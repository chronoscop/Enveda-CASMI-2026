#!/usr/bin/env python
"""Test-set family features, the relatedness premise (Fable round 25 B2; 2026-10-17). Before building anchors and
candidate features, check that an anchor's structure recognises a relative's spectrum inside a test-like batch.

Batches of 400 view-B queries (role seed 0, answer in the pool; one query per structure) from one CV fold, at two
densities: "random", and "dense" (relative clusters of at most 5 added until 17% of the batch has a Tanimoto >= 0.7
relative in it, the np-examples' share; the rest random). Anchors: up to 150 members identified by v17 out-of-fold (top-1
correct), with their true structures (the detector is under test, not the anchor choice); targets: the other members.
Per (target, anchor) pair:
  e0    intensity share of the target's spectra explained by the anchor's pieces (chem/fragments: one / two bond cuts,
        +-2 H; peaks >= 1% of the base peak and below the precursor - 0.5; mean over up to 3 spectra);
  eD    the same with the pieces also shifted by D = target neutral mass (observed precursor and adduct) - anchor mass:
        the shift-aware support of Fable's B2;  gain = eD - e0;  eD_z = eD standardised over the target's anchors
        (median, 1.4826 MAD + 0.01);
  mcos  best modified cosine over up to 3 x 3 spectra ("raw": all peaks, as scripts/probes/family_propagation.py;
        "clean": peaks >= 1% of the base peak and below the precursor - 0.5), with the matched peaks of the best.
Relatives: Tanimoto(target answer, anchor) >= 0.7. Reported: recall at non-relative FPR 1% / 0.2% / 0.1% (all pairs);
at each density's own base rate, pair precision and best-anchor links (a target links to its top anchor when that one
clears the threshold); the common-modification prefilter (D within 0.005 Da of 0 or of a listed modification, either
sign) as the one registered variant. Gates (docs/experiments.md, registered before the run):
  G1  a shift-aware detector (eD, gain, eD_z) recalls >= 0.40 of the relative pairs at non-relative FPR 1%, and beats
      the raw modified cosine's >= 0.7 point (higher recall at that point's FPR);
  G2  with the best of them on the dense batches, some threshold on the grid (pair FPR 1% .. 0.02%) gives best-anchor
      links with precision >= 0.30 and recall >= 0.20 (targets linked to a relative / targets with a relative anchor);
      if not, the prefilter variant must.
G1 fails -> the line stops (Fable B6); G1 and G2 (or the prefilter's G2) pass -> anchors, features and the three-density
CV; G2 fails both ways -> stop as well. Read-only.

    python scripts/probes/family_relatedness.py [--batches 6] [--workers 22]

Writes runs/probes/family_relatedness.md and runs/probes/family_relatedness_pairs.parquet.
"""
import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family_propagation import fingerprints  # noqa: E402

from casmi import paths  # noqa: E402
from casmi.data.library import Library  # noqa: E402

COMMON = {  # neutral mass differences of common natural-product modifications (Da)
    "H2": 2.0156501, "CH2": 14.0156501, "O": 15.9949146, "H2O": 18.0105647, "C2H2": 26.0156501, "CO": 27.9949146,
    "C2H4": 28.0313001, "CH2O": 30.0105647, "O2": 31.9898292, "C2H2O": 42.0105647, "CO2": 43.9898292, "C5H8": 68.0626003,
    "SO3": 79.9568148, "C3H2O3": 86.0003939, "C5H8O4": 132.0422587, "C6H10O4": 146.0579088, "C9H6O2": 146.0367794,
    "C7H4O4": 152.0109584, "C6H10O5": 162.0528234, "C9H6O3": 162.0316941, "C6H8O6": 176.0320880, "C10H8O3": 176.0473441,
    "C12H20O9": 308.1107322, "C12H20O10": 324.1056468}
COMMON_MASSES = np.array(sorted(COMMON.values()))
FPR_GRID = (0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002)


def clean(mz, intensity, precursor, floor=0.01):
    keep = (intensity >= floor * intensity.max()) & (mz < precursor - 0.5) if len(mz) else np.zeros(0, bool)
    return mz[keep], intensity[keep]


def modified_cosine(a, b, tol=0.01):
    """(score, matched peaks): greedy modified cosine of two spectra (mz, intensity, precursor m/z); peaks match directly
    or shifted by the precursor difference; sqrt intensities; each peak used once."""
    (mz1, i1, p1), (mz2, i2, p2) = a, b
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0
    w1, w2 = np.sqrt(i1) / np.linalg.norm(np.sqrt(i1)), np.sqrt(i2) / np.linalg.norm(np.sqrt(i2))
    pairs = []
    for shift in (0.0, p1 - p2):
        d = np.abs(mz1[:, None] - (mz2[None, :] + shift))
        r, c = np.nonzero(d <= tol)
        pairs += list(zip(w1[r] * w2[c], r, c))
    pairs.sort(reverse=True)
    used1, used2, score = set(), set(), 0.0
    for s, r, c in pairs:
        if r in used1 or c in used2:
            continue
        used1.add(r)
        used2.add(c)
        score += s
    return float(score), len(used1)


def common_modification(delta, tol=0.005):
    d = np.abs(np.asarray(delta, np.float64))
    pos = np.clip(np.searchsorted(COMMON_MASSES, d), 1, len(COMMON_MASSES) - 1)
    near = np.minimum(np.abs(COMMON_MASSES[pos] - d), np.abs(COMMON_MASSES[pos - 1] - d))
    return (d <= tol) | (near <= tol)


def _batch(item):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from casmi.chem.fragments import explained, fragment_masses
    RDLogger.DisableLog("rdApp.*")
    batch, level, fold, targets, anchors, tanimoto = item
    frags = [fragment_masses(smiles) for _, smiles, _ in anchors]
    masses = [ExactMolWt(Chem.MolFromSmiles(smiles)) for _, smiles, _ in anchors]
    out = []
    for t, (tq, tspec) in enumerate(targets):
        tmass = float(np.median([s["neutral"] for s in tspec]))
        for a, (aq, _, aspec) in enumerate(anchors):
            f, delta = frags[a], tmass - masses[a]
            if abs(delta) > 0.005 and len(f):
                shifted = f + delta
                fd = np.unique(np.r_[f, shifted[shifted > 10.0]])
            else:
                fd = f
            e0 = float(np.mean([explained(f, s["mz"], s["it"], s["prec"], s["neg"], s["na"])[0] for s in tspec]))
            ed = float(np.mean([explained(fd, s["mz"], s["it"], s["prec"], s["neg"], s["na"])[0] for s in tspec])) if fd is not f else e0
            raw = max((modified_cosine((s["mz"], s["it"], s["prec"]), (u["mz"], u["it"], u["prec"])) for s in tspec for u in aspec),
                      default=(0.0, 0))
            cln = max((modified_cosine((s["cmz"], s["cit"], s["prec"]), (u["cmz"], u["cit"], u["prec"])) for s in tspec for u in aspec),
                      default=(0.0, 0))
            out.append((batch, level, fold, tq, aq, float(tanimoto[t, a]), delta, e0, ed, raw[0], raw[1], cln[0], cln[1]))
    return out


def dense_batch(members, neighbours, rng, size=400, share=0.17, max_family=5):
    chosen = []
    in_batch = set()
    for seed in rng.permutation([m for m in members if len(neighbours[m])]):
        with_relative = sum(any(j in in_batch for j in neighbours[i]) for i in chosen)
        if with_relative >= share * size or len(chosen) >= size:
            break
        if seed in in_batch:
            continue
        free = [j for j in neighbours[seed] if j not in in_batch]
        family = [int(seed)] + [int(j) for j in rng.permutation(free)[:max_family - 1]] if free else []
        for i in family[:size - len(chosen)]:
            chosen.append(i)
            in_batch.add(i)
    rest = [m for m in rng.permutation(members) if m not in in_batch][:size - len(chosen)]
    return np.array(chosen + [int(m) for m in rest])


def recall_at(x, rel, fpr):
    """(threshold, recall) at a non-relative FPR; a tie block at the threshold (discrete scores) counts as below it when
    it would push the FPR past 1.5x the target."""
    neg = x[~rel]
    tau = np.quantile(neg, 1.0 - fpr, method="higher")
    above = (x[rel] > tau) if (neg >= tau).mean() > 1.5 * fpr else (x[rel] >= tau)
    return tau, float(above.mean()) if rel.any() else float("nan")


def links(df, col, tau):
    """Best-anchor links per target: (precision, recall over targets with a relative anchor, linked targets)."""
    top = df.loc[df.groupby(["batch", "target"])[col].idxmax()]
    has = df.groupby(["batch", "target"]).rel.any()
    linked = top[top[col] >= tau]
    precision = float(linked.rel.mean()) if len(linked) else float("nan")
    recall = float(linked.rel.sum() / has.sum()) if has.sum() else float("nan")
    return precision, recall, len(linked)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/m3_20261016T213118Z_3", help="v17 seed-0 ranker (out-of-fold ranks)")
    parser.add_argument("--batches", type=int, default=6, help="batches per fold and density")
    parser.add_argument("--anchors", type=int, default=150)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--folds", default="0,1,2,3,4", help="smoke test: --folds 0 --batches 1")
    args = parser.parse_args()
    from rdkit import DataStructs
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    dirs = json.loads((Path(cfg["m1_run"]) / "stage1.json").read_text())["dirs"]
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "query_id", "view", "role_seed", "fold", "pc_only", "official_key",
                                                            "rank_m3", "query_instrument"])
    b = res[res.view.eq("B") & ~res.pc_only.astype(bool) & res.role_seed.eq(0)].drop_duplicates("official_key").reset_index(drop=True)
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles"])
    smiles = pool.drop_duplicates("official_key").set_index("official_key").output_smiles.reindex(b.official_key).to_numpy(dtype=object)
    fps = fingerprints(smiles)
    ok = np.array([f is not None for f in fps])
    b, smiles, fps = b[ok].reset_index(drop=True), smiles[ok], [f for f in fps if f is not None]
    identified = b.rank_m3.to_numpy() == 1

    cvq = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    lib = Library(dirs["library"])
    meta = lib.meta[["precursor_mz", "precursor_neutral_mass", "adduct"]]
    prec, neutral, adduct = meta.precursor_mz.to_numpy(), meta.precursor_neutral_mass.to_numpy(), meta.adduct.astype(str).to_numpy()
    spectra = []
    for qid in b.query_id:
        out = []
        for r in cvq[qid]:
            mz, it = lib.peaks(int(r))
            mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
            if len(mz) == 0 or not np.isfinite(neutral[r]):
                continue
            cmz, cit = clean(mz, it, prec[r])
            out.append({"mz": mz, "it": it, "cmz": cmz, "cit": cit, "prec": float(prec[r]), "neutral": float(neutral[r]),
                        "neg": adduct[r].endswith("-"), "na": "Na" in adduct[r]})
            if len(out) == 3:
                break
        spectra.append(out)
    has_spec = np.array([len(s) > 0 for s in spectra])

    rng = np.random.default_rng(0)
    items, stats = [], []
    for fold in [int(f) for f in args.folds.split(",")]:
        members = np.flatnonzero((b.fold.to_numpy() == fold) & has_spec)
        sub = [fps[i] for i in members]
        neighbours = {}
        for j, i in enumerate(members):
            sims = np.array(DataStructs.BulkTanimotoSimilarity(sub[j], sub))
            sims[j] = 0.0
            neighbours[int(i)] = members[sims >= 0.7].tolist()
        for level in ("random", "dense"):
            for k in range(args.batches):
                batch = rng.choice(members, 400, replace=False) if level == "random" else dense_batch(members, neighbours, rng)
                in_batch = set(batch.tolist())
                share = float(np.mean([any(j in in_batch for j in neighbours[int(i)]) for i in batch]))
                ident = batch[identified[batch]]
                anchors = rng.permutation(ident)[:args.anchors]
                targets = np.setdiff1d(batch, anchors)
                tani = np.array([DataStructs.BulkTanimotoSimilarity(fps[t], [fps[a] for a in anchors]) for t in targets])
                bid = len(items)
                stats.append((bid, level, int(fold), share, len(targets), len(anchors)))
                items.append((bid, level, int(fold), [(int(b.qidx.iat[t]), spectra[t]) for t in targets],
                              [(int(b.qidx.iat[a]), smiles[a], spectra[a]) for a in anchors], tani))
    print(f"{len(items)} batches; computing pairs with {args.workers} workers", flush=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, part in enumerate(ex.map(_batch, items), 1):
            rows += part
            if n % 10 == 0:
                print(f"  {n}/{len(items)} batches", flush=True)
    cols = ["batch", "level", "fold", "target", "anchor", "tanimoto", "delta", "e0", "eD", "mcos_raw", "mcos_raw_n", "mcos", "mcos_n"]
    df = pd.DataFrame(rows, columns=cols)
    df["gain"] = df.eD - df.e0
    g = df.groupby(["batch", "target"]).eD
    med = g.transform("median")
    mad = (df.eD - med).abs().groupby([df.batch, df.target]).transform("median")
    df["eD_z"] = (df.eD - med) / (1.4826 * mad + 0.01)
    df["mcos6"] = np.where(df.mcos_n >= 6, df.mcos, 0.0)
    df["rel"] = df.tanimoto >= 0.7
    df["common"] = common_modification(df.delta)
    tims = dict(zip(b.qidx, b.query_instrument.eq("timstof")))
    df["tims"] = df.target.map(tims).fillna(False).astype(bool)
    out_dir = paths.repo_root() / "runs" / "probes"
    df.to_parquet(out_dir / "family_relatedness_pairs.parquet", index=False)

    st = pd.DataFrame(stats, columns=["batch", "level", "fold", "share", "targets", "anchors"])
    rel = df.rel.to_numpy()
    lines = ["# Test-set family features: does the anchor's structure recognise a relative? (Fable round 25 B2)", "",
             f"v17 seed-0 out-of-fold ranks (`{args.run}`); view B, role seed 0, answers in the pool; {len(items)} batches of 400 "
             f"({args.batches} per fold and density), up to {args.anchors} identified anchors each.", "",
             "| density | batches | members with a relative in the batch | targets / batch | anchors / batch | targets with a relative anchor | relative anchors / target | pairs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for level in ("random", "dense"):
        s, d = st[st.level.eq(level)], df[df.level.eq(level)]
        per_t = d.groupby(["batch", "target"]).rel.sum()
        lines.append(f"| {level} | {len(s)} | {s.share.mean():.3f} | {s.targets.mean():.0f} | {s.anchors.mean():.0f} | {(per_t > 0).mean():.3f} | "
                     f"{per_t.mean():.3f} | {len(d):,} |")
    detectors = ["eD", "gain", "eD_z", "e0", "mcos_raw", "mcos", "mcos6"]
    lines += ["", f"## Recall of relative pairs at non-relative FPR (all pairs: {int(rel.sum()):,} relative, {int((~rel).sum()):,} not)", "",
              "| detector | FPR 1% | 0.2% | 0.1% | relatives median | non-relatives median |", "|---|---:|---:|---:|---:|---:|"]
    x_of = {c: df[c].to_numpy(np.float64) for c in detectors}
    for c in detectors:
        x = x_of[c]
        r = [recall_at(x, rel, f)[1] for f in (0.01, 0.002, 0.001)]
        lines.append(f"| {c} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | {np.median(x[rel]):.3f} | {np.median(x[~rel]):.3f} |")
    ref_fpr = float((x_of["mcos_raw"][~rel] >= 0.7).mean())
    ref_rec = float((x_of["mcos_raw"][rel] >= 0.7).mean())
    lines += ["", f"Raw modified cosine >= 0.7: FPR {ref_fpr:.4f}, recall {ref_rec:.3f} (family_propagation: 0.043 / 0.289). "
              f"Clean >= 0.8 with >= 6 peaks (Fable's fallback): FPR {float((x_of['mcos6'][~rel] >= 0.8).mean()):.4f}, "
              f"recall {float((x_of['mcos6'][rel] >= 0.8).mean()):.3f}."]
    if df.tims.any() and df[df.tims].rel.sum() >= 30:
        t = df[df.tims]
        lines += ["", f"timsTOF targets ({int(t.rel.sum())} relative pairs): recall at FPR 1% — " +
                  ", ".join(f"{c} {recall_at(t[c].to_numpy(np.float64), t.rel.to_numpy(), 0.01)[1]:.3f}" for c in detectors)]

    shift_aware = ["eD", "gain", "eD_z"]
    best = max(shift_aware, key=lambda c: recall_at(x_of[c], rel, 0.01)[1])
    best_rec = recall_at(x_of[best], rel, 0.01)[1]
    beats = recall_at(x_of[best], rel, max(ref_fpr, 1e-6))[1] > ref_rec
    g1 = best_rec >= 0.40 and beats
    lines += ["", f"**G1**: best shift-aware detector {best}: recall {best_rec:.3f} at FPR 1% (needs >= 0.40); at the raw cosine point's FPR "
              f"{ref_fpr:.4f} it recalls {recall_at(x_of[best], rel, max(ref_fpr, 1e-6))[1]:.3f} against {ref_rec:.3f} -> **{'PASS' if g1 else 'FAIL'}**"]

    def link_table(col, variant):
        x = df[col].to_numpy(np.float64)
        if variant == "prefilter":
            x = np.where(df.common.to_numpy(), x, -np.inf)
        d = df.assign(_x=x)
        rows_, ok_ = [], False
        for f in FPR_GRID:
            tau = np.quantile(x[~rel], 1.0 - f, method="higher")
            cells = []
            for level in ("random", "dense"):
                p, r, n = links(d[d.level.eq(level)], "_x", tau)
                cells.append(f"{p:.3f} / {r:.3f} ({n:,})")
                if level == "dense" and p >= 0.30 and r >= 0.20:
                    ok_ = True
            pair = d[d.level.eq("dense")]
            above = pair._x.to_numpy() >= tau
            pp = float(pair.rel.to_numpy()[above].mean()) if above.any() else float("nan")
            rows_.append(f"| {f:.4f} | {cells[0]} | {cells[1]} | {pp:.3f} |")
        return rows_, ok_

    lines += ["", f"## Base rate: best-anchor links with {best} (precision / recall over targets with a relative anchor, linked targets)", "",
              "Threshold = the detector's value at the given non-relative pair FPR (all pairs).", ""]
    g2 = {}
    for variant in ("all pairs", "prefilter"):
        if variant == "prefilter":
            lines += ["", f"Prefilter (D = 0 or a common modification within 0.005 Da): passes {df[df.rel].common.mean():.3f} of the relative "
                      f"pairs and {df[~df.rel].common.mean():.3f} of the others.", ""]
        lines += [f"**{variant}**", "", "| pair FPR | random | dense | dense pair precision |", "|---:|---|---|---:|"]
        table, g2[variant] = link_table(best, variant)
        lines += table
    passed2 = g2["all pairs"] or g2["prefilter"]
    lines += ["", f"**G2** (dense: precision >= 0.30 with recall >= 0.20 at some threshold): all pairs **{'PASS' if g2['all pairs'] else 'FAIL'}**, "
              f"prefilter **{'PASS' if g2['prefilter'] else 'FAIL'}**",
              "", f"**Decision (registered rule)**: {'build anchors, features and the three-density CV' if g1 and passed2 else 'stop the line and record'}."]
    (out_dir / "family_relatedness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
