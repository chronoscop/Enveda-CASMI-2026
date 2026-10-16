#!/usr/bin/env python
"""Which kinds of PubChem depositors mark the test's kind of molecules, and do they say more than the total count
(2026-10-16, before the split-popularity counts of scripts/build_popularity_split.py enter the ranker)? Read-only.

(1) Spectra proxies. A CV class-2 answer (B) has public spectra by construction; a test class-2 answer by definition has none.
A source that marks B answers more often than COCONUT structures without spectra *of the same overall popularity* proxies
"has public spectra" and must not be a feature (MoNA is the known case). Matching on popularity separates this from plain
fame: public libraries were measured on purchased standards, so vendors mark B answers more often too, but no more often than
equally popular structures without spectra. Popularity = distinct non-spec, non-own sources, binned 0, 1-2, 3-5, 6-10, 11-20,
21-50, 51-100, >100. Groups: official class-1 examples (np-examples), B answers, E twins' answers (synthetic), enveda-180
answers, COCONUT structures with / without spectra (samples, mass 150-1200).

(2) Information beyond the total. For the B queries of a ranker run with --save-oof, the answer against its strongest
competitor (best-scored wrong candidate; generated candidates carry no counts, as in the features): the share of pairs in
which each category's count favours the answer or the competitor, and the cross-validated AUC of a logistic model on the
category differences against one on the total's difference (dm weights).

    python scripts/probes/popsplit_audit.py --split artifacts/pubchem_popularity_split/<key> --pairs runs/probes/popsplit_work/pairs.npy

Writes runs/probes/popsplit_audit.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.popularity import hash_keys

M1_RUN = "runs/m1_20261011T042236Z"
BINS = [0, 1, 3, 6, 11, 21, 51, 101]
KEPT = ["vend_bio", "vend", "lit", "db", "screen"]


def key_index(keys_sorted, official_keys):
    """Row of each official key in the artifact's sorted hash table, -1 when absent."""
    h = hash_keys(np.asarray(official_keys, dtype=object))
    pos = np.clip(np.searchsorted(keys_sorted, h), 0, len(keys_sorted) - 1)
    return np.where(np.asarray(keys_sorted[pos]) == h, pos, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--run", default="runs/m3_20261015T190122Z")
    parser.add_argument("--features", default="artifacts/novelty/v15_features.parquet")
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args()
    split = Path(args.split)
    manifest = json.loads((split / "manifest.json").read_text())
    columns = manifest["columns"]
    keys = np.load(split / "keys.npy", mmap_mode="r")
    counts = np.load(split / "counts.npy", mmap_mode="r")
    sources = pd.read_csv(split / "sources.tsv", sep="\t", quoting=3, na_filter=False)
    code = np.load(args.pairs, mmap_mode="r")
    pair_key = np.asarray(code) >> 10
    kept = [columns.index(c) for c in KEPT]

    dirs = json.load(open(Path(M1_RUN) / "stage1.json"))["dirs"]
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "exact_mass", "in_train", "in_coconut"])
    run = Path(args.run)
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "qidx_base", "view", "is_np", "pc_only", "official_key",
                                                            "rank_m3", "w_B_all"])
    rng = np.random.default_rng(0)
    in_range = pool.exact_mass.between(150, 1200).to_numpy()
    with_spec = np.flatnonzero(pool.in_coconut.to_numpy() & pool.in_train.to_numpy() & in_range)
    without = np.flatnonzero(pool.in_coconut.to_numpy() & ~pool.in_train.to_numpy() & in_range)
    groups = {
        "np-examples": res[res.view.eq("A") & res.is_np].official_key.unique(),
        "B answers": res[res.view.eq("B") & ~res.pc_only].official_key.unique(),
        "E twins (synthetic)": res[res.view.eq("B") & res.pc_only].official_key.unique(),
        "enveda-180": res[res.view.eq("A") & ~res.is_np].official_key.unique(),
        "COCONUT with spectra": pool.official_key.to_numpy()[rng.choice(with_spec, args.sample, replace=False)],
        "COCONUT without spectra": pool.official_key.to_numpy()[rng.choice(without, args.sample, replace=False)]}
    rows = {g: key_index(keys, k) for g, k in groups.items()}

    def table(idx):
        c = np.zeros((len(idx), len(columns)), np.int64)
        hit = idx >= 0
        c[hit] = np.asarray(counts[idx[hit]], np.int64)
        return c

    def source_sets(idx):
        """Set of source ids of each structure row (empty when absent)."""
        out = []
        for i in idx:
            if i < 0:
                out.append(set())
                continue
            lo, hi = np.searchsorted(pair_key, [i, i + 1])
            out.append(set((np.asarray(code[lo:hi]) & 1023).tolist()))
        return out

    tab = {g: table(i) for g, i in rows.items()}
    sets = {g: source_sets(i) for g, i in rows.items()}
    lines = ["# Split popularity audit (PubChem depositors by kind)", "",
             f"Artifact `{split}`; categories {columns}; spec and own are never features.", "",
             "## 1. Share of each group with at least one source of each category", "",
             "| group | n | in PubChem | " + " | ".join(columns) + " | median kept sources |", "|---|---:|---:|" + "---:|" * (len(columns) + 1)]
    for g, c in tab.items():
        kept_n = c[:, kept].sum(axis=1)
        lines.append(f"| {g} | {len(c):,} | {(rows[g] >= 0).mean():.3f} | " + " | ".join(f"{(c[:, j] > 0).mean():.3f}" for j in range(len(columns)))
                     + f" | {np.median(kept_n):.0f} |")

    # popularity-matched ratio of each source: B answers against COCONUT without spectra, bins of kept sources
    def bins_of(c):
        return np.digitize(c[:, kept].sum(axis=1), BINS) - 1
    b_bins, r_bins = bins_of(tab["B answers"]), bins_of(tab["COCONUT without spectra"])
    b_w = np.bincount(b_bins, minlength=len(BINS)).astype(float)
    r_n = np.bincount(r_bins, minlength=len(BINS)).astype(float)
    weight_ref = np.divide(b_w, r_n, out=np.zeros_like(b_w), where=r_n > 0)[r_bins]   # reference reweighted to B's bins
    covered = b_w[r_n > 0].sum() / b_w.sum()
    n_sources = len(sources)
    has_b = np.zeros((len(b_bins), n_sources), bool)
    for i, s in enumerate(sets["B answers"]):
        has_b[i, list(s)] = True
    has_r = np.zeros((len(r_bins), n_sources), bool)
    for i, s in enumerate(sets["COCONUT without spectra"]):
        has_r[i, list(s)] = True
    has_np = np.zeros((len(sets["np-examples"]), n_sources), bool)
    for i, s in enumerate(sets["np-examples"]):
        has_np[i, list(s)] = True
    in_b_bins = np.isin(b_bins, np.flatnonzero(r_n > 0))
    share_b = has_b[in_b_bins].mean(axis=0)
    share_r = (has_r * weight_ref[:, None]).sum(axis=0) / max(weight_ref.sum(), 1e-12)
    share_raw_r = has_r.mean(axis=0)
    share_np = has_np.mean(axis=0)
    ratio = np.divide(share_b + 0.005, share_r + 0.005)
    frame = sources.assign(share_np=share_np, share_b=share_b, share_ref_matched=share_r, share_ref_raw=share_raw_r, ratio=ratio)
    lines += ["", f"## 2. Spectra proxies: B answers against COCONUT structures without spectra matched on popularity (bins of kept sources {BINS}; "
              f"{covered:.3f} of B's weight in bins the reference covers)", "",
              "Sources with matched ratio > 3 and B share > 0.02 (candidates for exclusion), then the category medians:", "",
              "| source | category | np-examples | B | ref. matched | ref. raw | ratio |", "|---|---|---:|---:|---:|---:|---:|"]
    proxy = (frame.ratio.to_numpy() > 3) & (frame.share_b.to_numpy() > 0.02) & frame.category.isin(KEPT).to_numpy()
    flagged = frame[(frame.ratio > 3) & (frame.share_b > 0.02)].sort_values("ratio", ascending=False)
    for r in flagged.itertuples():
        lines.append(f"| {r.source} | {r.category} | {r.share_np:.3f} | {r.share_b:.3f} | {r.share_ref_matched:.3f} | {r.share_ref_raw:.3f} | {r.ratio:.1f} |")
    lines += ["", "| category | sources with B share > 0.02 | median matched ratio | max |", "|---|---:|---:|---:|"]
    big = frame[frame.share_b > 0.02]
    for c, part in big.groupby("category"):
        lines.append(f"| {c} | {len(part)} | {part.ratio.median():.2f} | {part.ratio.max():.1f} |")
    frame.sort_values("share_b", ascending=False).to_csv(paths.repo_root() / "runs" / "probes" / "popsplit_sources.tsv", sep="\t", index=False)

    # (2) answer against its strongest competitor in the B queries of the OOF run
    b_q = res[res.view.eq("B") & ~res.pc_only]
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "is_answer", "m3"])
    feats = pd.read_parquet(args.features, columns=["pool_id", "generated", "pop_sid"])
    keep = oof.qidx.isin(b_q.qidx).to_numpy()
    oof, feats = oof[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
    cfg = json.loads((run / "config.json").read_text())
    pc_structures = pd.read_parquet(Path(cfg["pubchem"]["run"]) / "structures.parquet").sort_values("pc_id").official_key.to_numpy(dtype=object)
    gen_structures = pd.read_parquet(Path(cfg["generated"]["run"]) / "structures.parquet").sort_values("gen_id").official_key.to_numpy(dtype=object)
    ext_keys = np.concatenate([pool.official_key.to_numpy(dtype=object), pc_structures, gen_structures])
    wrong = oof[~oof.is_answer.astype(bool)]
    comp_row = wrong.groupby("qidx").m3.idxmax()
    ans_row = oof[oof.is_answer.astype(bool)].groupby("qidx").m3.idxmax()
    common = comp_row.index.intersection(ans_row.index)
    a_rows, c_rows = ans_row.reindex(common).to_numpy(), comp_row.reindex(common).to_numpy()

    cat_ids = np.array([KEPT.index(c) if c in KEPT else -1 for c in sources.category])
    cat_ids[proxy] = -1                               # section 4: the flagged spectra proxies leave the kept categories

    def clean_counts(idx):
        out = np.zeros((len(idx), len(KEPT)))
        for i, s in enumerate(source_sets(idx)):
            c = cat_ids[list(s)] if s else np.zeros(0, int)
            out[i] = np.bincount(c[c >= 0], minlength=len(KEPT))
        return out

    def row_counts(r):
        ids = feats.pool_id.to_numpy(np.int64)[r]
        idx = key_index(keys, ext_keys[ids])
        c = table(idx)
        gen = feats.generated.to_numpy()[r] > 0
        c[gen] = 0
        clean = clean_counts(np.where(gen, -1, idx))
        return np.log1p(c[:, kept].astype(np.float64)), feats.pop_sid.to_numpy(np.float64)[r], np.log1p(clean)
    ca, ta, ka = row_counts(a_rows)
    cc, tc, kc = row_counts(c_rows)
    meta = b_q.set_index("qidx").reindex(common)
    w = meta.w_B_all.fillna(0).to_numpy(np.float64)
    fail = meta.rank_m3.to_numpy() > 1
    lines += ["", f"## 3. Answer against its strongest competitor, B queries of `{run.name}` ({len(common):,} queries; failures "
              f"{fail.mean():.3f}); shares weighted dm", "",
              "| evidence | failures: favours answer | favours competitor | successes: favours answer | favours competitor |",
              "|---|---:|---:|---:|---:|"]

    def favour(da, mask):
        ww = w[mask]
        return float((ww * (da[mask] > 0)).sum() / ww.sum()), float((ww * (da[mask] < 0)).sum() / ww.sum())
    evidences = {"total deposits (pop_sid)": ta - tc, "kept sources (sum)": ca.sum(1) - cc.sum(1),
                 **{c: ca[:, j] - cc[:, j] for j, c in enumerate(KEPT)}}
    for name, d in evidences.items():
        fa, fc = favour(d, fail)
        sa, sc = favour(d, ~fail)
        lines.append(f"| {name} | {fa:.3f} | {fc:.3f} | {sa:.3f} | {sc:.3f} |")

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    # symmetric pairs: (answer - competitor, 1) and (competitor - answer, 0); 5 folds by query
    fold = np.random.default_rng(1).integers(0, 5, len(common))
    sets_x = {"total": (ta - tc)[:, None], "kept sum": (ca.sum(1) - cc.sum(1))[:, None], "categories": ca - cc,
              "total + categories": np.column_stack([ta - tc, ca - cc]),
              "section 4: kept sum without proxies": (np.log1p(np.expm1(ka).sum(1)) - np.log1p(np.expm1(kc).sum(1)))[:, None],
              "section 4: categories without proxies": ka - kc}
    lines += ["", "Cross-validated AUC (5 folds by query, dm weights) of a logistic model telling the answer from its competitor:", "",
              "| inputs | AUC all | AUC failures |", "|---|---:|---:|"]
    for name, x in sets_x.items():
        score = np.zeros(len(common))
        for k in range(5):
            tr, te = fold != k, fold == k
            X = np.vstack([x[tr], -x[tr]])
            y = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
            model = LogisticRegression(max_iter=1000).fit(X, y, sample_weight=np.r_[w[tr], w[tr]])
            score[te] = model.decision_function(x[te])
        both = np.r_[score, -score]
        yy = np.r_[np.ones(len(score)), np.zeros(len(score))]
        ww = np.r_[w, w]
        auc_all = roc_auc_score(yy, both, sample_weight=ww)
        m2 = np.r_[fail, fail]
        auc_fail = roc_auc_score(yy[m2], both[m2], sample_weight=ww[m2])
        lines.append(f"| {name} | {auc_all:.4f} | {auc_fail:.4f} |")
    lines += ["", f"Section 4: the {int(proxy.sum())} kept-category sources flagged in section 2 (matched ratio > 3, B share > 0.02) "
              "removed from the counts (the pre-registered rule): " + "; ".join(sorted(sources.source[proxy]))]
    out = paths.repo_root() / "runs" / "probes" / "popsplit_audit.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
