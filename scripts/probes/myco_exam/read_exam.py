#!/usr/bin/env python
"""MycoMSBase exam reading (runs/probes/myco_exam/exam_manifest.md section 6; report only, no decision): per-molecule RR@25 of the two
finals on the official key, MRR overall and by layer, the paired d = B' - A' with molecule and generic-Murcko-scaffold bootstrap
intervals, the usability line of section 7.

Layers (section 6): L_pool = the answer's official key in A''s bundle pool (labels.in_pool, fixed before the runs); the others by A''s
candidate dump: L_pc = the answer among the PubChem candidates, L_gen = not there but among the generated candidates, L_none = not a
candidate. Also the label split (PubChem-only / neither) and the sensitivity rows (strict best train cosine < 0.9, HZI-copyright
molecules, molecules with an [M+H]+ spectrum).

    CASMI_CPUS=16 python scripts/probes/myco_exam/read_exam.py
Writes runs/probes/myco_exam/{read.json, rr.parquet, read.md}.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts/probes"))
sys.path.insert(0, str(ROOT / "scripts/probes/ext_v2"))
import score_external as se  # noqa: E402  (reciprocal_ranks)
from score_v2 import cluster_ci, scaffolds  # noqa: E402

EXAM = Path(os.environ.get("MYCO_EXAM_DIR", ROOT / "runs/probes/myco_exam"))   # override only for a mock test of this reader
DATA = EXAM / "data"
RUNS = EXAM / "runs"
ARMS = {"A": RUNS / "A", "B": RUNS / "B"}
SOURCE = {0: "pool", 1: "pubchem", 2: "generated"}
REPS = 2000


def boot(values, seed=0, reps=REPS):
    """Molecule bootstrap of the mean (score_external.ci's draws): (q2.5, q97.5, SD of the means)."""
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (reps, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(means.std(ddof=1))


def dumps(run_dir):
    out = []
    for d in sorted(Path(run_dir).rglob("candidate_dump")):
        c = pd.read_parquet(d / "candidates.parquet", columns=["molecule_id", "source", "official_key", "rank"])
        c["branch"] = d.parent.name
        out.append(c)
    return pd.concat(out, ignore_index=True)


def locate(dump, labels):
    """Per molecule: the answer's best source among the candidates (pool > pubchem > generated > none), its rank, the winner's source."""
    ans = labels.set_index("molecule_id").official_key
    d = dump[dump.official_key.to_numpy() == dump.molecule_id.map(ans).to_numpy()]
    rows = {}
    for m in labels.molecule_id:
        g = d[d.molecule_id == m]
        srcs = set(g.source.astype(int))
        best = next((SOURCE[s] for s in (0, 1, 2) if s in srcs), "none")
        rows[m] = {"answer_source": best, "answer_rank": int(g["rank"].min()) if len(g) else 0}
    first = dump[dump["rank"] == 1].drop_duplicates("molecule_id").set_index("molecule_id").source
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["winner_source"] = [SOURCE.get(int(first.get(m, -1)), "none") for m in out.index]
    out["branch"] = dump.drop_duplicates("molecule_id").set_index("molecule_id").branch.reindex(out.index).fillna("").to_numpy()
    return out


def row(name, mask, rr, scaf):
    rec = {"population": name, "n": int(mask.sum()), "scaffolds": int(len(set(scaf[mask])))}
    for arm in ARMS:
        x = rr[arm][mask]
        lo, hi, sd = boot(x)
        clo, chi = cluster_ci(x, scaf[mask])
        rec[arm] = {"mrr": float(x.mean()) if mask.any() else None, "lo": lo, "hi": hi, "cluster_lo": clo, "cluster_hi": chi,
                    "top1": float((x == 1).mean()) if mask.any() else None, "in_top25": float((x > 0).mean()) if mask.any() else None}
    d = rr["B"][mask] - rr["A"][mask]
    lo, hi, sd = boot(d)
    clo, chi = cluster_ci(d, scaf[mask])
    rec["d_B_minus_A"] = {"mean": float(d.mean()) if mask.any() else None, "lo": lo, "hi": hi, "se": max(sd, (hi - lo) / 3.92) if mask.any() else None,
                          "cluster_lo": clo, "cluster_hi": chi, "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    return rec


def main():
    from casmi.chem.structures import official_keys
    from casmi.metric import official as official_metric
    labels = pd.read_parquet(DATA / "labels.parquet")
    labels["molecule_id"] = labels.molecule_id.astype(str)
    subs = {a: d / "submission.csv" for a, d in ARMS.items()}
    frames = {a: pd.read_csv(p, dtype=str, keep_default_na=False) for a, p in subs.items()}
    for a, fr in frames.items():
        if set(fr.molecule_id) != set(labels.molecule_id):
            raise SystemExit(f"{a}: submission molecules differ from the exam's")
    smiles = sorted({s.strip() for fr in frames.values() for cell in fr.smiles for s in cell.split(";") if s.strip()})
    keys = dict(zip(smiles, official_keys(smiles, workers=int(os.environ.get("CASMI_CPUS", "16")))))
    rr = {a: se.reciprocal_ranks(p, labels, keys).reindex(labels.molecule_id).to_numpy(np.float64) for a, p in subs.items()}
    official_metric.install_dependencies()
    checks = {}
    for a in ARMS:
        value = official_metric.score(labels[["molecule_id", "smiles"]].copy(), frames[a][["molecule_id", "smiles"]].copy(), "molecule_id")
        checks[a] = {"official_v14": float(value), "mean_rr": float(rr[a].mean()), "agree": bool(abs(value - rr[a].mean()) < 1e-9),
                     "list_lengths": sorted({len([s for s in c.split(";") if s.strip()]) for c in frames[a].smiles})}
    loc = {a: locate(dumps(d), labels).reindex(labels.molecule_id) for a, d in ARMS.items()}
    layer = np.where(labels.in_pool.to_numpy(bool), "L_pool",
                     loc["A"].answer_source.map({"pubchem": "L_pc", "generated": "L_gen", "none": "L_none", "pool": "L_pool?"}).to_numpy())
    labels["layer"] = layer
    scaf = scaffolds(labels.smiles.tolist())
    labels["scaffold"] = scaf
    pops = {"all": np.ones(len(labels), bool)}
    for name in ("L_pool", "L_pc", "L_gen", "L_none", "L_pool?"):
        if (layer == name).any():
            pops[name] = layer == name
    pops["not in pool (L_pc + L_gen + L_none)"] = ~labels.in_pool.to_numpy(bool)
    pops["label: PubChem only"] = (labels.population == "pubchem_only").to_numpy()
    pops["label: neither"] = (labels.population == "neither").to_numpy()
    pops["strict (best train cos < 0.9)"] = (labels.best_train_cos < 0.9).to_numpy()
    pops["copyright HZI only"] = labels.copyright_hzi_only.to_numpy(bool)
    pops["has [M+H]+"] = labels.main_adduct.to_numpy(bool)
    pops["B' high branch (s* >= .8)"] = (loc["B"].branch == "branch_high").to_numpy()
    pops["B' low branch"] = (loc["B"].branch == "branch_low").to_numpy()
    rows = [row(n, m, rr, scaf) for n, m in pops.items() if m.any()]
    a_pool = next(r for r in rows if r["population"] == "L_pool")["A"]["mrr"]
    usable = {"n_molecules": int(len(labels)), "n_ge_100": bool(len(labels) >= 100), "A_mrr_L_pool": a_pool,
              "A_L_pool_in_.30_.85": bool(a_pool is not None and 0.30 <= a_pool <= 0.85)}
    usable["usable"] = usable["n_ge_100"] and usable["A_L_pool_in_.30_.85"]
    d_all = next(r for r in rows if r["population"] == "all")["d_B_minus_A"]
    usable["review_trigger_|d|>=.04_and_>3SE"] = bool(abs(d_all["mean"]) >= 0.04 and abs(d_all["mean"]) > 3 * d_all["se"])
    cross = {a: pd.crosstab(labels.layer, loc[a].answer_source.to_numpy()).to_dict() for a in ARMS}
    losses = {}
    for a in ARMS:
        r = loc[a].answer_rank.to_numpy()
        cat = np.where(r == 1, "first", np.where((r > 1) & (r <= 25), "2-25", np.where(r > 25, "listed beyond 25", "not listed")))
        losses[a] = {lay: pd.Series(cat[layer == lay]).value_counts().to_dict() for lay in sorted(set(layer))}
        losses[a]["winner_source_when_not_first"] = {lay: pd.Series(loc[a].winner_source.to_numpy()[(layer == lay) & (cat != "first")]).value_counts().to_dict()
                                                     for lay in sorted(set(layer))}
    manifest = json.loads((ARMS["B"] / "submission_manifest.json").read_text())
    report = {"checks": checks, "usability": usable, "rows": rows, "layer_counts": pd.Series(layer).value_counts().to_dict(),
              "answer_source_by_layer": cross, "answer_rank_by_layer": losses, "gate_B": manifest.get("gate"),
              "manifest_sha256": (EXAM / "exam_manifest.md.sha256").read_text().split()[0]}
    (EXAM / "read.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    out = labels.assign(rr_A=rr["A"], rr_B=rr["B"], d=rr["B"] - rr["A"])
    for a in ARMS:
        out = out.merge(loc[a].add_suffix(f"_{a}"), left_on="molecule_id", right_index=True, how="left")
    out.to_parquet(EXAM / "rr.parquet", index=False)

    def f(x):
        return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    lines = ["| 人群 | n | 骨架 | A′ MRR（分子区间；骨架区间）/ top1 | B′ MRR / top1 | d = B′ − A′（分子区间；骨架区间）好 / 坏 |", "|---|---:|---:|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['population']} | {r['n']} | {r['scaffolds']} | {f(r['A']['mrr'])}（{f(r['A']['lo'])}–{f(r['A']['hi'])}；{f(r['A']['cluster_lo'])}–{f(r['A']['cluster_hi'])}）/ {f(r['A']['top1'])} "
                     f"| {f(r['B']['mrr'])}（{f(r['B']['lo'])}–{f(r['B']['hi'])}）/ {f(r['B']['top1'])} "
                     f"| {r['d_B_minus_A']['mean']:+.4f}（{r['d_B_minus_A']['lo']:+.4f}..{r['d_B_minus_A']['hi']:+.4f}；{r['d_B_minus_A']['cluster_lo']:+.4f}..{r['d_B_minus_A']['cluster_hi']:+.4f}）{r['d_B_minus_A']['better']} / {r['d_B_minus_A']['worse']} |")
    (EXAM / "read.md").write_text("\n".join(lines) + "\n\n```json\n" + json.dumps({"checks": checks, "usability": usable, "layer_counts": report["layer_counts"],
                                                                                    "answer_rank_by_layer": losses, "gate_B": report["gate_B"]}, indent=1, default=str) + "\n```\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(json.dumps({"checks": checks, "usability": usable}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
