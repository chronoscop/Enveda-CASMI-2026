#!/usr/bin/env python
"""AnalytiCon-collection prior premise (2026-10-24): what would a post-hoc boost of the pool candidates that COCONUT lists in its
'AnalytiCon Discovery NPs' collection do, if the test's structures come from Enveda's natural-product library (bought from
AnalytiCon Discovery, MS2Mol preprint section 4.1.1)?

[证据] behind it: 105 of the 250 enveda-np-examples structures (0.42) are in that collection, against 0.10-0.23 of the COCONUT
structures of the public libraries and 0.0077 of COCONUT.

For the view instances of M3 runs (oof.parquet; the mean over the runs = seeds), the answer's rank after m3 + beta * AC, where AC = a
pool candidate whose official key is in the collection (PubChem-only and generated candidates are never AC: in the B_pc / C_gen
twins the answer is not in COCONUT, as a class-2 PubChem-only or class-3 answer would not be). Reported per view (A_np, A, B, B_pc,
C_gen; E twins left out) and answer tag (AC / not AC): MRR@25 per beta (raw and dm weights), and test mixes: FIT view shares
(class 1 0.16 as A_np with its measured AC share, B 0.17 with the AC share of its answers set to p, B_pc 0.15, C_gen 0.52 either as
all its instances or as the twins of AC answers only: a class-3 answer that is a relative of collection structures).

    python scripts/probes/ac_prior.py [--runs runs/m3_20261022T122216Z,..._2,..._3] [--coconut-full /root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip]

Writes runs/probes/ac_prior.md and .parquet (per view instance: tag and reciprocal rank per beta).
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402

BETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e6]
FIT = {"A": 0.16, "B": 0.17, "B_pc": 0.15, "C_gen": 0.52}
COLLECTION = "AnalytiCon Discovery NPs"


def analyticon_keys(full_zip):
    """InChIKey14 of the COCONUT entries in the collection, cached in runs/probes/coconut_analyticon.parquet."""
    cache = paths.repo_root() / "runs/probes/coconut_analyticon.parquet"
    if not cache.is_file():
        z = zipfile.ZipFile(full_zip)
        c = pd.read_csv(z.open(z.namelist()[0]), usecols=["standard_inchi_key", "collections"], dtype=str)
        c = c[c.collections.fillna("").str.contains(COLLECTION, regex=False)]
        pd.DataFrame({"key": c.standard_inchi_key.str[:14].drop_duplicates()}).to_parquet(cache, index=False)
    return set(pd.read_parquet(cache).key)


def reciprocal_ranks(run, ac_pool):
    """[n_instances, len(BETAS)] reciprocal ranks (MRR@25 terms) of the answer after the boost, indexed by qidx."""
    oof = pq.read_table(Path(run) / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"]).to_pandas()
    pool_row = oof.source.to_numpy() == 0
    ac = np.zeros(len(oof), bool)
    ac[pool_row] = ac_pool[oof.id.to_numpy(np.int64)[pool_row]]
    codes, uniq = pd.factorize(oof.qidx.to_numpy())
    is_answer = oof.is_answer.to_numpy(bool)
    m3 = oof.m3.to_numpy(np.float64)
    a_score = np.full(len(uniq), np.nan)
    a_ac = np.zeros(len(uniq), bool)
    a_score[codes[is_answer]] = m3[is_answer]
    a_ac[codes[is_answer]] = ac[is_answer]
    out = np.zeros((len(uniq), len(BETAS)))
    for j, beta in enumerate(BETAS):
        above = (m3 + beta * ac) > (a_score[codes] + beta * a_ac[codes])
        rank = 1 + np.bincount(codes, weights=(above & ~is_answer).astype(float), minlength=len(uniq))
        out[:, j] = np.where(np.isnan(a_score) | (rank > 25), 0.0, 1.0 / rank)
    return pd.DataFrame(out, index=uniq, columns=[f"b{j}" for j in range(len(BETAS))]), pd.Series(a_ac, index=uniq)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs/m3_20261022T122216Z,runs/m3_20261022T122216Z_2,runs/m3_20261022T122216Z_3")
    parser.add_argument("--coconut-full", default="/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
    parser.add_argument("--out", default="runs/probes/ac_prior")
    args = parser.parse_args()
    runs = args.runs.split(",")
    keys = analyticon_keys(args.coconut_full)
    config = json.loads((Path(runs[0]) / "config.json").read_text())
    stage1 = json.loads((Path(config["m1_run"]) / "stage1.json").read_text())
    pool_key = pd.read_parquet(Path(stage1["dirs"]["pool"]) / "pool.parquet", columns=["official_key"]).official_key
    ac_pool = pool_key.isin(keys).to_numpy()
    total, tag = None, None
    for run in runs:
        rr, a_ac = reciprocal_ranks(run, ac_pool)
        total = rr if total is None else total.add(rr, fill_value=0.0)
        tag = a_ac if tag is None else tag
        print(f"{run}: {len(rr):,} view instances", flush=True)
    rr = total / len(runs)
    res = pd.read_parquet(Path(runs[0]) / "results.parquet", columns=["qidx", "view", "pc_only", "query_lib", "official_key",
                                                                      "rank_m3", "w_B_all"]).set_index("qidx")
    res = res[~res.pc_only.astype(bool)]
    t = res.join(rr, how="inner")
    t["ac_key"] = t.official_key.isin(keys).to_numpy()   # the answer's structure is in the collection (any view)
    t["ac_answer"] = tag.reindex(t.index).fillna(False).astype(bool).to_numpy()   # ... and the answer is an AC pool candidate
    check = np.where((t.rank_m3 >= 1) & (t.rank_m3 <= 25), 1.0 / t.rank_m3.clip(lower=1), 0.0)
    t["view2"] = np.where((t.view == "A") & (t.query_lib == "enveda-np-examples"), "A_np", t.view)
    t["w"] = np.where(t.view.isin(["B", "B_pc", "C_gen"]), t.w_B_all.fillna(1.0), 1.0)
    cols = [f"b{j}" for j in range(len(BETAS))]
    lines = [f"# AnalytiCon-collection prior (post-hoc m3 + beta * AC): {', '.join(Path(r).name for r in runs)}", "",
             f"Collection keys {len(keys):,}, in the pool {int(ac_pool.sum()):,}. Beta 0 against the runs' own rank_m3 (first run): "
             f"mean |difference| {np.abs(check - t.b0.to_numpy()).mean():.4f} (seed mean vs one seed).", "",
             "| view | answer | instances | dm weight share | " + " | ".join(f"β {b:g}" for b in BETAS) + " |",
             "|---" * (4 + len(BETAS)) + "|"]
    per = {}
    for view in ("A_np", "A", "B", "B_pc", "C_gen"):
        v = t[t.view2 == view]
        for label, m in (("AC", v.ac_key.to_numpy()), ("not AC", ~v.ac_key.to_numpy())):
            g = v[m]
            if not len(g):
                continue
            w = g.w.to_numpy()
            raw = [g[c].mean() for c in cols]
            dm = [float(np.sum(g[c].to_numpy() * w) / w.sum()) for c in cols]
            per[(view, label)] = (raw, dm)
            lines.append(f"| {view} | {label} | {len(g):,} | {w.sum() / v.w.sum():.3f} | "
                         + " | ".join(f"{a:.4f} / {b:.4f}" for a, b in zip(raw, dm)) + " |")
    lines += ["", "Cells: raw / dm. 'AC' = the answer's structure is in the collection; in B_pc / C_gen its twin answer is not in the "
              "pool, so it is not boosted there.", "",
              "## Test mixes (FIT shares; class 1 = A_np at its measured AC share; p = AC share of the B answers; dm weights)", "",
              "| C_gen as | p | " + " | ".join(f"β {b:g}" for b in BETAS) + " | best β gain |", "|---" * (3 + len(BETAS)) + "|"]
    v = t[t.view2 == "A_np"]
    p_a = float(v.ac_key.mean())
    for cgen in ("all instances", "AC twins"):
        for p in (None, 0.1, 0.2, 0.3, 0.42, 0.6, 0.8):
            if p is None:   # the CV's own AC share of the B answers (dm)
                v = t[t.view2 == "B"]
                p_b = float(v.w[v.ac_key].sum() / v.w.sum())
            else:
                p_b = p
            vals = []
            for j in range(len(BETAS)):
                tot = FIT["A"] * (p_a * per[("A_np", "AC")][0][j] + (1 - p_a) * per[("A_np", "not AC")][0][j])
                tot += FIT["B"] * (p_b * per[("B", "AC")][1][j] + (1 - p_b) * per[("B", "not AC")][1][j])
                v = t[t.view2 == "B_pc"]
                tot += FIT["B_pc"] * float(np.sum(v[cols[j]] * v.w) / v.w.sum())
                if cgen == "AC twins":
                    tot += FIT["C_gen"] * per[("C_gen", "AC")][1][j]
                else:
                    v = t[t.view2 == "C_gen"]
                    tot += FIT["C_gen"] * float(np.sum(v[cols[j]] * v.w) / v.w.sum())
                vals.append(tot / sum(FIT.values()))
            best = int(np.argmax(vals))
            lines.append(f"| {cgen} | {'CV %.3f' % p_b if p is None else p} | " + " | ".join(f"{x:+.4f}" if j else f"{x:.4f}"
                                                                                      for j, x in enumerate(np.array(vals) - np.r_[0, [vals[0]] * (len(vals) - 1)]))
                         + f" | β {BETAS[best]:g}: {vals[best] - vals[0]:+.4f} |")
    lines += ["", f"Class 1 (A_np) AC share {p_a:.3f}. Cells after β 0 are differences to β 0."]
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / args.out
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    t.drop(columns=["w_B_all"]).to_parquet(out.with_suffix(".parquet"))
    print(text, flush=True)


if __name__ == "__main__":
    main()
