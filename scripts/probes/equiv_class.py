#!/usr/bin/env python
"""Equivalence-class premise (2026-10-23; Fable round 31 question 1; docs/experiments.md 19:10 UTC): are the candidates that beat the
answer members of large families of near-identical candidates (one scaffold, many substituent placements), whose members each look
as good as an isolated candidate with the same evidence?

For the B / B_pc / C_gen view instances of one fold of an M3 run (oof.parquet), the top --top candidates by the M3 score; a
candidate's class is its Murcko scaffold (acyclic structures are classes of one); k = the class size within that top list.
Reported (raw and dm weights): the share of the candidates ranked above the answer with k >= 5, and on the decision pairs (the
answer against the best-ranked non-answer) P(k_rival > k_answer) - P(k_rival < k_answer), for errors and correct queries apart.

    python scripts/probes/equiv_class.py [--m3-run runs/m3_20261022T122216Z] [--fold 0] [--top 100] [--workers 8]

Writes runs/probes/equiv_class.md and .parquet (per view instance: answer rank, k of the answer and of the rival).
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402
from casmi.assets import read_json  # noqa: E402


def scaffolds(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        try:
            mol = Chem.MolFromSmiles(s)
            core = MurckoScaffold.GetScaffoldForMol(mol) if mol is not None else None
            key = Chem.MolToSmiles(core) if core is not None and core.GetNumAtoms() else ""
        except Exception:
            key = ""
        out.append(key)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261022T122216Z")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.monotonic()
    run = Path(args.m3_run)
    config = read_json(run / "config.json")
    oof = pq.read_table(run / "oof.parquet", filters=[("fold", "=", args.fold)]).to_pandas()
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "view", "fold", "component_id", "w_B_all", "rank_m3"])
    res = res[(res.fold == args.fold) & res.view.isin(["B", "B_pc", "C_gen"])].set_index("qidx")
    oof = oof[oof.qidx.isin(res.index)]
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    oof["pos"] = oof.groupby("qidx").cumcount() + 1
    top = oof[oof.pos <= args.top].copy()
    # structures of the three sources: pool / PubChem / generated ids -> SMILES
    stage1 = read_json(Path(config["m1_run"]) / "stage1.json")
    pool = pd.read_parquet(Path(stage1["dirs"]["pool"]) / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy(dtype=object)
    pc = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "output_smiles"]).sort_values("pc_id")
    gen = pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id")
    tables = {0: pool, 1: pc.output_smiles.to_numpy(dtype=object), 2: gen.output_smiles.to_numpy(dtype=object)}
    smiles = np.empty(len(top), dtype=object)
    for s, table in tables.items():
        m = top.source.to_numpy() == s
        smiles[m] = table[top.id.to_numpy(np.int64)[m]]
    unique = pd.unique(smiles)
    print(f"{res.shape[0]:,} view instances, {len(top):,} top-{args.top} rows, {len(unique):,} distinct SMILES; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    chunks = [unique[i:i + 2000].tolist() for i in range(0, len(unique), 2000)]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        keys = [k for part in ex.map(scaffolds, chunks) for k in part]
    scaffold_of = dict(zip(unique, keys))
    top["scaffold"] = [scaffold_of[s] for s in smiles]
    size = top.groupby(["qidx", "scaffold"]).scaffold.transform("size")
    top["k"] = np.where(top.scaffold.to_numpy() == "", 1, size.to_numpy())
    print(f"scaffolds in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    rows = []
    for q, g in top.groupby("qidx", sort=False):
        ans = g[g.is_answer.astype(bool)]
        if ans.empty:
            continue
        a_pos, a_k = int(ans.pos.iloc[0]), int(ans.k.iloc[0])
        rival = g[~g.is_answer.astype(bool)].iloc[0]
        above = g[g.pos < a_pos]
        rows.append({"qidx": q, "answer_pos": a_pos, "k_answer": a_k, "k_rival": int(rival.k), "rival_pos": int(rival.pos),
                     "above": len(above), "above_k5": int((above.k >= 5).sum())})
    t = pd.DataFrame(rows).set_index("qidx").join(res[["view", "w_B_all"]])
    t["w"] = t.w_B_all.fillna(1.0)
    t.to_parquet(paths.repo_root() / "runs/probes/equiv_class.parquet")
    err, ok = t[t.answer_pos > 1], t[t.answer_pos == 1]

    def wmean(x, w):
        return float(np.sum(x * w) / max(np.sum(w), 1e-12))
    lines = [f"# Equivalence classes of the M3 top {args.top} (Murcko scaffold), {run.name} fold {args.fold}", "",
             f"{len(t):,} view instances with the answer in the top {args.top}: {len(err):,} errors, {len(ok):,} correct.", "",
             "| subset | n | share of candidates above the answer with k ≥ 5 (raw / dm) | P(k_rival > k_answer) − P(k_rival < k_answer) (raw / dm) | ties |",
             "|---|---|---|---|---|"]
    verdict = {}
    for label, f in [("errors, all views", err), ("correct, all views", ok)] + [(f"errors, {v}", err[err.view == v]) for v in ("B", "B_pc", "C_gen")]:
        if f.empty:
            continue
        share_raw = f.above_k5.sum() / max(f.above.sum(), 1)
        share_dm = float((f.above_k5 * f.w).sum() / max((f.above * f.w).sum(), 1e-12))
        bigger, smaller = (f.k_rival > f.k_answer).to_numpy(float), (f.k_rival < f.k_answer).to_numpy(float)
        d_raw, d_dm = float(bigger.mean() - smaller.mean()), wmean(bigger - smaller, f.w.to_numpy())
        verdict[label] = {"share_k5_raw": round(float(share_raw), 4), "share_k5_dm": round(share_dm, 4), "d_raw": round(d_raw, 4), "d_dm": round(d_dm, 4)}
        lines.append(f"| {label} | {len(f):,} | {share_raw:.3f} / {share_dm:.3f} | {d_raw:+.3f} / {d_dm:+.3f} | {float((f.k_rival == f.k_answer).mean()):.3f} |")
    e = verdict.get("errors, all views", {})
    passed = bool(e and e["share_k5_dm"] > 0.5 and e["d_dm"] >= 0.10)
    lines += ["", "Class sizes: answer k median "
              f"{t.k_answer.median():.0f} (p90 {t.k_answer.quantile(0.9):.0f}); rival k median {t.k_rival.median():.0f} (p90 {t.k_rival.quantile(0.9):.0f}).",
              f"\nRegistered line (docs/experiments.md 2026-10-23 19:10 UTC): errors, share with k ≥ 5 > 0.5 and d ≥ +0.10 (dm): {'PASS' if passed else 'not passed'}.",
              f"\nTotal {(time.monotonic() - started) / 60:.1f} min."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs/probes/equiv_class.md").write_text(text, encoding="utf-8")
    (paths.repo_root() / "runs/probes/equiv_class.json").write_text(json.dumps({"pass": passed, "verdict": verdict}, indent=1), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
