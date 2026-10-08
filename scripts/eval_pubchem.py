#!/usr/bin/env python
"""CV of the PubChem channel (skeleton): can the M2 model find class-2 answers among PubChem compounds?

    python scripts/eval_pubchem.py --m1-run runs/m1_<UTC> --m2-run runs/m2_<UTC> --b-other 1000

View B_pc: the class-2 queries of the M1 run (their whole leakage component is out of the reference
library) with the answer treated as PubChem-only. The PubChem list removes structures that are in the pool,
except the answer's own component, so the answer can come back only through PubChem; the M1 list of the
query is assumed not to contain it. Reported per subset (B_tims_np, B_tims, B_other sample):
  window size and distinct structures; answer present among the pass-1 structures (stereo-free SMILES: a
  lower bound, tautomers can be written differently); answer within the pass-1 top_k; MRR@25 of the PubChem
  list alone; and fixed slot rules that merge the M1 list with the PubChem list, scored on B_pc (answer only
  via PubChem) and on B (answer in the pool, M1 rank from the score report): the gain and the cost.
M2 logits come from the fold model of each query's fold, i.e. trained without that fold.
Outputs runs/pc_<UTC>/: results.parquet, report.md, config.json.
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.pubchem import PubChemIndex
from casmi.chem.structures import limit_child_threads
from casmi.data.library import Library
from casmi.evaluation.views import bootstrap_ci, reciprocal_rank
from casmi.models.fingerprint import GpuCSR, TrainParams, load_model, predict_logits
from casmi.retrieval.rank import neutral_mass

_W = {}


class _Exclude:
    """Pool keys minus the answer's own component (the answer stays findable through PubChem)."""

    def __init__(self, pool, allowed):
        self.pool, self.allowed = pool, allowed

    def __contains__(self, key):
        return key in self.pool and key not in self.allowed


def _init(pubchem_dir, pool_path):
    from casmi.retrieval import pubchem_channel
    pubchem_channel.init_worker()
    _W["index"] = PubChemIndex(pubchem_dir)
    _W["pool"] = frozenset(pd.read_parquet(pool_path, columns=["official_key"]).official_key)


def _task(item):
    from casmi.retrieval.pubchem_channel import pubchem_list
    qidx, masses, logits, allowed, answer_key, answer_smiles, top_k = item
    started = time.monotonic()
    final, diag = pubchem_list(_W["index"], masses, logits, _Exclude(_W["pool"], frozenset(allowed)), top_k=top_k,
                               target_smiles=answer_smiles)
    keys = [k for k, _, _, _ in final]
    return {"qidx": qidx, "pc_rank": keys.index(answer_key) + 1 if answer_key in keys else 0, "pc_listed": len(keys),
            "top_cid": final[0][3] if final else -1, "seconds": round(time.monotonic() - started, 2),
            **{f"pc_{k}": v for k, v in diag.items()}}


def bundle_logits(m2_run, folds_needed, row_lists, fold_of, device):
    """Mean M2 logits per query from the model of the query's fold."""
    config = read_json(m2_run / "config.json")
    binned = Path(config["binned_dir"])
    params = TrainParams(**config["train_params"])
    indptr = np.load(binned / "indptr.npy")
    csr = GpuCSR(indptr, np.load(binned / "indices.npy"), np.load(binned / "values.npy"),
                 read_json(binned / "manifest.json")["stats"]["n_bins"], device)
    cond = torch.as_tensor(np.load(binned / "cond.npy"), device=device)
    out = np.zeros((len(row_lists), 2215), np.float32)
    for fold in folds_needed:
        mine = np.flatnonzero(fold_of == fold)
        if not len(mine):
            continue
        model = load_model(m2_run / f"fold_{fold}" / "best.pt", csr.n_cols, cond.shape[1], params, device)
        rows = [row_lists[i] for i in mine]
        owner = torch.as_tensor(np.repeat(np.arange(len(rows)), [len(r) for r in rows]), device=device)
        logits = predict_logits(model, csr, cond, np.concatenate(rows))
        mean = torch.zeros((len(rows), logits.shape[1]), device=device).index_add_(0, owner, logits)
        mean /= torch.bincount(owner, minlength=len(rows)).clamp_min(1).unsqueeze(1).float()
        out[mine] = mean.cpu().numpy()
    return out


def merged_rank(pc_rank, pool_rank, rule):
    """Answer position after merging the M1 list (answer at pool_rank, 0 = absent) with the PubChem list
    (answer at pc_rank). Rules: interleave_pool (M1 first), interleave_pc (PubChem first), slots3 (PubChem
    in positions 3, 6, 9, ...), pool_only."""
    pc_rank, pool_rank = np.asarray(pc_rank), np.asarray(pool_rank)
    if rule == "pool_only":
        return np.where(pool_rank > 0, pool_rank, 0)
    if rule == "interleave_pool":
        return np.where(pool_rank > 0, 2 * pool_rank - 1, np.where(pc_rank > 0, 2 * pc_rank, 0))
    if rule == "interleave_pc":
        return np.where(pool_rank > 0, 2 * pool_rank, np.where(pc_rank > 0, 2 * pc_rank - 1, 0))
    if rule == "slots3":  # PubChem item j at position 3j; M1 item i at position i + floor((i - 1) / 2)
        return np.where(pool_rank > 0, pool_rank + (pool_rank - 1) // 2, np.where(pc_rank > 0, 3 * pc_rank, 0))
    raise ValueError(rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--m1-tag", default="top300", help="score_<tag> report with rank_m1")
    parser.add_argument("--m2-run", required=True)
    parser.add_argument("--b-other", type=int, default=1000, help="B-other queries sampled (B-timsTOF: all)")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-queries", type=int, default=0, help="random subset (smoke tests)")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    args = parser.parse_args()
    started = time.monotonic()
    out = paths.runs_dir() / f"pc_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    import build_assets as B
    from casmi.assets import asset_dir, is_complete
    pc_dir = asset_dir("pubchem", B.pubchem_spec(cfg))
    if not is_complete(pc_dir):
        raise SystemExit("Build the PubChem index first: python scripts/build_assets.py pubchem")
    m1_run, m2_run = Path(args.m1_run), Path(args.m2_run)
    stage1 = read_json(m1_run / "stage1.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet")
    b = queries[queries.view.eq("B") & queries.answer_pool_id.ge(0)]
    other = b[b.query_instrument.ne("timstof")]
    b = pd.concat([b[b.query_instrument.eq("timstof")], other.sample(min(args.b_other, len(other)), random_state=0)])
    if args.max_queries:
        b = b.sample(min(args.max_queries, len(b)), random_state=0)
    b = b.sort_values("qidx").reset_index(drop=True)
    m1_rank = pd.read_parquet(m1_run / f"score_{args.m1_tag}" / "results.parquet", columns=["qidx", "rank_m1"]).set_index("qidx").rank_m1
    b["rank_m1"] = m1_rank.reindex(b.qidx).to_numpy()
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = [np.asarray(cv_rows[q], np.int64) for q in b.query_id]
    meta = Library(dirs["library"]).meta
    masses = [[neutral_mass(meta.precursor_mz.iat[r], meta.adduct.iat[r])[0] for r in rs] for rs in rows]
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    members = structures.groupby("component_id").official_key.apply(list)
    print(f"{len(b):,} queries; computing M2 logits", flush=True)
    logits = bundle_logits(m2_run, sorted(b.fold.unique()), rows, b.fold.to_numpy(), torch.device("cuda"))
    items = [(int(q.qidx), masses[i], logits[i], members.get(q.component_id, [q.official_key]), q.official_key,
              pool.output_smiles.iat[int(q.answer_pool_id)], args.top_k) for i, q in enumerate(b.itertuples(index=False))]
    workers = args.workers or available_cpus()
    limit_child_threads()
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init, initargs=(str(pc_dir), str(dirs["pool"] / "pool.parquet"))) as ex:
        for n, record in enumerate(ex.map(_task, items, chunksize=4), 1):
            records.append(record)
            if n % 100 == 0:
                print(f"{n:,}/{len(items):,} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = b.drop(columns=["row_ids"], errors="ignore").merge(pd.DataFrame(records), on="qidx")
    res.to_parquet(out / "results.parquet", index=False)
    subsets = {"B_tims_np": res.is_np & res.query_instrument.eq("timstof"), "B_tims": res.query_instrument.eq("timstof"),
               "B_other_sample": res.query_instrument.ne("timstof")}
    lines = [f"# PubChem channel CV — {out.name}", "", f"M1 run {m1_run.name} (score_{args.m1_tag}), M2 run {m2_run.name}, "
             f"PubChem index {pc_dir.name}, pass-1 top_k {args.top_k}.", "",
             "| subset | n | window p50 / p90 | distinct p50 | answer in window* | in pass-1 top-k | PubChem list MRR@25 (95% CI) | R@1 | R@25 |",
             "|---|---:|---|---:|---:|---:|---|---:|---:|"]
    for name, sel in subsets.items():
        f = res[sel]
        if f.empty:
            continue
        rr = reciprocal_rank(f.pc_rank.to_numpy())
        ci = bootstrap_ci(rr, f.component_id.to_numpy())
        lines.append(f"| {name} | {len(f)} | {f.pc_window.median():.0f} / {f.pc_window.quantile(0.9):.0f} | {f.pc_distinct.median():.0f} | "
                     f"{(f.pc_target_pass1_rank > 0).mean():.3f} | {((f.pc_target_pass1_rank > 0) & (f.pc_target_pass1_rank <= args.top_k)).mean():.3f} | "
                     f"{rr.mean():.4f} ({ci[0]:.4f}–{ci[1]:.4f}) | {(f.pc_rank == 1).mean():.3f} | {((f.pc_rank > 0) & (f.pc_rank <= 25)).mean():.3f} |")
    lines += ["", "*present among the pass-1 structures by stereo-free canonical SMILES (lower bound).", "",
              "Merged lists (MRR@25): B_pc = answer only through PubChem; B = answer in the pool at its M1 rank.", "",
              "| rule | " + " | ".join(f"{n} B_pc | {n} B" for n in subsets) + " |", "|---|" + "---:|---:|" * len(subsets)]
    for rule in ("pool_only", "slots3", "interleave_pool", "interleave_pc"):
        cells = []
        for name, sel in subsets.items():
            f = res[sel]
            cells.append(f"{reciprocal_rank(merged_rank(f.pc_rank, np.zeros(len(f), int), rule)).mean():.4f}")
            cells.append(f"{reciprocal_rank(merged_rank(np.zeros(len(f), int), f.rank_m1, rule)).mean():.4f}")
        lines.append(f"| {rule} | " + " | ".join(cells) + " |")
    lines += ["", f"Seconds per query: p50 {res.seconds.median():.2f}, p90 {res.seconds.quantile(0.9):.2f}; "
              f"window truncated for {int(res.pc_truncated.sum())} queries; total {(time.monotonic() - started) / 60:.1f} min."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json_atomic(out / "config.json", {"m1_run": str(m1_run), "m1_tag": args.m1_tag, "m2_run": str(m2_run),
                                            "pubchem_dir": str(pc_dir), "b_other": args.b_other, "top_k": args.top_k,
                                            "workers": workers, **run_cv.git_state()})
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
