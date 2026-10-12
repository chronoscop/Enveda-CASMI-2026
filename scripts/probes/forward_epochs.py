#!/usr/bin/env python
"""Probe: PubChem-list retrieval of every saved epoch of forward-model runs, paired against a baseline model.

    python scripts/probes/forward_epochs.py --base runs/fwd_<UTC> --runs runs/fwd_<A> [runs/fwd_<B> ...] [--out runs/probes/fwd_epochs]

Phase 1 of the plan (docs/plan.md §0) compares training recipes by retrieval instead of dev NLL. Queries: the held-out
fold of the models (all runs must share it), view B of the rebuilt PubChem CV run with the answer on the list — B
structures sampled per maxT band (--per-band) and E twins (enveda-180 structures on timsTOF, PubChem only; --e-max).
Every listed candidate is scored by models.forward.ForwardScorer (the CV / submission scorer, float32). Per model:
MRR@25 of the answer within its list by ll alone and by M2 + ll (sum of within-query z-scores), and the paired
difference from the baseline with a bootstrap 95% CI over queries. Models: the baseline's best.pt, and best.pt plus
every epoch_<k>.pt (train_forward.py --save-epochs) of each run.

The candidates' graphs are featurized once and cached in <out>/items.pkl (--prepare-only stops there, CPU only); each
model's ranks are written to <out>/ranks/<run>__<weights>.parquet and reused on a rerun. Writes <out>/summary.md.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

from casmi.assets import available_cpus, read_json

BANDS = ["B <0.5", "B 0.5-0.7", "B >=0.7", "E"]


def _featurize(smiles):
    from casmi.models.graph import featurize
    return [featurize(s) for s in smiles]


def prepare(args, fold):
    dirs = {k: Path(p) for k, p in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    roles = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "role_class"])
    e_keys = set(roles.official_key[roles.role_class.eq("E")])
    q = pd.read_parquet(Path(args.pcx) / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "official_key", "answer_list_rank"])
    q = q[q.view.eq("B") & q.fold.eq(fold) & (q.answer_list_rank > 0)].copy()
    density = pd.read_parquet(Path(args.m1_run) / "answer_density.parquet").set_index("qidx").maxT
    q["maxT"] = density.reindex(q.qidx).to_numpy()
    band = pd.cut(q.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=BANDS[:3]).astype(str)
    q["band"] = np.where(q.official_key.isin(e_keys), "E", band)
    sample = pd.concat([g.sample(min(args.e_max if b == "E" else args.per_band, len(g)), random_state=0)
                        for b, g in q.groupby("band")]).sort_values("qidx").reset_index(drop=True)
    cand = pd.read_parquet(Path(args.pcx) / "candidates.parquet", columns=["qidx", "pc_id", "m2", "is_answer"])
    cand = cand[cand.qidx.isin(sample.qidx)]
    structs = pd.read_parquet(Path(args.pcx) / "structures.parquet", columns=["pc_id", "formula", "output_smiles"])
    structs = structs[structs.pc_id.isin(cand.pc_id)].drop_duplicates("pc_id").reset_index(drop=True)
    print(f"fold {fold}: {len(sample):,} queries ({sample.band.value_counts().to_dict()}), {len(cand):,} candidates, "
          f"{len(structs):,} structures to featurize", flush=True)
    smiles = structs.output_smiles.tolist()
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with ProcessPoolExecutor(args.workers) as pool:
        graphs = [g for part in pool.map(_featurize, chunks) for g in part]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(args.binned_dir) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    position = pd.Series(np.arange(len(structs)), index=structs.pc_id.to_numpy())
    by_q = dict(tuple(cand.groupby("qidx")))
    queries = []
    for r in sample.itertuples(index=False):
        c = by_q[r.qidx]
        spectra = []
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(meta.precursor_mz.iloc[row]),
                            meta.adduct.iloc[row], np.array(cond_all[row])))
        queries.append({"qidx": int(r.qidx), "band": r.band, "maxT": float(r.maxT), "pos": position[c.pc_id.to_numpy()].to_numpy(),
                        "m2": c.m2.to_numpy(np.float64), "answer": int(np.flatnonzero(c.is_answer.to_numpy())[0]), "spectra": spectra})
    return {"fold": fold, "pcx": args.pcx, "m1_run": args.m1_run, "per_band": args.per_band, "e_max": args.e_max,
            "graphs": graphs, "formula": structs.formula.tolist(), "queries": queries}


def rank_of(scores, answer):
    return 1 + int((scores > scores[answer]).sum())


def score_model(run, weights, items, device, group=16):
    import torch
    from casmi.models.forward import ForwardScorer, load_forward
    from casmi.ranker.features import FWD_LL_FLOOR
    model, vocab = load_forward(run, device, weights=weights)
    scorer = ForwardScorer(model.float(), vocab, device)
    graphs, formula, queries = items["graphs"], items["formula"], items["queries"]
    rows = []
    for g in range(0, len(queries), group):
        part = queries[g:g + group]
        batch = [([graphs[i] for i in q["pos"]], [formula[i] for i in q["pos"]], q["spectra"]) for q in part]
        for q, (ll, _) in zip(part, scorer.score_many(batch)):
            ll = np.where(np.isfinite(ll), ll, FWD_LL_FLOOR)
            z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
            f = np.array([formula[i] for i in q["pos"]])
            same = f == f[q["answer"]]
            rows.append({"qidx": q["qidx"], "band": q["band"], "n": len(ll), "ll": rank_of(ll, q["answer"]),
                         "m2+ll": rank_of(z(q["m2"]) + z(ll), q["answer"]),
                         "iso_ll": rank_of(ll[same], int(np.flatnonzero(np.flatnonzero(same) == q["answer"])[0]))})
    del model, scorer
    torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="baseline run (its best.pt)")
    parser.add_argument("--runs", nargs="*", default=[], help="runs trained with --save-epochs")
    parser.add_argument("--pcx", default="runs/pcx_20261011T154602Z")
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--e-max", type=int, default=600)
    parser.add_argument("--out", default="runs/probes/fwd_epochs")
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    out = Path(args.out)
    (out / "ranks").mkdir(parents=True, exist_ok=True)
    configs = {r: read_json(Path(r) / "config.json") for r in [args.base, *args.runs]}
    fold = configs[args.base]["fold"]
    if any(c["fold"] != fold for c in configs.values()):
        raise SystemExit("all runs must hold out the same fold")
    args.binned_dir = configs[args.base]["binned_dir"]
    cache = out / "items.pkl"
    if cache.exists():
        items = pickle.loads(cache.read_bytes())
        if (items["fold"], items["pcx"], items["m1_run"], items["per_band"], items["e_max"]) != (fold, args.pcx, args.m1_run, args.per_band, args.e_max):
            raise SystemExit(f"{cache} was built for another fold / PubChem run / sample; use another --out")
    else:
        items = prepare(args, fold)
        cache.write_bytes(pickle.dumps(items, protocol=4))
        print(f"items cached in {cache} after {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if args.prepare_only:
        return
    import torch
    device = torch.device("cuda")
    models = [(args.base, "best.pt")]
    for r in args.runs:
        epochs = sorted(Path(r).glob("epoch_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        models += [(r, "best.pt"), *[(r, p.name) for p in epochs]]
    ranks = {}
    for run, weights in models:
        path = out / "ranks" / f"{Path(run).name}__{Path(weights).stem}.parquet"
        if not path.exists():
            t = time.monotonic()
            score_model(run, weights, items, device).to_parquet(path, index=False)
            print(f"{Path(run).name} {weights}: scored in {(time.monotonic() - t) / 60:.1f} min", flush=True)
        ranks[(run, weights)] = pd.read_parquet(path)
    base = ranks[(args.base, "best.pt")]
    boot = np.random.default_rng(0)
    draws = {b: boot.integers(0, n, (2000, n)) for b, n in base.band.value_counts().items()}
    rr = lambda frame, s: np.where(frame[s] <= 25, 1.0 / frame[s], 0.0)  # noqa: E731
    lines = [f"# Forward-model epochs on PubChem lists — fold {fold}, baseline {Path(args.base).name}", "",
             f"Queries with the answer listed ({args.pcx}): " + ", ".join(f"{b} n={int((base.band == b).sum())}" for b in BANDS)
             + ". MRR@25 of the answer within its list; in brackets the paired difference from the baseline with a bootstrap "
             "95% CI over queries. dev NLL: the run's own dev split (history.json).", ""]
    for scorer in ("ll", "m2+ll"):
        lines += [f"## {scorer}", "", "| run | weights | dev NLL | " + " | ".join(BANDS) + " |", "|---|---|---:|" + "---|" * len(BANDS)]
        for (run, weights), frame in ranks.items():
            if not (frame.qidx.to_numpy() == base.qidx.to_numpy()).all():
                raise SystemExit(f"{run} {weights}: scored other queries than the baseline")
            history = {h["epoch"]: h for h in read_json(Path(run) / "history.json")} if (Path(run) / "history.json").exists() else {}
            epoch = int(Path(weights).stem.split("_")[1]) if weights.startswith("epoch_") else None
            dev = f"{history[epoch]['dev_nll']:.3f}" if epoch in history else ("min " + f"{min(h['dev_nll'] for h in history.values()):.3f}" if history else "")
            cells = []
            for b in BANDS:
                sel = (base.band == b).to_numpy()
                a, d = rr(frame, scorer)[sel], rr(frame, scorer)[sel] - rr(base, scorer)[sel]
                if (run, weights) == (args.base, "best.pt"):
                    cells.append(f"{a.mean():.3f}")
                else:
                    ci = np.quantile(d[draws[b]].mean(axis=1), [0.025, 0.975])
                    cells.append(f"{a.mean():.3f} ({d.mean():+.3f}, {ci[0]:+.3f}..{ci[1]:+.3f})")
            lines.append(f"| {Path(run).name} | {Path(weights).stem} | {dev} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append(f"Total {(time.monotonic() - started) / 60:.1f} min.")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
