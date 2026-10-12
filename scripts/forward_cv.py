#!/usr/bin/env python
"""Forward-model scores of every CV candidate (pool, PubChem, generated) for the M3 ranker.

    python scripts/forward_cv.py --models 0=runs/fwd_A,1=runs/fwd_B,2=...,4=runs/fwd_E \
        --pubchem-run runs/pcx_<UTC> --generated-run runs/gen_<UTC>

Each base query (views A and B of the PubChem run's M1 run) of fold k is scored by the forward model of fold k
(scripts/train_forward.py --fold k: trained without fold k's structures), with models.forward.ForwardScorer,
the scorer the submission uses: the pool candidates of the M1 run, the PubChem candidates of the PubChem run
and the generated candidates of the generation run. B_pc / C_gen twins reuse their base query's scores.
Output runs/fwdcv_<UTC>/scores.parquet: qidx, source (0 pool, 1 PubChem, 2 generated), id (pool_id, pc_id,
gen_id), fwd_ll, fwd_cos; config.json.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import ForwardScorer, load_forward
from casmi.chem.fragments import fragment_sets
from casmi.models.graph import featurize


def _bits(frame):
    """[n, 2215] uint8 bits of a structures table with packed ecfp / maccs bytes."""
    if not len(frame):
        return np.zeros((0, 2215), np.uint8)
    ecfp = np.frombuffer(b"".join(frame.ecfp.tolist()), np.uint8).reshape(len(frame), -1)
    maccs = np.frombuffer(b"".join(frame.maccs.tolist()), np.uint8).reshape(len(frame), -1)
    return unpack_fingerprints(ecfp, maccs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True, help="fold=run pairs, comma separated")
    parser.add_argument("--pubchem-run", required=True)
    parser.add_argument("--generated-run", default="")
    parser.add_argument("--base", default="", help="an earlier run of the same models and PubChem run: only the generated candidates "
                        "are scored and its pool / PubChem rows are copied (a new generation run on top of existing scores)")
    parser.add_argument("--max-queries", type=int, default=0, help="per fold (smoke test)")
    parser.add_argument("--group", type=int, default=16, help="queries scored together")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    models = {int(k): v for k, v in (pair.split("=") for pair in args.models.split(","))}
    out = paths.new_run_dir("fwdcv")
    print("Run directory:", out, flush=True)
    pc_run = Path(args.pubchem_run)
    pc_config = read_json(pc_run / "config.json")
    m1_run = Path(pc_config["m1_run"])
    write_json_atomic(out / "config.json", {"models": models, "pubchem_run": str(pc_run), "generated_run": args.generated_run,
                                            "m1_run": str(m1_run), "max_queries": args.max_queries, "base": args.base,
                                            **run_cv.git_state()})
    if args.base:
        base_config = read_json(Path(args.base) / "config.json")
        same = lambda x, y: Path(x).resolve() == Path(y).resolve()  # noqa: E731
        if ({int(k) for k in base_config["models"]} != set(models) or not all(same(base_config["models"][str(k)], v) for k, v in models.items())
                or not same(base_config["pubchem_run"], pc_run) or not args.generated_run):
            raise SystemExit("--base needs --generated-run and a run of the same fold models and PubChem run")
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    queries = queries[queries.fold.isin(list(models))]
    if args.max_queries:
        queries = queries.groupby("fold", group_keys=False)[queries.columns].apply(lambda g: g.head(args.max_queries))
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    binned_dir = read_json(Path(next(iter(models.values()))) / "config.json")["binned_dir"]
    cond_all = np.load(Path(binned_dir) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    kinds = {read_json(Path(r) / "config.json").get("encoder", "mlp") for r in models.values()}
    if len(kinds) != 1:
        raise SystemExit(f"Fold models mix encoders: {kinds}")
    gnn = bool(kinds & {"gnn", "gnnfrag"})
    frag = kinds == {"gnnfrag"}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    pool_bits = None if gnn or args.base else unpack_fingerprints(np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy"))   # host memory
    pool_formula, pool_smiles = pool.formula.to_numpy(), pool.output_smiles.to_numpy()
    sources = []
    if not args.base:
        cand = pd.read_parquet(m1_run / "candidates.parquet", columns=["qidx", "pool_id"])
        sources.append((0, cand.rename(columns={"pool_id": "id"}), None, None, None))
        pc = pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id"]).rename(columns={"pc_id": "id"})
        pc_struct = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "formula", "ecfp", "maccs", "output_smiles"]).sort_values("pc_id")
        sources.append((1, pc, None if gnn else _bits(pc_struct), pc_struct.formula.to_numpy(), pc_struct.output_smiles.to_numpy()))
    if args.generated_run:
        gen_run = Path(args.generated_run)
        gen = pd.read_parquet(gen_run / "candidates.parquet", columns=["qidx", "gen_id"]).rename(columns={"gen_id": "id"})
        gen_struct = pd.read_parquet(gen_run / "structures.parquet", columns=["gen_id", "formula", "ecfp", "maccs", "output_smiles"]).sort_values("gen_id")
        sources.append((2, gen, None if gnn else _bits(gen_struct), gen_struct.formula.to_numpy(), gen_struct.output_smiles.to_numpy()))
    by_source = [(s, dict(tuple(frame[frame.qidx.isin(queries.qidx)].groupby("qidx"))), bits, formula, smiles)
                 for s, frame, bits, formula, smiles in sources]
    graphs = {}   # gnn: featurized graph (and fragment set) per SMILES (structures recur across queries)

    def graph_of(smiles):
        if smiles not in graphs:
            if len(graphs) > 300_000:
                graphs.clear()
            graphs[smiles] = (featurize(smiles), fragment_sets(smiles)) if frag else featurize(smiles)
        return graphs[smiles]
    print(f"{len(queries):,} base queries in folds {sorted(models)}; candidate rows: "
          + ", ".join(f"source {s} {sum(len(g) for g in d.values()):,}" for s, d, _, _, _ in by_source)
          + f"; encoder {next(iter(kinds))}", flush=True)
    results = []
    for fold, run in sorted(models.items()):
        model, vocab = load_forward(run, device)
        scorer = ForwardScorer(model, vocab, device)
        fold_q = queries[queries.fold.eq(fold)]
        t = time.monotonic()
        for start in range(0, len(fold_q), args.group):
            items, keys = [], []
            for r in fold_q.iloc[start:start + args.group].itertuples(index=False):
                spectra = []
                for row in np.asarray(cv_rows[r.query_id], np.int64):
                    a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                    spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(precursor[row]), adduct[row], cond_all[row]))
                parts = [(source, groups[r.qidx].id.to_numpy(np.int64), bits, formula, smiles)
                         for source, groups, bits, formula, smiles in by_source if r.qidx in groups]
                if not parts:
                    continue
                src = np.concatenate([np.full(len(ids), s, np.int8) for s, ids, _, _, _ in parts])
                ids = np.concatenate([ids for _, ids, _, _, _ in parts])
                f = np.concatenate([(pool_formula if s == 0 else formula)[i] for s, i, _, formula, _ in parts])
                if gnn:
                    smi = np.concatenate([(pool_smiles if s == 0 else smiles)[i] for s, i, _, _, smiles in parts])
                    structs_in = [graph_of(x) for x in smi.tolist()]
                else:
                    b = np.concatenate([(pool_bits if s == 0 else bits)[i] for s, i, bits, _, _ in parts])
                    structs_in = torch.as_tensor(b, device=device).float()
                items.append((structs_in, list(f), spectra))
                keys.append((r.qidx, src, ids))
            for (qidx, src, ids), (ll, cos) in zip(keys, scorer.score_many(items)):
                results.append(pd.DataFrame({"qidx": qidx, "source": src, "id": ids, "fwd_ll": ll.astype(np.float32),
                                             "fwd_cos": cos.astype(np.float32)}))
            done = min(start + args.group, len(fold_q))
            if done % 1000 < args.group or done == len(fold_q):
                print(f"fold {fold}: {done:,}/{len(fold_q):,} queries; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    scores = pd.concat(results, ignore_index=True)
    if args.base:
        base = pd.read_parquet(Path(args.base) / "scores.parquet")
        scores = pd.concat([base[base.source != 2], scores], ignore_index=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    print(f"{len(scores):,} scores; non-finite ll {int((~np.isfinite(scores.fwd_ll)).sum()):,}; "
          f"total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
