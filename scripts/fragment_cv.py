#!/usr/bin/env python
"""Substructure explainability of every CV candidate (chem/fragments.py, MetFrag-like), for train_m3.py --fragments.

    python scripts/fragment_cv.py --pubchem-run runs/pcx_<UTC> --generated-run runs/gen_<UTC> [--workers 6]

For every base query of the PubChem run's M1 run and each of its candidates (pool window, PubChem list, generated list, as
forward_cv.py enumerates them), the share of the query spectra's peak intensity and of their peaks explained by the
candidate's own one- and two-bond cleavage fragments (mean over the bundle's spectra). Queries are processed in mass order
in worker chunks with a per-worker cache of fragment sets (structures recur in neighbouring windows).
Outputs runs/fragcv_<UTC>/scores.parquet (qidx, source, id, msf_expl, msf_npk), config.json.
"""
import argparse
from collections import OrderedDict
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.structures import limit_child_threads

_CACHE = OrderedDict()


def _frags(smiles):
    from casmi.chem.fragments import fragment_masses
    f = _CACHE.get(smiles)
    if f is None:
        f = fragment_masses(smiles)
        _CACHE[smiles] = f
        if len(_CACHE) > 200_000:
            _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(smiles)
    return f


def _chunk(items):
    from casmi.chem.fragments import explained
    out = []
    for qidx, src, ids, smiles, spectra in items:
        expl = np.zeros(len(ids), np.float32)
        npk = np.zeros(len(ids), np.float32)
        for j, s in enumerate(smiles):
            f = _frags(s)
            vals = [explained(f, mz, inten, prec, neg, na) for mz, inten, prec, neg, na in spectra]
            if vals:
                expl[j], npk[j] = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
        out.append((qidx, src, ids, expl, npk))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pubchem-run", required=True)
    parser.add_argument("--generated-run", default="")
    parser.add_argument("--base", default="", help="an earlier run on the same PubChem run: only the generated candidates are scored "
                        "and its pool / PubChem rows are copied (a new generation run on top of existing scores)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=40, help="queries per worker task")
    parser.add_argument("--max-queries", type=int, default=0, help="first N queries in mass order (smoke test)")
    args = parser.parse_args()
    started = time.monotonic()
    out = paths.new_run_dir("fragcv")
    print("Run directory:", out, flush=True)
    pc_run = Path(args.pubchem_run)
    m1_run = Path(read_json(pc_run / "config.json")["m1_run"])
    write_json_atomic(out / "config.json", {"pubchem_run": str(pc_run), "generated_run": args.generated_run, "m1_run": str(m1_run),
                                            "max_queries": args.max_queries, "base": args.base, **run_cv.git_state()})
    pc_config = read_json(pc_run / "config.json")
    append_mode, copy_generated = False, False
    if args.base:
        base_config = read_json(Path(args.base) / "config.json")
        same = lambda x, y: Path(x).resolve() == Path(y).resolve()  # noqa: E731
        if pc_config.get("append_to") and same(base_config["pubchem_run"], pc_config["append_to"]):
            # popularity picks appended to the base's PubChem run (pubchem_cv.py --append-to): copy the base's rows, score the new
            append_mode = True
            copy_generated = bool(args.generated_run) and bool(base_config.get("generated_run")) and same(base_config["generated_run"], args.generated_run)
        elif not same(base_config["pubchem_run"], pc_run) or not args.generated_run:
            raise SystemExit("--base needs --generated-run and a run on the same PubChem run (or the run an --append-to run extends)")
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "mass"]).sort_values("mass")
    if args.max_queries:
        queries = queries.head(args.max_queries)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.astype(str).to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    smiles_of = {0: pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()}
    sources = []
    if append_mode:
        base_scores = pd.read_parquet(Path(args.base) / "scores.parquet")
        old_struct = pd.read_parquet(Path(pc_config["append_to"]) / "structures.parquet", columns=["pc_id", "official_key"]).sort_values("pc_id")
        pc_struct = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "output_smiles", "official_key"]).sort_values("pc_id")
        if not (pc_struct.official_key.to_numpy()[:len(old_struct)] == old_struct.official_key.to_numpy()).all():
            raise SystemExit("append: the base PubChem run's structure ids changed")
        smiles_of[1] = pc_struct.output_smiles.to_numpy()
        pc = pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id"]).rename(columns={"pc_id": "id"})
        pc_key = pc.qidx.to_numpy(np.int64) * (1 << 32) + pc.id.to_numpy(np.int64)
        old = base_scores[base_scores.source == 1]
        old_key = old.qidx.to_numpy(np.int64) * (1 << 32) + old.id.to_numpy(np.int64)
        if not np.isin(old_key, pc_key).all():
            raise SystemExit("append: rows of the base's PubChem scores are missing from the appended candidate table")
        sources.append((1, pc[~np.isin(pc_key, old_key)]))
    if not args.base:
        sources.append((0, pd.read_parquet(m1_run / "candidates.parquet", columns=["qidx", "pool_id"]).rename(columns={"pool_id": "id"})))
        pc_struct = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "output_smiles"]).sort_values("pc_id")
        smiles_of[1] = pc_struct.output_smiles.to_numpy()
        sources.append((1, pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id"]).rename(columns={"pc_id": "id"})))
    if args.generated_run and not copy_generated:
        gen_run = Path(args.generated_run)
        gen_struct = pd.read_parquet(gen_run / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id")
        smiles_of[2] = gen_struct.output_smiles.to_numpy()
        sources.append((2, pd.read_parquet(gen_run / "candidates.parquet", columns=["qidx", "gen_id"]).rename(columns={"gen_id": "id"})))
    wanted = set(queries.qidx.tolist())
    groups = [(s, {q: g.id.to_numpy(np.int64) for q, g in frame[frame.qidx.isin(wanted)].groupby("qidx")}) for s, frame in sources]
    items = []
    for r in queries.itertuples(index=False):
        parts = [(s, g[r.qidx]) for s, g in groups if r.qidx in g]
        if not parts:
            continue
        spectra = []
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(precursor[row]),
                            adduct[row].endswith("-"), "Na" in adduct[row]))
        src = np.concatenate([np.full(len(ids), s, np.int8) for s, ids in parts])
        ids = np.concatenate([ids for _, ids in parts])
        smiles = np.concatenate([smiles_of[s][ids_] for s, ids_ in parts]).tolist()
        items.append((int(r.qidx), src, ids, smiles, spectra))
    tasks = [items[i:i + args.chunk] for i in range(0, len(items), args.chunk)]
    print(f"{len(items):,} queries, {sum(len(it[2]) for it in items):,} candidate rows, {len(tasks):,} tasks", flush=True)
    limit_child_threads()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 2),
                                                mp_context=multiprocessing.get_context("spawn")) as ex:
        # heaviest windows first (no tail on the last, largest molecules); the rows keep the mass order
        for k, done in enumerate(ex.map(_chunk, tasks[::-1]), 1):
            results.append([pd.DataFrame({"qidx": qidx, "source": src, "id": ids, "msf_expl": expl, "msf_npk": npk})
                            for qidx, src, ids, expl, npk in done])
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} tasks; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    scores = pd.concat([frame for part in results[::-1] for frame in part], ignore_index=True)
    if append_mode:
        scores = pd.concat([base_scores[base_scores.source.isin([0, 1, 2] if copy_generated else [0, 1])], scores], ignore_index=True)
        if scores.duplicated(["qidx", "source", "id"]).any():
            raise SystemExit("append: duplicated score rows")
    elif args.base:
        base = pd.read_parquet(Path(args.base) / "scores.parquet")
        scores = pd.concat([base[base.source != 2], scores], ignore_index=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    print(f"{len(scores):,} scores; mean explained intensity {scores.msf_expl.mean():.3f}; total {(time.monotonic() - started) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
