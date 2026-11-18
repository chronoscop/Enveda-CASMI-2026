#!/usr/bin/env python
"""Model C's scores for the CV ranker inputs: each fold's C model scores the candidates of that fold's queries (out of fold).

    python scripts/c_features.py --run runs/m2armCf<k>_<UTC> --fold k --m1-run runs/m1_<UTC> --wide runs/widefp_<UTC> \
        --pubchem-run runs/pcx_<UTC> --generated-run runs/gen_<UTC>                 # writes into the C run (or --out DIR)
    python scripts/c_features.py --keep-stored --m2-run runs/m2_<UTC> --fold k --m1-run runs/m1_<UTC> \
        --pubchem-run runs/pcx_<UTC> --generated-run runs/gen_<UTC> --out DIR          # production M2's tables of fold k, unchanged

Per fold k, with fold k's C model (scripts/train_c.py --fold k) and its bit selection (scripts/select_wide_bits.py --fold k):
  logits_fold<k>.npy  one row per M1 query of fold k in qidx order: models/fpnet.query_logits (the query's spectra merged per polarity,
                      logits averaged over the polarities; bfloat16 autocast, items sorted by peak count in batches of 128); --logits
                      reuses stored ones (bfloat16 products differ in the last bits between GPU models; the rest is exact)
  m2_scores.parquet   one row per M1 candidate (the M1 run's candidates.parquet order): qidx, pool_id, m2 = the candidate's selected
                      wide bits . its query's logits (float32 sums on the GPU), NaN outside fold k
  pcx/, gen/          the PubChem and generated CV tables restricted to fold k's queries with their m2 column replaced by the same
                      score: candidate sets and every other column unchanged (the channels chose them with production M2); the other
                      files of the source runs are linked
Then scripts/train_m3.py --m2-run <out> --pubchem <out>/pcx --generated <out>/gen --family <out>/gen --dump-ranker-inputs ... builds
fold k's ranker rows with C's M2-family features (m2, m2_gap, m2_rank, m2_z, m2_gap_src, m2_rank_src); --keep-stored writes the same
fold-restricted tables with production M2's stored m2 column, for the matching production rows.
"""
import argparse
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":   # thread defaults of a run; an import leaves the environment alone
    for name, value in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("NUMBA_NUM_THREADS", "4")):
        os.environ.setdefault(name, value)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from casmi.assets import read_json, write_json_atomic  # noqa: E402
from train_c import LibraryPeaks, PackedBits, score_rows, selection_tag, unpack_gpu  # noqa: E402

TABLES = (("pcx", "pc_id", "pc"), ("gen", "gen_id", "gen"))
NOT_LINKED = ("candidates.parquet", "logits.npy", "config.json", "queries.parquet")


def fold_queries(m1_run, fold):
    """The M1 run's queries of one fold in qidx order and, per query, its spectra's library rows."""
    m1_run = Path(m1_run)
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    q = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx")
    q = q[q.fold.eq(fold)].reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    return q, [np.asarray(cv_rows[i], np.int64) for i in q.query_id], dirs


class RawLookup:
    """Packed raw wide fingerprints of PubChem or generated structures by source id (scripts/wide_fingerprints.py's <name>_ids.npy and
    <name>_raw.npy; also the parts <name>_rest_* of a directory written in two passes)."""

    def __init__(self, wide, name):
        self.parts = []
        for suffix in ("", "_rest"):
            ids_path = Path(wide) / f"{name}{suffix}_ids.npy"
            if ids_path.is_file():
                self.parts.append((np.load(ids_path), np.load(Path(wide) / f"{name}{suffix}_raw.npy", mmap_mode="r"),
                                   np.load(Path(wide) / f"{name}{suffix}_ok.npy")))
        if not self.parts:
            raise SystemExit(f"{wide}: no wide fingerprints of source {name}")

    def ok(self, ids):
        """ok flags (the structure's fingerprint was computed) of source ids."""
        ids = np.asarray(ids)
        ok, found = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
        for known, _, flags in self.parts:
            at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
            hit = (known[at] == ids) & ~found
            ok[hit] = flags[at[hit]]
            found |= hit
        if not found.all():
            raise SystemExit(f"{int((~found).sum()):,} structures without wide fingerprints")
        return ok

    def rows(self, ids):
        ids = np.asarray(ids)
        out, ok, found = None, np.zeros(len(ids), bool), np.zeros(len(ids), bool)
        for known, raw, flags in self.parts:
            if out is None:
                out = np.zeros((len(ids), raw.shape[1]), np.uint8)
            at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
            hit = (known[at] == ids) & ~found
            if hit.any():
                order = np.argsort(at[hit], kind="stable")
                idx = np.flatnonzero(hit)[order]
                out[idx] = raw[at[hit][order]]
                ok[idx] = flags[at[hit][order]]
                found |= hit
        if not found.all():
            raise SystemExit(f"{int((~found).sum()):,} structures without wide fingerprints")
        return out, ok


def select_gpu(packed_raw, selected, device, n_raw=16551):
    """Packed raw rows (numpy) -> the selected bits [n, len(selected)] uint8 on the device."""
    import torch
    bits = unpack_gpu(torch.as_tensor(np.ascontiguousarray(packed_raw), device=device), n_raw)
    return bits[:, torch.as_tensor(selected, device=device)]


def fold_table(source, queries):
    """The rows of a CV candidate table (candidates.parquet) whose query is among `queries`, in the table's order."""
    cand = pd.read_parquet(source / "candidates.parquet")
    return cand[cand.qidx.isin(queries.qidx)].reset_index(drop=True)


def write_table(target, source, queries, cand, extra_config):
    """A fold-restricted copy of a CV candidate table: cand as candidates.parquet, the source's queries of `queries` as queries.parquet,
    the source's config.json plus extra_config, and links to the source's other files (structures, known parents, ...)."""
    target.mkdir(parents=True, exist_ok=True)
    for f in source.iterdir():
        if f.name in NOT_LINKED or f.name.startswith("m3_features_"):
            continue
        link = target / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    src_queries = pd.read_parquet(source / "queries.parquet")
    src_queries[src_queries.qidx.isin(queries.qidx)].to_parquet(target / "queries.parquet", index=False)
    cand.to_parquet(target / "candidates.parquet", index=False)
    (target / "config.json").write_text(json.dumps({**read_json(source / "config.json"), "rescored_from": str(source), **extra_config}, indent=1),
                                        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="fold k's C run (scripts/train_c.py --fold k)")
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--wide", help="scripts/wide_fingerprints.py directory with fold k's selection")
    parser.add_argument("--pubchem-run", help="PubChem CV run whose candidate table is rescored (with --generated-run)")
    parser.add_argument("--generated-run", help="generation CV run whose candidate table is rescored (with --pubchem-run)")
    parser.add_argument("--out", help="output directory (default: the C run)")
    parser.add_argument("--keep-stored", action="store_true", help="no C model: fold k's tables with the stored m2 column (needs --m2-run, --out)")
    parser.add_argument("--m2-run", help="with --keep-stored: the M2 run whose scores the tables hold (recorded only)")
    parser.add_argument("--logits", help="reuse these query logits (a logits_fold<k>.npy of this fold and model) instead of running the model: "
                        "bfloat16 matrix products differ in the last bits between GPU models, so this rebuilds the CV's features exactly")
    parser.add_argument("--chunk", type=int, default=20_000, help="candidate rows per GPU step (does not change the scores)")
    parser.add_argument("--memory-gb", type=float, default=7.0)
    args = parser.parse_args()
    started = time.monotonic()
    tables = bool(args.pubchem_run or args.generated_run)
    if tables and not (args.pubchem_run and args.generated_run):
        parser.error("--pubchem-run and --generated-run together")
    queries, rows, dirs = fold_queries(args.m1_run, args.fold)
    sources = {"pcx": Path(args.pubchem_run), "gen": Path(args.generated_run)} if tables else {}
    if args.keep_stored:
        if not (args.out and args.m2_run and tables):
            parser.error("--keep-stored needs --out, --m2-run, --pubchem-run and --generated-run")
        out = Path(args.out)
        report = {}
        for kind, _, _ in TABLES:
            cand = fold_table(sources[kind], queries)
            write_table(out / kind, sources[kind], queries, cand, {"m2_run": str(args.m2_run), "fold_only": args.fold, "keep_stored": True})
            report[kind] = {"rows": int(len(cand)), "kept_stored": True}
            print(f"{kind}: {len(cand):,} rows of fold {args.fold}, stored m2 kept", flush=True)
        write_json_atomic(out / "rescore.json", report)
        print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)
        return
    if not (args.run and args.wide):
        parser.error("--run and --wide (or --keep-stored)")
    import torch
    from casmi.models.fpnet import Spectra, load_fpnet, query_logits
    device = torch.device("cuda")
    torch.set_num_threads(2)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    run, wide, tag = Path(args.run), Path(args.wide), selection_tag(args.fold)
    out = Path(args.out) if args.out else run
    out.mkdir(parents=True, exist_ok=True)
    config = read_json(run / "config.json")
    run_fold = config.get("fold", int(config["folds"]) if str(config.get("folds", "")).isdigit() else None)   # the earliest runs record "folds" only
    if config.get("arm") != "C" or run_fold != args.fold:
        raise SystemExit(f"{run} is not fold {args.fold}'s C run")
    selected = np.load(wide / f"selected{tag}.npy")
    if len(selected) != int(config["n_bits"]):
        raise SystemExit(f"fold {args.fold}: the run predicts {config['n_bits']} bits, {wide}'s selection has {len(selected)}")
    p = LibraryPeaks(dirs["library"])
    spectra = Spectra(p.mz, p.intensity, p.offsets, p.precursor, p.adduct, p.adduct_z, p.ce_low, p.ce_high, p.ce_count)
    print(f"{len(queries):,} fold-{args.fold} queries, {sum(len(r) for r in rows):,} spectra; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if args.logits:
        logits = torch.as_tensor(np.load(args.logits), device=device)
        if tuple(logits.shape) != (len(queries), len(selected)):
            raise SystemExit(f"{args.logits}: shape {tuple(logits.shape)}, fold {args.fold} needs {(len(queries), len(selected))}")
    else:
        c = load_fpnet(run / "final.pt", device, adducts=config.get("adducts"))
        logits = torch.as_tensor(query_logits(c, spectra, rows), device=device)
        c = None
    np.save(out / f"logits_fold{args.fold}.npy", logits.cpu().numpy())
    print(f"logits {tuple(logits.shape)}{' (reused: ' + args.logits + ')' if args.logits else ''}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    bits = PackedBits(np.load(wide / f"pool_sel{tag}.npy"), len(selected), device)
    cand = pd.read_parquet(Path(args.m1_run) / "candidates.parquet", columns=["qidx", "pool_id"])
    in_fold = cand.qidx.isin(queries.qidx).to_numpy()
    owner = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy()).reindex(cand.qidx.to_numpy()[in_fold]).to_numpy()
    ids = torch.as_tensor(cand.pool_id.to_numpy()[in_fold], device=device)
    scores = np.full(len(cand), np.nan, np.float32)
    scores[in_fold] = score_rows(logits, owner, lambda a, b: bits[ids[a:b]], chunk=args.chunk)
    pd.DataFrame({"qidx": cand.qidx.to_numpy(), "pool_id": cand.pool_id.to_numpy(), "m2": scores}).to_parquet(out / "m2_scores.parquet", index=False)
    report = {"run": str(run), "fold": args.fold, "queries": int(len(queries)), "m1_candidates": int(in_fold.sum()), "n_bits": int(len(selected)),
              "logits": args.logits or "computed (models/fpnet.query_logits, bfloat16 autocast)"}
    print(f"scored {int(in_fold.sum()):,} M1 candidates; {(time.monotonic() - started) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB",
          flush=True)
    bits = ids = None
    torch.cuda.empty_cache()
    position = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy())
    for kind, id_col, name in TABLES if tables else ():
        table = fold_table(sources[kind], queries)
        owner = position.reindex(table.qidx.to_numpy()).to_numpy(np.int64)
        ids = table[id_col].to_numpy()
        lookup = RawLookup(wide, name)
        failed = int((~lookup.ok(np.unique(ids))).sum())
        if failed:
            print(f"{kind}: {failed:,} structures whose wide fingerprint failed: zero bits", flush=True)

        def bits_of(a, b, ids=ids, lookup=lookup):
            raw, _ = lookup.rows(ids[a:b])
            return select_gpu(raw, selected, device)
        new = score_rows(logits, owner, bits_of, chunk=args.chunk)
        if np.isnan(new).any():
            raise SystemExit(f"{kind}: NaN scores")
        write_table(out / kind, sources[kind], queries, table.assign(m2=new), {"m2_run": str(run), "fold_only": args.fold})
        report[kind] = {"rows": int(len(table)), "corr_with_stored": float(np.corrcoef(new, table.m2.to_numpy(np.float32))[0, 1]), "failed_structures": failed}
        print(f"{kind}: {len(table):,} rows; correlation with the stored m2 {report[kind]['corr_with_stored']:.4f}", flush=True)
    report["minutes"] = round((time.monotonic() - started) / 60, 1)
    write_json_atomic(out / "c_features.json", report)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
