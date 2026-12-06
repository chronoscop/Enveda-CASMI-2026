#!/usr/bin/env python
"""FFADD step 1 (registration runs/probes/ffadd/registration.md, section 1; appendix A): FragForward scores of one fold's
scripts/train_fragforward.py checkpoint (best.pt) on every candidate row of that fold (pool, PubChem and generated rows; the coverage
of the production FF five-fold CV scores runs/fwdcv_20261020T132042Z_3), by scripts/forward_cv.py's FragForward scoring path.

This is scripts/probes/gnnlong5f/fwd_score_fold.py (the GNN-long / GNN768-ADD per-fold scorer: forward_cv.py's path with the fold as an
argument) with the two FragForward differences of forward_cv.py itself, as in runs/probes/train_audit2 ff_exam_score.py (FF-LEN):
  - the model: models.fragforward.FragForwardScorer(load_fragforward(run, device), device) (float32, defaults), not ForwardScorer;
  - the structure input: forward_cv.structure_input with frag = the run's fragment support, i.e. (models.graph.featurize(smiles),
    chem.fragments.fragment_sets(smiles, support=<the checkpoint's support>)).
forward_cv.py semantics otherwise: base queries = the M1 run's (runs/m1_20261011T042236Z) queries of the fold; per base query its
spectra (cv queries row_ids -> library mz / intensity, precursor_mz, adduct, the binned asset's cond.npy row); its candidates: the M1
run's pool candidates (pool_id), runs/pcx_20261014T172314Z's PubChem candidates (pc_id), runs/gen_20261020T084817Z's generated
candidates (gen_id); scored in groups of 16 base queries (score_many) -> ll averaged over the query's usable spectra (-inf when the
ion cannot be formed under a spectrum's adduct; 0 / 0 when no spectrum is usable) and fwd_cos (the pieces' probability on the observed
peaks). A candidate's score does not depend on the other candidates of its list; the row order and the batch only change the GPU's
atomic-add order (the scorer's own noise floor).

Guards: the checkpoint's config.json fold must equal --fold and its encoder must be fragfwd; its fragment support and its binned asset
must equal the production fold-k FragForward model's (runs/fwdcv_20261020T132042Z_3/config.json "models"); the PubChem run's M1 run
must be the M1 run.

    .venv/bin/python -I scripts/probes/ffadd/ff_score_fold.py --fold K --run <run dir with best.pt, config.json> --out <dir> \
        [--sample-bases 200 --sample-seed 20261202] [--device cuda --memfrac 0.30 --workers 12 --threads 2]
Writes <out>/scores.parquet (qidx = base qidx, source, id, fwd_ll, fwd_cos; forward_cv.py's format, rows sorted by (qidx, source, id))
and <out>/config.json.
"""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
sys.path.insert(0, "/root/Enveda-CASMI-2026/src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
ROOT = Path("/root/Enveda-CASMI-2026")
M1 = ROOT / "runs" / "m1_20261011T042236Z"
PCX = ROOT / "runs" / "pcx_20261014T172314Z"
GEN = ROOT / "runs" / "gen_20261020T084817Z"
PROD_CV = ROOT / "runs" / "fwdcv_20261020T132042Z_3"
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _featurize_chunk(smiles, support):
    """forward_cv.structure_input((smiles, support)) for a chunk of SMILES."""
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    return [(featurize(s), fragment_sets(s, support=support)) for s in smiles]


def prod_models():
    """The production FragForward fold models of runs/fwdcv_20261020T132042Z_3 (its config.json)."""
    cfg = json.loads((PROD_CV / "config.json").read_text())
    return {int(k): (ROOT / v if not Path(v).is_absolute() else Path(v)) for k, v in cfg["models"].items()}


def fold_triples(m1_run, fold):
    """Every (base qidx, source, id) forward_cv.py scores for the fold, sorted by (qidx, source, id)."""
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    qf = queries[queries.fold.eq(fold)]
    keep = set(qf.qidx.to_numpy().tolist())
    parts = []
    for source, path, col in ((0, m1_run / "candidates.parquet", "pool_id"), (1, PCX / "candidates.parquet", "pc_id"),
                              (2, GEN / "candidates.parquet", "gen_id")):
        c = pd.read_parquet(path, columns=["qidx", col]).rename(columns={col: "id"})
        c = c[c.qidx.isin(keep)]
        parts.append(pd.DataFrame({"qidx": c.qidx.to_numpy(np.int64), "source": np.full(len(c), source, np.int8), "id": c.id.to_numpy(np.int64)}))
    trip = pd.concat(parts, ignore_index=True)
    if trip.duplicated(["qidx", "source", "id"]).any():
        raise SystemExit("duplicated (qidx, source, id) rows")
    trip = trip.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    return trip, qf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memfrac", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=12, help="featurizing processes (one thread each)")
    ap.add_argument("--threads", type=int, default=2, help="torch intra-op threads of this process")
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--block", type=int, default=256, help="base queries per featurizing block")
    ap.add_argument("--sample-bases", type=int, default=0, help="gate: a random sample of this many base queries of the fold")
    ap.add_argument("--sample-seed", type=int, default=20261202)
    args = ap.parse_args()
    if args.memfrac > 0.60 or args.workers + args.threads > 16:
        raise SystemExit("resources: memory fraction <= .60 and <= 16 CPU threads")
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memfrac)
    from casmi.assets import read_json
    from casmi.chem.structures import limit_child_threads
    from casmi.models.fragforward import FragForwardScorer, load_fragforward

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    rcfg = read_json(run / "config.json")
    if int(rcfg["fold"]) != args.fold:
        raise SystemExit(f"{run} is not a fold-{args.fold} model")
    encoder = rcfg.get("encoder", "mlp" if (run / "vocab.npz").is_file() else "fragfwd")   # forward_cv.encoder_of
    if encoder != "fragfwd":
        raise SystemExit(f"{run} is not a FragForward run ({encoder})")
    prod = prod_models()[args.fold]
    model = load_fragforward(run, device)   # best.pt: architecture + weights
    support = model.support
    prod_support = torch.load(prod / "best.pt", map_location="cpu", weights_only=False).get("support", "v1")
    if support != prod_support:
        raise SystemExit(f"fragment support {support} differs from the production fold-{args.fold} model's {prod_support}")
    ckpt_epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    scorer = FragForwardScorer(model, device)
    log(f"model {run} best.pt (epoch {ckpt_epoch}, support {support}) fold {args.fold} on {device}, memfrac {args.memfrac}, "
        f"workers {args.workers}, threads {args.threads}")

    pc_config = read_json(PCX / "config.json")
    m1_run = ROOT / pc_config["m1_run"]
    if m1_run.resolve() != M1.resolve():
        raise SystemExit("PubChem run's M1 run is not the archived scores' M1 run")
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    trip, qf = fold_triples(m1_run, args.fold)
    bases = np.sort(trip.qidx.unique())
    n_all_bases = len(bases)
    if args.sample_bases:
        rng = np.random.default_rng(args.sample_seed)
        bases = np.sort(rng.choice(bases, args.sample_bases, replace=False))
        trip = trip[trip.qidx.isin(bases)].reset_index(drop=True)
    log(f"{len(trip):,} (base query, candidate) rows over {len(bases):,} base queries (fold {args.fold} has {n_all_bases:,} with "
        f"candidates; {len(qf):,} base queries); by source " + ", ".join(f"{s}: {int((trip.source == s).sum()):,}" for s in (0, 1, 2)))

    queries = qf.set_index("qidx")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    binned_dir = rcfg["binned_dir"]
    if binned_dir != read_json(prod / "config.json")["binned_dir"]:
        raise SystemExit("binned asset differs from the production fold model's")
    cond_all = np.load(Path(binned_dir) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids

    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    pc = pd.read_parquet(PCX / "structures.parquet", columns=["pc_id", "formula", "output_smiles"]).sort_values("pc_id")
    gen = pd.read_parquet(GEN / "structures.parquet", columns=["gen_id", "formula", "output_smiles"]).sort_values("gen_id")
    if not (np.array_equal(pc.pc_id.to_numpy(), np.arange(len(pc))) and np.array_equal(gen.gen_id.to_numpy(), np.arange(len(gen)))):
        raise SystemExit("structure ids are not 0..n-1")
    formula = {0: pool.formula.to_numpy(), 1: pc.formula.to_numpy(), 2: gen.formula.to_numpy()}
    smiles = {0: pool.output_smiles.to_numpy(), 1: pc.output_smiles.to_numpy(), 2: gen.output_smiles.to_numpy()}
    del pool, pc, gen
    src_all, id_all = trip.source.to_numpy(np.int64), trip.id.to_numpy(np.int64)
    smi_all = np.empty(len(trip), object)
    f_all = np.empty(len(trip), object)
    for s in (0, 1, 2):
        m = src_all == s
        smi_all[m] = smiles[s][id_all[m]]
        f_all[m] = formula[s][id_all[m]]
    del smiles, formula
    qb = trip.qidx.to_numpy()
    starts = np.flatnonzero(np.r_[True, qb[1:] != qb[:-1]])
    ends = np.r_[starts[1:], len(trip)]
    log(f"tables loaded; candidates resolved (missing SMILES {int(pd.isna(smi_all).sum())})")

    limit_child_threads()
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(b0, b1):
        if b0 >= len(bases):
            return None
        uniq = pd.unique(smi_all[starts[b0]:ends[min(b1, len(bases)) - 1]])
        chunks = [uniq[i:i + 500].tolist() for i in range(0, len(uniq), 500)]
        return uniq, [executor.submit(_featurize_chunk, c, support) for c in chunks]

    ll_out = np.full(len(trip), np.nan, np.float32)
    cos_out = np.full(len(trip), np.nan, np.float32)
    pending = submit(0, args.block)
    t = time.monotonic()
    for b0 in range(0, len(bases), args.block):
        uniq, futs = pending
        graphs = dict(zip(uniq.tolist(), [g for f in futs for g in f.result()]))
        pending = submit(b0 + args.block, b0 + 2 * args.block)
        b1 = min(b0 + args.block, len(bases))
        for g0 in range(b0, b1, args.group):
            items, spans = [], []
            for k in range(g0, min(g0 + args.group, b1)):
                qid = queries.query_id[qb[starts[k]]]
                spectra = []
                for row in np.asarray(cv_rows[qid], np.int64):
                    a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                    spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(precursor[row]), adduct[row], cond_all[row]))
                sl = slice(starts[k], ends[k])
                items.append(([graphs[x] for x in smi_all[sl].tolist()], list(f_all[sl]), spectra))
                spans.append(sl)
            for sl, (ll, cos) in zip(spans, scorer.score_many(items)):
                ll_out[sl], cos_out[sl] = ll.astype(np.float32), cos.astype(np.float32)
        del graphs
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        log(f"{b1:,}/{len(bases):,} base queries; {(time.monotonic() - t) / 60:.1f} min; GPU peak allocated {peak:.2f} GiB")
    executor.shutdown()
    res = pd.DataFrame({"qidx": trip.qidx.to_numpy(np.int64), "source": src_all.astype(np.int8), "id": id_all,
                        "fwd_ll": ll_out, "fwd_cos": cos_out})
    res.to_parquet(out / "scores.parquet.tmp", index=False)
    os.replace(out / "scores.parquet.tmp", out / "scores.parquet")
    cfg = {"fold": args.fold, "run": str(run), "best_pt_resolved": str((run / "best.pt").resolve()), "epoch": ckpt_epoch,
           "support": support, "weights_sha256": file_sha256(run / "best.pt"), "production_fold_model": str(prod),
           "script": str(Path(__file__).resolve()), "script_sha256": file_sha256(__file__),
           "device": str(device), "memfrac": args.memfrac, "workers": args.workers, "threads": args.threads, "group": args.group,
           "block": args.block, "sample_bases": args.sample_bases, "sample_seed": args.sample_seed if args.sample_bases else None,
           "n_rows": int(len(res)), "n_bases": int(len(bases)), "nonfinite_ll": int((~np.isfinite(ll_out)).sum()),
           "nan_ll": int(np.isnan(ll_out).sum()), "neginf_ll": int(np.isneginf(ll_out).sum()), "nan_cos": int(np.isnan(cos_out).sum()),
           "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else None,
           "minutes": round((time.monotonic() - T0) / 60, 2), "pubchem_run": str(PCX), "generated_run": str(GEN), "m1_run": str(m1_run),
           "binned_dir": binned_dir, "torch": torch.__version__, "scores_sha256": file_sha256(out / "scores.parquet")}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"done: {len(res):,} rows, non-finite ll {cfg['nonfinite_ll']:,}")


if __name__ == "__main__":
    main()
