#!/usr/bin/env python
"""Train the M2 spectrum -> fingerprint model per CV fold on the GPU and score the M1 candidates.

    python scripts/train_m2.py --m1-run runs/m1_20261008T190411Z              # folds 0-4
    python scripts/train_m2.py --m1-run runs/m1_20261008T190411Z --folds 0    # one fold (quick check)
    python scripts/train_m2.py --resume runs/m2_<UTC>                          # continue an interrupted run
    python scripts/train_m2.py --m1-run ... --final                            # also train on all data (submission)
    python scripts/train_m2.py --m1-run ... --arch transformer --layers 4 --hidden 1024 --dropout 0.1 \
        --lr 3e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 30          # M5: peak transformer (models/transformer.py)

Training rows of the model that scores reported fold k: library rows usable in fold k under both role
seeds (library_mask of seeds 0 and 1: the B components and A query groups of fold k are removed, and
the swapped NP components of fold k entirely), monomer adducts, structure in the pool, non-empty
features. Epochs are chosen on a structure-grouped dev split inside those rows (components whose hash
falls in the first 5%; one spectrum per structure, test adducts, half COCONUT structures and half
others), never on the reported fold.

Outputs runs/m2_<UTC>/: fold_<k>/{best.pt,last.pt,history.json,done.json}, m2_scores.parquet (one score
per row of the M1 run's candidates.parquet: the Bernoulli log-likelihood ranking score z . logit of the
bundle's mean logits), config.json. Then: python scripts/score_m1.py <m1 run> --m2 runs/m2_<UTC>.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import build_assets as B
import run_cv
from casmi import paths
from casmi.assets import asset_dir, is_complete, read_json, write_json_atomic
from casmi.cv.design import library_mask
from casmi.models.fingerprint import (DevSet, GpuCSR, TrainParams, load_model, predict_logits, score_candidates, train_model,
                                      unpack_fingerprints)
from casmi.utils import stable_hash

DEV_PERCENT = 5
DEV_SEED = 20261009


def dev_components(meta, structures):
    """Boolean per library row: the row's leakage component is in the dev share."""
    component = meta.official_key.map(structures.set_index("official_key").component_id)
    chosen = {c for c in component.dropna().unique() if stable_hash(c, DEV_SEED) % 100 < DEV_PERCENT}
    return component.isin(chosen).to_numpy()


def build_dev(meta, rows_mask, lib_pool, pool, per_stratum, seed):
    eligible = np.flatnonzero(rows_mask & meta.is_test_adduct.to_numpy() & np.isfinite(meta.precursor_neutral_mass.to_numpy()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(eligible)
    _, first = np.unique(lib_pool[order], return_index=True)       # one spectrum per structure
    picked = order[np.sort(first)]
    in_coconut = pool.in_coconut.to_numpy()[lib_pool[picked]]       # evaluation design only, never a feature
    parts = []
    for name, sel in (("coconut", in_coconut), ("other", ~in_coconut)):
        parts.append((name, rng.permutation(picked[sel])[:per_stratum]))
    rows = np.concatenate([r for _, r in parts])
    stratum = np.concatenate([np.full(len(r), n) for n, r in parts])
    return DevSet.build(rows, lib_pool[rows], meta.precursor_neutral_mass.to_numpy()[rows], pool.exact_mass.to_numpy(), stratum)


def score_fold(model, csr, cond, pool_bits, queries, row_ids, cand_qidx, cand_pool, out):
    """Write the M2 score of every M1 candidate of `queries` into out (aligned with candidates.parquet)."""
    rows = [np.asarray(row_ids[q], np.int64) for q in queries.query_id]
    owner = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    logits = predict_logits(model, csr, cond, np.concatenate(rows))
    owner_t = torch.as_tensor(owner, device=logits.device)
    mean = torch.zeros((len(rows), logits.shape[1]), device=logits.device).index_add_(0, owner_t, logits)
    mean /= torch.bincount(owner_t, minlength=len(rows)).clamp_min(1).unsqueeze(1).float()
    local = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy())
    sel = np.flatnonzero(np.isin(cand_qidx, queries.qidx.to_numpy()))
    out[sel] = score_candidates(mean, local.reindex(cand_qidx[sel]).to_numpy(), cand_pool[sel], pool_bits).cpu().numpy()
    return len(sel)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", help="M1 run whose candidates are scored (runs/m1_<UTC>)")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--final", action="store_true", help="also train on all usable rows (submission model)")
    parser.add_argument("--resume", help="continue runs/m2_<UTC> with its saved settings")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--dev-per-stratum", type=int, default=2500)
    for field, value in TrainParams().as_dict().items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args()
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        args.m1_run, args.folds, args.final, args.dev_per_stratum = saved["m1_run"], saved["folds"], saved["final"], saved["dev_per_stratum"]
        params = TrainParams(**saved["train_params"])
    else:
        if not args.m1_run:
            raise SystemExit("--m1-run is required")
        params = TrainParams(**{f: getattr(args, f) for f in TrainParams().as_dict()})
        out = paths.runs_dir() / f"m2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("M2 training expects the GPU")
    device = torch.device("cuda")
    started = time.monotonic()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dirs = run_cv.locate(cfg)
    s_spec = B.structures_spec(cfg)
    binned_dir = asset_dir("binned", B.binned_spec(cfg, B.library_spec(cfg, s_spec)))
    if not is_complete(binned_dir):
        raise SystemExit("Build the features first: python scripts/build_assets.py binned")
    folds = [int(f) for f in str(args.folds).split(",") if f != ""]
    if not args.resume:
        write_json_atomic(out / "config.json", {
            "m1_run": args.m1_run, "folds": ",".join(map(str, folds)), "final": bool(args.final),
            "dev_per_stratum": args.dev_per_stratum, "dev_percent": DEV_PERCENT, "dev_seed": DEV_SEED,
            "train_params": params.as_dict(), "binned_dir": str(binned_dir),
            "feature_spec": read_json(binned_dir / "manifest.json")["spec"], "dirs": {k: str(v) for k, v in dirs.items()},
            **run_cv.git_state()})
    print("Run directory:", out, flush=True)

    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "adduct_n", "is_test_adduct", "precursor_neutral_mass", "ingest_lib",
                                    "instrument_family", "precursor_mz"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "exact_mass", "in_coconut"])
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy")
    maccs = np.load(dirs["pool"] / "maccs167.npy")
    pool_bits = torch.as_tensor(unpack_fingerprints(ecfp, maccs), device=device)
    del ecfp, maccs
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    indptr = np.load(binned_dir / "indptr.npy")
    csr = GpuCSR(indptr, np.load(binned_dir / "indices.npy"), np.load(binned_dir / "values.npy"),
                 read_json(binned_dir / "manifest.json")["stats"]["n_bins"], device)
    cond = torch.as_tensor(np.load(binned_dir / "cond.npy"), device=device)
    inputs = csr
    if params.arch == "transformer":   # peak tokens of the same curated spectra, the same 1% floor as the bins
        from casmi.models.transformer import PeakInputs, peak_arrays
        t = time.monotonic()
        floor = params.peak_floor if params.peak_floor >= 0 else read_json(binned_dir / "manifest.json")["spec"]["params"]["floor"]
        mz_p, int_p, n_p = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                       np.load(dirs["library"] / "offsets.npy"), params.max_peaks, floor)
        inputs = PeakInputs(mz_p, int_p, n_p, meta.precursor_mz.to_numpy(), cond, device)
        print(f"Peak tensors in {time.monotonic() - t:.0f} s (floor {floor}, cap {params.max_peaks}): peaks per spectrum median "
              f"{np.median(n_p):.0f}, at the cap {(n_p == params.max_peaks).mean():.3f}", flush=True)
        del mz_p, int_p
    row_target = torch.as_tensor(np.maximum(lib_pool, 0), device=device)
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(indptr) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    dev_rows_flag = dev_components(meta, structures)
    print(f"Loaded in {time.monotonic() - started:.0f} s: {int(usable.sum()):,} usable rows, {csr.indptr[-1].item():,} feature "
          f"entries, pool bits {tuple(pool_bits.shape)}, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    m1_run = Path(args.m1_run)
    m1_queries = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx")
    cands = pd.read_parquet(m1_run / "candidates.parquet", columns=["qidx", "pool_id"])
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    scores_path = out / "m2_scores.parquet"
    scores = (pd.read_parquet(scores_path).m2.to_numpy() if scores_path.is_file()
              else np.full(len(cands), np.nan, dtype=np.float32))
    cand_qidx, cand_pool = cands.qidx.to_numpy(), cands.pool_id.to_numpy()

    jobs = [(f"fold_{k}", k) for k in folds] + ([("final", None)] if args.final else [])
    for name, fold in jobs:
        job_dir = out / name
        allowed = usable.copy()
        if fold is not None:
            for seed in (0, 1):
                keep, _ = library_mask(_meta_for_mask(dirs), structures, fold, seed)
                allowed &= keep
        train_rows = np.flatnonzero(allowed & ~dev_rows_flag)
        dev = build_dev(meta, allowed & dev_rows_flag, lib_pool, pool, args.dev_per_stratum,
                        seed=DEV_SEED + (99 if fold is None else fold))
        if not (job_dir / "done.json").is_file():
            t = time.monotonic()
            print(f"[{name}] training on {len(train_rows):,} spectra ({len(np.unique(lib_pool[train_rows])):,} structures); "
                  f"dev {len(dev.rows):,} spectra ({ {str(k): int(v) for k, v in zip(*np.unique(dev.stratum, return_counts=True))} })", flush=True)
            history = train_model(inputs, cond, row_target, pool_bits, train_rows, dev, pool_bits, params, job_dir,
                                  resume=True, log=lambda msg: print(f"[{name}] {msg}", flush=True))
            best = max(history, key=lambda h: h["selection"])
            write_json_atomic(job_dir / "done.json", {"best_epoch": best["epoch"], "best": best, "epochs_run": len(history),
                                                      "train_rows": int(len(train_rows)), "dev_rows": int(len(dev.rows)),
                                                      "minutes": round((time.monotonic() - t) / 60, 1)})
        done = read_json(job_dir / "done.json")
        print(f"[{name}] best epoch {done['best_epoch']}: dev MRR {done['best']['mrr']:.4f} "
              f"(coconut {done['best'].get('mrr_coconut', float('nan')):.4f}, other {done['best'].get('mrr_other', float('nan')):.4f})",
              flush=True)
        if fold is not None:
            model = load_model(job_dir / "best.pt", inputs.n_cols, cond.shape[1], params, device)
            n = score_fold(model, inputs, cond, pool_bits, m1_queries[m1_queries.fold.eq(fold)], cv_rows, cand_qidx, cand_pool, scores)
            pd.DataFrame({"qidx": cand_qidx, "pool_id": cand_pool, "m2": scores}).to_parquet(scores_path, index=False)
            print(f"[{name}] scored {n:,} M1 candidates", flush=True)
            del model
    scored = np.isfinite(scores)
    print(json.dumps({"scored_candidates": int(scored.sum()), "of": int(len(scores)),
                      "minutes": round((time.monotonic() - started) / 60, 1)}), flush=True)
    if scored.all():
        print(f"Next: python scripts/score_m1.py {args.m1_run} --m2 {out} --tag m2", flush=True)


_MASK_META = {}


def _meta_for_mask(dirs):
    """Library metadata with the columns cv.design.library_mask needs (loaded once)."""
    if "meta" not in _MASK_META:
        _MASK_META["meta"] = pd.read_parquet(dirs["library"] / "spectra.parquet",
                                             columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    return _MASK_META["meta"]


if __name__ == "__main__":
    main()
