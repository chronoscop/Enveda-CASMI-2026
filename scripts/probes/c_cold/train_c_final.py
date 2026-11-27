#!/usr/bin/env python
"""Final C: arm C's recipe (scripts/probes/m2_arms/train_c.py, the fold models of G1 / G2-C) trained on all CV folds, as a production final model.

Speculative, registered with the cold-side reading (docs/experiments.md 2026-11-06 11:48): trained in parallel so that an ensemble with C is not
held up if the cold gate passes. Nothing here selects anything; the dev curve is logged only.

Differences from the fold models, all following the production final convention (scripts/train_m2.py --final; train_fragforward.py --fold -1):
  rows      every usable library row (no CV mask); training rows are those outside the dev components (train_m2.fold_rows(..., None)); the
            dev set is built from the dev components' rows with seed DEV_SEED + 99, as train_m2's final job
  bits      the wide target chosen on the final model's own training structures (scripts/probes/c_cold/wide_select_final.py:
            frequency in [0.005, 0.995]); the selected positions are copied into the run directory
  negatives the test's state: every pool structure (training structures with spectra and COCONUT-only structures) can be drawn as a
            negative, never one of the positive's leakage component (train_c.mirrored_negatives with no held-out fold)
Recipe unchanged: 25,000 steps, full cosine, batch 256, K 63, merge_p 0.3, seed 0; the final weights are read (no checkpoint selection).

    python scripts/probes/c_cold/train_c_final.py [--steps 25000] ; --resume runs/m2armCfinal_<UTC>
Outputs runs/m2armCfinal_<UTC>/{config.json, selected.npy, selection.json, last.pt, final.pt, history.json, done.json}.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for name, value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(name, value)
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "m2_arms"))
import common as C  # noqa: E402
import fpnet_rewrite as N  # noqa: E402
import train_c as TC  # noqa: E402
import train_m2 as T2  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import read_json, write_json_atomic  # noqa: E402
from m2_rank_eval import load_all  # noqa: E402
import run_cv  # noqa: E402

WIDE_FINAL = ROOT / "runs" / "probes" / "c_cold" / "wide_final"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--smoke", action="store_true", help="a run directory marked smoke")
    parser.add_argument("--stop-after", type=int, default=0, help="stop (with a checkpoint) after this step, to test --resume")
    parser.add_argument("--memory-gb", type=float, default=14.0)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    torch.set_num_threads(2)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        args.steps, args.seed = saved["steps"], saved["seed"]
    else:
        out = paths.new_run_dir("m2armCfinalsmoke" if args.smoke else "m2armCfinal")
    print("Run directory:", out, flush=True)
    data = load_all(C.M1_RUN, device)
    data["pool_bits"] = None
    del data["inputs"], data["cond"]
    torch.cuda.empty_cache()
    pool, lib_pool, structures, dirs, meta = data["pool"], data["lib_pool"], data["structures"], data["dirs"], data["meta"]
    usable, dev_flag = data["usable"], data["dev_flag"]
    allowed, train_rows = T2.fold_rows(dirs, structures, usable, dev_flag, None)
    dev = T2.build_dev(meta, allowed & dev_flag, lib_pool, pool, data["base_cfg"]["dev_per_stratum"], seed=T2.DEV_SEED + 99)
    del data
    if not (allowed == usable).all() or len(train_rows) != int((usable & ~dev_flag).sum()):
        raise SystemExit("fold_rows(None) is not 'usable rows outside the dev components'")
    if np.isin(lib_pool[dev.rows], lib_pool[train_rows]).any():
        raise SystemExit("a dev structure has training rows")
    selection = json.loads((WIDE_FINAL / "selection.json").read_text())
    if selection["n_train_rows"] != len(train_rows):
        raise SystemExit(f"the bit selection saw {selection['n_train_rows']:,} training rows, this run has {len(train_rows):,}")
    bits = C.PackedBits(np.load(WIDE_FINAL / "pool_sel.npy"), selection["n_bits"], device)
    if len(bits) != len(pool):
        raise SystemExit("pool_sel.npy is not aligned with the pool")
    inp = TC.Inputs(dirs, lib_pool, train_rows)
    # no held-out fold: a fold number no structure carries (structures.parquet uses -1 for the ~245k structures outside the CV folds, so -1 would
    # wrongly withhold those not in COCONUT)
    eligible, group = TC.mirrored_negatives(pool, structures, fold=1_000_000)
    if not eligible.all():
        raise SystemExit("the final model's negatives should cover the whole pool")
    pool_mass = pool.exact_mass.to_numpy(np.float64)
    if not np.all(np.diff(pool_mass) >= 0):
        raise SystemExit("the pool is not sorted by mass")
    eligible_ids = np.flatnonzero(eligible)
    lo_all = np.searchsorted(pool_mass, pool_mass * (1 - 10e-6), side="left")
    hi_all = np.searchsorted(pool_mass, pool_mass * (1 + 10e-6), side="right")
    win_lo, win_hi = np.searchsorted(eligible_ids, lo_all, side="left"), np.searchsorted(eligible_ids, hi_all, side="left")
    el = torch.as_tensor(TC.element_targets(pool.formula.to_numpy(dtype=object)), device=device)
    torch.manual_seed(args.seed)
    model = N.FPNetRewrite(bits.n_bits, len(inp.adducts)).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=TC.WD), dict(params=rest, weight_decay=0.0)], lr=TC.LR, betas=(0.9, 0.98))
    step, history = 0, []
    last = out / "last.pt"
    if args.resume and last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, history = state["step"], state["history"]
        torch.set_rng_state(state["rng"].cpu())
        torch.cuda.set_rng_state(state["rng_cuda"].cpu())
        print(f"Resumed at step {step}", flush=True)
    if not args.resume:
        shutil.copy(WIDE_FINAL / "selected.npy", out / "selected.npy")
        shutil.copy(WIDE_FINAL / "selection.json", out / "selection.json")
        write_json_atomic(out / "config.json", {
            "arm": "C", "fold": -1, "final": True, "m1_run": str(C.M1_RUN), "folds": "final", "steps": args.steps, "seed": args.seed, "n_bits": bits.n_bits,
            "selection": selection["rule"], "selected": "selected.npy (raw-bit positions of scripts/probes/m2_arms/wide_fp.py's 16,551-bit layout)",
            "adducts": inp.adducts, "n_parameters": n_parameters, "batch": TC.BATCH, "k": TC.K, "lr": TC.LR, "wd": TC.WD, "warmup": TC.WARMUP,
            "merge_p": TC.MERGE_P, "w_element": TC.W_ELEMENT, "max_peaks": N.MAX_PEAKS, "floor": N.PEAK_FLOOR, "merge_kmax": C.MERGE_KMAX, "merge_tol": C.MERGE_TOL,
            "rows": {"usable": int(usable.sum()), "train": int(len(train_rows)), "train_structures": int(len(np.unique(lib_pool[train_rows]))),
                     "dev_component_rows": int((usable & dev_flag).sum()), "dev": int(len(dev.rows)), "dev_seed": T2.DEV_SEED + 99},
            "negatives": {"eligible": int(eligible.sum()), "pool": int(len(eligible)), "never": "the positive's leakage component"},
            "dirs": {k: str(v) for k, v in dirs.items()}, "base": str(C.BASE_RUN), **run_cv.git_state()})
    print(f"{n_parameters:,} parameters, {bits.n_bits} bits, {len(inp.adducts)} adducts; {len(train_rows):,} training rows "
          f"({len(np.unique(lib_pool[train_rows])):,} structures), {len(inp.groups):,} groups; dev {len(dev.rows):,}; eligible negatives "
          f"{int(eligible.sum()):,} of {len(eligible):,}; loaded in {time.monotonic() - started:.0f} s; GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    ema = {}
    target = torch.zeros(TC.BATCH, dtype=torch.long, device=device)
    t0 = time.monotonic()
    first_step = step
    model.train()
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = TC.schedule(step, args.steps)
        rows, out_mz, out_y, out_n, out_e, out_known, out_merged, neg_seed = TC.make_batch(inp, train_rows, inp.groups, step, args.seed)
        pos = lib_pool[rows].astype(np.int64)
        negatives = N.draw_negatives(pos, group, eligible_ids, win_lo, win_hi, TC.K, neg_seed)
        p = inp.peaks
        model_args = TC.to_model_args(device, out_mz, out_y, out_n, p.precursor[rows], inp.adduct[rows], out_e, out_known, out_merged, p.polarity[rows])
        cand = torch.as_tensor(np.concatenate([pos[:, None], negatives], axis=1), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, elements = model(*model_args)
        z, elements = z.float(), elements.float()
        fp = bits[cand.reshape(-1)].float().reshape(TC.BATCH, TC.K + 1, bits.n_bits)
        scores = torch.einsum("bkn,bn->bk", fp, z)
        loss_rank = F.cross_entropy(scores, target)
        loss_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        loss_el = F.smooth_l1_loss(elements, el[cand[:, 0]])
        loss = loss_rank + loss_bce + TC.W_ELEMENT * loss_el
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        values = dict(loss=loss.item(), rank=loss_rank.item(), bce=loss_bce.item(), el=loss_el.item(), acc=(scores.argmax(1) == 0).float().mean().item())
        for k, v in values.items():
            ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
        if not math.isfinite(values["loss"]):
            raise SystemExit(f"non-finite loss at step {step}")
        if step % TC.LOG_EVERY == 0:
            print(f"step {step} lr {TC.schedule(step, args.steps):.2e} " + " ".join(f"{k} {v:.4f}" for k, v in ema.items())
                  + f" {(step - first_step) / (time.monotonic() - t0):.2f} it/s GPU peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        if step % TC.EVAL_EVERY == 0 or step == args.steps:
            curve = TC.dev_curve(model, inp, dev, bits, device, print)
            history.append({"step": step, "minutes": (time.monotonic() - t0) / 60, **ema, **curve})
            print("DEV (no selection)", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=1))
        if step % TC.CHECKPOINT_EVERY == 0 or step == args.steps or step == args.stop_after:
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history, "rng": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state()}, tmp)
            os.replace(tmp, last)
            if step == args.stop_after:
                print(f"stopping after step {step} (--stop-after)", flush=True)
                return
    torch.save({"model": model.state_dict(), "step": step, "n_bits": bits.n_bits, "adducts": inp.adducts}, out / "final.pt")
    write_json_atomic(out / "done.json", {"steps": step, "minutes": round((time.monotonic() - t0) / 60, 1), "last": history[-1] if history else None,
                                          "gpu_peak_gb": torch.cuda.max_memory_reserved() / 1e9})
    print(f"done: {step} steps in {(time.monotonic() - t0) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
