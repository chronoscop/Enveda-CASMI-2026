#!/usr/bin/env python
"""G1 arm C: the FPNet rewrite (fpnet_rewrite.py), fold 0, the masks of production M2. Fixed steps (25,000, full cosine), no checkpoint selection; the nested dev split only logs a curve and its rows stay out of training.

Loop per the third party's fold_safe/train_fpnet.py (read as text; the original training loop of the public weights is unpublished): AdamW lr 3e-4, wd 0.01 on parameters with at least two dimensions, betas (0.9, 0.98), warmup 2,000 steps, cosine to 2% of lr,
gradient norm clip 1.0, bfloat16 autocast, batch 256 (half uniform over training spectra, half uniform over (structure, polarity) groups), merge_p 0.3, K 63 negatives, loss = CE(answer vs negatives under z . logit) + BCE + 0.1 smooth-L1 on log1p element counts.

Negative state mirrors the test: positives are the production training rows; a pool structure can be a negative unless it belongs to CV fold 0 and is not in COCONUT (any role); never a structure of the answer's leakage component. Training setup only, never a feature.

    python scripts/probes/m2_arms/train_c.py [--steps 25000] [--smoke] ; --resume runs/m2armC_<UTC>
Outputs runs/m2armC_<UTC>/{config.json,last.pt,final.pt,history.json,done.json}.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

for name, value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(name, value)
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import fpnet_rewrite as N  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import read_json, write_json_atomic  # noqa: E402
from m2_rank_eval import load_all  # noqa: E402
import run_cv  # noqa: E402

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
BATCH, K, LR, WD, WARMUP, MERGE_P, W_ELEMENT = 256, 63, 3e-4, 0.01, 2000, 0.3, 0.1
CHECKPOINT_EVERY, EVAL_EVERY, LOG_EVERY = 2500, 5000, 200


def element_targets(formulas):
    import re
    pattern = re.compile(r"([A-Z][a-z]?)(\d*)")
    out = np.zeros((len(formulas), len(ELEMENTS)), np.float32)
    position = {e: i for i, e in enumerate(ELEMENTS)}
    for r, f in enumerate(formulas):
        if not isinstance(f, str):
            continue
        for element, count in pattern.findall(f):
            if element in position:
                out[r, position[element]] += int(count) if count else 1
    return np.log1p(out)


class Inputs:
    """What the batches read: library peaks in RAM, observation columns of the arm."""

    def __init__(self, dirs, lib_pool, train_rows):
        self.peaks = C.LibraryPeaks(dirs["library"])
        p = self.peaks
        known = np.isfinite(p.ce_low) & np.isfinite(p.ce_high)
        self.energy = np.where(known, (p.ce_low + p.ce_high) / 2.0, np.nan)   # the arm's mean energy: ours stores min and max per spectrum, the midpoint is the nearest
        self.energy_n = np.nan_to_num(p.ce_count)
        adducts, self.adduct = np.unique(p.adduct, return_inverse=True)
        self.adducts = adducts.tolist()
        self.adduct = self.adduct.astype(np.int64)
        self.group_of_row, self.group_ptr, self.group_rows, sizes = C.group_tables(train_rows, np.maximum(lib_pool, 0), p.polarity, len(p.adduct))
        self.groups = np.flatnonzero(sizes > 0)


def mirrored_negatives(pool, structures, fold=0):
    """(eligible mask over the pool, group per pool id): a structure of CV fold `fold` that is not in COCONUT is never a negative."""
    keys = pd.Series(pool.official_key.to_numpy(dtype=object))
    fold0 = set(structures.official_key[structures.fold.eq(fold)])
    in_fold0 = keys.isin(fold0).to_numpy()
    eligible = ~in_fold0 | pool.in_coconut.to_numpy(bool)
    group = keys.map(structures.drop_duplicates("official_key").set_index("official_key").component_id).fillna(keys)
    return eligible, pd.factorize(group)[0].astype(np.int64)


def schedule(step, total):
    return LR * min(1.0, (step + 1) / WARMUP) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(step / total, 1.0))))


def make_batch(inp, train_rows, groups, step, seed, k_peaks=N.MAX_PEAKS):
    rng = np.random.default_rng([seed, step])
    half = BATCH // 2
    first = rng.choice(train_rows, size=half, replace=False)
    picked = rng.choice(groups, size=BATCH - half, replace=False)
    second = inp.group_rows[inp.group_ptr[picked] + (rng.random(BATCH - half) * (inp.group_ptr[picked + 1] - inp.group_ptr[picked])).astype(np.int64)]
    rows = np.concatenate([first, second])
    seeds = rng.integers(0, 2**31 - 1, BATCH)
    out_mz, out_y = np.zeros((BATCH, k_peaks), np.float32), np.zeros((BATCH, k_peaks), np.float32)
    out_n, out_e, out_known, out_merged = np.zeros(BATCH, np.int64), np.zeros(BATCH), np.zeros(BATCH), np.zeros(BATCH)
    p = inp.peaks
    N.training_items(rows, seeds, inp.group_of_row, inp.group_ptr, inp.group_rows, p.mz, p.intensity, p.offsets, p.precursor, inp.energy, inp.energy_n, MERGE_P, C.MERGE_KMAX, C.MERGE_TOL, N.PEAK_FLOOR, k_peaks,
                     out_mz, out_y, out_n, out_e, out_known, out_merged)
    return rows, out_mz, out_y, out_n, out_e, out_known, out_merged, int(rng.integers(0, 2**31 - 1))


def to_model_args(device, out_mz, out_y, out_n, precursor, adduct, energy, known, merged, mode):
    """Tensors for FPNetRewrite.forward; an empty spectrum keeps one zero token unmasked (lineage's collate)."""
    length = max(int(out_n.max()), 1)
    padding = np.arange(length)[None, :] >= out_n[:, None]
    padding[out_n == 0, 0] = False
    T = lambda a, kind: torch.as_tensor(np.asarray(a, kind), device=device)  # noqa: E731
    return (T(out_mz[:, :length], np.float32), T(out_y[:, :length], np.float32), torch.as_tensor(padding, device=device), T(precursor, np.float32), T(adduct, np.int64), T(energy, np.float32), T(known, np.float32),
            T(np.asarray(merged, np.float32) / 4.0, np.float32), T(mode, np.float32))


@torch.no_grad()
def dev_curve(model, inp, dev, bits, device, log):
    """MRR@25 on the nested dev split's single spectra: a curve in the log, no selection."""
    model.eval()
    p = inp.peaks
    rows = dev.rows
    order = np.argsort(p.offsets[rows + 1] - p.offsets[rows], kind="stable")
    logits = torch.zeros((len(rows), bits.n_bits), device=device)
    for s in range(0, len(rows), 256):
        chunk = order[s:s + 256]
        r = rows[chunk]
        out_mz, out_y, out_n = np.zeros((len(r), N.MAX_PEAKS), np.float32), np.zeros((len(r), N.MAX_PEAKS), np.float32), np.zeros(len(r), np.int64)
        ptr = np.arange(len(r) + 1, dtype=np.int64)
        N.fixed_items(ptr, r.astype(np.int64), p.precursor[r], p.mz, p.intensity, p.offsets, C.MERGE_TOL, N.PEAK_FLOOR, N.MAX_PEAKS, out_mz, out_y, out_n)
        e = inp.energy[r]
        args = to_model_args(device, out_mz, out_y, out_n, p.precursor[r], inp.adduct[r], np.nan_to_num(e), np.isfinite(e).astype(np.float32), np.minimum(np.maximum(1.0, inp.energy_n[r]), 8.0), p.polarity[r])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = model(*args)
        logits[torch.as_tensor(chunk, device=device)] = z.float()
    owner = np.repeat(np.arange(len(rows)), np.diff(dev.cand_offsets))
    scores = C.score_rows(logits, owner, lambda a, b: bits[torch.as_tensor(dev.cand_ids[a:b], device=device)])
    rr = np.zeros(len(rows))
    for i in range(len(rows)):
        a, b = dev.cand_offsets[i], dev.cand_offsets[i + 1]
        hit = np.flatnonzero(dev.cand_ids[a:b] == dev.answers[i])
        if len(hit):
            rank = int((scores[a:b] >= scores[a:b][hit[0]]).sum())
            rr[i] = 1.0 / rank if rank <= 25 else 0.0
    model.train()
    out = {"mrr": float(rr.mean()), "n": int(len(rr))}
    for name in np.unique(dev.stratum):
        out[f"mrr_{name}"] = float(rr[dev.stratum == name].mean())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument("--fold", type=int, default=0, help="the CV fold whose model this is (fold 0: G1; folds 1-4: G2-C, the same recipe)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--smoke", action="store_true", help="a run directory marked smoke")
    parser.add_argument("--stop-after", type=int, default=0, help="stop (with a checkpoint) after this step, to test --resume")
    parser.add_argument("--memory-gb", type=float, default=12.0)
    parser.add_argument("--smoke-batch", type=int, default=0, help="smoke only: a smaller batch while the GPU is shared")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    if args.smoke_batch:
        if not args.smoke:
            raise SystemExit("--smoke-batch needs --smoke")
        global BATCH
        BATCH = args.smoke_batch
    torch.set_num_threads(2)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        args.steps, args.seed, args.fold = saved["steps"], saved["seed"], saved.get("fold", 0)
    else:
        out = paths.new_run_dir("m2armCsmoke" if args.smoke else ("m2armC" if args.fold == 0 else f"m2armCf{args.fold}"))
    print("Run directory:", out, flush=True)
    data = C.load_fold(args.fold, device)
    data["pool_bits"] = None
    torch.cuda.empty_cache()
    pool, lib_pool, train_rows, dev, structures, dirs = data["pool"], data["lib_pool"], data["train_rows"], data["dev"], data["structures"], data["dirs"]
    del data["inputs"], data["cond"]
    torch.cuda.empty_cache()
    if args.fold == 0 and len(train_rows) != 1_917_155:
        raise SystemExit(f"{len(train_rows):,} training rows, production M2 has 1,917,155")
    bits, wide_info = C.load_wide_pool_fold(args.fold, device)
    inp = Inputs(dirs, lib_pool, train_rows)
    eligible, group = mirrored_negatives(pool, structures, args.fold)
    pool_mass = pool.exact_mass.to_numpy(np.float64)
    if not np.all(np.diff(pool_mass) >= 0):
        raise SystemExit("the pool is not sorted by mass")
    eligible_ids = np.flatnonzero(eligible)
    lo_all = np.searchsorted(pool_mass, pool_mass * (1 - 10e-6), side="left")
    hi_all = np.searchsorted(pool_mass, pool_mass * (1 + 10e-6), side="right")
    win_lo, win_hi = np.searchsorted(eligible_ids, lo_all, side="left"), np.searchsorted(eligible_ids, hi_all, side="left")
    el = torch.as_tensor(element_targets(pool.formula.to_numpy(dtype=object)), device=device)
    torch.manual_seed(args.seed)
    model = N.FPNetRewrite(bits.n_bits, len(inp.adducts)).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=WD), dict(params=rest, weight_decay=0.0)], lr=LR, betas=(0.9, 0.98))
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
        write_json_atomic(out / "config.json", {
            "arm": "C", "fold": args.fold, "m1_run": str(C.M1_RUN), "folds": str(args.fold), "steps": args.steps, "seed": args.seed, "n_bits": bits.n_bits, "selection": wide_info["rule"], "adducts": inp.adducts, "n_parameters": n_parameters,
            "batch": BATCH, "k": K, "lr": LR, "wd": WD, "warmup": WARMUP, "merge_p": MERGE_P, "w_element": W_ELEMENT, "max_peaks": N.MAX_PEAKS, "floor": N.PEAK_FLOOR, "merge_kmax": C.MERGE_KMAX, "merge_tol": C.MERGE_TOL,
            "negatives": {"eligible": int(eligible.sum()), "pool": int(len(eligible)), "never": f"CV fold {args.fold} and not in COCONUT"}, "dirs": {k: str(v) for k, v in dirs.items()}, "base": str(C.BASE_RUN), **run_cv.git_state()})
    print(f"{n_parameters:,} parameters, {bits.n_bits} bits, {len(inp.adducts)} adducts; {len(train_rows):,} training rows, {len(inp.groups):,} groups; eligible negatives {int(eligible.sum()):,} of {len(eligible):,}; "
          f"loaded in {time.monotonic() - started:.0f} s; GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    ema = {}
    target = torch.zeros(BATCH, dtype=torch.long, device=device)
    pos_of_row = lib_pool
    t0 = time.monotonic()
    first_step = step
    model.train()
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = schedule(step, args.steps)
        rows, out_mz, out_y, out_n, out_e, out_known, out_merged, neg_seed = make_batch(inp, train_rows, inp.groups, step, args.seed)
        pos = pos_of_row[rows].astype(np.int64)
        negatives = N.draw_negatives(pos, group, eligible_ids, win_lo, win_hi, K, neg_seed)
        p = inp.peaks
        model_args = to_model_args(device, out_mz, out_y, out_n, p.precursor[rows], inp.adduct[rows], out_e, out_known, out_merged, p.polarity[rows])
        cand = torch.as_tensor(np.concatenate([pos[:, None], negatives], axis=1), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, elements = model(*model_args)
        z, elements = z.float(), elements.float()
        fp = bits[cand.reshape(-1)].float().reshape(BATCH, K + 1, bits.n_bits)
        scores = torch.einsum("bkn,bn->bk", fp, z)
        loss_rank = F.cross_entropy(scores, target)
        loss_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        loss_el = F.smooth_l1_loss(elements, el[cand[:, 0]])
        loss = loss_rank + loss_bce + W_ELEMENT * loss_el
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
        if step % LOG_EVERY == 0:
            print(f"step {step} lr {schedule(step, args.steps):.2e} " + " ".join(f"{k} {v:.4f}" for k, v in ema.items()) + f" {(step - first_step) / (time.monotonic() - t0):.2f} it/s GPU peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        if step % EVAL_EVERY == 0 or step == args.steps:
            curve = dev_curve(model, inp, dev, bits, device, print)
            history.append({"step": step, "minutes": (time.monotonic() - t0) / 60, **ema, **curve})
            print("DEV (no selection)", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=1))
        if step % CHECKPOINT_EVERY == 0 or step == args.steps or step == args.stop_after:
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history, "rng": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp)
            os.replace(tmp, last)
            if step == args.stop_after:
                print(f"stopping after step {step} (--stop-after)", flush=True)
                return
    torch.save({"model": model.state_dict(), "step": step, "n_bits": bits.n_bits, "adducts": inp.adducts}, out / "final.pt")
    write_json_atomic(out / "done.json", {"steps": step, "minutes": round((time.monotonic() - t0) / 60, 1), "last": history[-1] if history else None, "gpu_peak_gb": torch.cuda.max_memory_reserved() / 1e9})
    print(f"done: {step} steps in {(time.monotonic() - t0) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
