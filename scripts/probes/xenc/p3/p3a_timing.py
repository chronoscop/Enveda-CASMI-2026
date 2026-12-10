#!/usr/bin/env python
"""XENC P3a timing probe (no dev number, no model kept): per training step of T1r on P2's lists, the CPU batch assembly
(xenc_t1r.T1Data.batch) and the GPU part (to_dev + forward / backward / AdamW step, synchronised), measured separately, with the GPU lock
held only for --steps GPU steps. For choosing --parallel / prefetching of p3a_train.py.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_timing.py --lists 600 --steps 120
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3ac  # noqa: E402

p3ac.check_t1r()
import x2c  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402
import xenc_t1r as T1  # noqa: E402
import x2_train as X2T  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", type=int, default=600)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    w_hot, _ = X2T.w_hot_p2()
    folds = [1, 2, 3, 4]
    parts = {j: XF.FoldInputs(j, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log,
                              inst_subset=pd.read_parquet(x2c.BASE / f"names_f{j}.parquet", columns=["qidx"]).qidx.unique()[::7][:args.lists])
             for j in folds}
    D = X2T.data_from_parts(parts, folds, w_hot=w_hot)
    tr, dv = D.population(xenc_u=True)
    train_l = np.flatnonzero(tr)
    T = T1.T1Data(D, x2c.EXPORT)
    norm_cpu, _ = XT.norm_stats(D, train_l, torch.device("cpu"))
    rows = np.concatenate([np.arange(D.inst["row0"][i], D.inst["row0"][i] + D.inst["n_rows"][i]) for i in train_l])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p3a_train as P3T
    mnorm_cpu, _ = P3T.miss_norm_lowmem(T, rows)
    rng = np.random.default_rng(0)
    perm = rng.permutation(train_l)
    chunks = [perm[s:s + 16] for s in range(0, min(len(perm), 16 * args.steps), 16)]
    t0 = time.monotonic()
    bs = [T.batch(c) for c in chunks]
    cpu_ms = (time.monotonic() - t0) / len(chunks) * 1000
    from xenc_export import GpuGate
    gate = GpuGate(600.0)
    gate.acquire()
    try:
        dev = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(0.2)
        model = T1.make_t1r(96, 2, math.log(math.expm1(2.0)), 0.3).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        norm = tuple(t.to(dev) for t in norm_cpu)
        mnorm = tuple(t.to(dev) for t in mnorm_cpu)
        times = []
        model.train()
        for i, b in enumerate(bs):
            torch.cuda.synchronize()
            t1 = time.monotonic()
            t = T1.to_dev(b, norm, mnorm, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, _ = model(t)
            loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss.item()
            torch.cuda.synchronize()
            if i >= 10:
                times.append(time.monotonic() - t1)
        gpu_ms = float(np.median(times)) * 1000
        mem = torch.cuda.max_memory_allocated() / 1e9
        # evaluation batch (64 lists, float32, no grad)
        model.eval()
        ev = []
        with torch.no_grad():
            for s in range(0, min(len(perm), 64 * 8), 64):
                b = T.batch(perm[s:s + 64])
                torch.cuda.synchronize()
                t1 = time.monotonic()
                t = T1.to_dev(b, norm, mnorm, dev)
                model(t)
                torch.cuda.synchronize()
                ev.append(time.monotonic() - t1)
        mem_eval = torch.cuda.max_memory_allocated() / 1e9
    finally:
        gate.release()
    print({"train_lists": int(len(train_l)), "cpu_batch_ms": round(cpu_ms, 2), "gpu_step_ms_median": round(gpu_ms, 2),
           "eval64_ms_median": round(float(np.median(ev)) * 1000, 1), "gpu_max_alloc_train_gb": round(mem, 3), "gpu_max_alloc_with_eval_gb": round(mem_eval, 3)})


if __name__ == "__main__":
    main()
