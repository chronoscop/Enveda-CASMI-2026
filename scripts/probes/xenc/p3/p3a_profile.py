#!/usr/bin/env python
"""XENC P3a profiling probe (no dev number, no model kept): where one T1r training step spends its time on P2's lists — GPU busy time
(sum of CUDA kernel self times, torch.profiler) against the wall time of the step, forward / backward / optimiser separately. Holds the
GPU lock only while profiling.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_profile.py --lists 600 --steps 30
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
import x2c  # noqa: E402

p3ac.check_t1r()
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
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(4)
    w_hot, _ = X2T.w_hot_p2()
    folds = [1, 2, 3, 4]
    parts = {j: XF.FoldInputs(j, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log,
                              inst_subset=pd.read_parquet(x2c.BASE / f"names_f{j}.parquet", columns=["qidx"]).qidx.unique()[::7][:args.lists])
             for j in folds}
    D = X2T.data_from_parts(parts, folds, w_hot=w_hot)
    tr, _ = D.population(xenc_u=True)
    train_l = np.flatnonzero(tr)
    T = T1.T1Data(D, x2c.EXPORT)
    norm_cpu, _ = XT.norm_stats(D, train_l, torch.device("cpu"))
    import p3a_train as P3T
    rows = np.concatenate([np.arange(D.inst["row0"][i], D.inst["row0"][i] + D.inst["n_rows"][i]) for i in train_l])
    mnorm_cpu, _ = P3T.miss_norm_lowmem(T, rows)
    perm = np.random.default_rng(0).permutation(train_l)
    bs = [T.batch(perm[s:s + 16]) for s in range(0, 16 * (args.steps + 10), 16)]
    shapes = [(b["Xo"].shape, b["Xm"].shape) for b in bs[:5]]
    block = p3ac.GpuBlock(torch.device("cuda"))

    def run():
        dev = torch.device("cuda")
        model = T1.make_t1r(96, 2, math.log(math.expm1(2.0)), 0.3).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        norm = tuple(t.to(dev) for t in norm_cpu)
        mnorm = tuple(t.to(dev) for t in mnorm_cpu)
        model.train()
        parts_t = {"to_dev": [], "fwd": [], "bwd": [], "opt": [], "wall": []}
        for i, b in enumerate(bs):
            torch.cuda.synchronize()
            t0 = time.monotonic()
            t = T1.to_dev(b, norm, mnorm, dev)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, _ = model(t)
            loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            torch.cuda.synchronize()
            t2 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.cuda.synchronize()
            t3 = time.monotonic()
            opt.step()
            torch.cuda.synchronize()
            t4 = time.monotonic()
            if i >= 10:
                for n, v in zip(("to_dev", "fwd", "bwd", "opt", "wall"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                    parts_t[n].append(v * 1000)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            w0 = time.monotonic()
            for b in bs[10:10 + 10]:
                t = T1.to_dev(b, norm, mnorm, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit, _ = model(t)
                loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            wall10 = (time.monotonic() - w0) * 1000
        ka = prof.key_averages()
        cuda_total = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in ka) / 1000.0
        top = sorted(ka, key=lambda e: -getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)))[:12]
        return ({n: round(float(np.median(v)), 2) for n, v in parts_t.items()},
                {"wall_ms_10_steps": round(wall10, 1), "gpu_kernel_ms_10_steps": round(cuda_total, 1),
                 "top_kernels_ms": [(e.key[:60], round(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0, 2), e.count) for e in top]})
    med, prof = block.run(run)
    print({"train_lists": int(len(train_l)), "shapes_first5": [(list(a), list(b)) for a, b in shapes], "median_ms": med, "profile": prof})


if __name__ == "__main__":
    main()
