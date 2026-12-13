#!/usr/bin/env python
"""TUNE-1206 wave-2 copy of REGAUDIT's GNN training wrapper (scripts/probes/regaudit/train_wrap_ra.py, sha 1498fae1...): identical
except that it runs the trainer named by T2_TRAINER (default /root/wt-tune2/scripts/train_forward.py, branch tune1206w2: + --sched,
--struct-cap, --struct-power, --pin-lib-shares, --encoder-dropout, --head-dropout, --all-structures, --check-setup; defaults
unchanged), with /root/wt-tune2/scripts (run_cv, train_m2) and the trainer's own directory on sys.path. T2_TRAINER =
scripts/probes/tune1206/old9d5/train_forward.py (a byte copy of regaudit's 9d509591) runs the old trainer for the smoke's comparison.
REGAUDIT's docstring follows.
REGAUDIT copy of the GNN-LONG training wrapper (runs/probes/gnnlong/code/train_wrap.py, sha 7e63ebb9...): identical except that it
runs the regaudit worktree's scripts/train_forward.py (branch regaudit: + --weight-decay / --input-dropout, defaults unchanged).
Original docstring follows.
GNN-LONG training wrapper: cap this process's GPU memory at GNNLONG_MEMFRAC (default .45) of the card, cap torch's intra-op
threads at GNNLONG_THREADS (default 4), log the CUDA allocator peak every 300 s, then run scripts/train_forward.py UNCHANGED
(runpy, as __main__, with the given arguments). The cap is an allocator limit only; it changes no number.

GNNLONG_CKPT=1 (fallback, used only if the plain run hits CUDA out-of-memory under the cap; then for both arms): the graph encoder's
message-passing layers run under torch.utils.checkpoint (use_reentrant=False, RNG state preserved, autocast state restored), i.e.
the same layer function, same dropout masks, activations recomputed in backward instead of stored. Evaluation (no grad) and the
pooling are the original code.

    CASMI_RUNS_DIR=<dir> python train_wrap.py --annot ... (train_forward.py arguments)
"""
import os
import runpy
import sys
import threading
import time

import torch

ROOT = "/root/Enveda-CASMI-2026"
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GNNLONG_MEMFRAC", "0.45")))
torch.set_num_threads(int(os.environ.get("GNNLONG_THREADS", "4")))
TRAINER = os.environ.get("T2_TRAINER", "/root/wt-tune2/scripts/train_forward.py")
sys.path.insert(0, "/root/wt-tune2/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(TRAINER)))
sys.path.insert(0, os.path.join(ROOT, "src"))

if os.environ.get("GNNLONG_CKPT") == "1":
    import torch.utils.checkpoint as cp
    from casmi.models import graph as G
    _orig = G.GraphEncoder.propagate

    def _layer(x, e, src, dst, node_mlp, edge_mlp, norm):
        message = torch.relu(x[src] + e)
        agg = torch.zeros_like(x).index_add_(0, dst, message)
        x = x + node_mlp(norm(x + agg))
        e = e + edge_mlp(torch.cat([e, x[src], x[dst]], dim=1))
        return x, e

    def propagate(self, x, e, edge_index, owner, n_graphs):
        if not (torch.is_grad_enabled() and self.training):
            return _orig(self, x, e, edge_index, owner, n_graphs)
        src, dst = edge_index[0], edge_index[1]
        for node_mlp, edge_mlp, norm in zip(self.node_mlp, self.edge_mlp, self.norm):
            x, e = cp.checkpoint(_layer, x, e, src, dst, node_mlp, edge_mlp, norm, use_reentrant=False, preserve_rng_state=True)
        x = x.float()
        logit = self.gate(x).squeeze(1).float()
        top = torch.full((n_graphs,), float("-inf"), device=x.device).scatter_reduce(0, owner, logit, reduce="amax")
        w = torch.exp(logit - top[owner])
        denom = torch.zeros(n_graphs, device=x.device).index_add_(0, owner, w)
        return x, torch.zeros((n_graphs, self.dim), device=x.device).index_add_(0, owner, x * (w / denom[owner])[:, None])
    G.GraphEncoder.propagate = propagate
    print("GNNLONG_CKPT=1: encoder layers under activation checkpointing", flush=True)


def _mem_logger():
    while True:
        time.sleep(300)
        try:
            print(f"[gnnlong mem] peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, reserved "
                  f"{torch.cuda.memory_reserved() / 1e9:.2f} GB, cap {float(os.environ.get('GNNLONG_MEMFRAC', '0.45')):.2f} of "
                  f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
        except Exception:
            pass


threading.Thread(target=_mem_logger, daemon=True).start()
sys.argv = [TRAINER] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"[gnnlong mem] final peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
