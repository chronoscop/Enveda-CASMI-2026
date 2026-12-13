#!/usr/bin/env python
"""TUNE-1206 wave 2 smoke: record a training run's trajectory without changing it, then run the given script as __main__.

    T2_TRAJ=<out.jsonl> python traj_wrap.py <script.py> <its arguments...>

<script.py> is scripts/train_forward.py (either trainer: the wave-2 one or the byte copy of regaudit's 9d509591 in old9d5/) or
train_wrap_t2.py (GNN: memory cap, threads, optional checkpointing, then the trainer named by T2_TRAINER). Recorded, one JSON line
per optimizer step, in step order: {"step": k, "lr": the first parameter group's lr used by that step (global optimizer step
pre-hook), "loss": the value of the scalar tensor whose .backward() preceded that step (train_forward.py's loss = the step's NLL at
rank weight 0)}. Both hooks only read values (the loss is read with .item(), as the trainer itself does every step); nothing
numerical changes. /root/wt-tune2/scripts and the script's own directory go on sys.path (the trainer imports run_cv / train_m2).
"""
import json
import os
import runpy
import sys

import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

OUT = open(os.environ["T2_TRAJ"], "w", buffering=1)
_pending = []
_step = [0]
_backward = torch.Tensor.backward


def _recording_backward(self, *args, **kwargs):
    if self.dim() == 0:
        _pending.append(float(self.detach().float().item()))
    return _backward(self, *args, **kwargs)


def _pre_step(optimizer, args, kwargs):
    loss = _pending[-1] if _pending else None
    _pending.clear()
    OUT.write(json.dumps({"step": _step[0], "lr": optimizer.param_groups[0]["lr"], "loss": loss}) + "\n")
    _step[0] += 1


torch.Tensor.backward = _recording_backward
register_optimizer_step_pre_hook(_pre_step)
script = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
sys.path.insert(0, "/root/wt-tune2/scripts")
sys.path.insert(0, os.path.dirname(script))
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
OUT.close()
