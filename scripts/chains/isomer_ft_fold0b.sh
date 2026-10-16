#!/bin/bash
# Rerun of the random-decoy control of the fold-0 isomer fine-tune (the first run hit the GPU memory next to the v16 equivalence
# check: random decoys drew from the whole decoy universe; they now come from the training structures) and the gate (i) evaluation.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -qE "[.](v16eq)[[:space:]]"; do sleep 30; done
COMMON="--init runs/ffwd_20261013T194211Z --listwise 1.0 --decoys 7 --train-max 200000 --batch-size 64 --lr 1e-4 --epochs 2 --log-steps 1000 --workers 8"
log "fine-tune (random, control)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 python -u scripts/train_fragforward.py $COMMON --decoy-mode random > runs/logs/isoft_f0_random.log 2>&1 \
  || { log "fine-tune random failed"; exit 1; }
S=$(grep -m1 "Run directory" runs/logs/isoft_f0_scaffold.log | awk '{print $3}'); R=$(grep -m1 "Run directory" runs/logs/isoft_f0_random.log | awk '{print $3}')
log "held-out pair evaluation: base, $S, $R"
PYTHONPATH=scripts OMP_NUM_THREADS=4 python -u scripts/probes/isomer_pairs_eval.py --fold 0 --models runs/ffwd_20261013T194211Z,$S,$R --pairs 3000 > runs/logs/isoft_f0_eval.log 2>&1
log "isomer fine-tune fold 0 done (exit $?)"
