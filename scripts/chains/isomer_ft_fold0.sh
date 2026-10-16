#!/bin/bash
# FragForward isomer fine-tune, fold 0 (review section 32 and addendum; gates fixed before the run): from the fold-0 model
# runs/ffwd_20261013T194211Z, listwise loss (lambda 1.0) against 7 decoys per spectrum, 200k training spectra, 2 epochs, lr 1e-4,
# epoch by the dev same-scaffold pairwise accuracy. Arms: scaffold (pool relatives, same scaffold first; the pool has only 0.39
# per structure) and random (any pool structures: the control). Gate (i): on held-out same-scaffold pairs of fold 0 the
# scaffold arm beats the base by >= +0.04 and the random control is clearly lower.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
COMMON="--init runs/ffwd_20261013T194211Z --listwise 1.0 --decoys 7 --train-max 200000 --batch-size 64 --lr 1e-4 --epochs 2 --log-steps 1000 --workers 8"
for mode in scaffold random; do
  log "fine-tune ($mode)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 python -u scripts/train_fragforward.py $COMMON --decoy-mode $mode > runs/logs/isoft_f0_$mode.log 2>&1 \
    || { log "fine-tune $mode failed"; exit 1; }
done
S=$(grep -m1 "Run directory" runs/logs/isoft_f0_scaffold.log | awk '{print $3}'); R=$(grep -m1 "Run directory" runs/logs/isoft_f0_random.log | awk '{print $3}')
log "held-out pair evaluation: base, $S, $R"
PYTHONPATH=scripts OMP_NUM_THREADS=4 python -u scripts/probes/isomer_pairs_eval.py --fold 0 --models runs/ffwd_20261013T194211Z,$S,$R --pairs 3000 > runs/logs/isoft_f0_eval.log 2>&1
log "isomer fine-tune fold 0 done (exit $?)"
