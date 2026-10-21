#!/bin/bash
# Second FragForward seed (five folds, the production settings of runs/ffwd_20261013T194211Z.., --seed 1), an ingredient for
# forward-model seed averaging at the final fusion (docs/experiments.md 2026-10-21 07:13 UTC; scripts/average_forward_scores.py).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for k in 0 1 2 3 4; do
  log "fold $k"
  python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $k \
    --seed 1 --workers 8 > runs/logs/ffwd_s1_f$k.log 2>&1 || { log "fold $k failed"; exit 1; }
  log "fold $k done: $(grep -m1 -i 'run directory\|runs/ffwd_' runs/logs/ffwd_s1_f$k.log | head -1)"
done
log "ffwd seed 1 done"
