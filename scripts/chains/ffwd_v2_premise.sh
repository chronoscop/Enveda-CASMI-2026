#!/bin/bash
# FragForward support v2 premise (docs/experiments.md 2026-10-17 21:34 UTC): fold 0 with --support v2 (everything else as
# runs/ffwd_20261013T194211Z), started once the k_p 200 arm's three seeds have finished; then, if the registered first gate
# holds (checked by hand from the history), the fold-0 CV scores on v17's candidate runs and the stacking probe against v17 seed 0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until [ "$(grep -l '^exit' runs/logs/kp200_m3_s0.log runs/logs/kp200_m3_s1.log runs/logs/kp200_m3_s2.log 2>/dev/null | wc -l)" -eq 3 ]; do sleep 60; done
log "k_p 200 seeds done: fold 0 training with support v2"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 \
  --support v2 --workers 25 > runs/logs/ffwd_v2_f0.log 2>&1
echo "exit $?" >> runs/logs/ffwd_v2_f0.log
RUN=$(grep -m1 "Run directory" runs/logs/ffwd_v2_f0.log | awk '{print $3}')
log "training done: $RUN ($(tail -1 runs/logs/ffwd_v2_f0.log))"
