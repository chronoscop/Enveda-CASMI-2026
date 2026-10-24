#!/bin/bash
# FragForward two-seed average on the v25 / v24 candidate sets (final-fusion candidate; docs/experiments.md 2026-10-24 08:2x UTC): the seed-1
# fold models (runs/ffwd_20261021T*: folds 0-4) score the CV candidates of gen_20261020T084817Z (base = their scores of pfull's run, so only the
# generated candidates are new), then the mean with the production FragForward scores of set3tss (F3 = runs/fwdcv_20261020T132042Z_3).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
MODELS=0=runs/ffwd_20261021T071312Z,1=runs/ffwd_20261021T075824Z,2=runs/ffwd_20261021T084344Z,3=runs/ffwd_20261021T093042Z,4=runs/ffwd_20261021T102731Z
log "seed-1 FragForward scores of the set3tss candidates"
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z \
  --generated-run /root/Enveda-CASMI-2026/runs/gen_20261020T084817Z --base runs/fwdcv_20261022T012822Z --workers 20 \
  > runs/logs/ffwd2_scores.log 2>&1 || { log "scoring failed"; exit 1; }
S1=$(grep -m1 "Run directory" runs/logs/ffwd2_scores.log | awk '{print $NF}')
log "scored: $S1"
F3=$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt | grep "^F3=" | cut -d= -f2)
python scripts/average_forward_scores.py $F3 $S1 > runs/logs/ffwd2_average.log 2>&1 || { log "averaging failed"; exit 1; }
log "averaged: $(tail -1 runs/logs/ffwd2_average.log)"
tail -1 runs/logs/ffwd2_average.log > runs/logs/ffwd2_avg_run.txt
log "ffwd2 scores done"
