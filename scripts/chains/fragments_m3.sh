#!/bin/bash
# After fragment_cv.py: M3 = the popularity candidate's configuration + FRAGMENT_FEATURES, paired against it
# (runs/m3_20261011T034322Z).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
until grep -q "total .* min\|Traceback" runs/logs/fragcv.log 2>/dev/null; do sleep 60; done
FR=$(grep -m1 "Run directory" runs/logs/fragcv.log | awk '{print $3}')
[ -f "$FR/scores.parquet" ] || { log "fragment_cv failed"; exit 1; }
log "M3 + fragments ($FR)"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261010T195646Z \
  --generated runs/gen_20261009T190222Z --forward runs/fwdcv_20261011T013447Z,runs/fwdcv_20261011T014608Z --a-np-share 0.5 \
  --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --fragments "$FR" --baseline-m3 runs/m3_20261011T034322Z 2>&1 \
  | tee runs/logs/m3_frag.log
log "fragments experiment done: $(grep -m1 'Run directory' runs/logs/m3_frag.log | awk '{print $3}')"
