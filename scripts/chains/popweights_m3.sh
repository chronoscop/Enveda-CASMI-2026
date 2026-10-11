#!/bin/bash
# Honest value of the popularity prior: (b) the popularity M3 (runs/m3_20261011T034322Z, reused) re-reported with the
# popularity-matched views (*_dpm) vs the run without the prior; (a) popularity features with popularity-matched training.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
COMMON="--m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261010T195646Z --generated runs/gen_20261009T190222Z --forward runs/fwdcv_20261011T013447Z,runs/fwdcv_20261011T014608Z --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --baseline-m3 runs/m3_20261011T030756Z"
log "(b) reuse popularity M3, dpm views"
python scripts/train_m3.py $COMMON --reuse-m3 runs/m3_20261011T034322Z 2>&1 | tee runs/logs/m3_pop_dpm.log
log "(a) popularity M3 with popularity-matched training"
python scripts/train_m3.py $COMMON --popularity-weights --final 2>&1 | tee runs/logs/m3_pop_pw.log
log "popularity-weights experiments done"
