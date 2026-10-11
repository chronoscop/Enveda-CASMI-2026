#!/bin/bash
# M3 with PubChem popularity features on the night-2 configuration (PubChem pass-1 forward k_f 50, dual forward, NP share 0.5),
# paired against the same run without them (runs/m3_20261011T030756Z); then the popularity-strata robustness check.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
POP=artifacts/pubchem_popularity/c1d1429c293bbf9a
log "M3 + popularity"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261010T195646Z \
  --generated runs/gen_20261009T190222Z --forward /root/Enveda-CASMI-2026/runs/fwdcv_20261011T013447Z,/root/Enveda-CASMI-2026/runs/fwdcv_20261011T014608Z --a-np-share 0.5 --popularity $POP \
  --baseline-m3 runs/m3_20261011T030756Z --final 2>&1 | tee runs/logs/m3_pop.log
M3=$(grep -m1 "Run directory" runs/logs/m3_pop.log | awk '{print $3}')
[ -f "$M3/report.json" ] || { log "train_m3 failed"; exit 1; }
python scripts/popularity_strata.py "$M3" --baseline runs/m3_20261011T030756Z --popularity $POP 2>&1 | tee runs/logs/pop_strata.log
python scripts/loss_by_density.py "$M3" --baseline runs/m3_20261011T030756Z > runs/logs/loss_pop.log 2>&1
log "popularity experiment done: $M3"
