#!/bin/bash
# Submission prep (not submitted) for the best single model runs/m3_20261011T082440Z (popularity-matched training + fragment
# features): bundle, equivalence check, GPU dry run. Runs next to the rebuild's GPU training (light GPU use).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
M3=runs/m3_20261011T082440Z
log "bundle"
python scripts/export_bundle.py outputs/bundles/casmi-v3-popw --m1-run runs/m1_20261008T190411Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $M3 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261010T172849Z --slug casmi-v3-m0 2>&1 | tail -1
log "equivalence check"
python scripts/check_m3_equivalence.py $M3 --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/popw_equivalence.log | tail -3
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-popw --threads 4 --out outputs/dryrun_popw_gpu 2>&1 | grep "validated" | cut -c1-300
log "submission prep (popw) done"
