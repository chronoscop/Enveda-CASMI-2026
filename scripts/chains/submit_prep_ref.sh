#!/bin/bash
# Submission prep for X1 (M3 without the instrument flag, with reference-evidence features; runs/m3_20261012T070128Z):
# bundle, equivalence check of the live path against the CV ranks, GPU dry run. $1: a PID to wait for first (optional).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 20; done
M3=runs/m3_20261012T070128Z
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
log "bundle from $M3"
python scripts/export_bundle.py outputs/bundles/casmi-v3-ref --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --slug casmi-v3-m0 2>&1 | tail -2
log "equivalence check"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/ref_equivalence.log | tail -4
grep -q "^OK" runs/logs/ref_equivalence.log || { log "equivalence check failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-ref --threads 4 --out outputs/dryrun_ref_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-400
log "submission prep (ref) done"
