#!/bin/bash
# Submission prep of a v12 ranker: bundle, equivalence check of the live path against the CV ranks, GPU dry run.
#   scripts/chains/v12_prep.sh runs/m3_<UTC> outputs/bundles/<name> outputs/<dry run dir>
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
M3=$1; BUNDLE=$2; OUT=$3
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
log "bundle $BUNDLE from $M3"
python scripts/export_bundle.py $BUNDLE --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --slug casmi-v3-m0 2>&1 | tail -2
log "equivalence check"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/v12_equivalence.log | tail -4
grep -q "^OK" runs/logs/v12_equivalence.log || { log "equivalence check failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle $BUNDLE --threads 4 --out $OUT 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-500
log "v12 prep done"
