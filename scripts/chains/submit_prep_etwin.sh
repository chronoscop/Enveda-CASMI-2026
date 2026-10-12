#!/bin/bash
# Submission prep for the rebuilt pipeline with E twins in the M3 training and fragment features
# (runs/logs/rb_m3_e03_frag.log): wait for that M3 (with --final), then bundle, equivalence check, GPU dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
until grep -q "total [0-9.]* min" runs/logs/rb_m3_e03_frag.log 2>/dev/null; do
  grep -q "Traceback" runs/logs/rb_m3_e03_frag.log 2>/dev/null && { log "M3 failed"; exit 1; }
  sleep 30
done
M3=$(grep -m1 "Run directory" runs/logs/rb_m3_e03_frag.log | awk '{print $3}')
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
log "bundle from $M3"
python scripts/export_bundle.py outputs/bundles/casmi-v3-etwin --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --slug casmi-v3-m0 2>&1 | tail -2
log "equivalence check"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/etwin_equivalence.log | tail -4
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-etwin --threads 4 --out outputs/dryrun_etwin_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-400
log "submission prep (etwin) done"
