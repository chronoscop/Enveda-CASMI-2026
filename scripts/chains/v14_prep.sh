#!/bin/bash
# v14 submission prep: once the X3 + ffwd_* ranker with --final (scripts/chains/v14.sh, seed 0) and the final FragForward
# model exist: bundle -> equivalence check of the live path (with the FragForward fold models) -> GPU dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until [ -f runs/logs/v14_m3.txt ] && grep -q "^exit" runs/logs/ffwd_final.log 2>/dev/null; do sleep 30; done
M3=$(cat runs/logs/v14_m3.txt)
FF=$(grep -m1 "Run directory" runs/logs/ffwd_final.log | awk '{print $3}')
grep -q "^exit 0" runs/logs/ffwd_final.log && [ -f "$FF/best.pt" ] || { log "no final FragForward model"; exit 1; }
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
BUNDLE=outputs/bundles/casmi-v3-v14
log "bundle $BUNDLE from $M3 with $FF"
python scripts/export_bundle.py $BUNDLE --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --forward3-final "$FF" --slug casmi-v3-m0 2>&1 | tail -2
log "equivalence check"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor\|member = " | tee runs/logs/v14_equivalence.log | tail -4
grep -q "^OK" runs/logs/v14_equivalence.log || { log "equivalence check failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle $BUNDLE --threads 4 --out outputs/dryrun_v14_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-700
log "v14 prep done"
