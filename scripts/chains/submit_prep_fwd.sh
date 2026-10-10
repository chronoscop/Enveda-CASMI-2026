#!/bin/bash
# Submission candidate: M5-base pipeline + MLP forward-model features, forward scores in float32 (the CPU
# submission's precision). One job at a time: forward_cv (GPU) -> M3 (CPU) -> equivalence check -> bundle ->
# dry runs (normal, masked). Kaggle upload and submission follow by hand after reading the outputs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
M="0=runs/fwd_20261010T013242Z,1=runs/fwd_20261010T020611Z,2=runs/fwd_20261010T023542Z,3=runs/fwd_20261010T030414Z,4=runs/fwd_20261010T033221Z"
log "forward_cv float32 (M5-base candidates)"
python scripts/forward_cv.py --models "$M" --pubchem-run runs/pcx_20261009T151827Z --generated-run runs/gen_20261009T190222Z 2>&1 | tee runs/logs/fwdcv32_m5base.log
FC=$(grep -m1 "Run directory" runs/logs/fwdcv32_m5base.log | awk '{print $3}')
[ -f "$FC/scores.parquet" ] || { log "forward_cv failed"; exit 1; }
log "M3 + forward features (float32 scores)"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z \
  --generated runs/gen_20261009T190222Z --forward "$FC" --baseline-m3 runs/m3_20261009T191654Z --final 2>&1 | tee runs/logs/m3_fwd32_m5base.log
M3=$(grep -m1 "Run directory" runs/logs/m3_fwd32_m5base.log | awk '{print $3}')
[ -f "$M3/final.txt" ] || { log "train_m3 failed"; exit 1; }
log "equivalence check $M3"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | tee runs/logs/fwd_equivalence.log
grep -q "^OK:" runs/logs/fwd_equivalence.log || { log "equivalence check did not pass"; exit 1; }
log "bundle"
python scripts/export_bundle.py outputs/bundles/casmi-v3-fwd --m1-run runs/m1_20261008T190411Z --m1-tag top300 \
  --m2-run runs/m2_20261009T031250Z --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --slug casmi-v3-m0 2>&1 | tee runs/logs/fwd_bundle.log
grep -q "Bundle ready" runs/logs/fwd_bundle.log || { log "export failed"; exit 1; }
log "dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-fwd --threads 4 --out outputs/dryrun_fwd 2>&1 | tee runs/logs/fwd_dryrun.log
log "masked dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-fwd --threads 4 --mask-test-pool --out outputs/dryrun_fwd_masked 2>&1 | tee runs/logs/fwd_dryrun_masked.log
log "submission prep done"
