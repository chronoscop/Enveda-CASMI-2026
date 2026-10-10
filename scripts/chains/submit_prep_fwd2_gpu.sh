#!/bin/bash
# Submission candidate 2 (dual forward MLP + GNN, NP share 0.5) for a Kaggle T4 run. After the GNN final model:
# equivalence check -> bundle -> GPU dry run (the reference for the Kaggle output) -> CPU-only dry run (timing of the
# CPU fallback; runs while the Kaggle notebook runs). Upload, push and submit follow by hand after the GPU dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
until grep -q "Total .* min" runs/logs/fwd_gnn_final.log 2>/dev/null; do sleep 60; done
G=$(grep -m1 "Run directory" runs/logs/fwd_gnn_final.log | awk '{print $3}')
[ -f "$G/best.pt" ] || { log "GNN final missing"; exit 1; }
M3=runs/m3_20261010T165451Z
log "equivalence check $M3"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | tee runs/logs/fwd2_equivalence.log
grep -q "^OK:" runs/logs/fwd2_equivalence.log || { log "equivalence check did not pass"; exit 1; }
log "bundle (GNN final $G)"
python scripts/export_bundle.py outputs/bundles/casmi-v3-fwd2 --m1-run runs/m1_20261008T190411Z --m1-tag top300 \
  --m2-run runs/m2_20261009T031250Z --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final "$G" --slug casmi-v3-m0 2>&1 | tee runs/logs/fwd2_bundle.log
grep -q "Bundle ready" runs/logs/fwd2_bundle.log || { log "export failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-fwd2 --threads 4 --out outputs/dryrun_fwd2_gpu 2>&1 | tee runs/logs/fwd2_dryrun_gpu.log
grep -q "submission.csv validated" runs/logs/fwd2_dryrun_gpu.log || { log "GPU dry run failed"; exit 1; }
log "GPU dry run done"
log "CPU-only dry run"
CUDA_VISIBLE_DEVICES="" python scripts/predict.py --bundle outputs/bundles/casmi-v3-fwd2 --threads 4 --out outputs/dryrun_fwd2_cpu 2>&1 | tee runs/logs/fwd2_dryrun_cpu.log
log "submission prep 2 done"
