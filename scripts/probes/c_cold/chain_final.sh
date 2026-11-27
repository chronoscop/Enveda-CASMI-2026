#!/bin/bash
# Final C on the GPU (scripts/probes/c_cold/train_c_final.py), resumed from its last checkpoint if a first attempt dies.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
log "final C: start"
python -u scripts/probes/c_cold/train_c_final.py > runs/logs/c_cold_final_train.log 2>&1
code=$?
R=$(grep -m1 "Run directory" runs/logs/c_cold_final_train.log | awk '{print $3}')
echo "$R" > runs/probes/c_cold/final_run.txt
for attempt in 1 2; do
  [ $code -eq 0 ] && break
  log "final C: exit $code, resume $R (attempt $attempt)"
  python -u scripts/probes/c_cold/train_c_final.py --resume "$R" >> runs/logs/c_cold_final_train.log 2>&1
  code=$?
done
log "final C: exit $code ($R)"
