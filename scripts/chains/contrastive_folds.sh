#!/bin/bash
# Contrastive joint embedding (review section 30): five folds, 6 epochs each, best epoch on the nested structure-grouped dev
# split (train_contrastive.py), batch 128 as the 2026-10-11 fold-0 run. Trained in the GPU's idle time: a watcher pauses the
# trainer (SIGSTOP) while another process holds the GPU (the critical path's scoring steps) and resumes it when the GPU is
# free, so the pairing chains keep the whole GPU.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for fold in 0 1 2 3 4; do
    log "fold $fold"
    OMP_NUM_THREADS=2 nice -n 10 python -u scripts/train_contrastive.py --m1-run runs/m1_20261011T042236Z --fold $fold --epochs 6 --batch 128 \
        > runs/logs/cl_fold$fold.log 2>&1 &
    trainer=$!
    while kill -0 $trainer 2>/dev/null; do
        others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v -x "$trainer" | grep -c .)
        state=$(ps -o state= -p $trainer 2>/dev/null | tr -d ' ')
        if [ "$others" -gt 0 ] && [ "$state" != "T" ] && [ -n "$state" ]; then kill -STOP $trainer; log "fold $fold paused (GPU in use)"; fi
        if [ "$others" -eq 0 ] && [ "$state" = "T" ]; then kill -CONT $trainer; log "fold $fold resumed"; fi
        sleep 20
    done
    wait $trainer || { log "fold $fold failed"; exit 1; }
    log "fold $fold done: $(grep -m1 'Run directory' runs/logs/cl_fold$fold.log | awk '{print $3}')"
done
log "contrastive folds done"
