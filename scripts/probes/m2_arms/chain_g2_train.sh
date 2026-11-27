#!/bin/bash
# G2-C: arm C trained from scratch on folds 1-4 with the fold-0 recipe, one training at a time on the GPU; after each, that fold's query logits and M1 candidate scores.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
for k in 1 2 3 4; do
  until [ -f "runs/probes/m2_arms/wide/selection_f$k.json" ] && [ -f "runs/probes/m2_arms/wide/pool_sel_f$k.npy" ]; do sleep 30; done
  R=$(ls -dt runs/m2armCf${k}_2* 2>/dev/null | head -1)
  if [ -z "$R" ]; then
    log "fold $k: fresh run"
    python -u scripts/probes/m2_arms/train_c.py --fold $k --steps 25000 > "runs/logs/m2_arms_train_C_f$k.log" 2>&1
    R=$(ls -dt runs/m2armCf${k}_2* | head -1)
  fi
  attempt=0
  while [ ! -f "$R/done.json" ] && [ $attempt -lt 12 ]; do
    attempt=$((attempt + 1))
    log "fold $k: resume $R (attempt $attempt)"
    sleep 60
    python -u scripts/probes/m2_arms/train_c.py --resume "$R" >> "runs/logs/m2_arms_train_C_f$k.log" 2>&1
  done
  if [ ! -f "$R/done.json" ]; then log "fold $k: training failed"; exit 1; fi
  log "fold $k trained: $R"
  python -u scripts/probes/m2_arms/score.py --run "$R" --fold $k --name "C_f$k" --memory-gb 7 > "runs/logs/m2_arms_score_C_f$k.log" 2>&1 || log "fold $k: scoring failed"
  echo "$R" > "runs/probes/m2_arms/run_C_f$k.txt"
  log "fold $k scored"
done
log "chain end"
