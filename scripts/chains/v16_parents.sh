#!/bin/bash
# v16 parent ranker (review section 28 + addendum: v15c and v16 share one retrained ranker): the window parents' features of
# every CV query (A, B, B with the answer only in PubChem) through the submission's module in the precise float64 path,
# rounded to 1e-8 (exact ties, lists independent of GPU summation order), tag v16; then parent lists for every query from
# per-fold rankers trained on the labelled B queries of the other folds, with the final ranker (deterministic LightGBM).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "parent features of every query (tag v16, precise, rounded to 1e-8)"
OMP_NUM_THREADS=1 python -u scripts/parent_cv.py --features-tag v16 --round 8 --views A,pc_only,B --workers 14 > runs/logs/v16_features.log 2>&1 || { log "features failed"; exit 1; }
log "parent lists (per-fold rankers + final, rounded features)"
python -u scripts/parent_lists.py --rank v16 --train v16 --top 300 --round 8 --final > runs/logs/v16_lists.log 2>&1 || { log "lists failed"; exit 1; }
log "v16 parent ranker done: $(grep -m1 'Run directory' runs/logs/v16_lists.log | awk '{print $3}')"
