#!/bin/bash
# v15 stage 1 (docs/design_v15.md §4.1): the learned parent ranker's inputs for every B query whose answer is in the pool
# (all of the full v14 generation run's B queries): reachability (windows + forward-verified parents, the labels),
# shift-aware FragForward scores of every window parent (the query fold's model, GPU) and feasibility counts, tag "full".
# Then the sha256 of the outputs (the baseline the shared parent-feature module must reproduce). Starts when the f3 sweep ends.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]f3fam[[:space:]]"; do sleep 60; done
log "reachability of every B query (tag full)"
OMP_NUM_THREADS=1 python -u scripts/probes/generation_reach.py --per-band 1000000 --gen runs/gen_20261012T182146Z --tag full --workers 14 \
    > runs/logs/reach_full.log 2>&1 || { log "reachability failed"; exit 1; }
log "shift-aware scores of the window parents"
OMP_NUM_THREADS=4 python -u scripts/probes/parent_rank.py --audit runs/probes/generation_reach_full.parquet --tag full --workers 12 \
    > runs/logs/parent_rank_full.log 2>&1 || { log "scoring failed"; exit 1; }
log "feasibility"
OMP_NUM_THREADS=1 python -u scripts/probes/parent_feasibility.py --tag full --workers 25 > runs/logs/parent_feasibility_full.log 2>&1 || { log "feasibility failed"; exit 1; }
sha256sum runs/probes/generation_reach_full.parquet runs/probes/parent_rank_full.parquet runs/probes/parent_rank_scores_full.parquet \
    runs/probes/parent_feasibility_full.parquet > runs/probes/parent_features_full.sha256
log "v15 stage 1 done (parent features of every B query)"
