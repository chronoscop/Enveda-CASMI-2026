#!/bin/bash
# Training labels for the parent ranker beyond the 1,228 novel queries: a per-band sample of all B queries of the full
# generation run (verified one-edit parents by forward matching), then the shift-aware FragForward scores of their
# window parents (scripts/probes/parent_rank.py --audit). Input of the learned parent ranker (scripts/probes/parent_ltr.py).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "reachability of a per-band sample of B queries"
OMP_NUM_THREADS=1 python -u scripts/probes/generation_reach.py --per-band 600 --gen runs/gen_20261012T182146Z --tag ltr --workers 12 \
    > runs/logs/reach_ltr.log 2>&1 || { log "reachability failed"; exit 1; }
log "shift-aware scores of their window parents"
OMP_NUM_THREADS=4 python -u scripts/probes/parent_rank.py --audit runs/probes/generation_reach_ltr.parquet --tag ltr --workers 12 \
    > runs/logs/parent_rank_ltr.log 2>&1 || { log "scoring failed"; exit 1; }
log "parent labels done"
