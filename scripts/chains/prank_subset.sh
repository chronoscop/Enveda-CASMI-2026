#!/bin/bash
# Parent ranker into the generator, step 1 (review section 21 ②–③): on the subset of 2026-10-12 (generation run
# runs/gen_20261012T141707Z, edit set 1), every B query's verified parents (forward matching) and the shift-aware
# FragForward scores of its whole mass window; the learned parent ranker then picks the parents the generator edits.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "reachability of the subset's B queries"
OMP_NUM_THREADS=1 python -u scripts/probes/generation_reach.py --per-band 100000 --gen runs/gen_20261012T141707Z --tag subset --workers 12 \
    > runs/logs/reach_subset.log 2>&1 || { log "reachability failed"; exit 1; }
log "shift-aware scores of their window parents"
OMP_NUM_THREADS=4 python -u scripts/probes/parent_rank.py --audit runs/probes/generation_reach_subset.parquet --tag subset --workers 12 \
    > runs/logs/parent_rank_subset.log 2>&1 || { log "scoring failed"; exit 1; }
log "subset parent scores done"
