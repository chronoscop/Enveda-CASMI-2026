#!/bin/bash
# Feasibility counts (scripts/probes/parent_feasibility.py) for the parent ranker's other samples, then the generator chain
# (scripts/chains/prank_gen.sh) with the second-version parent lists (feasibility features included).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for tag in ltr subset; do
    log "feasibility of the $tag sample"
    OMP_NUM_THREADS=1 python -u scripts/probes/parent_feasibility.py --tag $tag --workers 10 > runs/logs/parent_feasibility_$tag.log 2>&1 || { log "failed"; exit 1; }
done
log "feasibility done; starting the generator chain"
scripts/chains/prank_gen.sh > runs/logs/prank_gen.log 2>&1
