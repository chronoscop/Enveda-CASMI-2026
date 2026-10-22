#!/bin/bash
# Night queue after pfull's arm B (2026-10-22): the ranker-objective premise (scripts/probes/ranker_objective.py, registered in
# docs/experiments.md 06:07 UTC; 24 threads, about an hour), then the cold new-parent arm (scripts/chains/parent_cold.sh, moved one
# slot back; its log stays runs/logs/pcold_chain.log, which scripts/chains/subm_prep.sh waits on).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 120; done
log "ranker objective premise (24 threads)"
OMP_NUM_THREADS=24 python -u scripts/probes/ranker_objective.py --threads 24 > runs/logs/ranker_objective.log 2>&1
echo "exit $?" >> runs/logs/ranker_objective.log
log "ranker objective: $(grep -E '^\| B ∪ B_pc ∪ C_gen' runs/logs/ranker_objective.log | cut -c1-220)"
log "cold new-parent arm (scripts/chains/parent_cold.sh)"
bash scripts/chains/parent_cold.sh > runs/logs/pcold_chain.log 2>&1
log "night queue done"
