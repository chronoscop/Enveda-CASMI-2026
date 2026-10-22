#!/bin/bash
# The rank_xendcg fold-0 premise on the cold configuration (coldset3s inputs; measurement for the final fusion, docs/experiments.md
# 2026-10-22 12:3x UTC), in the CPU slot after the hot xendcg arm (scripts/chains/xendcg_arm.sh).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "xendcg arm done|failed" runs/logs/xendcg_chain.log 2>/dev/null; do sleep 120; done
log "cold xendcg premise (24 threads)"
OMP_NUM_THREADS=24 python -u scripts/probes/ranker_objective.py --inputs runs/probes/nnr/coldset3s_s0_inputs.parquet \
  --m3-run runs/m3_20261020T221648Z_3 --threads 24 --out runs/probes/ranker_objective_cold > runs/logs/ranker_objective_cold.log 2>&1
echo "exit $?" >> runs/logs/ranker_objective_cold.log
log "cold xendcg: $(grep -E '^\| B ∪ B_pc ∪ C_gen' runs/logs/ranker_objective_cold.log | cut -c1-200)"
log "cold xendcg premise done"
