#!/bin/bash
# 2026-10-22 morning: once the hot xendcg final rankers are written (scripts/chains/xendcg_final_then_cold.sh, whose cold-arm step is
# skipped on purpose by holding runs/probes/ranker_objective_cold.json), the v25 packaging (scripts/chains/v25_package.sh: export,
# equivalence check, gated dry run, stress run), then the premise file back and the cold three-seed xendcg arm.
cd /root/Enveda-CASMI-2026 || exit 1
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -q "xendcg finals and cold arm done" runs/logs/xendcg_final_chain.log 2>/dev/null; do sleep 60; done
log "finals: $(cat runs/logs/xendcg_final_runs.txt)"
bash scripts/chains/v25_package.sh > runs/logs/v25_package_chain.log 2>&1
log "v25 packaging: $(tail -1 runs/logs/v25_package_chain.log | cut -c1-200)"
mv runs/probes/ranker_objective_cold.json.hold runs/probes/ranker_objective_cold.json
bash scripts/chains/xendcg_cold_arm.sh > runs/logs/xendcg_cold_arm_chain.log 2>&1
log "v25 and cold arm done"
