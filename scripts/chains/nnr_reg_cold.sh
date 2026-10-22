#!/bin/bash
# Step 3 of scripts/chains/night_gpu.sh on its own (registered in docs/experiments.md 2026-10-22 01:55 UTC; stopped at 22:03 to keep
# arm B's rankers alone on the CPU): once pfull is done, the regularized network ranker on the cold inputs (--hidden 128 --dropout
# 0.3, seed 0), blended with cold tree c0, against the cold trees c0 + c1. GPU plus one CPU process, beside the objective premise.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 120; done
log "regularized network ranker (cold inputs)"
OMP_NUM_THREADS=2 python -u scripts/train_nn_ranker.py --inputs runs/probes/nnr/coldset3s_s0_inputs.parquet --tree runs/m3_20261020T221648Z_3 \
  --seed 0 --hidden 128 --dropout 0.3 > runs/logs/nnr_reg_cold_train.log 2>&1 || { log "regularized network failed"; exit 1; }
NR=$(grep -m1 "Run directory" runs/logs/nnr_reg_cold_train.log | awk '{print $NF}')
C0=runs/m3_20261020T221648Z_3
SHARES=$(cat runs/logs/f3_shares.txt)
CN=$(python scripts/probes/blend_rankers.py $C0 $NR --weight 0.5 | tail -1 | awk '{print $NF}')
CC=runs/probes/blend/m3_20261020T221648Z_3_x_m3_20261020T221648Z_w0.5
python scripts/scenario_table.py $CN $CC $SHARES > runs/logs/nnr_reg_cold_vs_coldtrees.log 2>&1
log "regularized cold blend vs c0 + c1: $(grep -m1 'main cell S1 × dm' runs/logs/nnr_reg_cold_vs_coldtrees.log | cut -c1-100); B_tims_np $(grep -E '^\| B_tims_np ' runs/logs/nnr_reg_cold_vs_coldtrees.log | cut -d'|' -f6)"
log "nnr reg cold done"
