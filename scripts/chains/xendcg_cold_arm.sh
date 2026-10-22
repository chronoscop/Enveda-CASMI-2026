#!/bin/bash
# The three-seed rank_xendcg arm on the cold configuration (coldset3s = set3tss + --popularity-weights), after the cold fold-0 premise
# (scripts/chains/xendcg_cold_premise.sh) and only if that premise is positive on classes 2-3 (pooled dm > 0): the hot arm passed every
# standard check (docs/experiments.md 2026-10-22 14:12 UTC) and the final pair's blend member needs the cold side. Table against coldset3s.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "cold xendcg premise done|failed" runs/logs/xendcg_cold_chain.log 2>/dev/null; do sleep 120; done
DM=$(python -c "import json; print(json.load(open('runs/probes/ranker_objective_cold.json'))['views']['B ∪ B_pc ∪ C_gen']['dm'])" 2>/dev/null || echo nan)
POS=$(python -c "import math; x = float('$DM'); print(int(not math.isnan(x) and x > 0))")
log "cold premise pooled dm $DM"
[ "$POS" = 1 ] || { log "cold premise not positive: cold arm skipped"; log "cold xendcg arm done"; exit 0; }
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss / coldset3s
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
BASE=$(cat runs/logs/coldset3s_runs.txt)
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --popularity-weights --objective rank_xendcg"
log "cold xendcg arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/xendcg_cold_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/xendcg_cold_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/xendcg_cold_m3_s$s.log || { log "cold xendcg seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/xendcg_cold_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/xendcg_cold_runs.txt
python scripts/scenario_table.py $(cat runs/logs/xendcg_cold_runs.txt) $BASE $SHARES > runs/logs/xendcg_cold_vs_coldset3s.log 2>&1
log "cold xendcg vs coldset3s: $(grep -m1 'main cell S1 × dm' runs/logs/xendcg_cold_vs_coldset3s.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/xendcg_cold_vs_coldset3s.log); B_tims_np $(grep -E '^\| B_tims_np ' runs/logs/xendcg_cold_vs_coldset3s.log | cut -d'|' -f6)"
log "cold xendcg arm done"
