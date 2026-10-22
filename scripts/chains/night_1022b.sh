#!/bin/bash
# Night queue (2026-10-22; replaces night_1022.sh, which had not started anything): after pfull's arm B, the ranker-objective premise
# (scripts/probes/ranker_objective.py, registered in docs/experiments.md 06:07 UTC); if it passes its registered line
# (runs/probes/ranker_objective.json "pass"), the three-seed rank_xendcg arm on the set3tss configuration (same inputs and arguments,
# without --final) and its scenario table against set3tss; then the cold new-parent arm (scripts/chains/parent_cold.sh, whose log
# runs/logs/pcold_chain.log scripts/chains/subm_prep.sh waits on).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 120; done
log "ranker objective premise (24 threads)"
OMP_NUM_THREADS=24 python -u scripts/probes/ranker_objective.py --threads 24 > runs/logs/ranker_objective.log 2>&1
echo "exit $?" >> runs/logs/ranker_objective.log
log "ranker objective: $(grep -E '^\| B ∪ B_pc ∪ C_gen' runs/logs/ranker_objective.log | cut -c1-220); $(grep -m1 'Registered line' runs/logs/ranker_objective.log | cut -c1-200)"
PASS=$(python -c "import json; print(int(json.load(open('runs/probes/ranker_objective.json'))['pass']))" 2>/dev/null || echo 0)
if [ "$PASS" = 1 ]; then
  eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss
  SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
  BASE=$(cat runs/logs/set3tss_runs.txt)
  COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg"
  log "xendcg arm: three seeds x 9 threads"
  PIDS=()
  for s in 0 1 2; do
    (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/xendcg_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/xendcg_m3_s$s.log) &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  OK=1
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/xendcg_m3_s$s.log || { log "xendcg seed $s failed"; OK=0; }; done
  if [ $OK = 1 ]; then
    for s in 0 1 2; do grep -m1 "Run directory" runs/logs/xendcg_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/xendcg_runs.txt
    python scripts/scenario_table.py $(cat runs/logs/xendcg_runs.txt) $BASE $SHARES > runs/logs/xendcg_vs_set3tss.log 2>&1
    log "xendcg vs set3tss: $(grep -m1 'main cell S1 × dm' runs/logs/xendcg_vs_set3tss.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/xendcg_vs_set3tss.log)"
  fi
fi
log "cold new-parent arm (scripts/chains/parent_cold.sh)"
bash scripts/chains/parent_cold.sh > runs/logs/pcold_chain.log 2>&1
log "night queue done"
