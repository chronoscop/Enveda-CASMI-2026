#!/bin/bash
# min_data_in_leaf 50 on the v25 configuration (registered in docs/experiments.md 2026-10-23 05:20 UTC; standard adoption criteria):
# the value the nested dev split chose in runs/probes/ranker_params.md (dev map@25 0.7981 against 0.7952 at 100 and 0.7974 at 25);
# three seeds x 9 threads (as the xendcg arm), scenario table against v25's rankers (runs/logs/xendcg_runs.txt).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss / v25
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg \
--min-data-in-leaf 50"
log "min_data_in_leaf 50 arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/mdl50_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/mdl50_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/mdl50_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/mdl50_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/mdl50_runs.txt
python scripts/scenario_table.py $(cat runs/logs/mdl50_runs.txt) $(cat runs/logs/xendcg_runs.txt) $SHARES > runs/logs/mdl50_vs_xendcg.log 2>&1
log "mdl50 vs v25's rankers: $(grep -m1 'main cell S1 × dm' runs/logs/mdl50_vs_xendcg.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/mdl50_vs_xendcg.log)"
log "mdl50 arm done"
