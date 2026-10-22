#!/bin/bash
# If the late-interaction model passes its second gate (docs/experiments.md 2026-10-22 20:36 UTC): folds 1-4 (six epochs each,
# fold 0 is runs/cl_20261022T192736Z), every CV candidate scored by its fold's model, then the hot configuration's rankers (v25:
# set3tss inputs, rank_xendcg) with the late-interaction score as a fourth forward run (cfwd_*), three seeds, table against v25's
# CV rankers (runs/logs/xendcg_runs.txt). Launch by hand after reading gate 2; the arm itself is registered separately.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
MODELS="0=runs/cl_20261022T192736Z"
for k in 1 2 3 4; do
  log "late interaction fold $k (six epochs)"
  python -u scripts/train_contrastive.py --m1-run runs/m1_20261011T042236Z --fold $k --late-interaction --epochs 6 \
    > runs/logs/late_f$k.log 2>&1 || { log "fold $k failed"; exit 1; }
  MODELS="$MODELS,$k=$(grep -m1 'Run directory' runs/logs/late_f$k.log | awk '{print $NF}')"
done
echo "$MODELS" > runs/logs/late_fold_models.txt
log "all-fold scoring: $MODELS"
python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z \
  --workers 20 > runs/logs/late_fwdcv.log 2>&1 || { log "scoring failed"; exit 1; }
LATE=$(grep -m1 "Run directory" runs/logs/late_fwdcv.log | awk '{print $3}')
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss / v25
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3,$LATE --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg"
log "late-interaction arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/latearm_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/latearm_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/latearm_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/latearm_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/latearm_runs.txt
python scripts/scenario_table.py $(cat runs/logs/latearm_runs.txt) $(cat runs/logs/xendcg_runs.txt) $SHARES > runs/logs/latearm_vs_xendcg.log 2>&1
log "late-interaction arm vs v25's rankers: $(grep -m1 'main cell S1 × dm' runs/logs/latearm_vs_xendcg.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/latearm_vs_xendcg.log)"
log "late folds done"
