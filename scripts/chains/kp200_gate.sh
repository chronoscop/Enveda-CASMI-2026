#!/bin/bash
# k_p 200 with the class-1 gate (docs/experiments.md 2026-10-18 01:30 UTC): rebuild the k_p 200 PubChem candidates on top of
# v17's run (append mode), score only the new rows with the three forward models (forward_cv --base = v17's scores),
# fragments, then the arm (v17 configuration + k_p 200, popularity picks stop at 50 where s_star >= 0.8), three seeds x 9
# threads, against the v17 finals (same CV ranks as v17's arm).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
GEN=runs/gen_20261015T043315Z
V17="runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z"
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
log "k_p 200: append the popularity picks to v17's PubChem run"
python -u scripts/pubchem_cv.py --append-to runs/pcx_20261014T172314Z --k-p 200 \
  --index-popularity artifacts/pubchem_index_popularity/8b181373709bfcbe/counts.npy --workers 25 > runs/logs/kp200g_append.log 2>&1 \
  || { log "append failed"; exit 1; }
PCX=$(grep -m1 "Run directory" runs/logs/kp200g_append.log | awk '{print $3}')
log "PubChem run $PCX; forward scores of the new rows (append mode)"
for spec in "fwd1 runs/fwdcv_20261015T082829Z" "fwd2 runs/fwdcv_20261015T083846Z" "fwd3 runs/fwdcv_20261015T091326Z"; do
  set -- $spec
  MODELS=$(python -c "import json; c = json.load(open('$2/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  python -u scripts/forward_cv.py --models $MODELS --pubchem-run $PCX --generated-run $GEN --base $2 --workers 22 > runs/logs/kp200g_$1.log 2>&1
  echo "exit $?" >> runs/logs/kp200g_$1.log
  grep -q "^exit 0" runs/logs/kp200g_$1.log || { log "forward $1 failed"; exit 1; }
  log "forward $1 done: $(grep -m1 'Run directory' runs/logs/kp200g_$1.log | awk '{print $3}')"
done
F1=$(grep -m1 "Run directory" runs/logs/kp200g_fwd1.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/kp200g_fwd2.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/kp200g_fwd3.log | awk '{print $3}')
log "fragments"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --workers 25 > runs/logs/kp200g_frag.log 2>&1 || { log "fragments failed"; exit 1; }
FR=$(grep -m1 "Run directory" runs/logs/kp200g_frag.log | awk '{print $3}')
log "arm kp200g: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --pubchem $PCX --pc-k-p 200 --pc-k-p-strong 50 --pc-strong-sim 0.8 \
     --forward $F1,$F2,$F3 --fragments $FR --seed $s > runs/logs/kp200g_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/kp200g_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/kp200g_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/kp200g_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/kp200g_runs.txt
python scripts/scenario_table.py $RUNS $V17 > runs/logs/kp200g_scenario.log 2>&1
log "arm kp200g: $(grep -m1 'main cell S1 × dm' runs/logs/kp200g_scenario.log | cut -c1-110); $(tail -1 runs/logs/kp200g_scenario.log)"
