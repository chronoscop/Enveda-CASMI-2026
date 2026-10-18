#!/bin/bash
# f3 retest after the gen12 probe (class 3 substantial): v17 configuration with --f3 0.32 instead of 0.25, three seeds x 9
# threads, against the v17 finals (same CV ranks as v17's arm). Seed 0
# starts first so that only one process builds a missing feature table; the other two follow once it trains fold 0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
# Started at 00:10 Arizona alongside the A1 premise chain (its FragForward scoring is GPU-bound, about 2 CPUs busy) and the
# blend equivalence check (about 1.5 CPUs).
GEN=runs/gen_20261015T043315Z
V17="runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z"
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.32 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z"
log "arm f3_032: three seeds x 9 threads (seed 0 first)"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/f3_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/f3_m3_s$s.log) &
  PIDS+=($!)
  [ $s -eq 0 ] && until grep -q "^\[fold 0\]" runs/logs/f3_m3_s0.log 2>/dev/null || grep -q "^exit" runs/logs/f3_m3_s0.log 2>/dev/null; do sleep 30; done
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/f3_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/f3_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/f3_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $V17 $SHARES > runs/logs/f3_scenario.log 2>&1
log "arm f3_032: $(grep -m1 'main cell S1 × dm' runs/logs/f3_scenario.log | cut -c1-110); $(tail -1 runs/logs/f3_scenario.log)"
