#!/bin/bash
# Known-or-novel discriminator in the ranker (review section 31, 1(b), formal test): the v15 configuration + --novelty (the
# discriminator's cross-fitted probabilities per view instance, runs/m3_20261015T190122Z_novelty/proba.parquet), three seeds,
# against the v15 seeds. Gates fixed before the run (review 31 + the 2026-10-15 "easy classes first" rule): main cell S1 lower
# bound with seed noise > 0, B >= -0.003, E_pc >= -0.003, A_np as the v15 gates; B, B_pc and A_x not significantly negative.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -qE "[.](batchd18|v15csp)[[:space:]]"; do sleep 60; done   # one heavy CPU chain at a time
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated runs/gen_20261015T043315Z --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 --novelty runs/m3_20261015T190122Z_novelty/proba.parquet"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v15 + novelty features, three seeds"
for s in 0 1 2; do run_seed nov_m3_s$s $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/nov_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/nov_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $N runs/m3_20261015T104126Z,runs/m3_20261015T104927Z,runs/m3_20261015T104927Z_2 > runs/logs/novelty_m3_scenario.log 2>&1
log "novelty in M3 done: runs/logs/novelty_m3_scenario.log"
