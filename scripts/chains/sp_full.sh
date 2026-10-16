#!/bin/bash
# Structure prior, full data (the subset pairing of 2026-10-16 06:23 UTC was +0.0032 on the main cell with a lower bound of
# -0.0017: positive on A_x, B_pc and B, harmless on E, under-powered): the v15 configuration + --structure-prior, three seeds,
# against the v15 seeds. Gates fixed before the run: main cell S1 lower bound with seed noise > 0, B >= -0.003, E_pc >= -0.003,
# A_np as the v15 gates; B, B_pc and A_x not significantly negative ("easy classes first").
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "NP scores of the v15 generated structures"
OMP_NUM_THREADS=1 nice -n 10 python -u scripts/structure_prior.py --tables runs/gen_20261015T043315Z/structures.parquet --workers 6 >> runs/logs/np_scores.log 2>&1 || { log "NP scores failed"; exit 1; }
while screen -ls | grep -qE "[.](novm3)[[:space:]]"; do sleep 60; done   # one heavy CPU chain at a time
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated runs/gen_20261015T043315Z --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 --structure-prior artifacts/structure_prior/np_scores.parquet"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v15 + structure prior, three seeds"
for s in 0 1 2; do run_seed spf_m3_s$s $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/spf_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/spf_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $N runs/m3_20261015T104126Z,runs/m3_20261015T104927Z,runs/m3_20261015T104927Z_2 > runs/logs/sp_full_scenario.log 2>&1
log "structure prior full done: runs/logs/sp_full_scenario.log"
