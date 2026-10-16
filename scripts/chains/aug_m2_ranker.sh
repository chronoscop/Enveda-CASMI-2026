#!/bin/bash
# Forward-augmented M2 (debiased, 5 folds: runs/m2_20261016T080725Z) at the ranker level, FEATURE-ONLY (2026-10-16 night):
# the m2 column of the PubChem and generated candidate runs re-scored with the new M2 (scripts/rescore_m2.py; candidate sets
# and pass-1 selection unchanged), the pool candidates' m2 from the new run; everything else the v15 configuration; three seeds
# against the v15 seeds. Gates fixed before the run: main cell S1 lower bound with seed noise > 0, all cells >= -0.003, B >= -0.003,
# E_pc >= -0.003, A_np as the v15 gates; B, B_pc and A_x not significantly negative ("easy classes first").
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
M2=runs/m2_20261016T080725Z
until grep -q "^exit" runs/logs/sim_m2_folds14.log 2>/dev/null; do sleep 60; done
grep -q "^exit 0" runs/logs/sim_m2_folds14.log || { log "M2 folds 1-4 failed"; exit 1; }
log "re-score the PubChem and generated candidates with $M2"
OMP_NUM_THREADS=4 python -u scripts/rescore_m2.py --source runs/pcx_20261014T172314Z --m2-run $M2 > runs/logs/aug_rescore_pcx.log 2>&1 || { log "PubChem re-scoring failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/rescore_m2.py --source runs/gen_20261015T043315Z --m2-run $M2 > runs/logs/aug_rescore_gen.log 2>&1 || { log "generated re-scoring failed"; exit 1; }
PCX=$(grep -o "runs/pcxm2_[0-9TZ]*" runs/logs/aug_rescore_pcx.log | tail -1)
GEN=$(grep -o "runs/genm2_[0-9TZ]*" runs/logs/aug_rescore_gen.log | tail -1)
[ -n "$PCX" ] && [ -n "$GEN" ] || { log "re-scored run directories not found"; exit 1; }
log "re-scored: $PCX $GEN"
while screen -ls | grep -qE "[.](spfull)[[:space:]]"; do sleep 60; done   # one heavy CPU chain at a time
BASE="--m1-run runs/m1_20261011T042236Z --m2-run $M2 --pubchem $PCX --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v15 + augmented M2, seed 0 (builds the feature caches)"
run_seed aug_m3_s0 $BASE --seed 0 &
until grep -q "\[time\] feature table" runs/logs/aug_m3_s0.log 2>/dev/null || grep -q "^exit" runs/logs/aug_m3_s0.log 2>/dev/null; do sleep 60; done
log "seeds 1 and 2"
for s in 1 2; do run_seed aug_m3_s$s $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/aug_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/aug_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $N runs/m3_20261015T104126Z,runs/m3_20261015T104927Z,runs/m3_20261015T104927Z_2 > runs/logs/aug_m3_scenario.log 2>&1
log "augmented M2 at the ranker level done: runs/logs/aug_m3_scenario.log"
