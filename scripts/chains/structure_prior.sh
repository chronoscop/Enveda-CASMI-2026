#!/bin/bash
# Structure prior (review section 30, (A) 1): the v15c ranker configuration (v16 subset pairing, its generation and scores)
# + --structure-prior (RDKit NP-likeness of each candidate; sp_np, its rank and gap within the query), three seeds in
# parallel, against v15c's three seeds. Rules fixed before the run (docs/experiments.md 2026-10-15 20:00 row): the v15 gates
# (main cell S1 lower bound with seed noise > 0, the 12 cells' lowest lower bound >= -0.003, B >= -0.003, A_np point >= -0.005
# and lower bound >= -0.02, E_pc >= -0.003, E_gen point >= -0.003), with the B and E views read separately (a natural-product
# prior is overrated where the answers are natural products and can hurt where they are synthetic); whatever the table, it
# is a candidate for the final submission with the structure priors (one with, one without).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -qE "[.](v16sub|batchd18)[[:space:]]"; do sleep 60; done   # one heavy chain at a time
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v15c_m3_s$s.log || { log "v15c rankers missing"; exit 1; }; done
while screen -ls | grep -q "[.]npscore2[[:space:]]"; do sleep 30; done   # NP scores of the v15c generated structures
tail -1 runs/logs/np_scores.log | grep -q "^exit 0" || { log "NP scores missing"; exit 1; }
PCK=$(grep -m1 "Run directory" runs/logs/kp_append.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
run_dir() { grep -m1 "Run directory" "runs/logs/$1.log" | awk '{print $3}'; }
GEN=$(run_dir v15c_gen)
FR=$(run_dir v15c_frag)
F="$(run_dir v15c_fwd),$(run_dir v15c_gfwd),$(run_dir v15c_ffwd)"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
ARGS="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 \
--drop-features q_tims --generated $GEN --family $GEN --forward $F --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25 \
--structure-prior artifacts/structure_prior/np_scores.parquet"
log "structure prior: three seeds on the v15c configuration ($GEN)"
run_seed sp_m3_s0 $ARGS --seed 0 &
until grep -qE "Features from cache|Features: [0-9,]+ rows|^exit" runs/logs/sp_m3_s0.log 2>/dev/null; do sleep 20; done
run_seed sp_m3_s1 $ARGS --seed 1 &
run_seed sp_m3_s2 $ARGS --seed 2 &
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/sp_m3_s$s.log || { log "structure prior seed $s failed"; exit 1; }; done
S=$(for s in 0 1 2; do run_dir sp_m3_s$s; done | paste -sd,)
C=$(for s in 0 1 2; do run_dir v15c_m3_s$s; done | paste -sd,)
python scripts/scenario_table.py $S $C > runs/logs/structure_prior_scenario.log 2>&1
log "structure prior done: $S against v15c $C (runs/logs/structure_prior_scenario.log)"
