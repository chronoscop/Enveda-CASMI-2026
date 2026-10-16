#!/bin/bash
# After the batch d18 simulation: the v15c rankers (three seeds; the v16 pairing chain that would have trained them stopped
# when v16s FragForward ran out of GPU memory, 2026-10-15 17:51), then structure-prior seeds 1 and 2 (seed 0 ran ahead), then
# the structure-prior table against v15c. Rules fixed before the run: docs/experiments.md 2026-10-15 20:00 row (v15 gates,
# B and E read separately).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -qE "[.](batchd18|dreamsprobe)[[:space:]]"; do sleep 60; done   # one heavy chain at a time
PCK=$(grep -m1 "Run directory" runs/logs/kp_append.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
run_dir() { grep -m1 "Run directory" "runs/logs/$1.log" | awk '{print $3}'; }
GEN=$(run_dir v15c_gen); FR=$(run_dir v15c_frag); F="$(run_dir v15c_fwd),$(run_dir v15c_gfwd),$(run_dir v15c_ffwd)"
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 \
--drop-features q_tims --generated $GEN --family $GEN --forward $F --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
run_seed() { local name=$1 cpus=$2; shift 2; CASMI_CPUS=$cpus OMP_NUM_THREADS=$cpus python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v15c rankers, three seeds ($GEN)"
for s in 0 1 2; do run_seed v15c_m3_s$s 9 $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v15c_m3_s$s.log || { log "v15c seed $s failed"; exit 1; }; done
grep -q "^exit 0" runs/logs/sp_m3_s0.log || { log "structure-prior seed 0 missing"; exit 1; }
log "structure prior: seeds 1 and 2"
for s in 1 2; do run_seed sp_m3_s$s 13 $BASE --structure-prior artifacts/structure_prior/np_scores.parquet --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/sp_m3_s$s.log || { log "structure-prior seed $s failed"; exit 1; }; done
S=$(for s in 0 1 2; do run_dir sp_m3_s$s; done | paste -sd,)
C=$(for s in 0 1 2; do run_dir v15c_m3_s$s; done | paste -sd,)
python scripts/scenario_table.py $S $C > runs/logs/structure_prior_scenario.log 2>&1
log "structure prior done: runs/logs/structure_prior_scenario.log ($S against v15c $C)"
