#!/bin/bash
# k_p 200 filler overnight: GNN and FragForward scores of the appended rows on the GPU with 2 featurization workers at low
# priority while the v15 generation holds the CPU (no featurization workers: one core, the rest is v15's) (fragments and MLP are done: kp200_score.sh); then, once the v15 build
# (rankers and the no-X3 mirror) has finished, the v14 configuration with k_p 200, three seeds in parallel, against k_p 50.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PK2=$(grep -m1 "Run directory" runs/logs/kp200_append.log | awk '{print $3}')
GEN=runs/gen_20261012T182146Z
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
log "k_p 200 rows: GNN (in-process featurization, nice 10)"
OMP_NUM_THREADS=1 nice -n 10 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PK2 --generated-run $GEN --base runs/fwdcv_20261014T185255Z --workers 0 \
    > runs/logs/kp200_gfwd.log 2>&1 || { log "GNN failed"; exit 1; }
if grep -q "scores of the generated candidates" runs/logs/v15_build.log; then   # v15 is scoring on the GPU: give way
    log "v15 scoring has started: FragForward for k_p 200 waits for the v15 build"
    while screen -ls | grep -q "[.]v15build[[:space:]]"; do sleep 60; done
fi
log "k_p 200 rows: FragForward (in-process featurization, nice 10)"
OMP_NUM_THREADS=1 nice -n 10 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PK2 --generated-run $GEN --base runs/fwdcv_20261014T185843Z --workers 0 \
    > runs/logs/kp200_ffwd.log 2>&1 || { log "FragForward failed"; exit 1; }
log "k_p 200 scores done; rankers wait for the v15 build"
while screen -ls | grep -q "[.]v15build[[:space:]]"; do sleep 60; done
FR=$(grep -m1 "Run directory" runs/logs/kp200_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/kp200_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/kp200_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/kp200_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
ARGS="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PK2 --pc-k-p 200 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v14 configuration + k_p 200, three seeds in parallel"
run_seed kp200_m3_s0 $ARGS --seed 0 &
until grep -qE "Features from cache|Features: [0-9,]+ rows|^exit" runs/logs/kp200_m3_s0.log 2>/dev/null; do sleep 20; done
run_seed kp200_m3_s1 $ARGS --seed 1 &
run_seed kp200_m3_s2 $ARGS --seed 2 &
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/kp200_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/kp200_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $RUNS runs/m3_20261014T203618Z,runs/m3_20261014T212114Z,runs/m3_20261014T220843Z > runs/logs/kp200_scenario.log 2>&1
log "k_p 200 done: $RUNS"
