#!/bin/bash
# v15 stages 2-3 (docs/design_v15.md §4): parent lists for every B query (per-fold rankers on the other folds' labelled
# queries, deterministic; final ranker for the submission) -> the full generation with the learned parents and the
# known-structure counts -> scores of the generated candidates (pool / PubChem rows copied from the k_p runs) -> the v14 +
# k_p 50 ranker configuration with --family, three seeds with final models, against v14 (adoption) and against v14 + k_p
# (attribution) -> the no-X3 mirror (three seeds with finals, against v15: the second submission's premise).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]v15par[[:space:]]"; do sleep 60; done
grep -q "v15 stage 1 done" runs/logs/v15_parents.log || { log "stage 1 missing"; exit 1; }
PCX=runs/pcx_20261011T154602Z
PCK=$(grep -m1 "Run directory" runs/logs/kp_append.log | awk '{print $3}')
log "parent lists of every B query (tag full) and the final parent ranker"
python -u scripts/parent_lists.py --rank full --train full --top 300 --final > runs/logs/v15_lists.log 2>&1 || { log "lists failed"; exit 1; }
PL=$(grep -m1 "Run directory" runs/logs/v15_lists.log | awk '{print $3}')
log "full generation with the learned parents and known-structure counts ($PL)"
nice -n 5 python -u scripts/generation_cv.py --pubchem-run $PCX --top-parents 100 --chunk-size 50 --workers 25 --parents $PL --count-known \
    > runs/logs/v15_gen.log 2>&1 || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/v15_gen.log | awk '{print $3}')
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
log "scores of the generated candidates ($GEN)"
python -u scripts/fragment_cv.py --pubchem-run $PCK --generated-run $GEN --base runs/fragcv_20261014T184827Z --workers 25 > runs/logs/v15_frag.log 2>&1 || { log "fragments failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261014T185032Z > runs/logs/v15_fwd.log 2>&1 || { log "MLP failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261014T185255Z --workers 24 > runs/logs/v15_gfwd.log 2>&1 || { log "GNN failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261014T185843Z --workers 24 > runs/logs/v15_ffwd.log 2>&1 || { log "FragForward failed"; exit 1; }
FR=$(grep -m1 "Run directory" runs/logs/v15_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v15_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/v15_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/v15_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --family $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25 --final"
V14=runs/m3_20261014T074131Z,runs/m3_20261014T082425Z,runs/m3_20261014T091727Z
KP=runs/m3_20261014T203618Z,runs/m3_20261014T212114Z,runs/m3_20261014T220843Z
# rankers: seed 0 builds the shared feature cache, then seeds 1 and 2 join; three processes with 9 CPUs each (CASMI_CPUS) so
# each one's single-threaded data assembly overlaps the others' training; peak memory about 50 GB per process
run_seed() {
    local name=$1; shift
    CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1
    echo "exit $?" >> runs/logs/$name.log
}
three_seeds() {   # $1: log prefix, the rest: train_m3 arguments
    local prefix=$1; shift
    run_seed ${prefix}_s0 "$@" --seed 0 &
    until grep -qE "Features from cache|Features: [0-9,]+ rows|^exit" runs/logs/${prefix}_s0.log 2>/dev/null; do sleep 20; done
    run_seed ${prefix}_s1 "$@" --seed 1 &
    run_seed ${prefix}_s2 "$@" --seed 2 &
    wait
    for s in 0 1 2; do grep -q "^exit 0" runs/logs/${prefix}_s$s.log || return 1; done
}
log "v15 rankers, three seeds in parallel"
three_seeds v15_m3 $BASE --x3 || { log "v15 rankers failed"; exit 1; }
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/v15_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $RUNS $V14 > runs/logs/v15_scenario.log 2>&1
python scripts/scenario_table.py $RUNS $KP > runs/logs/v15_vs_kp_scenario.log 2>&1
log "v15 rankers done: $RUNS"
log "v15 without X3 (second submission), three seeds in parallel"
three_seeds v15nox3_m3 $BASE || { log "no-X3 rankers failed"; exit 1; }
NOX3=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/v15nox3_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $NOX3 $RUNS > runs/logs/v15_noX3_mirror.log 2>&1
log "v15 build done: $RUNS; without X3 $NOX3"
