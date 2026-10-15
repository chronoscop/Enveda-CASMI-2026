#!/bin/bash
# v16 subset pairing (review section 28 + addendum): both sides use the retrained parent ranker (v16_parents.sh; learned
# parents for every query, precise rounded features). v15c = v15's generator (top 100) with learned parents for A and
# PubChem-only B queries too (the CV made consistent with the submission); v16 = v15c + top 300 parents + stereo-free edits.
# Subset = generation_cv --b-share 0.2 (every A query, 20% of B). Scores of the generated rows (pool / PubChem rows copied
# from the k_p 50 runs), then the v15 ranker configuration, three seeds per side in parallel, v16 against v15c.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]v16par[[:space:]]"; do sleep 60; done
grep -q "v16 parent ranker done" runs/logs/v16_parents.log || { log "parent ranker missing"; exit 1; }
while screen -ls | grep -q "[.]kp200n[[:space:]]"; do sleep 60; done   # one ranker job at a time
PL=$(grep -m1 "Run directory" runs/logs/v16_lists.log | awk '{print $3}')
PCX=runs/pcx_20261011T154602Z
PCK=$(grep -m1 "Run directory" runs/logs/kp_append.log | awk '{print $3}')
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
side() {   # $1 name, the rest: extra generation_cv arguments; prints the generation run directory
    local name=$1; shift
    log "$name: subset generation ($*)"
    nice -n 5 python -u scripts/generation_cv.py --pubchem-run $PCX --chunk-size 50 --workers 25 --b-share 0.2 --parents $PL --count-known "$@" \
        > runs/logs/${name}_gen.log 2>&1 || { log "$name generation failed"; exit 1; }
    local gen=$(grep -m1 "Run directory" runs/logs/${name}_gen.log | awk '{print $3}')
    log "$name: scores of the generated candidates ($gen)"
    python -u scripts/fragment_cv.py --pubchem-run $PCK --generated-run $gen --base runs/fragcv_20261014T184827Z --workers 25 > runs/logs/${name}_frag.log 2>&1 || { log "$name fragments failed"; exit 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCK --generated-run $gen --base runs/fwdcv_20261014T185032Z > runs/logs/${name}_fwd.log 2>&1 || { log "$name MLP failed"; exit 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCK --generated-run $gen --base runs/fwdcv_20261014T185255Z --workers 24 > runs/logs/${name}_gfwd.log 2>&1 || { log "$name GNN failed"; exit 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PCK --generated-run $gen --generated-queries --base runs/fwdcv_20261014T185843Z --workers 24 > runs/logs/${name}_ffwd.log 2>&1 || { log "$name FragForward failed"; exit 1; }
}
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
three_seeds() {
    local prefix=$1; shift
    run_seed ${prefix}_s0 "$@" --seed 0 &
    until grep -qE "Features from cache|Features: [0-9,]+ rows|^exit" runs/logs/${prefix}_s0.log 2>/dev/null; do sleep 20; done
    run_seed ${prefix}_s1 "$@" --seed 1 &
    run_seed ${prefix}_s2 "$@" --seed 2 &
    wait
    for s in 0 1 2; do grep -q "^exit 0" runs/logs/${prefix}_s$s.log || return 1; done
}
rankers() {   # $1 name: the v15 ranker configuration on that side's generation and scores
    local name=$1
    local gen=$(grep -m1 "Run directory" runs/logs/${name}_gen.log | awk '{print $3}')
    local fr=$(grep -m1 "Run directory" runs/logs/${name}_frag.log | awk '{print $3}')
    local f1=$(grep -m1 "Run directory" runs/logs/${name}_fwd.log | awk '{print $3}') f2=$(grep -m1 "Run directory" runs/logs/${name}_gfwd.log | awk '{print $3}') f3=$(grep -m1 "Run directory" runs/logs/${name}_ffwd.log | awk '{print $3}')
    log "$name: rankers, three seeds in parallel"
    three_seeds ${name}_m3 --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 --a-np-share 0.5 \
        --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 \
        --drop-features q_tims --generated $gen --family $gen --forward $f1,$f2,$f3 --fragments $fr --class1-twins $AX --ax-share 0.5 --f3 0.25 \
        || { log "$name rankers failed"; exit 1; }
}
side v15c --top-parents 100
side v16s --top-parents 300 --stereo-free
rankers v15c
rankers v16s
C=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/v15c_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
V=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/v16s_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $V $C > runs/logs/v16_vs_v15c_scenario.log 2>&1
log "v16 subset pairing done: v16 $V against v15c $C"
