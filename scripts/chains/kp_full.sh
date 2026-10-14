#!/bin/bash
# k_p 50 (review sections 24-25): the PubChem run with the popularity picks appended (pubchem_cv.py --append-to, screen
# kpapp) -> scores of the appended rows only (base rows copied: MLP, GNN, FragForward, fragments) -> the v14 ranker
# configuration (ax-share 0.5, f3 0.25, X3, ffwd_*) with --pc-k-p 50, three seeds, against v14's three seeds.
# Gate: main cell S1 with seed noise > 0; E_pc and the B_pc <= 2-record stratum not below -0.003 (point estimates).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]kpapp[[:space:]]"; do sleep 60; done
grep -q "^exit 0" runs/logs/kp_append.log || { log "append failed"; exit 1; }
PCK=$(grep -m1 "Run directory" runs/logs/kp_append.log | awk '{print $3}')
GEN=runs/gen_20261012T182146Z
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
log "scores of the appended rows ($PCK)"
python -u scripts/fragment_cv.py --pubchem-run $PCK --generated-run $GEN --base runs/fragcv_20261013T022949Z --workers 10 > runs/logs/kp_frag.log 2>&1 || { log "fragments failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261013T024741Z > runs/logs/kp_fwd.log 2>&1 || { log "MLP failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261013T025553Z --workers 8 > runs/logs/kp_gfwd.log 2>&1 || { log "GNN failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PCK --generated-run $GEN --base runs/fwdcv_20261014T033129Z --workers 10 > runs/logs/kp_ffwd.log 2>&1 || { log "FragForward failed"; exit 1; }
FR=$(grep -m1 "Run directory" runs/logs/kp_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/kp_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/kp_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/kp_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
# one ranker job at a time: after the generator chain's rankers
while screen -ls | grep -q "[.]prankgen[[:space:]]"; do sleep 60; done
RUNS=""
for seed in 0 1 2; do
    log "v14 configuration + k_p 50, seed $seed"
    OMP_NUM_THREADS=12 python -u scripts/train_m3.py $COMMON --seed $seed > runs/logs/kp_m3_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
    RUNS="$RUNS${RUNS:+,}$(grep -m1 "Run directory" runs/logs/kp_m3_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $RUNS runs/m3_20261014T074131Z,runs/m3_20261014T082425Z,runs/m3_20261014T091727Z > runs/logs/kp_scenario.log 2>&1
log "k_p 50 done: $RUNS"
