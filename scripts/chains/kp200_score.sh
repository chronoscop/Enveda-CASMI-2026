#!/bin/bash
# Filler: scores of the k_p 200 appended rows (append mode: the k_p 50 runs' rows copied) for fragments, MLP and GNN, in
# the gap before v15 stage 1's feasibility step; FragForward scores and the rankers wait until v15 is built.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "k_p 200 append done" runs/logs/kp200.log; do sleep 15; done
grep -q "^exit 0" runs/logs/kp200_append.log || { log "append failed"; exit 1; }
PK2=$(grep -m1 "Run directory" runs/logs/kp200_append.log | awk '{print $3}')
GEN=runs/gen_20261012T182146Z
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
log "k_p 200 rows: fragments, MLP, GNN ($PK2)"
python -u scripts/fragment_cv.py --pubchem-run $PK2 --generated-run $GEN --base runs/fragcv_20261014T184827Z --workers 25 > runs/logs/kp200_frag.log 2>&1 || { log "fragments failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PK2 --generated-run $GEN --base runs/fwdcv_20261014T185032Z > runs/logs/kp200_fwd.log 2>&1 || { log "MLP failed"; exit 1; }
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PK2 --generated-run $GEN --base runs/fwdcv_20261014T185255Z --workers 24 > runs/logs/kp200_gfwd.log 2>&1 || { log "GNN failed"; exit 1; }
log "k_p 200 scores done (fragments, MLP, GNN; FragForward and rankers after v15)"
