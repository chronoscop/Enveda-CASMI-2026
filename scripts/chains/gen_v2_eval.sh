#!/bin/bash
# Generator v2 (parents by mass), staged evaluation on all A queries + 30% of the B queries:
# wait for the generation CV (screen genv2) and for the GPU (screen seed2), then score the new generated candidates
# (fragments on the CPU; MLP and GNN forward models on the GPU; pool / PubChem rows copied from the existing runs),
# and train two rankers on the same queries: the current generation run against the new one.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]genv2[[:space:]]"; do sleep 30; done
GEN=$(grep -m1 "Run directory" runs/logs/gen_v2_cv.log | awk '{print $3}')
[ -f "$GEN/candidates.parquet" ] || { log "generation run failed"; exit 1; }
PCX=runs/pcx_20261011T154602Z
log "fragment scores of the generated candidates ($GEN)"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --base runs/fragcv_20261012T025834Z > runs/logs/gen_v2_frag.log 2>&1 || exit 1
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
while screen -ls | grep -q "[.]seed2[[:space:]]"; do sleep 30; done
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
log "forward scores (MLP)"
python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T230009Z > runs/logs/gen_v2_fwd.log 2>&1 || exit 1
log "forward scores (GNN)"
python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T231825Z > runs/logs/gen_v2_gfwd.log 2>&1 || exit 1
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims"
log "M3 on the subset with the current generation run (baseline)"
python -u scripts/gen_subset.py runs/gen_20261011T224453Z $GEN > runs/logs/gen_v2_subset.log 2>&1 || exit 1
OLD=$(tail -n 1 runs/logs/gen_v2_subset.log)
python -u scripts/train_m3.py $COMMON --generated $OLD --forward runs/fwdcv_20261011T230009Z,runs/fwdcv_20261011T231825Z --fragments runs/fragcv_20261012T025834Z > runs/logs/gen_v2_m3_old.log 2>&1 || exit 1
BASE=$(grep -m1 "Run directory" runs/logs/gen_v2_m3_old.log | awk '{print $3}')
log "M3 on the subset with generator v2 (baseline $BASE)"
python -u scripts/train_m3.py $COMMON --generated $GEN --forward $F1,$F2 --fragments $FR --baseline-m3 $BASE > runs/logs/gen_v2_m3_new.log 2>&1
log "generator v2 evaluation done"
