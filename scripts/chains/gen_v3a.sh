#!/bin/bash
# Generator with the second edit set (chem/edits.EXTRA_EDITS; external review round 13, question 1 item 1), staged on the
# subset of 2026-10-12 (all A queries + 20% of the B queries): generation CV, scores of the new candidates, and the v12
# ranker configuration on the subset with the first edit set (baseline) and with the second.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
OLD=runs/gen_20261012T141707Z
log "generation CV, edit set 2, subset"
nice -n 10 python -u scripts/generation_cv.py --pubchem-run $PCX --top-parents 100 --chunk-size 50 --workers 12 --b-share 0.2 --edit-set 2 > runs/logs/gen_v3a_cv.log 2>&1 || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/gen_v3a_cv.log | awk '{print $3}')
log "fragment scores ($GEN)"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --base runs/fragcv_20261012T025834Z --workers 12 > runs/logs/gen_v3a_frag.log 2>&1 || exit 1
FR=$(grep -m1 "Run directory" runs/logs/gen_v3a_frag.log | awk '{print $3}')
while screen -ls | grep -q "[.]stage2[[:space:]]"; do sleep 30; done
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
log "forward scores (MLP, GNN)"
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T230009Z > runs/logs/gen_v3a_fwd.log 2>&1 || exit 1
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T231825Z > runs/logs/gen_v3a_gfwd.log 2>&1 || exit 1
F1=$(grep -m1 "Run directory" runs/logs/gen_v3a_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/gen_v3a_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25"
while screen -ls | grep -q "[.]seedp[[:space:]]\|[.]seedp2[[:space:]]"; do sleep 60; done
OF=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}'); O1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}'); O2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
log "M3 on the subset, edit set 1 (baseline)"
python -u scripts/train_m3.py $COMMON --generated $OLD --forward $O1,$O2 --fragments $OF > runs/logs/gen_v3a_m3_base.log 2>&1 || exit 1
BASE=$(grep -m1 "Run directory" runs/logs/gen_v3a_m3_base.log | awk '{print $3}')
log "M3 on the subset, edit set 2"
python -u scripts/train_m3.py $COMMON --generated $GEN --forward $F1,$F2 --fragments $FR --baseline-m3 $BASE > runs/logs/gen_v3a_m3_new.log 2>&1 || exit 1
NEW=$(grep -m1 "Run directory" runs/logs/gen_v3a_m3_new.log | awk '{print $3}')
python scripts/scenario_table.py $NEW $BASE > runs/logs/gen_v3a_scenario.log 2>&1
log "edit set 2 staged evaluation done: $NEW against $BASE"
