#!/bin/bash
# Parent ranker into the generator, step 2: learned parent lists for the subset's B queries (ranker per fold) -> generation
# CV with those parents (everything else as the subset baseline runs/gen_20261012T141707Z: generator v2, top 100 parents,
# edit set 1) -> scores of the new candidates (fragments, MLP, GNN, FragForward; pool / PubChem rows copied) -> the v12
# configuration + ffwd_* on the subset, three seeds, against the same configuration with the old generator
# (scripts/chains/ffwd_subset.sh, new side).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]prank[[:space:]]"; do sleep 60; done
grep -q "subset parent scores done" runs/logs/prank_subset.log || { log "parent scores missing"; exit 1; }
PCX=runs/pcx_20261011T154602Z
log "learned parent lists"
python -u scripts/parent_lists.py --rank subset --train novel,ltr,subset --top 300 > runs/logs/prank_lists.log 2>&1 || { log "lists failed"; exit 1; }
PL=$(grep -m1 "Run directory" runs/logs/prank_lists.log | awk '{print $3}')
log "generation CV with the learned parents ($PL)"
nice -n 5 python -u scripts/generation_cv.py --pubchem-run $PCX --top-parents 100 --chunk-size 50 --workers 14 --b-share 0.2 --parents $PL \
    > runs/logs/prank_gen_cv.log 2>&1 || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/prank_gen_cv.log | awk '{print $3}')
log "scores of the new candidates ($GEN)"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --base runs/fragcv_20261012T025834Z --workers 12 > runs/logs/prank_frag.log 2>&1 || exit 1
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T230009Z > runs/logs/prank_fwd.log 2>&1 || exit 1
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T231825Z --workers 8 > runs/logs/prank_gfwd.log 2>&1 || exit 1
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PCX --generated-run $GEN --generated-queries --base runs/fwdcv_20261014T013833Z --workers 12 > runs/logs/prank_ffwd.log 2>&1 || exit 1
FR=$(grep -m1 "Run directory" runs/logs/prank_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/prank_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/prank_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/prank_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25 --generated $GEN --fragments $FR --forward $F1,$F2,$F3"
BASES=""; NEWS=""
for seed in 0 1 2; do
    log "subset M3 with the learned parents, seed $seed"
    python -u scripts/train_m3.py $COMMON --seed $seed > runs/logs/prank_m3_s$seed.log 2>&1 || { log "M3 failed"; exit 1; }
    NEWS="$NEWS${NEWS:+,}$(grep -m1 "Run directory" runs/logs/prank_m3_s$seed.log | awk '{print $3}')"
    BASES="$BASES${BASES:+,}$(grep -m1 "Run directory" runs/logs/ffwd_subset_new_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $NEWS $BASES > runs/logs/prank_scenario.log 2>&1
log "parent-ranker generator on the subset done: $NEWS against $BASES"
