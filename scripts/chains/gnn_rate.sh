#!/bin/bash
# Exchange rate of a forward-model improvement at ranker level (external review round 9): the 384 x 6 graph forward model
# retrained on the current CV design (5 folds; the folds of 2026-10-10 belong to the design before the E twins), its scores
# for every CV candidate (pool, PubChem, generator v2), and the v12 ranker configuration with those scores in place of the
# 512 x 8 model's, paired with the v12 ranker. The list-level gain of 512 x 8 over 384 x 6 is known (cold band +0.03).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4   # GPU jobs: the host shows 255 cores
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
MODELS=""
for fold in 0 1 2 3 4; do
    if ! grep -q "^Total" runs/logs/gnn384_f$fold.log 2>/dev/null; then
        log "384 x 6 forward model, fold $fold"
        python -u scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $fold \
            --encoder gnn --dim 384 --gnn-layers 6 > runs/logs/gnn384_f$fold.log 2>&1 || { log "fold $fold failed"; exit 1; }
    fi
    RUN=$(grep -m1 "Run directory" runs/logs/gnn384_f$fold.log | awk '{print $3}')
    MODELS="$MODELS${MODELS:+,}$fold=$RUN"
done
log "scores of all CV candidates ($MODELS)"
python -u scripts/forward_cv.py --models $MODELS --pubchem-run $PCX --generated-run $GEN > runs/logs/gnn384_cv.log 2>&1 || { log "scoring failed"; exit 1; }
SMALL=$(grep -m1 "Run directory" runs/logs/gnn384_cv.log | awk '{print $3}')
while screen -ls | grep -q "[.]v12full[[:space:]]"; do sleep 60; done
M3=$(cat runs/logs/v12_m3.txt 2>/dev/null)
[ -f "$M3/results.parquet" ] || { log "no v12 ranker to pair with"; exit 1; }
SHARE=$(python -c "import json; print(json.load(open('$M3/config.json'))['ax_share'])")
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
log "M3 with the 384 x 6 scores (ax-share $SHARE), paired with $M3"
env -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u OPENBLAS_NUM_THREADS -u NUMEXPR_NUM_THREADS python -u scripts/train_m3.py \
    --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
    --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
    --drop-features q_tims --generated $GEN --forward $F1,$SMALL --fragments $FR --f3 0.25 --class1-twins $AX --ax-share $SHARE \
    --baseline-m3 $M3 > runs/logs/gnn384_m3.log 2>&1 || { log "M3 failed"; exit 1; }
S3=$(grep -m1 "Run directory" runs/logs/gnn384_m3.log | awk '{print $3}')
python scripts/scenario_table.py $M3 $S3 > runs/logs/gnn_rate_scenario.log 2>&1
log "exchange rate done: $M3 (512 x 8) against $S3 (384 x 6)"
