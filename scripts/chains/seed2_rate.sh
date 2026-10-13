#!/bin/bash
# Seed ensemble of the 512 x 8 graph forward model in the v12 configuration (external review round 10, question 4): the
# second seed's fold models score the generator-v2 candidates (pool / PubChem rows copied from runs/fwdcv_20261012T135234Z),
# the two seeds are averaged, and the v12 ranker configuration with the averaged scores is paired with the v12 ranker.
# GPU after scripts/chains/gnn_rate.sh has scored; the ranker after the other chains' rankers.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "^\[.*\] M3 with the 384 x 6 scores\|failed\|no v12 ranker" runs/logs/gnn_rate.log 2>/dev/null || ! screen -ls | grep -q "[.]gnnrate[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
SEED2="0=runs/fwd_20261012T062233Z,1=runs/fwd_20261012T092647Z,2=runs/fwd_20261012T103619Z,3=runs/fwd_20261012T114120Z,4=runs/fwd_20261012T124429Z"
log "second seed: scores of the generator-v2 candidates"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/forward_cv.py --models $SEED2 --pubchem-run $PCX --generated-run $GEN \
    --base runs/fwdcv_20261012T135234Z > runs/logs/seed2_v12_cv.log 2>&1 || { log "scoring failed"; exit 1; }
S2=$(grep -m1 "Run directory" runs/logs/seed2_v12_cv.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
python scripts/average_forward_scores.py $F2 $S2 > runs/logs/seed2_v12_avg.log 2>&1 || { log "averaging failed"; exit 1; }
AVG=$(tail -n 1 runs/logs/seed2_v12_avg.log)
while screen -ls | grep -q "[.]v12full[[:space:]]\|[.]fwdablate[[:space:]]\|[.]ablate2[[:space:]]\|[.]matchfull[[:space:]]\|[.]gnnrate[[:space:]]"; do sleep 60; done
M3=$(cat runs/logs/v12_m3.txt 2>/dev/null)
[ -f "$M3/results.parquet" ] || { log "no v12 ranker to pair with"; exit 1; }
SHARE=$(python -c "import json; print(json.load(open('$M3/config.json'))['ax_share'])")
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
log "M3 with the two-seed average ($AVG), paired with $M3"
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
    --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
    --drop-features q_tims --generated $GEN --forward $F1,$AVG --fragments $FR --f3 0.25 --class1-twins $AX --ax-share $SHARE \
    --baseline-m3 $M3 > runs/logs/seed2_v12_m3.log 2>&1 || { log "M3 failed"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/seed2_v12_m3.log | awk '{print $3}')
python scripts/scenario_table.py $RUN $M3 > runs/logs/seed2_v12_scenario.log 2>&1
log "seed ensemble pairing done: $RUN against $M3"
