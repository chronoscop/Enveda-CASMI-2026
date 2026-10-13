#!/bin/bash
# Match-quality and weakest-link features (MATCH_FEATURES) on full data in the v12 configuration, paired with the v12 ranker
# (24 cells). Motive: with the A_x twins in training the timsTOF natural-product class-2 queries lose (B_tims_np -0.066 at
# ax-share 0.5, 2026-10-13); these features are meant to tell a true sparse-reference match from a decoy with library
# evidence. CPU only; after the ablation chains.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]v12full[[:space:]]\|[.]fwdablate[[:space:]]\|[.]ablate2[[:space:]]"; do sleep 60; done
M3=$(cat runs/logs/v12_m3.txt 2>/dev/null)
[ -f "$M3/results.parquet" ] || { log "no v12 ranker to pair with"; exit 1; }
SHARE=$(python -c "import json; print(json.load(open('$M3/config.json'))['ax_share'])")
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
REF=$(grep -m1 "Run directory" runs/logs/refcv_match.log | awk '{print $3}')
log "v12 configuration + match features (ax-share $SHARE), paired with $M3"
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
    --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference $REF --match-features \
    --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25 --class1-twins $AX --ax-share $SHARE \
    --baseline-m3 $M3 > runs/logs/match_full.log 2>&1 || { log "M3 failed"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/match_full.log | awk '{print $3}')
python scripts/scenario_table.py $RUN $M3 > runs/logs/match_full_scenario.log 2>&1
log "match features on full data done: $RUN against $M3"
