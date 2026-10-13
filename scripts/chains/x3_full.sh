#!/bin/bash
# X3 on full data in the v12 configuration (identity evidence from other-instrument references only), paired with v12.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
M3=runs/m3_20261013T055948Z
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
log "v12 configuration + X3, paired with $M3"
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
    --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 \
    --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25 --class1-twins $AX --ax-share 0.5 \
    --baseline-m3 $M3 $1 > runs/logs/x3_full.log 2>&1 || { log "M3 failed"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/x3_full.log | awk '{print $3}')
python scripts/scenario_table.py $RUN $M3 > runs/logs/x3_full_scenario.log 2>&1
log "X3 on full data done: $RUN against $M3"
