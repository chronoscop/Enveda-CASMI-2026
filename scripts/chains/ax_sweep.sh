#!/bin/bash
# ax-share dose-response on the staged subset (third twin construction): 0.3 (the fallback of v12) and 0.8 (the "typical
# world" prior of external review round 8), each against the report-only run (ax-share 0) of ax_step.sh.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR"
A0=$(grep -m1 "Run directory" runs/logs/ax_report.log | awk '{print $3}')
AX=runs/c1twin_20261012T185741Z
for share in 0.3 0.8; do
    log "ax-share $share"
    python -u scripts/train_m3.py $COMMON --class1-twins $AX --ax-share $share --baseline-m3 $A0 > runs/logs/ax_train_$share.log 2>&1 || exit 1
    RUN=$(grep -m1 "Run directory" runs/logs/ax_train_$share.log | awk '{print $3}')
    python scripts/scenario_table.py $RUN $A0 > runs/logs/ax_train_scenario_$share.log 2>&1
done
log "ax sweep done"
