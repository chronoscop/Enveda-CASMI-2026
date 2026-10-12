#!/bin/bash
# Step 2 (class 1 with the real, sparse reference counts) on the staged subset: the G0 configuration with the A_x twins,
# first reported only (the current ranker on sparse class 1), then trained on (half of class 1's weight).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]gate2[[:space:]]"; do sleep 30; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR"
G0=$(grep -m1 "Run directory" runs/logs/gate_g0.log | awk '{print $3}')
AX=runs/c1twin_20261012T185741Z
log "A_x twins reported (no training weight)"
python -u scripts/train_m3.py $COMMON --class1-twins $AX --baseline-m3 $G0 > runs/logs/ax_report.log 2>&1 || exit 1
A0=$(grep -m1 "Run directory" runs/logs/ax_report.log | awk '{print $3}')
python scripts/scenario_table.py $A0 $G0 > runs/logs/ax_report_scenario.log 2>&1
log "A_x twins trained on (ax-share 0.5)"
python -u scripts/train_m3.py $COMMON --class1-twins $AX --ax-share 0.5 --baseline-m3 $A0 > runs/logs/ax_train.log 2>&1 || exit 1
A1=$(grep -m1 "Run directory" runs/logs/ax_train.log | awk '{print $3}')
python scripts/scenario_table.py $A1 $A0 > runs/logs/ax_train_scenario.log 2>&1
log "class-1 twins done"
