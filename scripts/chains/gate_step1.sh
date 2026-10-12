#!/bin/bash
# Class-3 source gating, step 1, on the staged query subset (generator v2 run runs/gen_20261012T141707Z):
# G0 = generated candidates without popularity (features.py 2026-10-12) at f3 0.15, against the leak-free v2 ranker;
# G1 / G2 = f3 0.25 / 0.32 against G0. Each with the scenario table; results carry the above_* diagnostic.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]x1f[[:space:]]"; do sleep 30; done   # a full M3 run holds ~30 GB
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR"
PREV=$(grep -m1 "Run directory" runs/logs/gen_v2_m3_new_fixed.log | awk '{print $3}')
log "G0: generated candidates without popularity, f3 0.15"
python -u scripts/train_m3.py $COMMON --baseline-m3 $PREV > runs/logs/gate_g0.log 2>&1 || exit 1
G0=$(grep -m1 "Run directory" runs/logs/gate_g0.log | awk '{print $3}')
python scripts/scenario_table.py $G0 $PREV > runs/logs/gate_g0_scenario.log 2>&1
for F3 in 0.25 0.32; do
  log "f3 $F3"
  python -u scripts/train_m3.py $COMMON --f3 $F3 --baseline-m3 $G0 > runs/logs/gate_f3_$F3.log 2>&1 || exit 1
  R=$(grep -m1 "Run directory" runs/logs/gate_f3_$F3.log | awk '{print $3}')
  python scripts/scenario_table.py $R $G0 > runs/logs/gate_f3_${F3}_scenario.log 2>&1
done
log "gate step 1 done"
# Step 2 (class 1 with the real, sparse reference counts): the same configuration with the A_x twins, first reported only
# (the current ranker on sparse class 1), then trained on (half of class 1's weight).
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
