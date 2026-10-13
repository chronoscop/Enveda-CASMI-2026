#!/bin/bash
# Match-quality features of the reference evidence (MATCH_FEATURES; external review round 8, question 2) on the staged
# subset: with the A_x twins trained on (ax-share 0.5) and without (report only), each against the same run without the
# features (scripts/chains/ax_step.sh). The evidence run and the twins were recomputed with the new columns.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]axsweep[[:space:]]"; do sleep 30; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
REF=$(grep -m1 "Run directory" runs/logs/refcv_match.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
[ -f "$REF/scores.parquet" ] && [ -f "$AX/answers.parquet" ] || { log "no evidence run or twins"; exit 1; }
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference $REF --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX --match-features"
A0=$(grep -m1 "Run directory" runs/logs/ax_report.log | awk '{print $3}')
A1=$(grep -m1 "Run directory" runs/logs/ax_train.log | awk '{print $3}')
log "match features, ax-share 0.5 (against $A1)"
python -u scripts/train_m3.py $COMMON --ax-share 0.5 --baseline-m3 $A1 > runs/logs/match_ax05.log 2>&1 || exit 1
M1=$(grep -m1 "Run directory" runs/logs/match_ax05.log | awk '{print $3}')
python scripts/scenario_table.py $M1 $A1 > runs/logs/match_ax05_scenario.log 2>&1
python scripts/scenario_table.py $M1 $A0 > runs/logs/match_ax05_vs_ax0_scenario.log 2>&1
log "match features, ax-share 0 (against $A0)"
python -u scripts/train_m3.py $COMMON --baseline-m3 $A0 > runs/logs/match_ax0.log 2>&1 || exit 1
M0=$(grep -m1 "Run directory" runs/logs/match_ax0.log | awk '{print $3}')
python scripts/scenario_table.py $M0 $A0 > runs/logs/match_ax0_scenario.log 2>&1
log "match features done"
