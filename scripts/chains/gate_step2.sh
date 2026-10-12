#!/bin/bash
# Class-3 source gating, step 2, on the staged subset: SOURCE_FEATURES on top of f3 0.25 (the largest class-3 weight that
# left the A and B views unchanged, gate_step1.sh), against the f3 0.25 run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]gate1[[:space:]]"; do sleep 30; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25"
BASE=$(grep -m1 "Run directory" runs/logs/gate_f3_0.25.log | awk '{print $3}')
log "source features on f3 0.25 (baseline $BASE)"
python -u scripts/train_m3.py $COMMON --source-features --baseline-m3 $BASE > runs/logs/gate_source.log 2>&1 || exit 1
R=$(grep -m1 "Run directory" runs/logs/gate_source.log | awk '{print $3}')
python scripts/scenario_table.py $R $BASE > runs/logs/gate_source_scenario.log 2>&1
log "gate step 2 done"
