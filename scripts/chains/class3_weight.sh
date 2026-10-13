#!/bin/bash
# After the direction change of 2026-10-13 (class 3 is about half of the test: shares S3): the candidate for final
# submission A (generator v2, X3, A_x twins reported only = ax-share 0, f3 0.25, with --final), and the class-3 training
# weight raised to 0.40 and 0.52 in the same configuration, each paired with the f3 0.25 run. Under S1 f3 0.32 cost
# class 2 more than it gained; with class 2 at 20% and class 3 at 52% the trade is different. CPU only.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]x3full[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX"
V0=$(grep -m1 "Run directory" runs/logs/v12_ax0.log | awk '{print $3}')
log "submission A candidate: ax-share 0 + X3, f3 0.25, final (paired with the same without X3, $V0)"
python -u scripts/train_m3.py $COMMON --f3 0.25 --baseline-m3 $V0 --final > runs/logs/subA_f025.log 2>&1 || { log "failed"; exit 1; }
A=$(grep -m1 "Run directory" runs/logs/subA_f025.log | awk '{print $3}')
python scripts/scenario_table.py $A $V0 > runs/logs/subA_f025_vs_v0.log 2>&1
for f3 in 0.40 0.52; do
    log "the same with f3 $f3 (final), paired with $A"
    python -u scripts/train_m3.py $COMMON --f3 $f3 --baseline-m3 $A --final > runs/logs/subA_f$f3.log 2>&1 || { log "failed"; exit 1; }
    RUN=$(grep -m1 "Run directory" runs/logs/subA_f$f3.log | awk '{print $3}')
    python scripts/scenario_table.py $RUN $A > runs/logs/subA_f${f3}_vs_f025.log 2>&1
done
log "class-3 weight runs done"
