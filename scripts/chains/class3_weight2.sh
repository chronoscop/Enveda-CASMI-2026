#!/bin/bash
# Class-3 training weight in the MAIN configuration (v12: ax-share 0.5, no X3; external review round 12, question 2 (d)):
# f3 0.40 and 0.52 with --final, each paired with v12. Replaces the last two runs of scripts/chains/class3_weight.sh, which
# were queued on the X3 / ax-share 0 configuration before round 12 made ax-share 0.5 the main submission again.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "the same with f3 0.40\|failed" runs/logs/class3_weight.log || ! screen -ls | grep -q "[.]class3w[[:space:]]"; do sleep 20; done
screen -S class3w -X quit
for pid in $(ps -eo pid,comm,args | awk '$2 ~ /python/ && /train_m3.py/ && /--x3/ && /--f3 0.40/ {print $1}'); do kill $pid; done
sleep 5
M3=runs/m3_20261013T055948Z
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
for f3 in 0.40 0.52; do
    log "v12 configuration with f3 $f3 (final), paired with $M3"
    python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
        --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
        --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 $f3 \
        --baseline-m3 $M3 --final > runs/logs/v12_f3_$f3.log 2>&1 || { log "failed"; exit 1; }
    RUN=$(grep -m1 "Run directory" runs/logs/v12_f3_$f3.log | awk '{print $3}')
    python scripts/scenario_table.py $RUN $M3 > runs/logs/v12_f3_${f3}_scenario.log 2>&1
done
log "class-3 weight in the main configuration done"
