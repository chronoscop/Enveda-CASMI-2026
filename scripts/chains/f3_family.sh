#!/bin/bash
# f3 (class-3 training weight) on the family-consensus configuration, subset: 0.15 and 0.35 against 0.25 (the
# family_subset.sh seeds), three seeds each (review section 26 addendum: the learned-parent generator lists more class-3
# answers, so the weight set under generator v2 may be off). Starts when the stereo-free premise check ends.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while pgrep -f "generation_cv.py.*--max-queries 500" > /dev/null; do sleep 30; done
PCX=runs/pcx_20261011T154602Z
GEN=$(grep -m1 "Run directory" runs/logs/prank_gen_cv.log | awk '{print $3}')
FAM=$(grep -m1 "Run directory" runs/logs/family_gen_cv.log | awk '{print $3}')
FR=$(grep -m1 "Run directory" runs/logs/prank_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/prank_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/prank_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/prank_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --generated $GEN --fragments $FR --forward $F1,$F2,$F3 --family $FAM"
BASE=""
for seed in 0 1 2; do BASE="$BASE${BASE:+,}$(grep -m1 "Run directory" runs/logs/family_m3_s$seed.log | awk '{print $3}')"; done
for f3 in 0.15 0.35; do
    RUNS=""
    for seed in 0 1 2; do
        log "family consensus, f3 $f3, seed $seed"
        python -u scripts/train_m3.py $COMMON --f3 $f3 --seed $seed > runs/logs/f3fam_${f3}_s$seed.log 2>&1 || { log "M3 failed"; exit 1; }
        RUNS="$RUNS${RUNS:+,}$(grep -m1 "Run directory" runs/logs/f3fam_${f3}_s$seed.log | awk '{print $3}')"
    done
    python scripts/scenario_table.py $RUNS $BASE > runs/logs/f3fam_${f3}_scenario.log 2>&1
    log "f3 $f3 done: $RUNS against $BASE"
done
log "f3 sweep on the family configuration done"
