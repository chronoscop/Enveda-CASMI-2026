#!/bin/bash
# Multiplicity feature (train_m3.py --gen-parents) on the learned-parent generator, subset: the configuration of
# scripts/chains/prank_gen.sh plus gen_parents (distinct parents that yield a generated product; 68% of generated B
# answers have more than one against 2.9% of all products), three seeds, against the prank_gen seeds (one variable) and
# against the old-generator seeds of ffwd_subset.sh (the generator v3 + feature package). Starts when the k_p chain ends.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]kpfull[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=$(grep -m1 "Run directory" runs/logs/prank_gen_cv.log | awk '{print $3}')
FR=$(grep -m1 "Run directory" runs/logs/prank_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/prank_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/prank_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/prank_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25 --generated $GEN --fragments $FR --forward $F1,$F2,$F3"
NEWS=""; PRANK=""; OLD=""
for seed in 0 1 2; do
    log "subset M3 with the learned parents + gen_parents, seed $seed"
    python -u scripts/train_m3.py $COMMON --gen-parents --seed $seed > runs/logs/gpar_m3_s$seed.log 2>&1 || { log "M3 failed"; exit 1; }
    NEWS="$NEWS${NEWS:+,}$(grep -m1 "Run directory" runs/logs/gpar_m3_s$seed.log | awk '{print $3}')"
    PRANK="$PRANK${PRANK:+,}$(grep -m1 "Run directory" runs/logs/prank_m3_s$seed.log | awk '{print $3}')"
    OLD="$OLD${OLD:+,}$(grep -m1 "Run directory" runs/logs/ffwd_subset_new_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $NEWS $PRANK > runs/logs/gpar_scenario.log 2>&1
python scripts/scenario_table.py $NEWS $OLD > runs/logs/gpar_vs_old_scenario.log 2>&1
log "gen_parents on the subset done: $NEWS against $PRANK (and the old generator $OLD)"
