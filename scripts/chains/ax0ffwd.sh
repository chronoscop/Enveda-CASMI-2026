#!/bin/bash
# The second final submission's configuration (external review round 14): ax-share 0 + X3 + ffwd_*, three seeds (each
# with --final), against v14's three seeds.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/ffwd_full_cv.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --f3 0.25"
RUNS=""
for seed in 0 1 2; do
    log "ax-share 0 + X3 + ffwd_*, seed $seed"
    python -u scripts/train_m3.py $BASE --seed $seed --final > runs/logs/ax0ffwd_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
    RUNS="$RUNS${RUNS:+,}$(grep -m1 "Run directory" runs/logs/ax0ffwd_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $RUNS runs/m3_20261014T074131Z,runs/m3_20261014T082425Z,runs/m3_20261014T091727Z > runs/logs/ax0ffwd_vs_v14.log 2>&1
log "ax-share 0 + X3 + ffwd_* done: $RUNS"
