#!/bin/bash
# The second final submission (review section 23): ax-share 0.5 + FragForward without X3, three rankers averaged. Seed 0 of
# scripts/chains/ffwd_full.sh has its final model (runs/m3_20261014T053316Z); seeds 1 and 2 are retrained with --final.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
F3=$(grep -m1 "Run directory" runs/logs/ffwd_full_cv.log | awk '{print $3}')
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
for seed in 1 2; do
    log "no X3 + ffwd_*, seed $seed with --final"
    python -u scripts/train_m3.py $COMMON --seed $seed --final > runs/logs/noX3_final_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
done
log "second-submission rankers done: runs/m3_20261014T053316Z $(grep -m1 'Run directory' runs/logs/noX3_final_s1.log | awk '{print $3}') $(grep -m1 'Run directory' runs/logs/noX3_final_s2.log | awk '{print $3}')"
