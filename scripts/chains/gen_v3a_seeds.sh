#!/bin/bash
# Second edit set on the subset, completed to three ranker seeds per side (the single-seed table of scripts/chains/gen_v3a.sh
# gave main cells of +0.004 / +0.006, inside the seed noise). Base side = the three edit-set-1 runs of
# scripts/chains/ffwd_subset.sh (same configuration, seeds 0-2); new side = runs/m3_20261014T022224Z (seed 0) + seeds 1, 2.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]ffwdsub[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261013T191300Z
FR=runs/fragcv_20261013T205727Z; F1=runs/fwdcv_20261013T211628Z; F2=runs/fwdcv_20261013T212015Z
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25"
NEWS=runs/m3_20261014T022224Z; BASES=""
for seed in 0 1 2; do
    B=$(grep -m1 "Run directory" runs/logs/ffwd_subset_base_s$seed.log | awk '{print $3}')
    [ -f "$B/results.parquet" ] || { log "no base run for seed $seed"; exit 1; }
    BASES="$BASES${BASES:+,}$B"
done
for seed in 1 2; do
    log "subset M3, edit set 2, seed $seed"
    python -u scripts/train_m3.py $COMMON --generated $GEN --forward $F1,$F2 --fragments $FR --seed $seed > runs/logs/gen_v3a_m3_new_s$seed.log 2>&1 || { log "failed"; exit 1; }
    NEWS="$NEWS,$(grep -m1 "Run directory" runs/logs/gen_v3a_m3_new_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $NEWS $BASES > runs/logs/gen_v3a_scenario_seeds.log 2>&1
log "edit set 2, three seeds per side: $NEWS against $BASES"
