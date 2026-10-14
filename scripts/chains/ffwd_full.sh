#!/bin/bash
# FragForward on the full data (after the subset evaluation passed): scores of every CV candidate with the five fold models,
# then the v12 ranker configuration with the ffwd_* family, three seeds (seed 0 with --final), against v12's three seeds.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]ffwdsub[[:space:]]\|[.]genv3s[[:space:]]"; do sleep 30; done
M="0=runs/ffwd_20261013T194211Z"
for f in 1 2 3 4; do M="$M,$f=$(grep -m1 "Run directory" runs/logs/ffwd_f$f.log | awk '{print $3}')"; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
log "scores of every CV candidate"
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $M --pubchem-run $PCX --generated-run $GEN --workers ${WORKERS:-22} \
    > runs/logs/ffwd_full_cv.log 2>&1 || { log "scoring failed"; exit 1; }
F3=$(grep -m1 "Run directory" runs/logs/ffwd_full_cv.log | awk '{print $3}')
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
V12=runs/m3_20261013T055948Z
A1=$(grep -m1 "Run directory" runs/logs/seedp_v12_s1.log | awk '{print $3}'); A2=$(grep -m1 "Run directory" runs/logs/seedp_v12_s2.log | awk '{print $3}')
RUNS=""
for seed in 0 1 2; do
    log "v12 + ffwd_*, seed $seed"
    python -u scripts/train_m3.py $COMMON --seed $seed --baseline-m3 $V12 $([ $seed = 0 ] && echo --final) > runs/logs/ffwd_full_m3_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
    RUNS="$RUNS${RUNS:+,}$(grep -m1 "Run directory" runs/logs/ffwd_full_m3_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $RUNS $V12,$A1,$A2 > runs/logs/ffwd_full_scenario.log 2>&1
log "FragForward on the full data done: $RUNS"
