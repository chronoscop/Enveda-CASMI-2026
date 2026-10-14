#!/bin/bash
# v14 = main configuration (ax-share 0.5, f3 0.25, X3) + FragForward (external review round 14), after the full-data
# FragForward table passed. CPU: the ranker with X3 + ffwd_*,
# three seeds (each with --final), paired with the three X3 seeds. Then bundle -> equivalence check -> GPU dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]ffwdfull[[:space:]]"; do sleep 30; done
# the final FragForward model (all structures) was started on its own (screen ffwdfinal, runs/logs/ffwd_final.log) while the
# GPU was idle (review round 14 addendum); scripts/chains/v14_prep.sh waits for it
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/ffwd_full_cv.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
X3=runs/m3_20261014T001040Z,runs/m3_20261014T005638Z,runs/m3_20261014T013310Z
RUNS=""
for seed in 0 1 2; do
    log "X3 + ffwd_*, seed $seed"
    # every seed with --final: the final submissions may average the three rankers' scores (review round 14)
    python -u scripts/train_m3.py $COMMON --seed $seed --baseline-m3 runs/m3_20261014T001040Z --final > runs/logs/v14_m3_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
    R=$(grep -m1 "Run directory" runs/logs/v14_m3_s$seed.log | awk '{print $3}')
    RUNS="$RUNS${RUNS:+,}$R"
    if [ $seed = 0 ]; then echo "$R" > runs/logs/v14_m3.txt; fi
done
python scripts/scenario_table.py $RUNS $X3 > runs/logs/v14_vs_x3_seeds.log 2>&1
log "X3 + ffwd_* three seeds done: $RUNS"
