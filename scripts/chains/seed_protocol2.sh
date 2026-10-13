#!/bin/bash
# After scripts/chains/seed_protocol.sh: X3 in the main configuration (ax-share 0.5, f3 0.25) with three ranker seeds —
# seed 0 with --final (the candidate for the main final submission, external review round 13) — and the seeded table
# against v12 (seeds 0-2). CPU only.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]class3w2[[:space:]]\|[.]seedp[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25"
V12=runs/m3_20261013T055948Z
RUNS=""
for seed in 0 1 2; do
    log "v12 + X3, seed $seed"
    python -u scripts/train_m3.py $COMMON --seed $seed --baseline-m3 $V12 $([ $seed = 0 ] && echo --final) > runs/logs/x3main_s$seed.log 2>&1 || { log "seed $seed failed"; exit 1; }
    RUNS="$RUNS${RUNS:+,}$(grep -m1 "Run directory" runs/logs/x3main_s$seed.log | awk '{print $3}')"
done
A1=$(grep -m1 "Run directory" runs/logs/seedp_v12_s1.log | awk '{print $3}'); A2=$(grep -m1 "Run directory" runs/logs/seedp_v12_s2.log | awk '{print $3}')
python scripts/scenario_table.py $RUNS $V12,$A1,$A2 > runs/logs/x3main_vs_v12_seeds.log 2>&1
log "X3 in the main configuration done: $RUNS"
