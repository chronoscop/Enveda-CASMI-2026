#!/bin/bash
# What each forward model is worth in the ranker today (external review round 10, question 4): the v12 configuration
# without the graph model's features, and without the MLP model's, each paired with the v12 ranker. CPU only; runs after
# scripts/chains/v12_full.sh (the feature cache exists by then).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]v12full[[:space:]]"; do sleep 60; done
M3=$(cat runs/logs/v12_m3.txt 2>/dev/null)
[ -f "$M3/results.parquet" ] || { log "no v12 ranker to pair with"; exit 1; }
SHARE=$(python -c "import json; print(json.load(open('$M3/config.json'))['ax_share'])")
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
for prefix in gfwd fwd; do
    DROP="q_tims,${prefix}_ll,${prefix}_cos,${prefix}_gap,${prefix}_rank,${prefix}_gap_src,${prefix}_rank_src"
    log "v12 configuration without the ${prefix}_* features (ax-share $SHARE)"
    python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
        --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
        --drop-features $DROP --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25 --class1-twins $AX --ax-share $SHARE \
        --baseline-m3 $M3 > runs/logs/ablate_$prefix.log 2>&1 || { log "$prefix ablation failed"; exit 1; }
    RUN=$(grep -m1 "Run directory" runs/logs/ablate_$prefix.log | awk '{print $3}')
    python scripts/scenario_table.py $M3 $RUN > runs/logs/ablate_${prefix}_scenario.log 2>&1
done
log "forward-model ablations done"
