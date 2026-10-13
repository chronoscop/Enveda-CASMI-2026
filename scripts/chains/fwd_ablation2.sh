#!/bin/bash
# More CPU-only pairings against the v12 ranker (external review round 10, question 4): the v12 configuration without both
# forward-model families, without the substructure explainability features (msf_*), and without the popularity features
# (pop_*; the candidate for the second final submission). Runs after scripts/chains/fwd_ablation.sh.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]v12full[[:space:]]\|[.]fwdablate[[:space:]]"; do sleep 60; done
M3=$(cat runs/logs/v12_m3.txt 2>/dev/null)
[ -f "$M3/results.parquet" ] || { log "no v12 ranker to pair with"; exit 1; }
SHARE=$(python -c "import json; print(json.load(open('$M3/config.json'))['ax_share'])")
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
FWD="fwd_ll,fwd_cos,fwd_gap,fwd_rank,fwd_gap_src,fwd_rank_src"
for name in both msf pop; do
    case $name in
        both) DROP="q_tims,$FWD,${FWD//fwd_/gfwd_}";;
        msf) DROP="q_tims,msf_expl,msf_npk,msf_gap,msf_rank,msf_rank_src";;
        pop) DROP="q_tims,pop_sid,pop_syn,pop_pmid,pop_gap,pop_rank,pop_rank_src";;
    esac
    log "v12 configuration without: $name (ax-share $SHARE)"
    python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
        --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
        --drop-features $DROP --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25 --class1-twins $AX --ax-share $SHARE \
        --baseline-m3 $M3 > runs/logs/ablate_$name.log 2>&1 || { log "$name ablation failed"; exit 1; }
    RUN=$(grep -m1 "Run directory" runs/logs/ablate_$name.log | awk '{print $3}')
    python scripts/scenario_table.py $M3 $RUN > runs/logs/ablate_${name}_scenario.log 2>&1
done
log "second set of ablations done"
