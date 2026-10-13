#!/bin/bash
# v12 on full data, after the full generator-v2 CV (screen genfull): score the new generated candidates, train the ranker
# with the A_x twins reported only (ax-share 0) and trained on (ax-share 0.5, --final), 24-cell scenario tables, and the
# fallback agreed in external review round 8: if a cell with class 1 = A_np has a CI lower bound below -0.006, train
# ax-share 0.3 and prepare that one. Then bundle, equivalence check and GPU dry run of the chosen ranker.
# MATCH=1 adds the match-quality features (set only if scripts/chains/match_step.sh passed on the subset).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]genfull[[:space:]]"; do sleep 60; done
while screen -ls | grep -q "[.]matchstep[[:space:]]\|[.]axsweep[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
[ -f "$GEN/candidates.parquet" ] || { log "generation run failed"; exit 1; }
# memory of the ranker runs (50 GB limit): one line per 30 s while a train_m3.py process is alive
(while true; do ps -eo rss,args | awk -v t="$(TZ=America/Phoenix date +%H:%M:%S)" '/scripts\/train_m3.py/ && !/awk/ {printf "%s %.1f GB\n", t, $1/1048576}'; sleep 30; done > runs/logs/v12_rss.log 2>&1) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
log "fragment scores of the generated candidates ($GEN)"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --base runs/fragcv_20261012T025834Z > runs/logs/v12_frag.log 2>&1 || exit 1
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
log "forward scores (MLP)"
python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T230009Z > runs/logs/v12_fwd.log 2>&1 || exit 1
log "forward scores (GNN)"
python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCX --generated-run $GEN --base runs/fwdcv_20261011T231825Z > runs/logs/v12_gfwd.log 2>&1 || exit 1
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
if [ "$MATCH" = "1" ]; then
    REF=$(grep -m1 "Run directory" runs/logs/refcv_match.log | awk '{print $3}'); EXTRA="--match-features"
else
    REF=runs/refcv_20261012T064806Z; EXTRA=""
fi
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
X1F=runs/m3_20261012T183308Z
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference $REF --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --f3 0.25 --class1-twins $AX $EXTRA"
log "M3: generator v2, f3 0.25, twins reported only"
python -u scripts/train_m3.py $COMMON --baseline-m3 $X1F > runs/logs/v12_ax0.log 2>&1 || exit 1
V0=$(grep -m1 "Run directory" runs/logs/v12_ax0.log | awk '{print $3}')
python scripts/scenario_table.py $V0 $X1F > runs/logs/v12_ax0_vs_x1f.log 2>&1
log "M3: + twins trained on, ax-share 0.5, final"
python -u scripts/train_m3.py $COMMON --ax-share 0.5 --baseline-m3 $V0 --final > runs/logs/v12_ax05.log 2>&1 || exit 1
V5=$(grep -m1 "Run directory" runs/logs/v12_ax05.log | awk '{print $3}')
python scripts/scenario_table.py $V5 $V0 > runs/logs/v12_ax05_vs_ax0.log 2>&1
python scripts/scenario_table.py $V5 $X1F > runs/logs/v12_ax05_vs_x1f.log 2>&1
M3=$V5
LOW=$(grep -m1 "all 12 cells: lowest CI bound" runs/logs/v12_ax05_vs_ax0.log | sed 's/.*lowest CI bound \([-+0-9.]*\).*/\1/')
log "ax-share 0.5 against 0: lowest CI bound of the cells with class 1 = A_np: $LOW"
if [ -n "$LOW" ] && python -c "import sys; sys.exit(0 if float('$LOW') < -0.006 else 1)"; then
    log "below -0.006: ax-share 0.3, final"
    python -u scripts/train_m3.py $COMMON --ax-share 0.3 --baseline-m3 $V0 --final > runs/logs/v12_ax03.log 2>&1 || exit 1
    M3=$(grep -m1 "Run directory" runs/logs/v12_ax03.log | awk '{print $3}')
    python scripts/scenario_table.py $M3 $V0 > runs/logs/v12_ax03_vs_ax0.log 2>&1
    python scripts/scenario_table.py $M3 $X1F > runs/logs/v12_ax03_vs_x1f.log 2>&1
fi
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
echo "$M3" > runs/logs/v12_m3.txt
log "bundle from $M3"
python scripts/export_bundle.py outputs/bundles/casmi-v3-ax --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run "$M3" --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --slug casmi-v3-m0 2>&1 | tail -2
log "equivalence check"
python scripts/check_m3_equivalence.py "$M3" --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/v12_equivalence.log | tail -4
grep -q "^OK" runs/logs/v12_equivalence.log || { log "equivalence check failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-ax --threads 4 --out outputs/dryrun_ax_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-400
log "v12 prep done"
