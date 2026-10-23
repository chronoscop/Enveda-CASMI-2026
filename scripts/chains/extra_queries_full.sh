#!/bin/bash
# Extra training queries, full arm: only if the fold-0 premise passed (runs/probes/extra_queries_premise.json "pass"; registered in
# docs/experiments.md 2026-10-23 00:35 UTC) or FORCE=1 (2026-10-23: the registered structure arm failed, but the equal-weight arm's
# controls passed their registered reading -- equal - reweight +0.0033, +0.0014..+0.0054 -- so the arm runs with --extra-weight equal). Fold 0's extras (artifacts/cv_extra/145c6e1f0dbeb7e5, 3,636) through the
# same pipeline, merged onto the folds 1-4 merge (runs/logs/xq_merge.log), then the v25 configuration's rankers, seeds 0-2 one
# after the other (the merged table is ~1.6x the production one), and the scenario table against v25's (runs/logs/xendcg_runs.txt)
# for the standard adoption criteria. Launch by hand after reading the premise.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
L=runs/logs/xq0
run() {   # name, log file, command...
  local name=$1 logf=$2
  shift 2
  log "$name"
  "$@" > "$logf" 2>&1
  local rc=$?
  echo "exit $rc" >> "$logf"
  [ $rc = 0 ] || { log "$name failed (see $logf)"; exit 1; }
}
rundir() { grep -m1 "Run directory" "$1" | awk '{print $NF}'; }
PASS=$(python -c "import json; print(int(bool(json.load(open('runs/probes/extra_queries_premise.json'))['pass'])))" 2>/dev/null || echo 0)
[ "$PASS" = 1 ] || [ -n "$FORCE" ] || { log "premise not passed: nothing to do"; exit 0; }
XQ1=$(rundir runs/logs/xq_merge.log)
[ -f "$XQ1/runs.txt" ] || { log "no folds 1-4 merge"; exit 1; }
CV=artifacts/cv_extra/145c6e1f0dbeb7e5
MLP=0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z
GNN=0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z
FFWD=0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z

run "fold 0 M1" ${L}_m1.log python -u scripts/run_cv.py m1 --cv-dir $CV --assets-from runs/m1_20261011T042236Z
M1=$(rundir ${L}_m1.log)
run "answer density" ${L}_density.log python -u scripts/answer_density.py $M1
run "answer popularity" ${L}_popularity.log python -u scripts/answer_popularity.py $M1
run "M2 scores" ${L}_m2.log python -u scripts/train_m2.py --m1-run $M1 --models-from runs/m2_20261011T051116Z
M2=$(rundir ${L}_m2.log)
# every worker holds the five fold models on the GPU for the k_f picks: 27 workers ran out of its 44 GB (2026-10-23), 10 fit
if [ -n "$PCX_RESUME" ]; then
  run "PubChem lists (resumed)" ${L}_pcx.log python -u scripts/pubchem_cv.py --resume $PCX_RESUME --workers 10 --old-run none
else
  run "PubChem lists" ${L}_pcx.log python -u scripts/pubchem_cv.py --m1-run $M1 --m2-run $M2 --k-m2 100 --k-g 100 --k-f 50 \
    --forward-max 5000 --forward-models $MLP --k-p 50 --index-popularity artifacts/pubchem_index_popularity/8b181373709bfcbe/counts.npy \
    --old-run none --workers 10
fi
PCX=$(rundir ${L}_pcx.log)
run "learned parents" ${L}_pcv.log python -u scripts/parent_cv.py --prank runs/prank_20261015T042015Z --views B --m1-run $M1 --pubchem-run $PCX
PCV=$(rundir ${L}_pcv.log)
run "generation" ${L}_gen.log python -u scripts/generation_cv.py --pubchem-run $PCX --parents $PCV --top-parents 300 \
  --edit-set 3 --stereo-free --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z \
  --count-known --chunk-size 10 --chunk-order mass --top-analogs 20
GEN=$(rundir ${L}_gen.log)
run "fragments" ${L}_frag.log python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN
FRAG=$(rundir ${L}_frag.log)
run "forward MLP" ${L}_fwd1.log python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCX --generated-run $GEN
FWD1=$(rundir ${L}_fwd1.log)
run "forward GNN" ${L}_fwd2.log python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCX --generated-run $GEN --workers 20
FWD2=$(rundir ${L}_fwd2.log)
run "forward FragForward" ${L}_fwd3.log python -u scripts/forward_cv.py --models $FFWD --pubchem-run $PCX --generated-run $GEN --workers 20
FWD3=$(rundir ${L}_fwd3.log)
run "reference evidence" ${L}_ref.log python -u scripts/reference_cv.py --m1-run $M1
REF=$(rundir ${L}_ref.log)
run "class-1 twins" ${L}_c1twin.log python -u scripts/class1_twins.py --m1-run $M1
C1=$(rundir ${L}_c1twin.log)
cat > ${L}_extra_runs.json <<EOF
{"m1": "$M1", "m2": "$M2", "pcx": "$PCX", "parents": "$PCV", "gen": "$GEN", "frag": "$FRAG", "fwd1": "$FWD1", "fwd2": "$FWD2",
 "fwd3": "$FWD3", "ref": "$REF", "c1twin": "$C1"}
EOF
python - "$XQ1" > ${L}_base_runs.json <<'EOF'
import json, sys
print(json.dumps({k: f"{sys.argv[1]}/{k}" for k in ("m1", "m2", "pcx", "gen", "frag", "fwd1", "fwd2", "fwd3", "ref", "c1twin")}))
EOF
run "merge onto the folds 1-4 merge" ${L}_merge.log python -u scripts/merge_extra_queries.py --extra ${L}_extra_runs.json --base ${L}_base_runs.json
XQ=$(rundir ${L}_merge.log)
eval "$(cat $XQ/runs.txt)"   # M1 M2 PCX GEN FRAG FWD1 FWD2 FWD3 REF C1TWIN of the merged runs
ARGS="--m1-run $M1 --m2-run $M2 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 \
--reference $REF --drop-features q_tims --generated $GEN --family $GEN --class1-twins $C1TWIN --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 --pubchem $PCX --pc-k-p 50 \
--forward $FWD1,$FWD2,$FWD3 --fragments $FRAG --f3 0.25 --objective rank_xendcg --save-oof --extra-weight ${EXTRA_WEIGHT:-equal}"
for s in 0 1 2; do
  run "ranker seed $s (all folds' extras, ${EXTRA_WEIGHT:-equal} weights)" ${L}_m3_s$s.log python -u scripts/train_m3.py $ARGS --seed $s
done
for s in 0 1 2; do rundir ${L}_m3_s$s.log; done | paste -sd, > runs/logs/xq_full_runs.txt
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
python scripts/scenario_table.py $(cat runs/logs/xq_full_runs.txt) $(cat runs/logs/xendcg_runs.txt) $SHARES > runs/logs/xq_full_vs_xendcg.log 2>&1
log "extras vs v25's rankers: $(grep -m1 'main cell S1 × dm' runs/logs/xq_full_vs_xendcg.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/xq_full_vs_xendcg.log)"
log "extra queries full arm done"
