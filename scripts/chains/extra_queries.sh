#!/bin/bash
# Extra training queries (docs/extra_queries.md; premise registered in docs/experiments.md 2026-10-23): the bundles of $CV through
# the production CV pipeline (assets, fold models and arguments of the v25 inputs), merged into the production runs
# (scripts/merge_extra_queries.py, which also checks the replicas against the production rows), the ranker inputs of the v25
# configuration dumped from the merged runs, and the fold-0 premise (scripts/probes/extra_queries_premise.py).
#   CV=artifacts/cv_extra/<key> bash scripts/chains/extra_queries.sh            # full
#   CV=artifacts/cv_extra/<smoke key> SMOKE=1 bash scripts/chains/extra_queries.sh   # stops after a sampled train_m3 check
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
L=runs/logs/xq${SMOKE:+_smoke}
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
: "${CV:?set CV=artifacts/cv_extra/<key>}"
MLP=0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z
GNN=0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z
FFWD=0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z

# resume after a failure: M1=<run> M2=<run> [PCX_RESUME=<partial pcx run>] skip the stages already done
if [ -z "$M1" ]; then
  run "M1 (analog search)" ${L}_m1.log python -u scripts/run_cv.py m1 --cv-dir $CV --assets-from runs/m1_20261011T042236Z
  M1=$(rundir ${L}_m1.log)
fi
python - "$M1" <<'EOF' || { log "analog parameters differ from the production run"; exit 1; }
import json, sys
a = json.load(open(sys.argv[1] + "/stage1.json"))["analog_params"]
b = json.load(open("runs/m1_20261011T042236Z/stage1.json"))["analog_params"]
assert a == b, (a, b)
EOF
[ -f $M1/answer_density.parquet ] || run "answer density" ${L}_density.log python -u scripts/answer_density.py $M1
[ -f $M1/answer_popularity.parquet ] || run "answer popularity" ${L}_popularity.log python -u scripts/answer_popularity.py $M1
if [ -z "$M2" ]; then
  run "M2 scores (production fold models)" ${L}_m2.log python -u scripts/train_m2.py --m1-run $M1 --models-from runs/m2_20261011T051116Z
  M2=$(rundir ${L}_m2.log)
fi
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
run "generation (two-stage, set 3)" ${L}_gen.log python -u scripts/generation_cv.py --pubchem-run $PCX --parents $PCV --top-parents 300 \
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
run "merge (replica checks in the log)" ${L}_merge.log python -u scripts/merge_extra_queries.py --extra ${L}_extra_runs.json
XQ=$(rundir ${L}_merge.log)
eval "$(cat $XQ/runs.txt)"   # M1 M2 PCX GEN FRAG FWD1 FWD2 FWD3 REF C1TWIN of the merged runs
ARGS="--m1-run $M1 --m2-run $M2 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 \
--reference $REF --drop-features q_tims --generated $GEN --family $GEN --class1-twins $C1TWIN --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 --pubchem $PCX --pc-k-p 50 \
--forward $FWD1,$FWD2,$FWD3 --fragments $FRAG --f3 0.25 --objective rank_xendcg"
if [ -n "$SMOKE" ]; then
  run "train_m3 on a sample of the merged runs" ${L}_m3.log python -u scripts/train_m3.py $ARGS --sample-queries 3000 \
    --dump-ranker-inputs runs/probes/xq_smoke_inputs.parquet
  log "smoke done: $XQ"
  exit 0
fi
run "ranker inputs of the merged runs (v25 configuration)" ${L}_dump.log python -u scripts/train_m3.py $ARGS \
  --dump-ranker-inputs runs/probes/xq_inputs.parquet
run "fold-0 premise" ${L}_premise.log python -u scripts/probes/extra_queries_premise.py --inputs runs/probes/xq_inputs.parquet
log "premise: $(grep -m1 'Registered line' ${L}_premise.log | cut -c1-260)"
log "extra queries done"
