#!/bin/bash
# C_STRICT chain for one mask (runs/probes/c_strict/decisions_pre_results.md): masked regeneration -> evidence of the new rows ->
# model C's features -> ranker inputs (production fold rankers' features, --strict) -> the high branch's inputs for the instances
# with s*' >= 0.8. Resumable: every stage writes a .done marker; generation resumes its chunks.
#   bash chain.sh <name> <arm>      name: eq0 | batch | time (masks in runs/probes/c_strict/masks); arm: none (eq0) | mask
# Code from the c-strict worktree, data and runs in the main repository.
set -u
NAME=$1
ARM=$2
REPO=/root/Enveda-CASMI-2026
WT=/root/wt-cstrict
cd $REPO || exit 1
source .venv/bin/activate
export PYTHONPATH=$WT/src CASMI_RUNS_DIR=$REPO/runs/probes/c_strict/runs CASMI_ARTIFACTS_DIR=$REPO/artifacts CASMI_DATA_DIR=$REPO/data/raw
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
GW=${GEN_WORKERS:-40}
CW=${CPU_WORKERS:-40}
log() { echo "[$(TZ=America/Phoenix date +%m-%d\ %H:%M:%S)] $NAME: $*"; }
MASKS=runs/probes/c_strict/masks
W=runs/probes/c_strict/work/$NAME
mkdir -p $W runs/logs
M1=runs/m1_20261011T042236Z
M2=runs/m2_20261011T051116Z
PCX=runs/pcx_20261011T154602Z
PCK=runs/pcx_20261014T172314Z
PRANK=runs/prank_20261015T042015Z
PRUNED=runs/gen_20261020T034716Z
GEN3=runs/gen_20261020T084817Z
GEN15=runs/gen_20261015T043315Z
F3_1=runs/fwdcv_20261020T132042Z; F3_2=runs/fwdcv_20261020T132042Z_2; F3_3=runs/fwdcv_20261020T132042Z_3; FR3=runs/fragcv_20261020T132041Z
F15_1=runs/fwdcv_20261015T082829Z; F15_2=runs/fwdcv_20261015T083846Z; F15_3=runs/fwdcv_20261015T091326Z; FR15=runs/fragcv_20261015T080213Z
WIDE=runs/widefp_20261118T025503Z
CRUNS=(runs/m2armC_20261105T185431Z runs/m2armCf1_20261105T230815Z runs/m2armCf2_20261106T012329Z runs/m2armCf3_20261106T024755Z runs/m2armCf4_20261106T041253Z)
POP=artifacts/pubchem_popularity/c1d1429c293bbf9a
SPLIT=artifacts/pubchem_popularity_split/9e71507dfb34b1e4
REFCV=runs/refcv_20261012T064806Z
C1TWIN=runs/c1twin_20261012T224858Z
MASKFILE=$MASKS/masks_$NAME.parquet
done_() { [ -f "$W/$1.done" ]; }
gpu_wait() {   # the NP-heavy GNN probe holds the GPU until it writes DONE or FAILED (or its memory is released)
  until [ -f runs/probes/np_heavy_fwd/DONE ] || [ -f runs/probes/np_heavy_fwd/FAILED ] || \
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 4000 ]; do sleep 60; done
}
mark() { touch "$W/$1.done"; }
rundir() { grep -m1 "Run directory" "$1" | awk '{print $3}'; }
models_of() { python -c "import json,sys; c=json.load(open('$1/config.json')); print(','.join(f'{k}={v}' for k,v in sorted(c['models'].items())))"; }

gen() {   # $1 tag (low|hi), $2 density name, $3.. extra generation args
  local tag=$1 dens=$2; shift 2
  if done_ gen_$tag; then return 0; fi
  local resume=""
  [ -s $W/gen_$tag.txt ] && [ -d "$(cat $W/gen_$tag.txt)" ] && resume="--resume $(cat $W/gen_$tag.txt)"
  log "generation $tag ($dens, arm $ARM) $resume"
  nice -n 5 python -u $WT/scripts/generation_cv.py --pubchem-run $PCX --parents $PRANK --count-known --batch-dir $MASKS --density $dens \
    --arm $ARM --workers $GW "$@" $resume > runs/logs/cstrict_${NAME}_gen_$tag.log 2>&1 &
  local pid=$!
  until grep -q "Run directory" runs/logs/cstrict_${NAME}_gen_$tag.log 2>/dev/null || ! kill -0 $pid 2>/dev/null; do sleep 2; done
  rundir runs/logs/cstrict_${NAME}_gen_$tag.log > $W/gen_$tag.txt
  wait $pid || { log "generation $tag failed"; return 1; }
  local ref=$GEN3; [ $tag = hi ] && ref=$GEN15
  python -u $WT/scripts/probes/c_strict/merge_scores.py align --gen "$(cat $W/gen_$tag.txt)" --ref-gen $ref \
    >> runs/logs/cstrict_${NAME}_gen_$tag.log 2>&1 || { log "align $tag failed"; return 1; }
  mark gen_$tag
}

evidence() {   # $1 tag, $2 ref gen, $3 F1, $4 F2, $5 F3, $6 FR
  local tag=$1 ref=$2 f1=$3 f2=$4 f3=$5 fr=$6
  if done_ evidence_$tag; then return 0; fi
  local g; g=$(cat $W/gen_$tag.txt)
  python -u $WT/scripts/probes/c_strict/merge_scores.py residual --gen $g --ref-gen $ref --out $W/res_$tag > runs/logs/cstrict_${NAME}_res_$tag.log 2>&1 || return 1
  local nres; nres=$(python -c "import json; print(json.load(open('$W/res_$tag/residual.json'))['residual_rows'])")
  log "evidence $tag: $nres residual rows"
  local i=0
  for spec in "fwd1:$f1" "fwd2:$f2" "fwd3:$f3"; do
    local k=${spec%%:*} base=${spec#*:}
    if [ "$nres" -gt 0 ] && ! done_ ${k}_$tag; then
      gpu_wait
      OMP_NUM_THREADS=4 python -u $WT/scripts/forward_cv.py --models "$(models_of $base)" --pubchem-run $PCK --generated-run $W/res_$tag \
        --generated-queries --base $base --workers 24 > runs/logs/cstrict_${NAME}_${k}_$tag.log 2>&1 || { log "$k $tag failed"; return 1; }
      rundir runs/logs/cstrict_${NAME}_${k}_$tag.log > $W/${k}_${tag}_res.txt
      mark ${k}_$tag
    fi
    local rs=""; [ "$nres" -gt 0 ] && rs="--residual-scores $(cat $W/${k}_${tag}_res.txt)"
    python -u $WT/scripts/probes/c_strict/merge_scores.py merge --gen $g --ref-gen $ref --ref-scores $base $rs --out $W/${k}_$tag \
      >> runs/logs/cstrict_${NAME}_res_$tag.log 2>&1 || { log "merge $k $tag failed"; return 1; }
  done
  if [ "$nres" -gt 0 ] && ! done_ frag_$tag; then
    python -u $WT/scripts/fragment_cv.py --pubchem-run $PCK --generated-run $W/res_$tag --base $fr --workers $CW \
      > runs/logs/cstrict_${NAME}_frag_$tag.log 2>&1 || { log "fragments $tag failed"; return 1; }
    rundir runs/logs/cstrict_${NAME}_frag_$tag.log > $W/frag_${tag}_res.txt
    mark frag_$tag
  fi
  local rs=""; [ "$nres" -gt 0 ] && rs="--residual-scores $(cat $W/frag_${tag}_res.txt)"
  python -u $WT/scripts/probes/c_strict/merge_scores.py merge --gen $g --ref-gen $ref --ref-scores $fr $rs --out $W/frag_$tag \
    >> runs/logs/cstrict_${NAME}_res_$tag.log 2>&1 || { log "merge frag $tag failed"; return 1; }
  mark evidence_$tag
}

LOWDUMP="--m1-run $M1 --a-np-share 0.5 --popularity $POP --e-share 0.3 --reference $REFCV --drop-features q_tims --class1-twins $C1TWIN \
--ax-share 0.5 --x3 --structure-prior smiles --popularity-split $SPLIT --pc-k-p 50 --f3 0.25 --seed 0 --objective rank_xendcg \
--batch-masks $MASKFILE --strict --dump-ids"

filter_cgen() {   # $1 dump -> $2 the C_gen twin rows only
  python - "$1" "$2" <<'EOF'
import sys
import pyarrow.compute as pc
import pyarrow.parquet as pq
t = pq.read_table(sys.argv[1])
q = t["qidx"]
t = t.filter(pc.and_(pc.greater_equal(q, 20_000_000), pc.less(q, 30_000_000)))
pq.write_table(t, sys.argv[2])
print(f"{sys.argv[2]}: {t.num_rows:,} C_gen rows", flush=True)
EOF
}

fold_inputs() {   # $1 fold
  local k=$1 g; g=$(cat $W/gen_low.txt)
  if done_ inputs_f$k; then return 0; fi
  log "fold $k: wide fingerprints, C features, ranker inputs"
  done_ wide_f$k || { python -u $WT/scripts/probes/c_strict/merge_scores.py wide --gen $g --ref-gen $GEN3 --ref-wide $WIDE --fold $k \
      --workers $CW --out $W/wide_f$k > runs/logs/cstrict_${NAME}_wide_f$k.log 2>&1 && mark wide_f$k; } || { log "wide f$k failed"; return 1; }
  gpu_wait
  done_ cfeat_f$k || { python -u $WT/scripts/c_features.py --run ${CRUNS[$k]} --fold $k --m1-run $M1 --wide $W/wide_f$k --pubchem-run $PCK \
      --generated-run $g --logits runs/repro_x17c/C_f$k/logits_fold$k.npy --out $W/C_f$k > runs/logs/cstrict_${NAME}_cfeat_f$k.log 2>&1 \
      && python -u $WT/scripts/probes/c_strict/merge_scores.py cfix --gen $g --ref-gen $GEN3 --ref-scores runs/repro_x17c/C_f$k/gen \
      --out $W/C_f$k/gen >> runs/logs/cstrict_${NAME}_cfeat_f$k.log 2>&1 \
      && python -u $WT/scripts/c_features.py --keep-stored --m2-run $M2 --fold $k --m1-run $M1 --pubchem-run $PCK --generated-run $g \
      --out $W/base_f$k >> runs/logs/cstrict_${NAME}_cfeat_f$k.log 2>&1 && mark cfeat_f$k; } || { log "C features f$k failed"; return 1; }
  local FW="--forward $W/fwd1_low,$W/fwd2_low,$W/fwd3_low --fragments $W/frag_low"
  for arm in base C; do
    local m2run=$M2; [ $arm = C ] && m2run=$W/C_f$k
    done_ dump_${arm}_f$k || { CASMI_CPUS=16 OMP_NUM_THREADS=16 python -u $WT/scripts/train_m3.py $LOWDUMP $FW --m2-run $m2run \
        --pubchem $W/${arm}_f$k/pcx --generated $W/${arm}_f$k/gen --family $W/${arm}_f$k/gen \
        --dump-ranker-inputs $W/${arm}_f$k/inputs.parquet > runs/logs/cstrict_${NAME}_dump_${arm}_f$k.log 2>&1 \
        && filter_cgen $W/${arm}_f$k/inputs.parquet $W/cgen_${arm}_f$k.parquet >> runs/logs/cstrict_${NAME}_dump_${arm}_f$k.log 2>&1 \
        && mark dump_${arm}_f$k; } || { log "dump $arm f$k failed"; return 1; }
  done
  rm -f $W/base_f$k/inputs.parquet $W/C_f$k/inputs.parquet $W/wide_f$k/gen_raw.npy
  find $W -maxdepth 3 -name "m3_features_*.parquet" -path "*_f$k/*" -delete
  mark inputs_f$k
}

high() {
  if done_ high; then return 0; fi
  python -u $WT/scripts/probes/c_strict/score.py gate --name $NAME > runs/logs/cstrict_${NAME}_gate.log 2>&1 || { log "gate failed"; return 1; }
  local n; n=$(python -c "import pandas as pd; print(len(pd.read_parquet('$MASKS/affected_hi_$NAME.parquet')))")
  log "high branch: $n instances with s*' >= 0.8 among the regenerated ones"
  if [ "$n" -gt 0 ]; then
    gen hi hi_$NAME --top-parents 100 --chunk-size 50 || return 1
    evidence hi $GEN15 $F15_1 $F15_2 $F15_3 $FR15 || return 1
    local g; g=$(cat $W/gen_hi.txt)
    mkdir -p $W/pck_link   # the PubChem run's files as links: train_m3's feature cache lands here, not in the production run
    for f in $PCK/*; do case $(basename $f) in m3_features_*) ;; *) [ -e $W/pck_link/$(basename $f) ] || ln -s $(readlink -f $f) $W/pck_link/;; esac; done
    done_ dump_hi || { CASMI_CPUS=16 OMP_NUM_THREADS=16 python -u $WT/scripts/train_m3.py --m1-run $M1 --m2-run $M2 --pubchem $W/pck_link --pc-k-p 50 \
        --a-np-share 0.5 --popularity $POP --popularity-weights --e-share 0.3 --reference $REFCV --drop-features q_tims --generated $g \
        --family $g --forward $W/fwd1_hi,$W/fwd2_hi,$W/fwd3_hi --fragments $W/frag_hi --class1-twins $C1TWIN --ax-share 0.5 --f3 0.25 --x3 \
        --structure-prior ${NP_TABLE:-artifacts/structure_prior/np_scores.parquet} --popularity-split $SPLIT --seed 0 \
        --batch-masks $MASKS/masks_hi_$NAME.parquet --strict --dump-ids --dump-ranker-inputs $W/hi_inputs.parquet \
        > runs/logs/cstrict_${NAME}_dump_hi.log 2>&1 && filter_cgen $W/hi_inputs.parquet $W/cgen_hi.parquet >> runs/logs/cstrict_${NAME}_dump_hi.log 2>&1 \
        && rm -f $W/hi_inputs.parquet $W/pck_link/m3_features_*.parquet && mark dump_hi; } || { log "high dump failed"; return 1; }
  fi
  mark high
}

log "start (arm $ARM)"
gen low $NAME --top-parents 300 --edit-set 3 --stereo-free --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run $PRUNED \
  --chunk-size 10 || exit 1
evidence low $GEN3 $F3_1 $F3_2 $F3_3 $FR3 || exit 1
for k in 0 1 2 3 4; do
  n=$(python -c "import pandas as pd; q=pd.read_parquet('$(cat $W/gen_low.txt)/queries.parquet'); print(int((q.fold.astype(int)==$k).sum()))")
  [ "$n" -gt 0 ] || { mark inputs_f$k; continue; }
  fold_inputs $k || exit 1
done
high || exit 1
gpu_wait
python -u $WT/scripts/probes/c_strict/score.py score --name $NAME > runs/logs/cstrict_${NAME}_score.log 2>&1 || { log "score failed"; exit 1; }
mark chain
log "done"
