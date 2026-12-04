#!/bin/bash
# GNN-LONG pipeline (registration runs/probes/gnnlong/registration.md, sha256 ad820914...). Started by wait_gate.sh once the four G2
# done markers exist. Re-runnable: finished steps are skipped; training resumes from last.pt.
#  1) equivalence gate: production fold-0 best.pt re-scored on the exam rows; |NP RR - stored gfwd| <= .002 or stop;
#  2) C8 (--epochs 8) then score its best.pt and last epoch; delete C8 last.pt (logged);
#  3) L24 (--epochs 24) then score; delete L24 last.pt (logged);
#  4) the registered reading.
# Fallback rule (fixed before any training): if a training attempt dies with CUDA out-of-memory under the .45 cap, every later
# attempt (this arm and the next) runs with GNNLONG_CKPT=1 (activation checkpointing of the encoder layers: same math, same dropout
# masks; checked bit-identical on the CPU) and resumes from the run's last.pt when there is one.
# Registered copy: runs/probes/gnnlong/code/pipeline.sh (sha256 3da922bd...), run from the session scratchpad
# (G = <scratchpad>/gnnlong, code in $G/code). Changes for a clean clone (2026-12-04), commands untouched:
#   CASMI_REPO the checkout (default: the one holding this script); CASMI_PY the interpreter (default $CASMI_REPO/.venv/bin/python)
#   GL_WORK    the working folder (was the scratchpad's gnnlong/; default runs/probes/gnnlong/work): logs, scores, run dirs
#              (CASMI_RUNS_DIR=$GL_WORK/runs, as the original), *.rundir, ckpt_mode
#   train_wrap.py from scripts/probes/gnnlong_train/; the premise's exam scorer and reader (gnn_exam_score.py, gnnlong_read.py)
#              from GL_CODE (default runs/probes/gnnlong/code, where the registered copies are kept; they read the MassFormer
#              premise's exam folder, a scratchpad product; not part of the submission's lineage)
# Only arm l24's training (its best.pt = runs/probes/gnnlong/assets/l24, fold 0 of the five-fold GNN-long models) is in the S_g
# submission's lineage; train_folds.sh with GL_FOLDS=0 runs the same training command alone.
set -u
R=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}
G=${GL_WORK:-$R/runs/probes/gnnlong/work}
CODE=${GL_CODE:-$R/runs/probes/gnnlong/code}
WRAP=$R/scripts/probes/gnnlong_train/train_wrap.py
PY=${CASMI_PY:-$R/.venv/bin/python}
mkdir -p $G/logs
OUTP=$R/runs/probes/gnnlong
exec 9>$G/pipeline.lock
flock -n 9 || { echo "another pipeline holds the lock" >&2; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GNNLONG_MEMFRAC=0.45 GNNLONG_THREADS=4
export CASMI_RUNS_DIR=$G/runs
export PYTHONPATH=$R/src:$R/scripts
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date +%H:%M) AZ] $*" >> $G/logs/pipeline.log; }
fail() { log "PIPELINE_FAIL $*"; echo "PIPELINE_FAIL $*" > $G/PIPELINE_END; exit 1; }
cd $R
log "pipeline start pid $$"

score() {  # $1 run dir, $2 weights, $3 out name
  local d=$G/scores/$3
  if [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then log "score $3 exists"; return 0; fi
  log "scoring $3 ($1 $2)"
  $PY $CODE/gnn_exam_score.py --run $1 --weights $2 --out $d --device cuda --memfrac 0.45 --workers 8 --threads 2 \
      > $G/logs/score_$3.log 2>&1
  local rc=$?
  echo "rc $rc" >> $G/logs/score_$3.log
  [ $rc -eq 0 ] && [ -f $d/scores.parquet ] || fail "scoring $3 rc $rc"
  log "scored $3: $(tail -2 $G/logs/score_$3.log | head -1)"
}

epochs_done() {  # $1 run dir -> number of finished epochs in history.json
  [ -f $1/history.json ] || { echo 0; return; }
  $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json
}

train_arm() {  # $1 tag, $2 epochs
  local tag=$1 ep=$2 rd attempt
  for attempt in 1 2 3 4; do
    rd=$(cat $G/$tag.rundir 2>/dev/null || true)
    if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge "$ep" ]; then log "$tag: $ep epochs done ($rd)"; return 0; fi
    local ck=0; [ -f $G/ckpt_mode ] && ck=1
    local logf=$G/logs/train_${tag}_a$attempt.log
    [ -f $logf ] && logf=$G/logs/train_${tag}_a${attempt}_$(date -u +%H%M%S).log
    if [ -n "$rd" ]; then
      log "$tag attempt $attempt: resume $rd (ckpt $ck) -> $logf"
      GNNLONG_CKPT=$ck $PY $WRAP --resume $rd --seed 1234 > $logf 2>&1
    else
      log "$tag attempt $attempt: fresh (ckpt $ck) -> $logf"
      GNNLONG_CKPT=$ck $PY $WRAP --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z \
        --fold 0 --k 30000 --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 \
        --batch-size 1024 --epochs $ep --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1234 > $logf 2>&1
    fi
    local rc=$?
    echo "rc $rc" >> $logf
    if [ -z "$rd" ]; then
      rd=$(grep -m1 "^Run directory:" $logf | sed 's/^Run directory: //')
      [ -n "$rd" ] && echo "$rd" > $G/$tag.rundir
    fi
    log "$tag attempt $attempt rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0)"
    if grep -q "OutOfMemoryError\|CUDA out of memory" $logf; then
      log "$tag: CUDA out of memory under the cap -> GNNLONG_CKPT=1 from now on (fallback rule)"
      touch $G/ckpt_mode
    elif [ $rc -ne 0 ]; then
      log "$tag: non-OOM failure (see $logf); retrying after 60 s"
      sleep 60
    fi
  done
  rd=$(cat $G/$tag.rundir 2>/dev/null || true)
  [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge "$ep" ] || fail "$tag training did not finish"
}

del_last() {  # $1 run dir
  if [ -f $1/last.pt ]; then
    local sz=$(du -h $1/last.pt | cut -f1)
    rm -f $1/last.pt
    echo "$(date -u +%FT%TZ) GNN-LONG deleted $1/last.pt ($sz): optimizer + last-epoch state of a finished run, already scored (exam scores in $G/scores); best.pt kept" >> $R/deletions.log
    log "deleted $1/last.pt ($sz)"
  fi
}

# 1) equivalence gate
score $R/runs/fwd_20261011T101809Z best.pt prod_best
if [ ! -f $OUTP/gate.json ] || ! grep -q '"pass": true' $OUTP/gate.json; then
  $PY $CODE/gnnlong_read.py --scores $G/scores --gate-only > $G/logs/gate.log 2>&1
  rc=$?
  log "gate: $(grep GATE $G/logs/gate.log)"
  [ $rc -eq 0 ] || fail "scoring-path equivalence gate (rc $rc; see $OUTP/gate.txt)"
fi
# 2) C8
train_arm c8 8
C8=$(cat $G/c8.rundir)
score $C8 best.pt c8_best
if [ ! -f $G/scores/c8_last/scores.parquet ]; then score $C8 last.pt c8_last; fi
del_last $C8
# 3) L24
train_arm l24 24
L24=$(cat $G/l24.rundir)
score $L24 best.pt l24_best
if [ ! -f $G/scores/l24_last/scores.parquet ]; then score $L24 last.pt l24_last; fi
del_last $L24
# 4) reading
$PY $CODE/gnnlong_read.py --scores $G/scores --c8-run $C8 --l24-run $L24 > $G/logs/read.log 2>&1
rc=$?
echo "rc $rc" >> $G/logs/read.log
[ $rc -eq 0 ] || fail "reading rc $rc"
log "PIPELINE_DONE"
echo "PIPELINE_DONE" > $G/PIPELINE_END
