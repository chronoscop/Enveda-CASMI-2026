#!/bin/bash
# fast-rankers profile (2026-11-22): one fold of the tuned-hot tree-M2 group (R-ax0's base20: --config hot --arm base, 20 LightGBM
# threads), run from a code tree <code> (holding scripts/ and src/), under py-spy (native frames, idle samples, 5 Hz) and the
# tree-RSS guard with a 1 s trace (scripts/probes/fast_rankers/guard_trace.py; 45 GB tree, 100 GB container).
#   bash scripts/probes/fast_rankers/fold.sh <label> <code> <seed> <folds> [extra train_c_rankers.py arguments ...]
# Writes runs/probes/fast_rankers/<label>/: hot_base_s<seed>/ (the run directory), pyspy.raw, guard.{log,trace.csv,json}.
set -u
ROOT=/root/Enveda-CASMI-2026
LABEL=$1; CODE=$2; SEED=$3; FOLDS=$4; shift 4
PY=$ROOT/.venv/bin/python
PYSPY=${PYSPY:-py-spy}   # py-spy 0.4.4 (pip install py-spy into any directory; it must be the ranker's parent: ptrace scope 1)
OUT=$ROOT/runs/probes/fast_rankers/$LABEL
HOT=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
BASE=$(cd $ROOT && ls runs/repro_x17c/base_f{0,1,2,3,4}/inputs.parquet | paste -sd,)
GUARD=$(dirname "$(readlink -f "$0")")/guard_trace.py
export PYTHONPATH=$CODE/src:$CODE/scripts
cd $ROOT
mkdir -p $OUT
echo "$(date -u +%H:%M:%S) UTC $LABEL start (code $CODE, seed $SEED, folds $FOLDS, extra: $*)"
$PY -u $GUARD $OUT/guard 45 100 -- $PYSPY record --native --idle --threads --rate 5 --format raw --output $OUT/pyspy.raw -- \
  $PY -u $CODE/scripts/train_c_rankers.py --config hot --arm base --seed $SEED --folds $FOLDS --threads 20 --hot-runs $HOT \
  --m1-run runs/m1_20261011T042236Z --base-dumps $BASE --out-root $OUT "$@" > /dev/null
rc=$?
echo "$(date -u +%H:%M:%S) UTC $LABEL exit $rc"
exit $rc
