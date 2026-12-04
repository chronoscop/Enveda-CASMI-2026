#!/bin/bash
# GNN-long five-fold arm, stage 1 (registration runs/probes/gnnlong/registration_5fold.md section 4; appendix A): the scoring chain.
#  0) build the stop-loss exam (CPU, in the background while step 1 runs);
#  1) under the GPU lock: the equivalence-gate samples (production 8-epoch fold models 1-4, 200 base queries each, seed 20261202);
#  1b) (appendix B) the self-consistency re-scorings: the same production model, sample, script and settings twice more (B, C) per fold;
#  2) the equivalence gate (gate_equiv.py, appendix B rules); FAIL -> stop here (nothing of L24 is scored);
#  3) under the GPU lock: L24 fold models 1-4 on every base query of their fold (fwd_score_fold.py);
#  4) release the lock; assemble the five-fold run (fold 0 = the screening's L24 scores) with the coverage gate.
# The reading (stoploss_read.py: dry run, then once for real) is run by hand after CHAIN_END says DONE.
# Re-runnable: a finished step (config.json present) is skipped.
#   setsid nohup bash scripts/probes/gnnlong5f/chain.sh > runs/probes/gnnlong/stoploss/logs/chain.out 2>&1 < /dev/null &
# Clean-clone parameters (2026-12-04; defaults = the original run): CASMI_REPO (default: the checkout holding this script), CASMI_PY
# (default $CASMI_REPO/.venv/bin/python), CASMI_GPU_LOCK (default /tmp/casmi_gpu.lock), GL_L24_RUNS (five comma-separated run folders,
# folds 0-4, of retrained GNN-long fold models; default the registered ones below; gl5_common.py then pins their digests instead)
set -u
R=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}
PY=${CASMI_PY:-$R/.venv/bin/python}
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
S=$R/scripts/probes/gnnlong5f
RUN=$R/runs/fwdcv_gnnlong24_20261203
SL=$R/runs/probes/gnnlong/stoploss
LOG=$SL/logs/chain.log
PROD=("" runs/fwd_20261011T112414Z runs/fwd_20261011T123012Z runs/fwd_20261011T133530Z runs/fwd_20261011T144037Z)
L24=("" runs/fwd_20261203T030137Z runs/fwd_20261203T030336Z runs/fwd_20261203T081525Z runs/fwd_20261203T081915Z)
[ -n "${GL_L24_RUNS:-}" ] && { IFS=, read -r -a _l24 <<< "$GL_L24_RUNS"; L24=("" "${_l24[@]:1:4}"); }
mkdir -p $RUN/gate $RUN/folds $SL/logs
cd $R || exit 1
say() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" >> $LOG; }
end() { echo "$1" > $SL/CHAIN_END; say "CHAIN_END $1"; exit "${2:-0}"; }
rm -f $SL/CHAIN_END
say "chain start pid $$ (disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free)"
EXPID=""
if [ ! -s $SL/exam/build.json ] || ! grep -q '"outputs"' $SL/exam/build.json; then
  $PY -I $S/build_exam.py > $SL/logs/build_exam.log 2>&1 &
  EXPID=$!
  say "exam build started pid $EXPID"
fi
exec 9> $LOCK
say "waiting for the GPU lock"
flock 9
say "GPU lock held"
for f in 1 2 3 4; do
  d=$RUN/gate/prod_f$f
  if [ ! -s $d/config.json ]; then
    say "gate sample fold $f (${PROD[$f]})"
    $PY -I $S/fwd_score_fold.py --fold $f --run ${PROD[$f]} --out $d --sample-bases 200 --sample-seed 20261202 --memfrac 0.30 \
        --workers 18 --threads 2 > $SL/logs/score_gate_f$f.log 2>&1
    rc=$?; say "gate sample fold $f rc $rc"
    [ $rc -eq 0 ] || end "FAIL gate sample fold $f rc $rc" 1
  fi
done
for f in 1 2 3 4; do
  for t in B C; do
    d=$RUN/gate/self_f${f}_$t
    if [ ! -s $d/config.json ]; then
      say "self-consistency re-score fold $f $t (${PROD[$f]})"
      $PY -I $S/fwd_score_fold.py --fold $f --run ${PROD[$f]} --out $d --sample-bases 200 --sample-seed 20261202 --memfrac 0.30 \
          --workers 18 --threads 2 > $SL/logs/score_self_f${f}_$t.log 2>&1
      rc=$?; say "self-consistency re-score fold $f $t rc $rc"
      [ $rc -eq 0 ] || end "FAIL self-consistency re-score fold $f $t rc $rc" 1
    fi
  done
done
if [ -n "$EXPID" ]; then wait $EXPID; rc=$?; say "exam build rc $rc"; [ $rc -eq 0 ] || end "FAIL exam build rc $rc" 1; fi
$PY -I $S/gate_equiv.py --gate-dir $RUN/gate > $SL/logs/gate_equiv.log 2>&1
rc=$?
say "equivalence gate rc $rc: $(grep 'EQUIVALENCE GATE' $SL/logs/gate_equiv.log)"
[ $rc -eq 0 ] || end "STOP equivalence gate failed (rc $rc; see $SL/gate_equiv.json)" 2
for f in 1 2 3 4; do
  d=$RUN/folds/f$f
  if [ ! -s $d/config.json ]; then
    say "L24 fold $f (${L24[$f]})"
    $PY -I $S/fwd_score_fold.py --fold $f --run ${L24[$f]} --out $d --memfrac 0.30 --workers 18 --threads 2 > $SL/logs/score_l24_f$f.log 2>&1
    rc=$?; say "L24 fold $f rc $rc: $(tail -1 $SL/logs/score_l24_f$f.log)"
    [ $rc -eq 0 ] || end "FAIL L24 fold $f rc $rc" 1
  fi
done
# fold 0 (rebuild only: GL_L24_RUNS set, or GL_SCORE_FOLD0=1): the original took fold 0 from the UPSTREAM-F0 screening's scores
# (fwd_score_f0.py = this scorer for fold 0); here fwd_score_fold.py --fold 0 scores it and assemble.py reads it (GL_FOLD0_SCORES)
if [ -n "${GL_L24_RUNS:-}" ] || [ "${GL_SCORE_FOLD0:-0}" = 1 ]; then
  F0=runs/probes/upstream_f0/gnnlong/models/l24
  [ -n "${GL_L24_RUNS:-}" ] && F0=${GL_L24_RUNS%%,*}
  d=$RUN/folds/f0
  if [ ! -s $d/config.json ]; then
    say "L24 fold 0 ($F0)"
    $PY -I $S/fwd_score_fold.py --fold 0 --run $F0 --out $d --memfrac 0.30 --workers 18 --threads 2 > $SL/logs/score_l24_f0.log 2>&1
    rc=$?; say "L24 fold 0 rc $rc: $(tail -1 $SL/logs/score_l24_f0.log)"
    [ $rc -eq 0 ] || end "FAIL L24 fold 0 rc $rc" 1
  fi
  export GL_FOLD0_SCORES=$d
fi
flock -u 9
exec 9>&-
say "GPU lock released"
$PY -I $S/assemble.py > $SL/logs/assemble.log 2>&1
rc=$?
say "assemble rc $rc: $(grep COVERAGE $SL/logs/assemble.log)"
[ $rc -eq 0 ] || end "STOP coverage gate failed (rc $rc)" 3
end "DONE" 0
