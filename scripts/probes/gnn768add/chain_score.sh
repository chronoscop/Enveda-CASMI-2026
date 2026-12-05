#!/bin/bash
# GNN768-ADD step 1 scoring chain (registration runs/probes/gnn768/5fold/registration.md; frozen prefix = its first 4,067 bytes,
# sha256 e4eb0b712e6ea2e7...; this chain's sha256 is in its appendix A).
#  0) waits (polling every 300 s) until the training driver's log (runs/probes/gnn768/5fold/logs/driver.log, written by
#     train_folds.sh) has TRAIN_DONE; gives up with CHAIN_FAIL at the step-1 reading deadline (12-06 12:00 AZ = 19:00Z);
#  1) checks the four fold runs (f{1..4}.rundir): best.pt present, history 24 epochs, config 768 x 10, 24 epochs, seed 1234, fold k;
#  2) holds /tmp/casmi_gpu.lock and scores each fold's best.pt (the script's rule: dev NLL minimum) by the pinned stop-loss path
#     scripts/probes/gnnlong5f/fwd_score_fold.py (86e49514..., unchanged) with the fold-0 chain's settings (memfrac .30, 14 featurizing
#     processes + 2 torch threads) -> runs/probes/gnn768/5fold/scores/l768_f<k>;
#  3) per fold: check_fold.py (rows, keys, NaN / -inf / non-finite positions vs the L24 archive's same fold; structural only) ->
#     scores/l768_f<k>/check.json and this log; then the fold run's last.pt, if still there, is deleted and logged in deletions.log;
#  4) end: SCORE_DONE (four folds scored and checked) or CHAIN_FAIL <reason>, in the log and in runs/probes/gnn768/5fold/SCORE_END.
# Re-runnable: a fold whose scores.parquet, config.json and a passed check.json exist is skipped; a failed scoring is retried once.
#   setsid nohup bash /root/wt-gnn768add/scripts/probes/gnn768add/chain_score.sh > runs/probes/gnn768/5fold/logs/chain_score.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$R/.venv/bin/python
SC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
CHK=$HERE/check_fold.py
G=$R/runs/probes/gnn768/5fold
DRV=$G/logs/driver.log
L=$G/logs/chain_score.log
END=$G/SCORE_END
DEADLINE=$(date -u -d '2026-12-06T19:00:00Z' +%s)
mkdir -p $G/logs $G/scores
cd $R || exit 1
echo $$ > $G/logs/chain_score.pid
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
fail() { say "CHAIN_FAIL $*"; echo "CHAIN_FAIL $*" > $END; exit 1; }
rm -f $END
[ "$(head -c 4067 $G/registration.md | sha256sum | cut -d' ' -f1)" = e4eb0b712e6ea2e7e963e0088d602b43092a0011efbffac5a1f5d9b2cd4cd331 ] \
  || fail "registration's frozen prefix changed"
for pin in "$SC 86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870" \
           "$R/scripts/probes/gnnlong5f/gl5_common.py f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43" \
           "$R/src/casmi/models/forward.py faf0dc50bc8be94dfe142f8b5f026eabf23729da683cf0afaf68b220460a4ff8" \
           "$R/src/casmi/models/graph.py 40840a1799acbc56b015f9eee4df37cf379425c6a707214ea27126e931e1bbb3"; do
  set -- $pin
  [ "$(sha256sum $1 | cut -d' ' -f1)" = "$2" ] || fail "pinned file changed: $1"
done
say "chain pid $$; chain_score.sh $(sha256sum $0 | cut -c1-16), check_fold.py $(sha256sum $CHK | cut -c1-16) (branch gnn768add $(git -C $HERE rev-parse --short HEAD 2>/dev/null)); waiting for TRAIN_DONE in $DRV"

# 0) wait for the training driver
n=0
until grep -q 'TRAIN_DONE' $DRV 2> /dev/null; do
  [ "$(date -u +%s)" -ge $DEADLINE ] && fail "time: no TRAIN_DONE by 12-06 12:00 AZ (step-1 reading deadline)"
  [ $((n % 12)) -eq 0 ] && say "waiting for TRAIN_DONE (driver log: $(tail -1 $DRV 2> /dev/null))"
  n=$((n + 1)); sleep 300
done
say "TRAIN_DONE seen: $(grep 'TRAIN_DONE' $DRV | tail -1)"

# 1) the four fold runs
epochs_done() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
declare -A RD
for k in 1 2 3 4; do
  rd=$(cat $G/f$k.rundir 2> /dev/null || true)
  [ -n "$rd" ] && [ -f $rd/best.pt ] || fail "fold $k: no run directory or best.pt (f$k.rundir '$rd')"
  [ "$(epochs_done $rd)" -ge 24 ] || fail "fold $k: training did not finish 24 epochs ($rd: $(epochs_done $rd))"
  $PY -c "
import json, sys
c = json.load(open(sys.argv[1] + '/config.json'))
sys.exit(0 if (c['fold'], c['dim'], c['gnn_layers'], c['epochs'], c['seed'], c['encoder']) == (int(sys.argv[2]), 768, 10, 24, 1234, 'gnn') else 1)
" $rd $k || fail "fold $k: run config is not 768 x 10, 24 epochs, seed 1234, fold $k ($rd)"
  RD[$k]=$rd
  say "fold $k run $rd: 24 epochs, best.pt $(sha256sum $rd/best.pt | cut -c1-16)"
done

# 2) + 3) score, check, clean up
say "waiting for the GPU lock"
exec 9> /tmp/casmi_gpu.lock
flock 9
say "GPU lock held; disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free; cgroup total_rss $(awk '/^total_rss /{printf "%.1f", $2/2^30}' /sys/fs/cgroup/memory/memory.stat) GiB"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bad=""
for k in 1 2 3 4; do
  rd=${RD[$k]}
  d=$G/scores/l768_f$k
  if [ -f $d/scores.parquet ] && [ -f $d/config.json ] && [ -f $d/check.json ] && grep -q '"pass": true' $d/check.json; then
    say "fold $k: scores and passed check exist; skipped"
  else
    if ! { [ -f $d/scores.parquet ] && [ -f $d/config.json ]; }; then
      ok=0
      for a in 1 2; do
        say "fold $k: scoring $rd/best.pt (attempt $a)"
        $PY -I $SC --fold $k --run $rd --out $d --memfrac 0.30 --workers 14 --threads 2 > $G/logs/score_l768_f${k}_a$a.log 2>&1
        rc=$?
        echo "rc $rc" >> $G/logs/score_l768_f${k}_a$a.log
        if [ $rc -eq 0 ] && [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then ok=1; break; fi
        say "fold $k: scoring attempt $a rc $rc (see logs/score_l768_f${k}_a$a.log)"
        sleep 60
      done
      [ $ok -eq 1 ] || fail "fold $k: scoring failed twice"
      say "fold $k scored: $(grep 'done:' $G/logs/score_l768_f${k}_a$a.log | tail -1)"
    fi
    out=$($PY -I $CHK --fold $k --scores $d --run $rd 2>&1)
    rc=$?
    say "fold $k check (rc $rc): $out"
    [ $rc -eq 0 ] || bad="$bad $k"
  fi
  if [ -f $rd/last.pt ]; then
    sz=$(du -h $rd/last.pt | cut -f1)
    rm -f $rd/last.pt
    echo "$(date -u +%FT%TZ) GNN768-ADD deleted $rd/last.pt ($sz): optimizer + last-epoch state of the finished fold-$k 768 x 10 run (24 epochs; best.pt kept; scores in runs/probes/gnn768/5fold/scores/l768_f$k; re-creatable by re-training with train_folds.sh)" >> $R/deletions.log
    say "fold $k: deleted $rd/last.pt ($sz)"
  fi
done
flock -u 9
say "GPU lock released"
[ -z "$bad" ] || fail "structural check failed for fold(s)$bad (see scores/l768_f<k>/check.json)"
say "SCORE_DONE"
echo "SCORE_DONE" > $END
