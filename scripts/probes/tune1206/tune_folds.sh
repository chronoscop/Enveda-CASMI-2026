#!/bin/bash
# TUNE-1206 fresh folds 1-4 of MLP-star and / or GNN-star (registration runs/probes/tune1206/registration.md: frozen first 5,289 bytes
# sha256 b287b1d4..., section 2 "新鲜折闸"; design research_notes/fable_bottleneck/tune_1206_per_model.md 4.3 "接五折", 5 E; appendix C =
# this path's record). Branch tune1206folds, /root/wt-tune3; shared code t3lib.sh (pinned below), run checks t3_check.py, probe and
# reading stoploss_tune.py.
# Per fold k = 1..4 of each given arm (the arm names of the two waves' command tables: MLP MS1 MB5 ML48 MD0 MC MS2 MS3, GNN GC1 GC3 GC2
# GC4): train the arm's fold-0 command with only the fold changed (MLP: --fold k; GNN: --init the fold-k L24 model; the fold-0 share
# string of MS1 / GC3 -> --pin-lib-shares) with the wave-2 trainer (GNN via train_wrap_t2.py) -> t3_check.py run (config = the recipe
# but the fold, vocabulary = production fold k's, GNN initial dev NLL = the fold's L24 best +- .001, history, shares) -> last epoch
# (EMA arms: ema.pt) by tune_ckpt.py final into folds/<arm>/w/f<k>/ -> last.pt deleted -> scored on every fold-k candidate row by the
# family's scorer (MLP forward_cv_dev.py --models k=<w/f<k>> --folds k, RA_DEVICE=cuda; GNN fwd_score_fold.py --fold k, its gates)
# into folds/<arm>/f<k>/ {scores.parquet, config.json, provenance.json (tune_ckpt), run_check.json} -> stoploss_tune.py --probe
# (structural: provenance, configs, history, rows = the baseline archive's fold-k rows, non-finite positions) -> the run's best.pt /
# ema.pt deleted after ACCEPT (deletions.log; the scored weights stay in w/f<k>).
# Order and concurrency (measured needs: MLP training 16 GB host / 7,000 MiB GPU, GNN training 20 GB / 11,775 MiB, MLP scoring 54 GB /
# 4,000 MiB, GNN scoring 24 GB / 7,600 MiB; disk floor 10 GB + reservations MLP 2.4 / GNN 2.3 / GC2 2.7 GB, scoring 0.5): at most two
# trainings at once (at most one GNN, at most two MLP; the GNN chain first in the queue, but the MLP folds first when MLP-star is ML48
# or MB5, the longest folds: appendix R5-3), scorings one at a time, and a round that starts a scoring starts no training; a process
# starts only when cgroup total_rss + total_shmem + the not-yet-used reservations of own processes before their peak + its need <= 115
# GB, the disk (minus running reservations) and the free GPU memory (minus the before-peak GPU reservations) allow (appendix C
# supplement 1). A failed scoring is run once more. A FAILED job's run checkpoints are deleted when the disk is below the floor + the
# largest reservation.
# GPU: the lock file is not opened before 12-07 09:00 AZ (R5-3); no GPU while NNRREG runs (no runs/probes/nnrreg/DRIVER_END and a live
# process whose command line contains /scripts/probes/nnrreg/nr_driver.sh) before 12-07 14:00 AZ; the S_g5 build (TREES_DONE, no
# RANKS_*) starts nothing new; then, only once a job has room, the priority file is claimed atomically when absent ("TUNE1206F PID
# <pid> ..."; a foreign one = wait, unless its PID is dead = stale: taken over and logged; the EXIT trap removes it only while ours)
# and /tmp/casmi_gpu.lock taken (flock); with no own process for 15 min both are released and queued for again only when a job has
# room.
# Re-runnable: status words in folds/<arm>/status/f<k> (PENDING TRAINING TRAINED SCORING DONE FAILED); a finished training is not
# repeated, an interrupted non-EMA run resumes (--resume), an interrupted EMA run is retrained from scratch; a process of an earlier
# driver still running is waited for. End markers: folds/<arm>/END "DONE <UTC> f1-f4 probe ACCEPT" / "FAIL <UTC> ..." and
# runs/probes/tune1206/FOLDS_END "DONE <UTC> mlp=<arm|-> gnn=<arm|->" or "FAIL <reason> (<UTC>)". Reading afterwards (once per family):
# stoploss_tune.py --family mlp|gnn --arm <arm>.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-tune3/scripts/probes/tune1206/tune_folds.sh --mlp <arm> --gnn <arm> \
#       > runs/probes/tune1206/folds/driver.out 2>&1 < /dev/null &
#   bash tune_folds.sh --mlp A --gnn B --check          # pins, inits and the expanded commands (nothing runs)
#   bash tune_folds.sh --smoke --mlp MS1 --gnn GC1      # the smoke: fold 1 of each (MLP --max-steps 200, GNN 300), one process at a
#                                                       # time, scored with --max-queries 20 / --sample-bases 20; no NNRREG gate;
#                                                       # output runs/probes/tune1206/folds_smoke/
set -u
LIB=/root/wt-tune3/scripts/probes/tune1206/t3lib.sh; PIN_LIB=07c1aa246b403651c8785d86e267d8d083a03ac034f96a3b3588782080ecc90c
[ "$(sha256sum $LIB | cut -d' ' -f1)" = "$PIN_LIB" ] || { echo "t3lib.sh is not the pinned $PIN_LIB" >&2; exit 2; }
DRV_NAME=tune_folds.sh
. $LIB
PIN_CHK=10b53898803b305ec25332a7138aacd1426564cffef1d3defad3305200f748bc
PIN_RD=305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f
MLPA=""; GNNA=""; MODE=run; SFOLD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --mlp) MLPA=${2:-}; shift 2 ;;
    --gnn) GNNA=${2:-}; shift 2 ;;
    --check) MODE=check; shift ;;
    --smoke) MODE=smoke; shift ;;
    --smoke-fold) SFOLD=${2:-}; shift 2 ;;
    *) echo "usage: tune_folds.sh [--mlp ARM] [--gnn ARM] [--check | --smoke [--smoke-fold K]]" >&2; exit 2 ;;
  esac
done
[ -n "$MLPA$GNNA" ] || { echo "give --mlp and / or --gnn" >&2; exit 2; }
[ -z "$MLPA" ] || [[ " $MLP_ARMS " == *" $MLPA "* ]] || { echo "--mlp $MLPA: not one of $MLP_ARMS" >&2; exit 2; }
[ -z "$GNNA" ] || [[ " $GNN_ARMS " == *" $GNNA "* ]] || { echo "--gnn $GNNA: not one of $GNN_ARMS" >&2; exit 2; }
case "$SFOLD" in 1|2|3|4) ;; *) echo "--smoke-fold 1-4" >&2; exit 2 ;; esac
SMOKE=0; NO_NNR_GATE=0; EXTRA_TRAIN_mlp=""; EXTRA_TRAIN_gnn=""; EXTRA_SCORE_MLP=""; EXTRA_SCORE_GNN=""; CHECK_FLAGS=""; PROBE_FLAGS=""
MAX_TRAIN=2; MAX_MLP=2; MAX_GNN=1; SERIAL=0; FINAL_MODE=0
ROOT=$T/folds; END=$T/FOLDS_END
FOLDS="1 2 3 4"
if [ $MODE = smoke ]; then
  SMOKE=1; NO_NNR_GATE=1; ROOT=$T/folds_smoke; END=$ROOT/SMOKE_END; FOLDS=$SFOLD
  EXTRA_TRAIN_mlp="--max-steps 200"; EXTRA_TRAIN_gnn="--max-steps 300"; EXTRA_SCORE_MLP="--max-queries 20"; EXTRA_SCORE_GNN="--sample-bases 20"
  CHECK_FLAGS="--smoke"; PROBE_FLAGS="--smoke"; MAX_TRAIN=1; MAX_MLP=1; SERIAL=1
fi
JOBS=""; GJOBS=""; MJOBS=""
if [ $SMOKE = 1 ]; then [ -n "$MLPA" ] && JOBS="$MLPA:$SFOLD"; [ -n "$GNNA" ] && JOBS="$JOBS $GNNA:$SFOLD"
else
  [ -n "$GNNA" ] && for k in $FOLDS; do GJOBS="$GJOBS $GNNA:$k"; done; [ -n "$MLPA" ] && for k in $FOLDS; do MJOBS="$MJOBS $MLPA:$k"; done
  JOBS="$GJOBS$MJOBS"   # registration appendix R6 (replaces R5-3): GNN folds first (the GNN chain, at most one at a time, is the critical path)
fi
all_problems() {
  local p a k
  p=$(pin_problems)
  for a in $MLPA $GNNA; do p="$p$(cmd_problems $a)"; done
  if [ -n "$GNNA" ]; then for k in $FOLDS; do p="$p$(init_problems $k)"; done; fi
  echo "$p"
}
if [ $MODE = check ]; then
  for a in $MLPA $GNNA; do
    echo "$a (${KIND[$a]}, ${EP[$a]} epochs, reads EMA ${READS_EMA[$a]}): fold 0 = ${CMD[$a]}"
    for k in 1 2 3 4; do echo "  fold $k: $(fold_cmd $a $k)"; done
  done
  echo "jobs in queue order: $JOBS; at most $MAX_TRAIN trainings ($MAX_MLP MLP, $MAX_GNN GNN), scorings one at a time; output $ROOT; end $END"
  p=$(all_problems); echo "pins: ${p:-all ok}"; [ -z "$p" ]; exit $?
fi
mkdir -p $ROOT
L=$ROOT/driver.log
cd $R || exit 1
if [ -f $ROOT/driver.pid ]; then o=$(cat $ROOT/driver.pid); if [ "$o" != $$ ] && alive_cmd $o tune_folds.sh; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $ROOT/driver.pid
rm -f $END
MINE="TUNE1206F PID $$ "
if [ $SMOKE = 1 ]; then PRIO_TEXT="TUNE-1206 fresh-fold path smoke (fold $SFOLD: ${MLPA:--} 200 steps + scoring 20 queries, ${GNNA:--} 300 steps + 20 bases; ~10 min)"
else PRIO_TEXT="TUNE-1206 fresh folds 1-4 (mlp ${MLPA:--}, gnn ${GNNA:--}; ~4 GPU h)"; fi
trap 'own_prio && rm -f $PRIO' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
fail() { say "FAIL $*"; release_gpu; echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
p=$(all_problems); [ -z "$p" ] || fail "pins:$p"
say "driver PID $$ start ($MODE); pins ok; lib $(echo $PIN_LIB | cut -c1-16), trainer $(sha $TRAINER | cut -c1-16), check $(sha $CHK | cut -c1-16), reader $(sha $RD | cut -c1-16)"
say "jobs (queue order): $JOBS"
for j in $JOBS; do say "  $j: $(jcmd $j)$( [ -n "$(extra_train ${KIND[$(job_arm $j)]})" ] && echo " $(extra_train ${KIND[$(job_arm $j)]})")"; done
wait_lock_open
exec 9> $LOCK
adopt_states
run_loop
release_gpu
ok=""; bad=""
for a in $MLPA $GNNA; do
  f=""; for k in $FOLDS; do [ "$(jstate $a:$k)" = DONE ] || f="$f f$k:$(jstate $a:$k)"; done
  if [ -z "$f" ]; then ok="$ok $a"; [ $SMOKE = 1 ] || echo "DONE $(date -u +%FT%TZ) f1-f4 probe ACCEPT" > $ROOT/$a/END
  else bad="$bad $a($f )"; [ $SMOKE = 1 ] || echo "FAIL $(date -u +%FT%TZ)$f" > $ROOT/$a/END; fi
done
if [ $SMOKE = 1 ]; then
  smoke_cleanup
  $PY -I $CHK smoke-summary --roots $ROOT --out $ROOT/smoke_summary.json >> $L 2>&1
  echo "SMOKE_DONE $(date -u +%FT%TZ) jobs:$(for j in $JOBS; do printf ' %s=%s' $j "$(jstate $j)"; done)" > $END
  say "$(cat $END)"; exit 0
fi
if [ -z "$bad" ]; then echo "DONE $(date -u +%FT%TZ) mlp=${MLPA:--} gnn=${GNNA:--}" > $END; say "$(cat $END); next: stoploss_tune.py --family <f> --arm <arm>, once per family"
else echo "FAIL folds:$bad ($(date -u +%FT%TZ))" > $END; say "$(cat $END)"; fi
