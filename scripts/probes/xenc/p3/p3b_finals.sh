#!/bin/bash
# XENC P3b finals (TUNE registration appendix R21: "上线：新 bundle"; S_g6''s finals recipe, deploy5 finals5.sh / s6p_step3.sh step 4): the
# four groups' final models on all five folds' P3b tables (the CV tables: the XENC columns out of fold), for the external-set run and
# the submission. No fold statistic is produced (the trainers' dev numbers are the nested dev of every fold, as S_g6''s finals).
#   usage: p3b_finals.sh run | check
#  nets   after NETS_DONE (the CV networks): scripts/train_nn_rankers.py --table M2 then C --seeds 0,1,2 --final --folds "" --epochs 24
#         --hot-runs <hot89> --m1-run $M1 --base-dumps <P3b tables> --c-dumps <C dumps> --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet
#         --out-root runs/probes/xenc/p3/b/finals/nets (/tmp/casmi_gpu.lock per table, waiting while another job's priority file exists;
#         this driver never creates the priority file: P2 > P3b, successor 12-09); strip_test_key.py
#  trees  after TREES_DONE (the CV trees), one fit at a time: scripts/train_c_rankers.py --config hot --arm base|C --seed s --final --folds ""
#         --threads 27 --hot-runs <hot89> --m1-run $M1 --base-dumps <P3b tables> [--c-dumps <C dumps>] --out-root runs/probes/xenc/p3/b/finals/rankers
#         (S_g6''s finals: ~13 min per fit on this machine); a fit starts only when no P3b build process is running (the CV build has priority)
# Memory: cgroup (total_rss + total_shmem) + reserve (trees 52, nets 28) <= 110 GB, every start through p3b_admit.sh (successor 12-09:
# one admission lock with the other P3b drivers; the other live P3b runs' unpeaked reserves count). Writes FINALS_DONE.
#   cd /root/Enveda-CASMI-2026 && cp <this> runs/probes/xenc/p3/b/logs/p3b_finals.<stamp>.sh && \
#   setsid nohup bash runs/probes/xenc/p3/b/logs/p3b_finals.<stamp>.sh run >> runs/probes/xenc/p3/b/logs/finals.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
PY=$R/.venv/bin/python
OUT=$R/runs/probes/xenc/p3/b
L=$OUT/logs
FIN=$OUT/finals
SHM=/dev/shm/casmi_p3b
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
HOT=runs/probes/xenc/p3/b/hot89/m3_20261025T063530Z,runs/probes/xenc/p3/b/hot89/m3_20261025T092355Z,runs/probes/xenc/p3/b/hot89/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
MEM_LIMIT_GB=110
DEADLINE=$(date -u -d '2026-12-12T19:00:00Z' +%s)
MODE=${1:-check}
cd $R || exit 1
mkdir -p $L $FIN/rankers $FIN/nets
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/finals.log; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
now() { date -u +%s; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
building() { pgrep -f "p3b_build.py --stage build" > /dev/null; }
. /root/wt-xenc/scripts/probes/xenc/p3/p3b_admit.sh      # one admission lock for every heavy P3b start (successor 12-09 18:1x AZ)
wait_room() { local n=0 u; while true; do [ $(now) -ge $DEADLINE ] && return 99   # $1 what, $2 reserve, $3 tree|-, $4 own run name (pre-check)
    u=$(p3b_unpeaked_others ${4:-none})
    [ $(( $(mem_gb) + $2 + u )) -le $MEM_LIMIT_GB ] && { [ "${3:-}" != tree ] || ! building; } && return 0
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (reserve $2 GB + other P3b runs' unpeaked $u GB; rss+shmem $(mem_gb) GB$([ "${3:-}" = tree ] && building && echo '; a P3b build is running'))"
    n=$((n + 1)); sleep 30; done; }
fail() { log "FINALS_FAIL $*"; echo "FINALS_FAIL $* ($(date -u +%FT%TZ))" > $OUT/FINALS_FAIL_$2; exit 1; }
tables_ok() { local k; for k in 0 1 2 3 4; do $PY -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_inputs.py --fold $k >> $L/inputs_finals.log 2>&1 || return 1; done; }
if [ "$MODE" = check ]; then
  for a in base C; do for s in 0 1 2; do echo "tree final hot_${a}_s$s: $([ -f $FIN/rankers/hot_${a}_s$s/final.txt ] && echo done || echo -)"; done; done
  for T in M2 C; do for s in 0 1 2; do echo "net final ${T}_s$s: $([ -f $FIN/nets/${T}_s$s/final.pt ] && echo done || echo -)"; done; done
  exit 0
fi
[ "$MODE" = run ] || { echo "usage: p3b_finals.sh run | check" >&2; exit 2; }
echo "$(date -u +%FT%TZ) p3b_finals driver pid $$ ($(sha256sum $0 | cut -c1-16))" >> $OUT/pids.txt
log "finals driver start PID $$"
nets_part() {
  local T rc n pid
  until [ -f $OUT/NETS_DONE ]; do [ $(now) -ge $DEADLINE ] && fail "time: NETS_DONE" nets; sleep 60; done
  for T in M2 C; do
    [ -f $FIN/nets/$T.done ] && continue
    wait_room "final nets $T" 28 - final_nets || fail "time: final nets $T" nets
    tables_ok || fail "input tables before final nets $T" nets
    n=0
    exec 9>> $LOCK
    while true; do
      [ $(now) -ge $DEADLINE ] && fail "time: GPU" nets
      if [ -e $PRIO ]; then
        [ $((n % 20)) -eq 0 ] && log "final nets $T: waiting while $PRIO exists ($(head -c 120 $PRIO 2> /dev/null))"
        n=$((n + 1)); sleep 30; continue
      fi
      if flock -w 120 9; then
        if [ -e $PRIO ]; then flock -u 9; sleep 30; continue; fi
        break
      fi
      [ $((n % 5)) -eq 0 ] && log "final nets $T: GPU lock busy"
      n=$((n + 1))
    done
    p3b_admit final_nets 28 $MEM_LIMIT_GB $DEADLINE "final nets $T (GPU held)" || { flock -u 9; exec 9>&-; fail "time: final nets $T" nets; }
    log "final nets $T: GPU held; command train_nn_rankers.py --table $T --seeds 0,1,2 --final --folds \"\" --epochs 24 ..."
    env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 \
      $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --final --folds "" --epochs 24 --hot-runs $HOT --m1-run $M1 \
      --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $FIN/nets >> $L/finals_nets_$T.log 2>&1 < /dev/null 8>&- &
    pid=$!
    p3b_admitted final_nets $pid 28
    echo "$(date -u +%FT%TZ) final nets $T pid $pid" >> $OUT/pids.txt
    wait $pid; rc=$?
    p3b_done final_nets
    $PY scripts/probes/nnrlong/strip_test_key.py $FIN/nets/${T}_s*/history.json >> $L/finals_history_strip.tsv 2>> $L/finals.log
    flock -u 9; exec 9>&-
    log "final nets $T rc=$rc"
    [ $rc -eq 0 ] || fail "final nets $T (logs/finals_nets_$T.log)" nets
    touch $FIN/nets/$T.done
  done
  log "final nets done"
}
trees_part() {
  local a s rc pid
  until [ -f $OUT/TREES_DONE ]; do [ $(now) -ge $DEADLINE ] && fail "time: TREES_DONE" trees; sleep 60; done
  for a in base C; do for s in 0 1 2; do
    [ -f $FIN/rankers/hot_${a}_s$s/final.txt ] && continue
    wait_room "final tree hot_${a}_s$s" 52 tree final_tree || fail "time: final tree hot_${a}_s$s" trees
    tables_ok || fail "input tables before final tree hot_${a}_s$s" trees
    cargs=""; [ "$a" = "C" ] && cargs="--c-dumps $CD"
    p3b_admit final_tree 52 $MEM_LIMIT_GB $DEADLINE "final tree hot_${a}_s$s" || fail "time: final tree hot_${a}_s$s (admission)" trees
    log "final tree hot_${a}_s$s: start (rss+shmem $(mem_gb) GB)"
    PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $a --seed $s --final --folds "" --threads 27 --hot-runs $HOT \
      --m1-run $M1 --base-dumps $BASE $cargs --out-root $FIN/rankers >> $L/finals_tree_${a}_s$s.log 2>&1 < /dev/null 8>&- &
    pid=$!
    p3b_admitted final_tree $pid 52
    echo "$(date -u +%FT%TZ) final tree hot_${a}_s$s pid $pid" >> $OUT/pids.txt
    wait $pid; rc=$?
    p3b_done final_tree
    log "final tree hot_${a}_s$s: rc=$rc"
    [ $rc -eq 0 ] && [ -f $FIN/rankers/hot_${a}_s$s/final.txt ] || fail "final tree hot_${a}_s$s (logs/finals_tree_${a}_s$s.log)" trees
  done; done
  log "final trees done"
}
nets_part &
np_=$!
trees_part &
tp=$!
wait $np_; rn=$?
wait $tp; rt=$?
[ $rn -eq 0 ] && [ $rt -eq 0 ] || { log "finals ended with nets rc=$rn trees rc=$rt"; exit 1; }
echo "FINALS_DONE $(date -u +%FT%TZ)" > $OUT/FINALS_DONE
log "FINALS_DONE (6 tree finals, 6 net finals)"
