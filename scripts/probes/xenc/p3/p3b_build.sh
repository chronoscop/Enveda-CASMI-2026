#!/bin/bash
# XENC P3b build-side driver (TUNE registration appendix R21): after the training side (TRAIN_END = P3B_TRAIN_DONE, G-c pass), the
# remaining XENC columns, the five-fold X_b rank tables, the build gates and the reader's two formal dry runs. Resumable (finished pieces
# are skipped); nothing here computes a statistic of X_b.
#   usage: p3b_build.sh run | check
#  0. (successor 12-09) first the placebo XENC columns as soon as P2's p2/export_sh/PLACEBO_DONE exists (step 2 below, reserve 20 GB, it does
#     not wait for the training side); then waits for TRAIN_END (P3B_TRAIN_DONE) and for the registration (runs/probes/tune1206/
#     registration.md) to carry the sha256 of p3b_build.py and p3b_read.py (the main session registers them after the review); refuses
#     after 12-11 10:00 AZ (17:00Z)
#  1. xenc seen (real): p3b_seen.py xenc --real (needs the seen lists / pins / export with their passed records)
#  2. xenc placebo: p3b_xenc_cols.py --real --placebo (needs P2's p2/export_sh/PLACEBO_DONE): xenc/real_sh (the placebo line's columns)
#  3. input tables re-checked (rebuilt from their records when RAM was cleared: p3b_inputs.py)
#  4. builds: p3b_build.py --stage build --fold k, two folds at a time when memory allows (reserve 40 GB each; the second reserves 40 +
#     the unpeaked part of the first), 12 threads; the networks take the GPU lock per call (waiting while another job's priority file exists);
#     (successor 12-09) a build starts only while no P3b finals tree is pending (p3b_finals.sh alive with a tree final left): the finals
#     (52 GB fits, one at a time) go first because the external-set run waits for them; p3b_finals.sh in turn starts a tree only when no
#     build is running
#  5. p3b_build.py --stage gates (G-d 60 / 60, per-fold gates, instance sets, G-c, tables unchanged; writes build/ranks.json)
#  6. the reader's two formal dry runs (p3b_read.py: views from the real build, then kind s5 (X_b := W) and kind sg (X_b := S_g)) -> RANKS_DONE
# Memory line (user 12-09 16:3x): cgroup (total_rss + total_shmem) + reserve <= 110 GB; (successor 12-09 18:1x AZ) every heavy start goes
# through p3b_admit.sh (one admission lock with p3b_train.sh / p3b_finals.sh / the smoke; the other live P3b runs' unpeaked reserves count).
#   cd /root/Enveda-CASMI-2026 && cp <this> runs/probes/xenc/p3/b/logs/p3b_build.<stamp>.sh && \
#   setsid nohup bash runs/probes/xenc/p3/b/logs/p3b_build.<stamp>.sh run >> runs/probes/xenc/p3/b/logs/build.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-xenc/scripts/probes/xenc/p3
PY=$R/.venv/bin/python
OUT=$R/runs/probes/xenc/p3/b
L=$OUT/logs
P2=$R/runs/probes/xenc/p2
REG=$R/runs/probes/tune1206/registration.md
MEM_LIMIT_GB=110
BUILD_PEAK_GB=40
DEADLINE=$(date -u -d '2026-12-11T17:00:00Z' +%s)
MODE=${1:-check}
cd $R || exit 1
mkdir -p $L
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/build.log; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2> /dev/null; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
. $HERE/p3b_admit.sh      # one admission lock for every heavy P3b start (successor 12-09 18:1x AZ)
run_admitted() {   # $1 run name, $2 reserve GB, $3 label, $4 log file, then the command: admitted start, wait, run file removed; returns its rc
  local name=$1 res=$2 what=$3 lf=$4 pid rc
  shift 4
  p3b_admit $name $res $MEM_LIMIT_GB $DEADLINE "$what" || return 99
  "$@" >> $lf 2>&1 < /dev/null 8>&- &
  pid=$!
  p3b_admitted $name $pid $res
  echo "$(date -u +%FT%TZ) $what pid $pid" >> $OUT/pids.txt
  wait $pid; rc=$?
  p3b_done $name
  return $rc
}
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $OUT/RANKS_FAIL; exit 1; }
P2_HEAVY_LATEST=$(date -u -d '2026-12-10T02:30:00Z' +%s)     # 12-09 19:30 AZ
p2_heavy_done() {   # P2's memory-heavy CV / deploy steps finished (as p3b_train.sh)
  { [ -f $P2/CHAIN7B_DONE ] || { ok_json $P2/dry/standin_zero_sh/ranks.json && ok_json $P2/dry/standin_random_sh/ranks.json; }; } \
    && [ -f $P2/deploy/equiv_final/EQUIV_DONE ]
}
reg_ok() { local a b; a=$(sha256sum $HERE/p3b_build.py | cut -d' ' -f1); b=$(sha256sum $HERE/p3b_read.py | cut -d' ' -f1); grep -q "$a" $REG && grep -q "$b" $REG; }

if [ "$MODE" = check ]; then
  echo "P3b build driver check ($(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ)"
  echo "TRAIN_END: $(cat $OUT/TRAIN_END 2> /dev/null || echo none)"
  echo "registration carries p3b_build.py / p3b_read.py sha256: $(reg_ok && echo yes || echo no)"
  echo "xenc seen real: $(ok_json $OUT/xenc/real/xenc_seen.json && echo pass || echo no); placebo: $(ok_json $OUT/xenc/real_sh/xenc.json && echo pass || echo no) (P2 PLACEBO_DONE $([ -f $P2/export_sh/PLACEBO_DONE ] && echo yes || echo no))"
  echo "built folds: $(ls $OUT/build/build_f*.json 2> /dev/null | xargs -r -n1 basename | tr '\n' ' ')"
  echo "markers: $(ls $OUT | grep -E 'RANKS|DONE|END|FAIL' | tr '\n' ' ')"
  exit 0
fi
[ "$MODE" = run ] || { echo "usage: p3b_build.sh run | check" >&2; exit 2; }
echo "$(date -u +%FT%TZ) p3b_build driver pid $$ ($(sha256sum $0 | cut -c1-16))" >> $OUT/pids.txt
log "build driver start PID $$ ($0)"
# 2. xenc placebo
n=0
until [ -f $P2/export_sh/PLACEBO_DONE ]; do
  [ $(now) -ge $DEADLINE ] && rfail "time: P2's PLACEBO_DONE"
  [ $((n % 20)) -eq 0 ] && log "waiting for P2's export_sh/PLACEBO_DONE (the placebo line's evidence)"
  n=$((n + 1)); sleep 60
done
if ! ok_json $OUT/xenc/real_sh/xenc.json; then
  n=0
  until p2_heavy_done || [ $(now) -ge $P2_HEAVY_LATEST ]; do   # P2 > P3b: its heavy steps (ranks 30 GB, equivalence gate) first
    [ $((n % 20)) -eq 0 ] && log "xenc placebo: waiting for P2's heavy steps (latest 12-09 19:30 AZ)"
    n=$((n + 1)); sleep 30
  done
  run_admitted xsh 20 "xenc placebo" $L/xenc_real_sh.log env XENC_THREADS=16 $PY -I -B $HERE/p3b_xenc_cols.py --real --placebo --folds 0,1,2,3,4 \
    || rfail "xenc placebo (logs/xenc_real_sh.log)"
  log "xenc placebo: done"
fi
n=0
until [ -f $OUT/TRAIN_END ] && grep -q '^P3B_TRAIN_DONE' $OUT/TRAIN_END && ok_json $OUT/gates/gc.json; do
  [ -f $OUT/TRAIN_END ] && ! grep -q '^P3B_TRAIN_DONE' $OUT/TRAIN_END && rfail "the training side failed: $(cat $OUT/TRAIN_END)"
  [ $(now) -ge $DEADLINE ] && rfail "time: TRAIN_END"
  [ $((n % 20)) -eq 0 ] && log "waiting for TRAIN_END (P3B_TRAIN_DONE) and gates/gc.json"
  n=$((n + 1)); sleep 60
done
# 1. xenc seen
if ! ok_json $OUT/xenc/real/xenc_seen.json; then
  XENC_THREADS=8 $PY -I -B $HERE/p3b_seen.py xenc --real >> $L/xenc_seen_real.log 2>&1 || rfail "xenc seen (logs/xenc_seen_real.log)"
  log "xenc seen real: done"
fi
# 0'. registration
n=0
until reg_ok; do
  [ $(now) -ge $DEADLINE ] && rfail "time: the registration does not carry p3b_build.py / p3b_read.py sha256"
  [ $((n % 6)) -eq 0 ] && log "waiting for the registration to carry p3b_build.py $(sha256sum $HERE/p3b_build.py | cut -c1-16) and p3b_read.py $(sha256sum $HERE/p3b_read.py | cut -c1-16)"
  n=$((n + 1)); sleep 300
done
log "registration carries p3b_build.py and p3b_read.py"
# 3. tables
for k in 0 1 2 3 4; do
  run_admitted tables 14 "input table fold $k" $L/inputs_build.log $PY -I -B $HERE/p3b_inputs.py --fold $k || rfail "input table fold $k (logs/inputs_build.log)"
done
# 4. builds
finals_trees_pending() {   # a live p3b_finals.sh driver with a tree final still to fit (its fits go first; see step 4)
  local a s
  pgrep -f "p3b_finals.*\.sh run" > /dev/null || return 1
  for a in base C; do for s in 0 1 2; do [ -f $OUT/finals/rankers/hot_${a}_s$s/final.txt ] || return 0; done; done
  return 1
}
build_one() {
  local k=$1 n=0
  while finals_trees_pending; do
    [ $(now) -ge $DEADLINE ] && return 99
    [ $((n % 20)) -eq 0 ] && log "fold $k build: waiting for the P3b finals' tree fits (they go first: the external-set run waits for them)"
    n=$((n + 1)); sleep 60
  done
  log "fold $k: build admission (rss+shmem $(mem_gb) GB)"
  run_admitted build_f$k $BUILD_PEAK_GB "fold $k build" $L/build_f$k.log env P3B_BUILD_THREADS=12 $PY -I -B $HERE/p3b_build.py --stage build --fold $k
  local rc=$?
  log "fold $k: build rc=$rc"
  return $rc
}
for pair in "0 1" "2 3" "4"; do
  pids=""
  for k in $pair; do
    [ -f $OUT/build/build_f$k.json ] && { log "fold $k built"; continue; }
    build_one $k &
    pids="$pids $!"
    echo "$(date -u +%FT%TZ) build fold $k pid $!" >> $OUT/pids.txt
    sleep 90
  done
  bad=0
  for p in $pids; do wait $p || bad=1; done
  [ $bad -eq 0 ] || rfail "a build of folds ($pair) failed (logs/build_f*.log)"
done
# 5. gates
$PY -I -B $HERE/p3b_build.py --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log)"
log "build gates passed"
# 6. formal dry runs
RXP=$HERE/p3b_read.py
D=$OUT/read_x/dry
OMP_NUM_THREADS=8 $PY -I $RXP --make-views --cand $OUT/build >> $L/dry_formal.log 2>&1 || rfail "views (logs/dry_formal.log)"
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  rm -rf $D/$kind
  run_admitted dry 10 "formal dry run $kind (make-dry)" $L/dry_formal.log env OMP_NUM_THREADS=8 $PY -I $RXP --make-dry $D/$kind/ranks --from $src \
    && run_admitted dry 10 "formal dry run $kind" $L/dry_formal.log env OMP_NUM_THREADS=8 $PY -I $RXP --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out \
    || rfail "formal dry run $kind (logs/dry_formal.log)"
  log "formal dry run $kind passed"
done
rm -f $OUT/RANKS_FAIL
echo "RANKS_DONE $(date -u +%FT%TZ)" > $OUT/RANKS_DONE
log "RANKS_DONE (reading: p3b_read.py once, the main session's, after its registration)"
