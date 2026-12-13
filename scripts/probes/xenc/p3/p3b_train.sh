#!/bin/bash
# XENC P3b training-side driver (TUNE registration appendix R21): the XENC columns (P2's fifteen S0r fold matchers, out of fold), the
# 89-feature input tables, the four groups retrained with S_g6''s recipes and seeds (H, HC trees; NM, NC networks), resumable.
#   usage: p3b_train.sh all | check
#  1. xenc   (waits for runs/probes/xenc/p2/models/TRAIN_DONE + train_record.json pass) p3b_xenc_cols.py --real (CPU, 16 threads: P2's ranks
#            stage's settings), folds 0-4, parts main and cs -> runs/probes/xenc/p3/b/xenc/real (KAT-order / KAT-pin / KAT-x per fold)
#  2. tables p3b_inputs.py --fold k -> /dev/shm/casmi_p3b/inputs/base_f<k>/inputs.parquet (E6, G-c3; a table equal to its record is kept)
#  3. trees  (CPU, 27 threads, one fit at a time; fold-major: base s0-2, C s0-2 per fold; ~11-16 min each on this machine, S_g7 12-08):
#            scripts/train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads 27 --hot-runs <hot89 views> --m1-run $M1
#            --base-dumps <P3b tables> [--c-dumps <repro_x17c C dumps>] --out-root runs/probes/xenc/p3/b/models/rankers
#            (S_g6''s command with --hot-runs, --base-dumps, --out-root changed)                                    -> TREES_DONE
#  4. nets   (GPU; in parallel with the trees): scripts/train_nn_rankers.py --table M2 then C --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24
#            --hot-runs <hot89> --m1-run $M1 --base-dumps <P3b tables> --c-dumps <C dumps> --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet
#            --out-root runs/probes/xenc/p3/b/models/nets, OMP 8 (S_g6''s production command R0, hidden 512 / dropout .1 / 24 epochs);
#            per table: /tmp/casmi_gpu.lock (waiting while another job's priority file exists; none created here), released after
#            the table; strip_test_key.py on history.json after each table (no fold statistic is kept) -> NETS_DONE
#  5. G-c   p3b_gc.py: every model's config against S_g6''s counterpart (only dumps, features (+4 XENC), hot_runs (hot89), flag_columns
#            (nets: S_g6''s [] kept, extra columns >= 85 only) and git_* may differ; trees' weights.parquet byte-identical) -> TRAIN_END
# Scheduling (successor, 12-09 17:4x AZ; main session's ruling runs/probes/xenc/p3/RULING_memory.md and the P3b task: priority P2 > P3b > P3a):
#   trees start only after P2's heavy steps (CV chain 7b: placebo scoring, shmerge, the stand-in X ranks -> CHAIN7B_DONE or both
#   p2/dry/standin_{zero,random}_sh/ranks.json pass; deploy: p2/deploy/equiv_final/EQUIV_DONE) or at 12-09 19:30 AZ (02:30Z) at the latest;
#   networks start only after P2's heavy steps (as the trees) and after P2's GPU steps (the ten placebo SCORED.json, the deploy queue's XFINAL_DONE / XFINAL_FAIL, no P2 GPU
#   process alive), or from 12-09 22:00 AZ (05:00Z) whenever no P2 GPU process is alive, or at 12-10 02:00 AZ regardless (a table holds
#   the lock ~40 min, so it never starts under a running P2 GPU step before that); the GPU by the machine's convention: wait while another job's
#   /tmp/casmi_gpu_priority exists, hold /tmp/casmi_gpu.lock per table; this driver NEVER creates the priority file.
# Memory admission (successor 12-09 18:1x AZ): p3b_admit.sh, one lock for every heavy P3b start (trees, nets, the build driver's steps,
#   finals, the smoke). Memory (the main session's line, user 12-09 16:3x): a step starts only when cgroup (total_rss + total_shmem) + its reserve + the other
# loop's unpeaked reserve <= 110 GB (reserves: xenc 40, tables 14, trees 52 (S_g7 smoke 49.7 at 91 features), nets 28 (S_g6' 23.5));
# free disk >= 6 GB. Every step is resumable: finished tree folds / network folds are skipped, the trainers checkpoint per epoch.
# Deadline: no training step starts after 12-11 06:00 AZ (13:00Z) (R21: the P3 reading starts by 12-11 12:00 AZ).
#   cd /root/Enveda-CASMI-2026 && cp <this> runs/probes/xenc/p3/b/logs/p3b_train.<stamp>.sh && \
#   setsid nohup bash runs/probes/xenc/p3/b/logs/p3b_train.<stamp>.sh all >> runs/probes/xenc/p3/b/logs/train.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-xenc/scripts/probes/xenc/p3
PY=$R/.venv/bin/python
OUT=$R/runs/probes/xenc/p3/b
L=$OUT/logs
P2=$R/runs/probes/xenc/p2
SHM=/dev/shm/casmi_p3b
RK=$OUT/models/rankers
NT=$OUT/models/nets
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
HOT=runs/probes/xenc/p3/b/hot89/m3_20261025T063530Z,runs/probes/xenc/p3/b/hot89/m3_20261025T092355Z,runs/probes/xenc/p3/b/hot89/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
TREE_THREADS=27
MEM_LIMIT_GB=110
DISK_MIN=6000000000
DEADLINE=$(date -u -d '2026-12-11T13:00:00Z' +%s)
MODE=${1:-check}
cd $R || exit 1
mkdir -p $L $RK $NT
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train.log; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }
now() { date -u +%s; }
res_line() { echo "rss+shmem $(mem_gb) GB, free disk $(( $(free_disk) / 1000000000 )) GB, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1) MiB"; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2> /dev/null; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
. $HERE/p3b_admit.sh      # p3b_admit / p3b_admitted / p3b_done / p3b_unpeaked_others (one admission lock for every heavy P3b start)
wait_room() {   # $1 what, $2 reserve GB, $3 own run name: a pre-check (no lock): memory with every other P3b run's unpeaked reserve, and disk
  local n=0 u
  while true; do
    [ $(now) -ge $DEADLINE ] && return 99
    u=$(p3b_unpeaked_others ${3:-none})
    if [ $(( $(mem_gb) + $2 + u )) -le $MEM_LIMIT_GB ] && [ "$(free_disk)" -ge $DISK_MIN ]; then return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for room (reserve $2 GB + other P3b runs' unpeaked $u GB; $(res_line))"
    n=$((n + 1)); sleep 30
  done
}
fail() { log "P3B_TRAIN_FAIL $*"; echo "P3B_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $OUT/TRAIN_FAIL_$2; exit 1; }
P2_HEAVY_LATEST=$(date -u -d '2026-12-10T02:30:00Z' +%s)     # 12-09 19:30 AZ
P2_GPU_LATEST=$(date -u -d '2026-12-10T05:00:00Z' +%s)       # 12-09 22:00 AZ: from then on, whenever no P2 GPU process is alive
P2_GPU_HARD=$(date -u -d '2026-12-10T09:00:00Z' +%s)         # 12-10 02:00 AZ: regardless
p2_heavy_done() {   # P2's memory-heavy CV / deploy steps finished (placebo scoring, shmerge, stand-in X ranks; the equivalence gate)
  { [ -f $P2/CHAIN7B_DONE ] || { ok_json $P2/dry/standin_zero_sh/ranks.json && ok_json $P2/dry/standin_random_sh/ranks.json; }; } \
    && [ -f $P2/deploy/equiv_final/EQUIV_DONE ]
}
p2_gpu_alive() { pgrep -f 'x2_export.py .*--device cuda|replay_xenc.py|local_run_x.py|x2_ext_export.py' > /dev/null; }
p2_gpu_done() {     # P2's GPU steps finished: the ten placebo exports scored, the deploy queue ended, no P2 GPU process alive
  local part k
  for part in sh_inc sh_res; do for k in 0 1 2 3 4; do [ -f $P2/$part/export/f$k/SCORED.json ] || return 1; done; done
  { [ -f $P2/deploy/XFINAL_DONE ] || [ -f $P2/deploy/XFINAL_FAIL ]; } || return 1
  ! p2_gpu_alive
}
wait_p2() {   # $1 what, $2 heavy | gpu
  local n=0 latest fn
  if [ "$2" = heavy ]; then latest=$P2_HEAVY_LATEST; fn=p2_heavy_done; else latest=$P2_GPU_LATEST; fn=p2_gpu_done; fi
  while true; do
    if $fn; then log "$1: P2's $2 steps are done"; return 0; fi
    if [ "$2" = gpu ] && [ $(now) -ge $latest ] && ! p2_gpu_alive; then
      log "$1: past $(TZ=America/Phoenix date -d @$latest '+%m-%d %H:%M') AZ and no P2 GPU process alive; going on under the GPU convention"; return 0
    fi
    if [ "$2" = gpu ] && [ $(now) -ge $P2_GPU_HARD ]; then log "$1: the hard latest start (12-10 02:00 AZ) reached; going on under the GPU convention"; return 0; fi
    if [ "$2" = heavy ] && [ $(now) -ge $latest ]; then log "$1: the latest start for P2's $2 steps reached ($(TZ=America/Phoenix date -d @$latest '+%m-%d %H:%M') AZ); going on under the admission rules"; return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for P2's $2 steps (priority P2 > P3b; latest $(TZ=America/Phoenix date -d @$latest '+%m-%d %H:%M') AZ)"
    n=$((n + 1)); sleep 30
  done
}

if [ "$MODE" = check ]; then
  echo "P3b driver check ($(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ)"
  echo "P2 TRAIN_DONE: $([ -f $P2/models/TRAIN_DONE ] && cat $P2/models/TRAIN_DONE || echo no)"
  echo "xenc real: $(ok_json $OUT/xenc/real/xenc.json && echo pass || echo 'not yet')"
  for k in 0 1 2 3 4; do echo "table f$k: $(ok_json $OUT/gates/inputs_f$k.json && [ -f $SHM/inputs/base_f$k/inputs.parquet ] && echo 'present, record pass' || echo missing)"; done
  for a in base C; do for s in 0 1 2; do echo "trees hot_${a}_s$s: $(ls $RK/hot_${a}_s$s/oof_f*.npy 2> /dev/null | wc -l) / 5 folds"; done; done
  for T in M2 C; do for s in 0 1 2; do echo "nets ${T}_s$s: $(ls $NT/${T}_s$s/oof_f*.npy 2> /dev/null | wc -l) / 5 folds"; done; done
  echo "P2 heavy steps done: $(p2_heavy_done && echo yes || echo no); P2 GPU steps done: $(p2_gpu_done && echo yes || echo no)"
  echo "markers: $(ls $OUT | grep -E 'DONE|END|FAIL' | tr '\n' ' ')"
  echo "now: $(res_line)"
  exit 0
fi

trees_loop() {
  local k run a s d cargs tries rc pid
  wait_p2 "trees" heavy
  for k in 0 1 2 3 4; do
    for run in base:0 base:1 base:2 C:0 C:1 C:2; do
      a=${run%:*}; s=${run#*:}; d=$RK/hot_${a}_s$s
      if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then continue; fi
      cargs=""; [ "$a" = "C" ] && cargs="--c-dumps $CD"
      tries=0
      while true; do
        if ! p2_heavy_done; then   # P2 (admission line 88 GB) still has heavy steps: a 90 s gap before every fit lets its 30 s admission poll in first
          log "trees hot_${a}_s$s fold $k: P2's heavy steps not all done; 90 s gap for P2's admission"; sleep 90
        fi
        wait_room "trees hot_${a}_s$s fold $k" 52 trees || fail "time: trees hot_${a}_s$s fold $k not started by 12-11 06:00 AZ" trees
        p3b_admit trees 52 $MEM_LIMIT_GB $DEADLINE "trees hot_${a}_s$s fold $k" || fail "time: trees hot_${a}_s$s fold $k not admitted by 12-11 06:00 AZ" trees
        log "trees hot_${a}_s$s fold $k: start ($(res_line))"
        PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $a --seed $s --folds $k --threads $TREE_THREADS --hot-runs $HOT \
          --m1-run $M1 --base-dumps $BASE $cargs --out-root $RK >> $L/trees_${a}_s$s.log 2>&1 < /dev/null 8>&- &
        pid=$!
        p3b_admitted trees $pid 52
        echo "$(date -u +%FT%TZ) trees hot_${a}_s$s fold $k pid $pid" >> $OUT/pids.txt
        wait $pid; rc=$?
        p3b_done trees
        log "trees hot_${a}_s$s fold $k: rc=$rc ($(res_line))"
        [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
        tries=$((tries + 1)); [ $tries -ge 2 ] && fail "trees hot_${a}_s$s fold $k (logs/trees_${a}_s$s.log)" trees
      done
    done
    log "trees fold $k: six models done"
  done
  date -u +%FT%TZ > $OUT/TREES_DONE
  log "TREES_DONE"
}

HELD=0
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
STALE_SEEN=""
stale_prio() {   # another job's priority file whose named PID is dead for 10 minutes running: removed (logged); 1 otherwise
  local c p
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(grep -oE 'PID [0-9]+' <<< "$c" | head -1 | awk '{print $2}')
  if [ -z "$p" ] || alive $p; then STALE_SEEN=""; return 1; fi
  [ -n "$STALE_SEEN" ] || { STALE_SEEN=$(now); log "priority file names a dead PID $p; removed after 10 minutes if it stays: $(head -c 200 <<< "$c")"; }
  [ $(( $(now) - STALE_SEEN )) -ge 600 ] || return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO && log "stale priority file removed (PID $p dead for 10 minutes): $(head -c 200 <<< "$c")"
  STALE_SEEN=""
  return 0
}
acquire_gpu() {   # the machine's convention, never creating the priority file: wait while another job's priority file exists, then the lock
  local n=0
  exec 9>> $LOCK
  while true; do
    [ $(now) -ge $DEADLINE ] && { exec 9>&-; return 99; }
    if [ -e $PRIO ]; then
      stale_prio && continue
      [ $((n % 20)) -eq 0 ] && log "$1: waiting while $PRIO exists ($(head -c 150 $PRIO 2> /dev/null))"
      n=$((n + 1)); sleep 30; continue
    fi
    if flock -w 120 9; then
      if [ -e $PRIO ]; then flock -u 9; log "$1: a priority file appeared; lock given back"; sleep 30; continue; fi
      HELD=1; log "$1: GPU lock held ($(res_line))"; return 0
    fi
    [ $((n % 5)) -eq 0 ] && log "$1: GPU lock busy"
    n=$((n + 1))
  done
}

nets_loop() {
  local T tries rc pid
  trap 'release_gpu' EXIT
  wait_p2 "nets" heavy      # the task's rule: no big job and no GPU before P2's heavy steps are done (or 19:30 AZ)
  wait_p2 "nets" gpu
  for T in M2 C; do
    [ -f $NT/$T.done ] && { log "nets $T already done"; continue; }
    tries=0
    while true; do
      wait_room "nets $T" 28 nets || fail "time: nets $T not started by 12-11 06:00 AZ" nets
      acquire_gpu "P3b networks $T (~45 min)" || fail "time: the GPU for nets $T" nets
      p3b_admit nets 28 $MEM_LIMIT_GB $DEADLINE "nets $T (GPU held)" || { release_gpu; fail "time: nets $T" nets; }
      log "nets $T: command: scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT ($(res_line))"
      env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 \
        $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 \
        --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT >> $L/nets_$T.log 2>&1 < /dev/null 8>&- &
      pid=$!
      p3b_admitted nets $pid 28
      echo "$(date -u +%FT%TZ) nets $T pid $pid" >> $OUT/pids.txt
      wait $pid; rc=$?
      p3b_done nets
      $PY scripts/probes/nnrlong/strip_test_key.py $NT/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train.log
      release_gpu
      log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged; test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
      [ $rc -eq 0 ] && { touch $NT/$T.done; break; }
      tries=$((tries + 1)); [ $tries -ge 3 ] && fail "nets $T (logs/nets_$T.log)" nets
    done
  done
  date -u +%FT%TZ > $OUT/NETS_DONE
  log "NETS_DONE"
}

[ "$MODE" = all ] || { echo "usage: p3b_train.sh all | check" >&2; exit 2; }
if [ -f $L/train.pid ]; then o=$(cat $L/train.pid); if [ "$o" != $$ ] && alive $o && grep -q p3b_train $L/../logs/train.pid 2> /dev/null && grep -q p3b_train /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $L/train.pid
echo "$(date -u +%FT%TZ) p3b_train driver pid $$ ($(sha256sum $0 | cut -c1-16))" >> $OUT/pids.txt
log "driver start PID $$ ($0 $(sha256sum $0 | cut -c1-16)); $(res_line)"
# ---- 1. XENC columns
if ! ok_json $OUT/xenc/real/xenc.json; then
  n=0
  until [ -f $P2/models/TRAIN_DONE ] && ok_json $P2/models/train_record.json; do
    [ $(now) -ge $DEADLINE ] && fail "time: P2's TRAIN_DONE" xenc
    [ $((n % 20)) -eq 0 ] && log "xenc: waiting for P2's TRAIN_DONE (+ train_record.json pass)"
    n=$((n + 1)); sleep 30
  done
  log "xenc columns: start, five folds in parallel (P2 TRAIN_DONE $(cat $P2/models/TRAIN_DONE); $(res_line))"
  xp=()
  for k in 0 1 2 3 4; do
    ok_json $OUT/xenc/real/xenc_f$k.json && continue
    wait_room "xenc columns fold $k" 10 xenc || fail "time: xenc" xenc
    XENC_THREADS=16 $PY -I -B $HERE/p3b_xenc_cols.py --real --folds $k --parts main,cs >> $L/xenc_real_f$k.log 2>&1 < /dev/null &
    xp+=($!); echo "$(date -u +%FT%TZ) xenc real fold $k pid $!" >> $OUT/pids.txt
    sleep 20
  done
  for p in "${xp[@]}"; do wait $p || fail "xenc columns (pid $p; logs/xenc_real_f*.log)" xenc; done
  $PY -I -B $HERE/p3b_xenc_cols.py --real --folds "" >> $L/xenc_real_summary.log 2>&1 < /dev/null || fail "xenc summary" xenc
  ok_json $OUT/xenc/real/xenc.json || fail "xenc columns: no passing xenc.json" xenc
  log "xenc columns: done ($(sha256sum $OUT/xenc/real/xenc.json | cut -c1-16))"
fi
# ---- 2. input tables
for pair in "0 1" "2 3" "4"; do
  tpids=()
  for k in $pair; do
    if ! { ok_json $OUT/gates/inputs_f$k.json && [ -f $SHM/inputs/base_f$k/inputs.parquet ]; }; then
      wait_room "input table fold $k" 28 tables || fail "time: input table fold $k" tables
    fi
    $PY -I -B $HERE/p3b_inputs.py --fold $k >> $L/inputs_f$k.log 2>&1 < /dev/null &
    tpids+=($!)
    sleep 10
  done
  for p in "${tpids[@]}"; do wait $p || fail "input table (pid $p; logs/inputs_f*.log)" tables; done
done
for k in 0 1 2 3 4; do
  { ok_json $OUT/gates/inputs_f$k.json && [ -f $SHM/inputs/base_f$k/inputs.parquet ]; } || fail "input table fold $k missing after the build" tables
  log "input table fold $k: $(tail -1 $L/inputs_f$k.log | cut -c1-220)"
done
log "inputs: five P3b tables present and equal to their records ($(res_line))"
# ---- 3 / 4. trees and networks in parallel
trees_loop &
tp=$!
sleep 90
nets_loop &
np_=$!
echo "$(date -u +%FT%TZ) trees loop pid $tp, nets loop pid $np_" >> $OUT/pids.txt
wait $tp; rt=$?
wait $np_; rn=$?
[ $rt -eq 0 ] && [ $rn -eq 0 ] || { log "training loops ended with trees rc=$rt nets rc=$rn"; echo "P3B_TRAIN_FAIL trees rc=$rt nets rc=$rn ($(date -u +%FT%TZ))" > $OUT/TRAIN_END; exit 1; }
# ---- 5. G-c
$PY -I -B $HERE/p3b_gc.py >> $L/gc.log 2>&1 || { log "G-c failed (logs/gc.log)"; echo "P3B_TRAIN_FAIL G-c ($(date -u +%FT%TZ))" > $OUT/TRAIN_END; exit 1; }
echo "P3B_TRAIN_DONE $(date -u +%FT%TZ)" > $OUT/TRAIN_END
log "P3B_TRAIN_DONE (30 tree fold models, 6 network runs; G-c pass)"
