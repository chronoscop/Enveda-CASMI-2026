#!/bin/bash
# GNN768-ADD step 2 driver (registration runs/probes/gnn768/5fold/registration.md section 2; appendix B): S_g4's four groups, then its
# rank tables. Re-runnable: every finished piece is skipped (tree fold models, network tables, gates, built folds).
#  0. checks: the registration's frozen prefix and sha256 file; the pinned scripts (g4c.PINS / TRAIN_PINS); S_g4's input tables
#     (s2_inputs.py per fold: a table whose sha256 equals its passed record is kept, a missing one, e.g. after /dev/shm was cleared,
#     is rebuilt and must reproduce the recorded sha256); the L768 run's coverage record.
#  1. trees, CPU, in the background: H4 / HC4 = scripts/train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads 27
#     with --hot-runs = the hot79 views (73 + gfwd768_*), --base-dumps = S_g4's tables, --out-root runs/probes/gnn768/5fold/s2/rankers
#     (S_g's command, its appendix C.1.1, with only these three changed); fold-major; each start needs cgroup total_rss < 55 GiB and
#     >= 10 GiB free disk.
#  2. GPU, in the background, each process holding /tmp/casmi_gpu.lock for its whole run (non-blocking try every 30 s; total_rss < 70 GiB,
#     >= 10 GiB free disk): a) forward_cv.py --sample-queries 40 with the L768 fold models -> s2_gate_r768.py --path (its run deleted
#     after the gate passes); b) forward_cv.py with S_g's residual arguments, the L768 models and --base l768_cv -> s2_gate_r768.py
#     --residual; c) nets: scripts/train_nn_rankers.py --table M2 then C, seeds 0,1,2, folds 0-4, 24 epochs, 8 threads, --hot-runs hot79,
#     --base-dumps S_g4's tables (S_g's command otherwise); after each table scripts/probes/nnrlong/strip_test_key.py on its history.json
#     files (the fold-k test metric is removed unread; only nested dev is looked at).
#  3. TRAIN2_END = S2_TRAIN_DONE (trees, residual and nets done) or S2_TRAIN_FAIL <reason>.
#  4. rank tables: waits until registration.md carries appendix B with build_s4.py's, read_s2.py's and g4c.py's sha256 (and its sha256
#     file matches); build_s4.py --stage build per fold (12 threads, two folds at a time, each start needs total_rss < 55 GiB and >= 10 GiB
#     free disk), then --stage gates, then the formal dry run of the reader (S_g4 := the build tables' rebuilt S_g columns); RANKS_DONE
#     (or RANKS_FAIL <reason>); then S_g4's RAM input tables are deleted (deletions.log).
# Deadlines: training 12-08 06:00 AZ (13:00Z); rank tables 12-08 14:00 AZ (21:00Z) (the reading's is 12-08 18:00 AZ).
# Threads: trees 27 + one GPU process (nets 8, forward_cv 8 + 2) <= 37; builds 2 x 12 = 24 after the trees.
#   setsid nohup bash /root/wt-gnn768add/scripts/probes/gnn768add/s2_train.sh > runs/probes/gnn768/5fold/s2/logs/train2.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$R/.venv/bin/python
S2=$R/runs/probes/gnn768/5fold/s2
L=$S2/logs
LOCK=/tmp/casmi_gpu.lock
GIB=$((1024*1024*1024))
HOT=runs/probes/gnn768/5fold/s2/hot79/m3_20261025T063530Z,runs/probes/gnn768/5fold/s2/hot79/m3_20261025T092355Z,runs/probes/gnn768/5fold/s2/hot79/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo /dev/shm/casmi_gnn768add/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
L768=0=runs/fwd_20261204T214905Z,1=runs/fwd_20261205T035356Z,2=runs/fwd_20261205T035556Z,3=runs/fwd_20261205T134954Z,4=runs/fwd_20261205T135409Z
TRAIN_DEADLINE=$(date -u -d '2026-12-08T13:00:00Z' +%s)
RANK_DEADLINE=$(date -u -d '2026-12-08T21:00:00Z' +%s)
cd $R || exit 1
mkdir -p $L $S2/rankers $S2/nets $S2/build $S2/gates
echo $$ > $L/train2.pid
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train2.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') else 1)" "$1" 2>/dev/null; }
del_note() { printf '%s GNN768-ADD step 2 (s2_train.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }
pins_ok() {
  $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g4c as Q
files = {**{str(Q.SG_SCRIPTS / k): v for k, v in Q.PINS.items()}, **{str(Q.ROOT / k): v for k, v in Q.TRAIN_PINS.items()}}
bad = [f for f, h in files.items() if Q.sha256(f) != h]
ok = Q.registration_ok() and not bad
print("pins ok" if ok else f"pins FAIL: {bad}; registration ok {Q.registration_ok()}")
sys.exit(0 if ok else 1)
PYEOF
}
appendix_b_ok() {
  $PY -I - "$HERE" << 'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import g4c as Q
sys.exit(0 if Q.appendix_b_pins(Q.HERE / "build_s4.py", Q.HERE / "read_s2.py", Q.HERE / "g4c.py") else 1)
PYEOF
}
END=$S2/TRAIN2_END
RANKS=$S2/RANKS_DONE
tfail() { log "S2_TRAIN_FAIL $*"; echo "S2_TRAIN_FAIL $*" > $END; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $*" > $S2/RANKS_FAIL; exit 1; }

log "driver start PID $$; branch gnn768add $(git -C $HERE rev-parse --short HEAD) (dirty: $(git -C $HERE status --porcelain --untracked-files=no | wc -l) files); s2_train.sh $(sha256sum $0 | cut -c1-16)"
P=$(pins_ok 2>&1); rc=$?; log "$P"
[ $rc -eq 0 ] || tfail "pins / registration"

# ---- 0. inputs
for k in 0 1 2 3 4; do
  $PY -I $HERE/s2_inputs.py --fold $k >> $L/inputs_driver.log 2>&1 || tfail "S_g4 input table of fold $k (see logs/inputs_driver.log)"
done
log "inputs: five S_g4 tables present and equal to their records"
ok_json $S2/l768_cv/coverage.json || tfail "the L768 run's coverage record"
ok_json $S2/gates/hot79.json || tfail "the hot79 views' record"

# ---- 1. trees
trees() {
  for k in 0 1 2 3 4; do
    for run in base:0 base:1 base:2 C:0 C:1 C:2; do
      arm=${run%:*}; s=${run#*:}
      d=$S2/rankers/hot_${arm}_s$s
      if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then log "trees hot_${arm}_s$s fold $k exists"; continue; fi
      cargs=""
      [ "$arm" = "C" ] && cargs="--c-dumps $CD"
      tries=0
      while true; do
        n=0
        while true; do
          [ $(now) -ge $TRAIN_DEADLINE ] && { log "TREES_FAILED time (hot_${arm}_s$s fold $k not started)"; touch $L/TREES_FAILED; return 1; }
          r=$(rss); f=$(free_disk)
          [ "$r" -lt $((55*GIB)) ] && [ "$f" -ge $((10*GIB)) ] && break
          [ $((n % 20)) -eq 0 ] && log "trees hot_${arm}_s$s fold $k: waiting (total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB)"
          n=$((n + 1)); sleep 30
        done
        log "trees hot_${arm}_s$s fold $k: start (total_rss $(( $(rss) / GIB )) GiB, free disk $(( $(free_disk) / GIB )) GiB)"
        PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $arm --seed $s --folds $k --threads 27 --hot-runs $HOT \
          --m1-run $M1 --base-dumps $BASE $cargs --out-root runs/probes/gnn768/5fold/s2/rankers >> $L/trees_${arm}_s$s.log 2>&1
        rc=$?
        log "trees hot_${arm}_s$s fold $k: rc=$rc"
        [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
        tries=$((tries + 1))
        [ $tries -ge 2 ] && { log "TREES_FAILED hot_${arm}_s$s fold $k"; touch $L/TREES_FAILED; return 1; }
      done
    done
    touch $S2/rankers/fold_$k.done
    log "trees fold $k: six models done"
  done
  log "TREES_DONE"
  touch $L/TREES_DONE
}

# ---- 2. GPU
gpu_run() {   # name, command...: the command runs holding the GPU lock for its whole process; 99 = deadline
  local name=$1; shift
  local n=0
  while true; do
    [ $(now) -ge $TRAIN_DEADLINE ] && { log "$name: training deadline while waiting for the GPU lock"; return 99; }
    local r=$(rss) f=$(free_disk)
    if [ "$r" -lt $((70*GIB)) ] && [ "$f" -ge $((10*GIB)) ]; then
      flock -n -E 75 $LOCK "$@"
      local rc=$?
      if [ $rc -ne 75 ]; then
        log "$name: ran under the GPU lock (admitted at total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB), rc=$rc"
        return $rc
      fi
    fi
    [ $((n % 20)) -eq 0 ] && log "$name: waiting (total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB, or the GPU lock is busy)"
    n=$((n + 1)); sleep 30
  done
}
gpu() {
  local rc
  if ! ok_json $S2/gates/r768_path.json; then
    gpu_run r768_path env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$R/src $PY -u scripts/forward_cv.py \
      --models $L768 --workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z --sample-queries 40 \
      >> $L/r768_path.log 2>&1
    rc=$?
    RP=$(grep "Run directory:" $L/r768_path.log | tail -1 | awk '{print $3}')
    { [ $rc -eq 0 ] && [ -n "$RP" ]; } || { log "GPU_FAILED r768 path run rc=$rc"; touch $L/GPU_FAILED; return 1; }
    $PY -I $HERE/s2_gate_r768.py --path $RP >> $L/r768_path_gate.log 2>&1 || { log "GPU_FAILED r768 path gate (run kept: $RP)"; touch $L/GPU_FAILED; return 1; }
    sz=$(du -sh $RP | cut -f1)
    rm -rf $RP && del_note $RP "$sz: forward_cv.py sample run (L768 fold models, 40 queries per fold), gate r768 path passed (gates/r768_path.json); regenerable"
    log "r768 path gate passed; sample run $RP deleted ($sz)"
  fi
  if ! ok_json $S2/gates/r768.json; then
    gpu_run r768_residual env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$R/src $PY -u scripts/forward_cv.py \
      --models $L768 --workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/probes/c_strict/work/batch/res_low \
      --generated-queries --base runs/probes/gnn768/5fold/s2/l768_cv >> $L/r768_residual.log 2>&1
    rc=$?
    RR=$(grep "Run directory:" $L/r768_residual.log | tail -1 | awk '{print $3}')
    { [ $rc -eq 0 ] && [ -n "$RR" ]; } || { log "GPU_FAILED r768 residual run rc=$rc"; touch $L/GPU_FAILED; return 1; }
    echo "$RR" > $S2/gates/r768.rundir
    $PY -I $HERE/s2_gate_r768.py --residual $RR >> $L/r768_residual_gate.log 2>&1 || { log "GPU_FAILED r768 residual gate ($RR)"; touch $L/GPU_FAILED; return 1; }
    log "r768 residual gate passed ($RR)"
  fi
  touch $L/RESIDUAL_DONE
  for T in M2 C; do
    [ -f $S2/nets/$T.done ] && { log "nets $T already done"; continue; }
    tries=0
    while true; do
      log "nets $T: command: train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root runs/probes/gnn768/5fold/s2/nets"
      gpu_run nets_$T env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src \
        $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 \
        --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root runs/probes/gnn768/5fold/s2/nets \
        >> $L/nets_$T.log 2>&1
      rc=$?
      log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
      $PY scripts/probes/nnrlong/strip_test_key.py $S2/nets/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train2.log
      log "nets $T: test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
      [ $rc -eq 0 ] && { touch $S2/nets/$T.done; break; }
      [ $rc -eq 99 ] && { log "GPU_FAILED time (nets $T)"; touch $L/GPU_FAILED; return 1; }
      tries=$((tries + 1))
      [ $tries -ge 3 ] && { log "GPU_FAILED nets $T"; touch $L/GPU_FAILED; return 1; }
    done
  done
  log "NETS_DONE"
  touch $L/NETS_DONE
}

if [ ! -f $END ] || ! grep -q '^S2_TRAIN_DONE' $END; then
  rm -f $END $L/TREES_FAILED $L/GPU_FAILED
  trees &
  TP=$!
  gpu &
  GP=$!
  echo "trees $TP gpu $GP" > $L/train2.children
  log "trees subshell PID $TP, GPU subshell PID $GP"
  wait $TP; trc=$?
  wait $GP; grc=$?
  if [ $trc -eq 0 ] && [ $grc -eq 0 ] && [ -f $L/TREES_DONE ] && [ -f $L/RESIDUAL_DONE ] && [ -f $L/NETS_DONE ]; then
    echo "S2_TRAIN_DONE $(date -u +%FT%TZ)" > $END
    log "S2_TRAIN_DONE"
  else
    tfail "trees rc=$trc ($([ -f $L/TREES_FAILED ] && echo failed || echo ok)), gpu rc=$grc ($([ -f $L/GPU_FAILED ] && echo failed || echo ok))"
  fi
fi

# ---- 4. rank tables
n=0
until appendix_b_ok; do
  [ $(now) -ge $RANK_DEADLINE ] && rfail "time: appendix B with the build / reader sha256 not found"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix B (build_s4.py / read_s2.py / g4c.py sha256)"
  n=$((n + 1)); sleep 300
done
log "appendix B pins build_s4.py $(sha256sum $HERE/build_s4.py | cut -c1-16), read_s2.py $(sha256sum $HERE/read_s2.py | cut -c1-16), g4c.py $(sha256sum $HERE/g4c.py | cut -c1-16)"
build_one() {
  local k=$1 n=0
  while true; do
    [ $(now) -ge $RANK_DEADLINE ] && { log "fold $k: rank deadline before the build"; return 99; }
    local r=$(rss) f=$(free_disk)
    [ "$r" -lt $((55*GIB)) ] && [ "$f" -ge $((10*GIB)) ] && break
    [ $((n % 20)) -eq 0 ] && log "fold $k build: waiting (total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB)"
    n=$((n + 1)); sleep 30
  done
  log "fold $k: build start"
  S4_BUILD_THREADS=12 $PY -I $HERE/build_s4.py --stage build --fold $k >> $L/build_f$k.log 2>&1
  local rc=$?
  log "fold $k: build rc=$rc"
  return $rc
}
for pair in "0 1" "2 3" "4"; do
  pids=""
  for k in $pair; do
    if [ -f $S2/build/build_f$k.json ]; then log "fold $k built"; continue; fi
    build_one $k &
    pids="$pids $!"
    sleep 60
  done
  for p in $pids; do wait $p || rfail "a build of folds ($pair) failed (see logs/build_f*.log)"; done
done
$PY -I $HERE/build_s4.py --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
rm -rf $S2/dry/ranks $S2/dry/out
$PY -I $HERE/read_s2.py --make-dry $S2/dry/ranks --from build >> $L/dry_formal.log 2>&1 \
  && $PY -I $HERE/read_s2.py --dry --ranks $S2/dry/ranks --out $S2/dry/out >> $L/dry_formal.log 2>&1 \
  || rfail "formal dry run of the reader (logs/dry_formal.log)"
log "formal dry run passed"
echo "RANKS_DONE $(date -u +%FT%TZ)" > $RANKS
log "RANKS_DONE"
for k in 0 1 2 3 4; do
  t=/dev/shm/casmi_gnn768add/inputs/base_f$k/inputs.parquet
  if [ -f $t ]; then
    rm -f $t && del_note $t "RAM: S_g4's ranker input table of fold $k, sha256 in gates/inputs_f$k.json; training and rank tables done; regenerable with s2_inputs.py"
  fi
done
log "S_g4's RAM input tables deleted; driver end"
