#!/bin/bash
# FFADD step 2 driver (registration runs/probes/ffadd/registration.md section 2; appendix B): S_g5's inputs, four groups and rank tables.
# Re-runnable: every finished piece is skipped (fold-0 scores, the FF-L24 run, gates, input tables, network tables, tree fold models,
# built folds). Threads of this driver's processes <= 30 at any time (the machine is shared with KCPU): the GPU segment first, the trees
# (27) after it, the builds (2 x 12) after the trees.
#  0. checks: the registration's frozen prefix and sha256 file; pins5.sha256 (this step's training-side scripts, the step-1 scorer /
#     check, GNN768-ADD's and S_g's pinned scripts, the training code, the FF-L24 fold models, the production FF archives).
#  1. GPU segment (one blocking wait for /tmp/casmi_gpu.lock; /tmp/casmi_gpu_priority is created when the wait starts and removed when
#     the segment ends, also on every failure path; the lock is held for the whole segment, the CPU steps inside it included):
#     a) fold-0 FF-L24 scores: ff_score_fold.py --fold 0 with FF-LEN's fold-0 model (memfrac .40, 12 featurizing processes + 2 torch
#        threads; step 1's command) -> runs/probes/ffadd/scores/ffl24_f0; s2_ffl_cv.py --stage check0
#     b) s2_ffl_cv.py --stage assemble -> runs/probes/ffadd/s2/ffl24_cv (coverage gate against the production FF archive)
#     c) path gate: forward_cv.py --sample-queries 40 with the FF-L24 models -> s2_gate_rff.py --path; when it fails through Q4 alone:
#        the same command once more (run B) -> s2_gate_rff.py --r1 A B (GNN768-ADD's ruling R1 in its form); sample runs deleted after a pass
#     d) residual: forward_cv.py with S_g's residual arguments, the FF-L24 models and --base ffl24_cv -> s2_gate_rff.py --residual
#     e) S_g5's input tables: s2_inputs5.py --fold k (k = 0..4) -> /dev/shm/casmi_ffadd/inputs/base_f<k> (gates E0 / F1 / F2 / F3)
#     f) nets: scripts/train_nn_rankers.py --table M2 then C, seeds 0,1,2, folds 0-4, 24 epochs, OMP 8, --hot-runs hot85, --base-dumps
#        S_g5's tables, --out-root /dev/shm/casmi_ffadd/models/nets (S_g's command otherwise); after each table strip_test_key.py on its
#        history.json files (the fold-k test metric is removed unread; only nested dev is looked at)
#     every process start needs cgroup total_rss < 80 GiB and >= 10 GB free disk.
#  2. trees, CPU, after the GPU segment: H5 / HC5 = scripts/train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads 27
#     with --hot-runs = the hot85 views (73 + gfwd768_* + ffwdl_*), --base-dumps = S_g5's tables, --out-root /dev/shm/casmi_ffadd/models/
#     rankers (S_g's command, its appendix C.1.1, with only these three changed); fold-major; each start: total_rss < 80 GiB, >= 10 GB disk.
#  3. TRAIN2_END = S2_TRAIN_DONE or S2_TRAIN_FAIL <reason>.
#  4. rank tables: waits until registration.md carries appendix B with build_s5.py's, read_s5.py's and g5c.py's sha256 (and its sha256
#     file matches); build_s5.py --stage build per fold (12 threads, two folds at a time; total_rss < 80 GiB, >= 10 GB disk; network
#     predictions take the GPU lock per call, as S_g / S_g4's builds), --stage gates, the formal dry run of the reader (S_g5 := the build
#     tables' rebuilt S_g columns); RANKS_DONE (or RANKS_FAIL <reason>); then the models' small records (config / fits / history /
#     weights) are copied to s2/model_records and S_g5's RAM input tables are deleted (deletions.log; the RAM fold models are kept).
# Deadlines: training 12-08 06:00 AZ (13:00Z); rank tables 12-08 14:00 AZ (21:00Z) (the reading's is 12-08 18:00 AZ).
#   setsid nohup bash /root/wt-ffadd/scripts/probes/ffadd/s2_train5.sh >> runs/probes/ffadd/s2/logs/train2.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$R/.venv/bin/python
P=$R/runs/probes/ffadd
S2=$P/s2
L=$S2/logs
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
GIB=$((1024*1024*1024))
DISK_MIN=10000000000
RSS_MAX=$((80*GIB))
SHM=/dev/shm/casmi_ffadd
RK=$SHM/models/rankers
NT=$SHM/models/nets
HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z,runs/probes/ffadd/s2/hot85/m3_20261025T092355Z,runs/probes/ffadd/s2/hot85/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
F0RUN=runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z
FFL=0=$F0RUN,1=runs/probes/ffadd/runs/ffwd_20261206T114903Z,2=runs/probes/ffadd/runs/ffwd_20261206T141518Z,3=runs/probes/ffadd/runs/ffwd_20261206T164031Z,4=runs/probes/ffadd/runs/ffwd_20261206T190654Z
TRAIN_DEADLINE=$(date -u -d '2026-12-08T13:00:00Z' +%s)
RANK_DEADLINE=$(date -u -d '2026-12-08T21:00:00Z' +%s)
cd $R || exit 1
mkdir -p $L $S2/gates $S2/build $S2/runs $RK $NT
echo $$ > $L/train2.pid
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train2.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shmem() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc 0-9; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') else 1)" "$1" 2>/dev/null; }
del_note() { printf '%s FFADD step 2 (s2_train5.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }
res_line() { echo "total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shmem) / GIB )) GiB, free disk $(( $(free_disk) / 1000000000 )) GB"; }
pins_ok() { (cd / && sha256sum --quiet -c $HERE/pins5.sha256) >> $L/train2.log 2>&1 && $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g5c as Q
sys.exit(0 if Q.registration_ok() else 1)
PYEOF
}
appendix_b_ok() {
  $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g5c as Q
sys.exit(0 if Q.appendix_b_pins(Q.HERE / "build_s5.py", Q.HERE / "read_s5.py", Q.HERE / "g5c.py") else 1)
PYEOF
}
END=$S2/TRAIN2_END
PRIO_MINE=0
HELD=0
prio_take() { echo "FFADD step 2 driver PID $$ ($(date -u +%FT%TZ)): GPU segment (fold-0 FF-L24 scores, residual run, S_g5 networks)" > $PRIO; PRIO_MINE=1; log "priority file $PRIO written"; }
prio_drop() { if [ $PRIO_MINE -eq 1 ]; then grep -q "PID $$ " $PRIO 2> /dev/null && rm -f $PRIO; PRIO_MINE=0; log "priority file $PRIO removed"; fi; }
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
cleanup() { release_gpu; prio_drop; }
trap cleanup EXIT
trap 'log "driver got a signal; exiting (the EXIT trap releases the lock and removes the priority file)"; exit 143' TERM INT HUP
tfail() { log "S2_TRAIN_FAIL $*"; echo "S2_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; cleanup; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $S2/RANKS_FAIL; cleanup; exit 1; }
wait_res() {   # $1 what; waits for total_rss < 80 GiB and >= 10 GB free disk (fails at the training deadline)
  local n=0 r f
  while true; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: $1 had not started by 12-08 06:00 AZ"
    r=$(rss); f=$(free_disk)
    [ "$r" -lt $RSS_MAX ] && [ "$f" -ge $DISK_MIN ] && return 0
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for resources ($(res_line))"
    n=$((n + 1)); sleep 30
  done
}
acquire_gpu() {
  local n=0 u
  prio_take
  exec 9> $LOCK
  log "GPU segment: waiting for the GPU lock (blocking; $(res_line))"
  until flock -w 600 9; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: the GPU lock was not free by 12-08 06:00 AZ"
    [ $((n % 6)) -eq 0 ] && log "GPU segment: lock still busy (GPU in use $(gpu_used_mib) MiB)"
    n=$((n + 1))
  done
  HELD=1
  for i in $(seq 1 30); do
    u=$(gpu_used_mib)
    [ -z "$u" ] || [ "$u" -lt 6144 ] && break
    [ $i -eq 1 ] && log "GPU segment: lock held but the GPU shows $u MiB in use; waiting up to 30 min for it to drop below 6 GiB"
    sleep 60
  done
  log "GPU segment: GPU lock held (GPU in use $(gpu_used_mib) MiB; $(res_line))"
}
run_dir_of() { grep "Run directory:" $1 | tail -1 | awk '{print $3}'; }

log "driver start PID $$; branch ffadd $(git -C $HERE rev-parse --short HEAD) (dirty tracked files: $(git -C $HERE status --porcelain --untracked-files=no | wc -l)); s2_train5.sh $(sha256sum $0 | cut -c1-16)"
pins_ok || tfail "pins5.sha256 / registration"
log "pins ok ($(grep -c . $HERE/pins5.sha256) files); registration ok"

# ---- 1. GPU segment
gpu_segment() {
  local rc RA RB RR
  acquire_gpu
  # a) fold-0 FF-L24 scores
  if ! ok_json $P/scores/ffl24_f0/check.json; then
    wait_res "fold-0 FF-L24 scoring"
    log "fold-0 FF-L24 scoring: ff_score_fold.py --fold 0 --run $F0RUN (memfrac .40, 12 + 2 threads; $(res_line))"
    rm -rf $P/scores/ffl24_f0
    env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -I $HERE/ff_score_fold.py --fold 0 --run $F0RUN --out $P/scores/ffl24_f0 --device cuda --memfrac 0.40 --workers 12 --threads 2 \
      > $L/score_f0.log 2>&1 < /dev/null
    rc=$?
    log "fold-0 FF-L24 scoring rc=$rc: $(tail -1 $L/score_f0.log | cut -c1-200)"
    [ $rc -eq 0 ] || tfail "fold-0 FF-L24 scoring (logs/score_f0.log)"
    $PY -I $HERE/s2_ffl_cv.py --stage check0 >> $L/check_f0.log 2>&1 || tfail "fold-0 structural check (logs/check_f0.log)"
    log "fold-0 check: $(tail -1 $L/check_f0.log | cut -c1-300)"
  fi
  # b) the five-fold FF-L24 run
  if ! ok_json $S2/ffl24_cv/coverage.json; then
    wait_res "FF-L24 assembly"
    $PY -I $HERE/s2_ffl_cv.py --stage assemble >> $L/assemble.log 2>&1 || tfail "FF-L24 assembly / coverage (logs/assemble.log)"
    log "FF-L24 run assembled: $(grep -c PASS $L/assemble.log) PASS lines; $(tail -1 $L/assemble.log)"
  fi
  # c) path gate
  if ! ok_json $S2/gates/rffl_path.json; then
    wait_res "path run A"
    env CASMI_RUNS_DIR=$S2/runs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$R/src $PY -u scripts/forward_cv.py \
      --models $FFL --workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z --sample-queries 40 \
      > $L/path_A.log 2>&1 < /dev/null
    rc=$?; RA=$(run_dir_of $L/path_A.log)
    { [ $rc -eq 0 ] && [ -n "$RA" ]; } || tfail "path run A rc=$rc (logs/path_A.log)"
    if $PY -I $HERE/s2_gate_rff.py --path $RA >> $L/path_gate.log 2>&1; then
      log "path gate passed (run A $RA)"
    else
      $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('q4_only_failure') else 1)" $S2/gates/rffl_path.json \
        || tfail "path gate failed beyond Q4 (run kept: $RA; gates/rffl_path.json)"
      log "path gate failed through Q4 alone: run B of the same command, then the R1-form rule"
      wait_res "path run B"
      env CASMI_RUNS_DIR=$S2/runs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$R/src $PY -u scripts/forward_cv.py \
        --models $FFL --workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z --sample-queries 40 \
        > $L/path_B.log 2>&1 < /dev/null
      rc=$?; RB=$(run_dir_of $L/path_B.log)
      { [ $rc -eq 0 ] && [ -n "$RB" ]; } || tfail "path run B rc=$rc (logs/path_B.log)"
      $PY -I $HERE/s2_gate_rff.py --r1 $RA $RB >> $L/path_gate.log 2>&1 || tfail "path gate, R1 form, failed (runs kept: $RA $RB)"
      log "path gate passed in the R1 form (runs $RA, $RB)"
      sz=$(du -sh $RB | cut -f1); rm -rf $RB && del_note $RB "$sz: forward_cv.py sample run B (FF-L24 fold models, 40 queries per fold), path gate passed in the R1 form (gates/rffl_path.json); regenerable"
    fi
    sz=$(du -sh $RA | cut -f1); rm -rf $RA && del_note $RA "$sz: forward_cv.py sample run (FF-L24 fold models, 40 queries per fold), path gate passed (gates/rffl_path.json); regenerable"
  fi
  # d) residual run
  if ! ok_json $S2/gates/rffl.json; then
    wait_res "residual run"
    env CASMI_RUNS_DIR=$S2/runs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$R/src $PY -u scripts/forward_cv.py \
      --models $FFL --workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/probes/c_strict/work/batch/res_low \
      --generated-queries --base runs/probes/ffadd/s2/ffl24_cv > $L/residual.log 2>&1 < /dev/null
    rc=$?; RR=$(run_dir_of $L/residual.log)
    { [ $rc -eq 0 ] && [ -n "$RR" ]; } || tfail "residual run rc=$rc (logs/residual.log)"
    echo "$RR" > $S2/gates/rffl.rundir
    $PY -I $HERE/s2_gate_rff.py --residual $RR >> $L/residual_gate.log 2>&1 || tfail "residual gate ($RR; logs/residual_gate.log)"
    log "residual gate passed ($RR)"
  fi
  # e) S_g5's input tables
  for k in 0 1 2 3 4; do
    wait_res "input table fold $k"
    $PY -I $HERE/s2_inputs5.py --fold $k >> $L/inputs.log 2>&1 || tfail "S_g5 input table of fold $k (logs/inputs.log)"
  done
  ok_json $S2/gates/hot85.json || tfail "the hot85 views' record"
  log "inputs: five S_g5 tables present and equal to their records ($(res_line))"
  # f) nets
  for T in M2 C; do
    [ -f $NT/$T.done ] && { log "nets $T already done"; continue; }
    local tries=0
    while true; do
      wait_res "nets $T"
      log "nets $T: command: train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT ($(res_line))"
      env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src \
        $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 \
        --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT \
        >> $L/nets_$T.log 2>&1 < /dev/null
      rc=$?
      log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
      $PY scripts/probes/nnrlong/strip_test_key.py $NT/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train2.log
      log "nets $T: test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
      [ $rc -eq 0 ] && { touch $NT/$T.done; break; }
      tries=$((tries + 1))
      [ $tries -ge 3 ] && tfail "nets $T (logs/nets_$T.log)"
    done
  done
  log "NETS_DONE"
  release_gpu
  prio_drop
  log "GPU segment done"
}

# ---- 2. trees
trees() {
  local k run arm s d cargs tries rc
  for k in 0 1 2 3 4; do
    for run in base:0 base:1 base:2 C:0 C:1 C:2; do
      arm=${run%:*}; s=${run#*:}
      d=$RK/hot_${arm}_s$s
      if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then continue; fi
      cargs=""
      [ "$arm" = "C" ] && cargs="--c-dumps $CD"
      tries=0
      while true; do
        wait_res "trees hot_${arm}_s$s fold $k"
        log "trees hot_${arm}_s$s fold $k: start ($(res_line))"
        PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $arm --seed $s --folds $k --threads 27 --hot-runs $HOT \
          --m1-run $M1 --base-dumps $BASE $cargs --out-root $RK >> $L/trees_${arm}_s$s.log 2>&1 < /dev/null
        rc=$?
        log "trees hot_${arm}_s$s fold $k: rc=$rc"
        [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
        tries=$((tries + 1))
        [ $tries -ge 2 ] && tfail "trees hot_${arm}_s$s fold $k (logs/trees_${arm}_s$s.log)"
      done
    done
    log "trees fold $k: six models done"
  done
  log "TREES_DONE"
}

if [ ! -f $END ] || ! grep -q '^S2_TRAIN_DONE' $END; then
  rm -f $END
  if [ -f $NT/M2.done ] && [ -f $NT/C.done ] && ok_json $S2/gates/rffl.json && ok_json $S2/gates/hot85.json; then
    for k in 0 1 2 3 4; do $PY -I $HERE/s2_inputs5.py --fold $k >> $L/inputs.log 2>&1 || tfail "S_g5 input table of fold $k (rerun)"; done
    log "GPU segment already done; inputs present"
  else
    gpu_segment
  fi
  pins_ok || tfail "pins5.sha256 changed during the GPU segment"
  trees
  pins_ok || tfail "pins5.sha256 changed during the trees"
  echo "S2_TRAIN_DONE $(date -u +%FT%TZ)" > $END
  log "S2_TRAIN_DONE"
fi

# ---- 4. rank tables
n=0
until appendix_b_ok; do
  [ $(now) -ge $RANK_DEADLINE ] && rfail "time: appendix B with the build / reader sha256 not found"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix B (build_s5.py / read_s5.py / g5c.py sha256)"
  n=$((n + 1)); sleep 300
done
log "appendix B pins build_s5.py $(sha256sum $HERE/build_s5.py | cut -c1-16), read_s5.py $(sha256sum $HERE/read_s5.py | cut -c1-16), g5c.py $(sha256sum $HERE/g5c.py | cut -c1-16)"
pins_ok || rfail "pins5.sha256 / registration before the build"
for k in 0 1 2 3 4; do $PY -I $HERE/s2_inputs5.py --fold $k >> $L/inputs.log 2>&1 || rfail "S_g5 input table of fold $k before the build"; done
build_one() {
  local k=$1 n=0
  while true; do
    [ $(now) -ge $RANK_DEADLINE ] && { log "fold $k: rank deadline before the build"; return 99; }
    local r=$(rss) f=$(free_disk)
    [ "$r" -lt $RSS_MAX ] && [ "$f" -ge $DISK_MIN ] && break
    [ $((n % 20)) -eq 0 ] && log "fold $k build: waiting ($(res_line))"
    n=$((n + 1)); sleep 30
  done
  log "fold $k: build start ($(res_line))"
  S5_BUILD_THREADS=12 $PY -I $HERE/build_s5.py --stage build --fold $k >> $L/build_f$k.log 2>&1 < /dev/null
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
  bad=0
  for p in $pids; do wait $p || bad=1; done
  [ $bad -eq 0 ] || rfail "a build of folds ($pair) failed (see logs/build_f*.log)"
done
$PY -I $HERE/build_s5.py --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
rm -rf $S2/dry/ranks $S2/dry/out
$PY -I $HERE/read_s5.py --make-dry $S2/dry/ranks --from build >> $L/dry_formal.log 2>&1 \
  && $PY -I $HERE/read_s5.py --dry --ranks $S2/dry/ranks --out $S2/dry/out >> $L/dry_formal.log 2>&1 \
  || rfail "formal dry run of the reader (logs/dry_formal.log)"
log "formal dry run passed"
mkdir -p $S2/model_records
for d in $RK/hot_*_s* $NT/*_s*; do
  [ -d $d ] || continue
  t=$S2/model_records/$(basename $(dirname $d))/$(basename $d)
  mkdir -p $t
  for f in config.json fits.json history.json weights.parquet; do [ -f $d/$f ] && cp -p $d/$f $t/; done
done
log "model records copied to s2/model_records ($(find $S2/model_records -type f | wc -l) files)"
echo "RANKS_DONE $(date -u +%FT%TZ)" > $S2/RANKS_DONE
log "RANKS_DONE"
for k in 0 1 2 3 4; do
  t=$SHM/inputs/base_f$k/inputs.parquet
  if [ -f $t ]; then
    rm -f $t && del_note $t "RAM: S_g5's ranker input table of fold $k, sha256 in s2/gates/inputs5_f$k.json; training and rank tables done; regenerable with s2_inputs5.py"
  fi
done
log "S_g5's RAM input tables deleted (the RAM fold models in $SHM/models are kept for the main session); driver end"
