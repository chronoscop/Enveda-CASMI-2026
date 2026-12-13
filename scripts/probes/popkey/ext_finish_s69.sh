#!/bin/bash
# POPKEY registration 6.10 / appendix T: the s69 alias-on runs to the end, then the gates, the reading and the world models.
#   1. A run the s69 scheduler (SCHED_PID) gave up (6.10 incident: the full disk) is rerun with the run snapshot RUN_CODE and the
#      scheduler's own command (guard 116 GB, 28 threads, the same environment) as soon as a lane is free: the scheduler gone, or its
#      queue empty with at most one run left (never more than two lanes). Under the GPU lock once the scheduler has released it.
#   2. Disk: below 10 GB free, no new lane starts (the control file's max_lanes goes to 0; the scheduler finishes its running lanes) and
#      the chain stops, logged: the main session decides. Nothing else is deleted here.
#   3. Only when all four ext/A_on69_<batch> are complete (run_A_on69_<batch>.json, submission_manifest.json, both candidate dumps,
#      guard exit 0) do the gates s69 (POST_CODE: identity gate 4, G-a, G-b, G-c; the answer-raised list before any on-arm rank is
#      read) -> reading s69 -> world models run; a missing run or a stopping gate ends the chain, logged, before any RR is read.
#     RUN_CODE=<run snapshot> POST_CODE=<gates snapshot> ON_SRC=a2557df SCHED_PID=<pid> setsid nohup bash ext_finish_s69.sh > ... 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${RUN_CODE:?}" "${POST_CODE:?}" "${ON_SRC:?}" "${SCHED_PID:?}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/ext_finish_s69.log
STATE=$P/logs/ext_sched_s69.json
CONTROL=$P/logs/ext_sched_control.json
BATCHES="othernp r2 e180 otherlight"
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp [r2]=runs/probes/casmi22_exam/data/all)
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
complete() {   # the run's own completion markers
  local d=$P/ext/A_on69_$1
  [ -f $P/ext/run_A_on69_$1.json ] && [ -f $d/submission_manifest.json ] && [ -f $d/candidate_dump/candidates.parquet ] \
    && [ -f $d/candidate_dump_alias_off/candidates.parquet ] && grep -q '"exit": 0' $P/logs/guard_A_on69_$1.json 2>/dev/null
}
pause_lanes() {
  $PY -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); c['max_lanes']=0; open(p,'w').write(json.dumps(c))" $CONTROL
  log "disk $(free_gb) GB free < 10 GB: no new lane (max_lanes 0 in $CONTROL); the running lanes finish; chain stopped for the main session"
}
log "finish s69: PID $$, session $(ps -o sid= -p $$); scheduler PID $SCHED_PID; runs $RUN_CODE ($(cat $RUN_CODE/COMMIT)); gates $POST_CODE ($(cat $POST_CODE/COMMIT)); disk $(free_gb) GB free"
RERUN_PID=
while true; do
  sched_alive=0; kill -0 $SCHED_PID 2>/dev/null && sched_alive=1
  [ "$(free_gb)" -lt 10 ] && { pause_lanes; wait; exit 3; }
  if [ -z "$RERUN_PID" ]; then
    todo=
    if [ $sched_alive -eq 0 ]; then
      for b in $BATCHES; do complete $b || todo="$todo $b"; done
    else   # only what the scheduler gave up (its state file), and only with a lane free
      lane_free=$($PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(int(not s['queue'] and len(s['running']) <= 1))" $STATE 2>/dev/null || echo 0)
      if [ "$lane_free" = 1 ]; then
        for b in $($PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(' '.join(f['name'].split('_')[-1] for f in s['failed']))" $STATE); do
          complete $b || { kill -0 $SCHED_PID 2>/dev/null && grep -q "A_on69_$b FAILED.*given up" $P/logs/ext_sched_s69.log && todo="$todo $b"; }
        done
      fi
    fi
    todo=$(echo $todo | tr ' ' '\n' | sort -u | head -1)
    if [ -n "$todo" ]; then
      b=$todo
      for d in A_on69_$b A_on69_${b}_work; do
        [ -e $P/ext/$d ] && { n=1; while [ -e $P/ext/${d}_failed$n ]; do n=$((n + 1)); done; mv $P/ext/$d $P/ext/${d}_failed$n; log "ext/$d kept aside as ${d}_failed$n"; }
      done
      LOCK=(flock /tmp/casmi_gpu.lock)
      kill -0 $SCHED_PID 2>/dev/null && LOCK=()   # the scheduler holds the lock: this run is its second lane
      log "rerun A_on69_$b (28 threads; disk $(free_gb) GB free; ${LOCK[*]:-inside the lock of the scheduler})"
      "${LOCK[@]}" env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
        CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$RUN_CODE/src \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_A_on69_$b.json 116.0 -- \
        $PY -u $RUN_CODE/scripts/probes/popkey/pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn --data-dir ${DATA[$b]} \
        --out /root/Enveda-CASMI-2026/$P/ext/A_on69_$b --threads 28 --alias outputs/datasets/casmi-popularity-alias --arms \
        >> $P/logs/run_A_on69_$b.log 2>&1 &
      RERUN_PID=$!; RERUN_BATCH=$b
    fi
  elif ! kill -0 $RERUN_PID 2>/dev/null; then
    wait $RERUN_PID; log "rerun A_on69_$RERUN_BATCH exit $?"
    complete $RERUN_BATCH || { log "A_on69_$RERUN_BATCH still incomplete after its rerun: stop"; exit 1; }
    RERUN_PID=
  fi
  if [ $sched_alive -eq 0 ] && [ -z "$RERUN_PID" ]; then
    missing=; for b in $BATCHES; do complete $b || missing="$missing $b"; done
    [ -z "$missing" ] && break
    [ -n "$todo" ] || { log "scheduler gone, runs incomplete:$missing: stop"; exit 1; }
  fi
  sleep 30
done
for b in $BATCHES; do complete $b || { log "A_on69_$b incomplete (run json / manifest / dumps / guard exit): gates not started"; exit 1; }; done
log "all four on runs complete ($(for b in $BATCHES; do printf '%s ' $b; done)); scheduler: $(grep 'all runs finished' $P/logs/ext_sched_s69.log | tail -1)"
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -I $POST_CODE/scripts/probes/popkey/ext_gates.py --tag s69 --on-name A_on69 --on-src $ON_SRC > $P/logs/ext_gates_s69.log 2>&1
rc=$?; log "gates (s69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $POST_CODE/scripts/probes/popkey/ext_read.py --tag s69 --on-name A_on69 > $P/logs/ext_read_s69.log 2>&1
rc=$?; log "reading (s69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $POST_CODE/scripts/probes/popkey/world.py --ext $P/ext_rr_alias_s69.parquet --out $P/world_s69.json > $P/logs/world_s69.log 2>&1
log "world models exit $?"
