#!/bin/bash
# POPKEY registration appendix V: B' on the external sets, the gated final B (casmi-v3-v16sv high, casmi-v3-x17c low, s* >= .8) with the
# popularity alias and each branch's same-run official-key table (--arms), four batches (ext/B_on69_<batch>), at most two GPU lanes under the
# shared GPU lock (ext_sched.py; control file logs/ext_sched_control.json); then, only when all four runs are complete, the gates
# (ext_gates_b.py; the answer-raised list before any B' rank is read) -> reading (ext_read_b.py) -> world models (world.py). A gate that
# stops ends the chain before any RR is read.
#   - Disk: below 15 GB free no new lane starts (max_lanes 0 in the control file; the running lanes finish) and the chain stops, logged,
#     for the main session. A finished branch's work folder (<run>_work_s_star / _high / _low: its library copy, regenerable, read by
#     nothing after the branch) is deleted while the run goes on, logged in deletions.log; nothing else is deleted.
#   - A run the scheduler gives up is rerun alone (the scheduler's command) as soon as a lane is free; its partial folders kept aside.
#     CODE=<snapshot> ON_SRC=a2557df setsid nohup bash $CODE/scripts/probes/popkey/ext_chain_B69.sh > runs/probes/popkey/logs/ext_chain_B69.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?}" "${ON_SRC:?}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/ext_chain_B69.log
STATE=$P/logs/ext_sched_B69.json
CONTROL=$P/logs/ext_sched_control.json
HIGH=outputs/bundles/casmi-v3-v16sv
LOW=outputs/bundles/casmi-v3-x17c
BATCHES="othernp r2 e180 otherlight"
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp [r2]=runs/probes/casmi22_exam/data/all)
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
complete() {   # the run's own completion markers, both branches
  local d=$P/ext/B_on69_$1
  [ -f $P/ext/run_B_on69_$1.json ] && [ -f $d/submission_manifest.json ] && grep -q '"exit": 0' $P/logs/guard_B_on69_$1.json 2>/dev/null || return 1
  for br in high low; do
    [ -f $d/branch_$br/submission_manifest.json ] && [ -f $d/branch_$br/candidate_dump/candidates.parquet ] \
      && [ -f $d/branch_$br/candidate_dump_alias_off/candidates.parquet ] || return 1
  done
}
pause_lanes() {
  $PY -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); c['max_lanes']=0; open(p,'w').write(json.dumps(c))" $CONTROL
  log "disk $(free_gb) GB free < 15 GB: no new lane (max_lanes 0 in $CONTROL); the running lanes finish; chain stopped for the main session"
}
clean_finished_branches() {   # a finished branch's work folder: regenerable, read by nothing after the branch
  for b in $BATCHES; do
    local d=$P/ext/B_on69_$b
    for part in s_star high low; do
      local w=$P/ext/B_on69_${b}_work_$part done=
      [ -d $w ] || continue
      if [ $part = s_star ]; then [ -f $d/s_star/s_star.csv ] && done=1; else [ -f $d/branch_$part/submission_manifest.json ] && done=1; fi
      [ -n "$done" ] || continue
      size=$(du -sh $w | cut -f1)
      rm -rf -- "/root/Enveda-CASMI-2026/$w" && log "deleted $w ($size, the finished $part step's work folder)" \
        && printf '%s\n' "2026-$(TZ=America/Phoenix date +%m-%d\ %H:%M) AZ	POPKEY B69: deleted $w ($size: the work folder, a library copy, of the finished $part step of a running B' external run; regenerable, read by nothing after the step)" >> /root/Enveda-CASMI-2026/deletions.log
    done
  done
}
log "chain B69: code $CODE ($(cat $CODE/COMMIT)), on-run src $ON_SRC; PID $$, session $(ps -o sid= -p $$); disk $(free_gb) GB free"
for b in $BATCHES; do
  [ -e $P/ext/B_on69_$b ] && { log "ext/B_on69_$b exists: stop"; exit 1; }
done
[ "$(free_gb)" -lt 15 ] && { log "disk $(free_gb) GB free < 15 GB: not started"; exit 3; }
flock /tmp/casmi_gpu.lock env CODE=$CODE $PY -u $CODE/scripts/probes/popkey/ext_sched.py --bundle $HIGH --gated-low $LOW --arms on --on-name B_on69 \
  --tag B69 --gates none >> $P/logs/ext_sched_B69.out 2>&1 &
SCHED_PID=$!
log "scheduler started (flock PID $SCHED_PID)"
RERUN_PID=
while true; do
  sleep 30
  clean_finished_branches
  sched_alive=0; kill -0 $SCHED_PID 2>/dev/null && sched_alive=1
  [ "$(free_gb)" -lt 15 ] && { pause_lanes; wait; exit 3; }
  if [ -z "$RERUN_PID" ]; then
    todo=
    if [ $sched_alive -eq 0 ]; then
      for b in $BATCHES; do complete $b || todo="$todo $b"; done
    else   # only what the scheduler gave up, and only with a lane free
      lane_free=$($PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(int(not s['queue'] and len(s['running']) <= 1))" $STATE 2>/dev/null || echo 0)
      if [ "$lane_free" = 1 ]; then
        for b in $($PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(' '.join(f['name'].split('_')[-1] for f in s['failed']))" $STATE 2>/dev/null); do
          complete $b || { grep -q "B_on69_$b FAILED.*given up" $P/logs/ext_sched_B69.log && todo="$todo $b"; }
        done
      fi
    fi
    todo=$(echo $todo | tr ' ' '\n' | sort -u | head -1)
    if [ -n "$todo" ]; then
      b=$todo
      for d in B_on69_$b B_on69_${b}_work B_on69_${b}_work_s_star B_on69_${b}_work_high B_on69_${b}_work_low; do
        [ -e $P/ext/$d ] && { n=1; while [ -e $P/ext/${d}_failed$n ]; do n=$((n + 1)); done; mv $P/ext/$d $P/ext/${d}_failed$n; log "ext/$d kept aside as ${d}_failed$n"; }
      done
      LOCK=(flock /tmp/casmi_gpu.lock)
      kill -0 $SCHED_PID 2>/dev/null && LOCK=()   # the scheduler holds the lock: this run is its second lane
      log "rerun B_on69_$b (28 threads; disk $(free_gb) GB free; ${LOCK[*]:-inside the lock of the scheduler})"
      "${LOCK[@]}" env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
        CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_B_on69_$b.json 116.0 -- \
        $PY -u $CODE/scripts/probes/popkey/pipe_run.py --bundle $HIGH --gated-low $LOW --data-dir ${DATA[$b]} \
        --out /root/Enveda-CASMI-2026/$P/ext/B_on69_$b --threads 28 --alias outputs/datasets/casmi-popularity-alias --arms \
        >> $P/logs/run_B_on69_$b.log 2>&1 &
      RERUN_PID=$!; RERUN_BATCH=$b
    fi
  elif ! kill -0 $RERUN_PID 2>/dev/null; then
    wait $RERUN_PID; log "rerun B_on69_$RERUN_BATCH exit $?"
    complete $RERUN_BATCH || { log "B_on69_$RERUN_BATCH still incomplete after its rerun: stop"; exit 1; }
    RERUN_PID=
  fi
  if [ $sched_alive -eq 0 ] && [ -z "$RERUN_PID" ]; then
    missing=; for b in $BATCHES; do complete $b || missing="$missing $b"; done
    [ -z "$missing" ] && break
    [ -n "$todo" ] || { log "scheduler gone, runs incomplete:$missing: stop"; exit 1; }
  fi
done
clean_finished_branches
for b in $BATCHES; do complete $b || { log "B_on69_$b incomplete (run json / manifests / branch dumps / guard exit): gates not started"; exit 1; }; done
log "all four B' runs complete; scheduler: $(grep 'all runs finished' $P/logs/ext_sched_B69.log | tail -1)"
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -I $CODE/scripts/probes/popkey/ext_gates_b.py --tag B69 --on-name B_on69 --on-src $ON_SRC > $P/logs/ext_gates_B69.log 2>&1
rc=$?; log "gates (B69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/ext_read_b.py --tag B69 --on-name B_on69 > $P/logs/ext_read_B69.log 2>&1
rc=$?; log "reading (B69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/world.py --ext $P/ext_rr_alias_B69.parquet --out $P/world_B69.json > $P/logs/world_B69.log 2>&1
log "world models exit $?"
