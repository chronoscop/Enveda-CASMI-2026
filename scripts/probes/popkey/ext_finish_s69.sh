#!/bin/bash
# POPKEY registration 6.10 / appendix T: after the s69 scheduler (SCHED_PID, by PID), any alias-on run it did not finish is rerun alone (the
# run snapshot RUN_CODE, the scheduler's own command: guard, 28 threads, the same environment, under the GPU lock; partial folders kept
# aside), then, with all four ext/A_on69_<batch> complete: gates s69 (POST_CODE: identity gate 4, G-a, G-b, G-c; the answer-raised list
# written before any on-arm rank is read) -> reading s69 -> world models. A gate that stops ends the chain before any RR is read.
#     RUN_CODE=<run snapshot> POST_CODE=<gates snapshot> ON_SRC=a2557df SCHED_PID=<pid> setsid nohup bash ext_finish_s69.sh > ... 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${RUN_CODE:?}" "${POST_CODE:?}" "${ON_SRC:?}" "${SCHED_PID:?}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/ext_finish_s69.log
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
log "finish s69: PID $$, session $(ps -o sid= -p $$); waiting for the scheduler PID $SCHED_PID; runs $RUN_CODE ($(cat $RUN_CODE/COMMIT)); gates $POST_CODE ($(cat $POST_CODE/COMMIT))"
while kill -0 $SCHED_PID 2>/dev/null; do sleep 30; done
log "scheduler gone: $(grep 'all runs finished' $P/logs/ext_sched_s69.log | tail -1)"
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp [r2]=runs/probes/casmi22_exam/data/all)
complete() { [ -f $P/ext/A_on69_$1/submission_manifest.json ] && [ -f $P/ext/A_on69_$1/candidate_dump/candidates.parquet ] && [ -f $P/ext/A_on69_$1/candidate_dump_alias_off/candidates.parquet ]; }
for b in othernp r2 e180 otherlight; do
  complete $b && continue
  n=1; while [ -e $P/ext/A_on69_${b}_failed$n ]; do n=$((n + 1)); done
  for d in A_on69_$b A_on69_${b}_work; do [ -e $P/ext/$d ] && mv $P/ext/$d $P/ext/${d/A_on69_$b/A_on69_${b}_failed$n} && log "ext/$d kept aside as failed$n"; done
  log "rerun A_on69_$b (disk: $(df -h / | tail -1 | awk '{print $4}') free)"
  flock /tmp/casmi_gpu.lock env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
    CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$RUN_CODE/src \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_A_on69_$b.json 116.0 -- \
    $PY -u $RUN_CODE/scripts/probes/popkey/pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn --data-dir ${DATA[$b]} --out /root/Enveda-CASMI-2026/$P/ext/A_on69_$b \
    --threads 28 --alias outputs/datasets/casmi-popularity-alias --arms >> $P/logs/run_A_on69_$b.log 2>&1
  log "rerun A_on69_$b exit $?"
done
for b in othernp r2 e180 otherlight; do complete $b || { log "A_on69_$b incomplete: stop"; exit 1; }; done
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
