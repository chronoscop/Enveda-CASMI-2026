#!/bin/bash
# POPKEY registration 6.9 / appendix Q, step 3 (after the review of the 6.9 diff): the local smoke of the revised code, alone on the GPU
# (final A, 20 molecules, alias on with the in-run official-key table), then smoke_check.py (three activity numbers > 0, the on arm's
# pi-hat / o_gen equal to the same run's official-key record, its offset on the batch's generated rows only, first place 20 / 20).
#     CODE=<snapshot of the reviewed commit> setsid nohup bash $CODE/scripts/probes/popkey/smoke_s69.sh > runs/probes/popkey/logs/smoke_s69.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?CODE must name the code snapshot}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/smoke_s69.log
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
log "smoke s69: code $CODE ($(cat $CODE/COMMIT)); PID $$, session $(ps -o sid= -p $$)"
[ -e $P/smoke/A_s69 ] && { log "smoke/A_s69 exists: stop"; exit 1; }
flock /tmp/casmi_gpu.lock env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
  CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_smoke_A_s69.json 108 -- \
  $PY -u $CODE/scripts/probes/popkey/pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn --data-dir data/raw --out $P/smoke/A_s69 \
  --smoke 20 --threads 36 --alias outputs/datasets/casmi-popularity-alias --arms > $P/logs/run_smoke_A_s69.log 2>&1
log "smoke exit $?"
$PY -I $CODE/scripts/probes/popkey/smoke_check.py $P/smoke/A_s69 > $P/logs/smoke_check_s69.log 2>&1
log "smoke check exit $? ($P/smoke/A_s69/smoke_check.json)"
