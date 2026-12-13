#!/bin/bash
# POPKEY registration appendix V (6.4 item 3): the local smoke of B' on the deployment bundles (casmi-v3-v16sv-c22 high, casmi-v3-x17c-c22
# low, gate s* >= .8; the placeholder's 20 smoke molecules, 10 per branch, each branch asserting the alias), alone on the GPU: an arms run
# (each branch's same-run official-key table) and a deployment run (no arms), then smoke_check_b.py.
#     CODE=<snapshot> setsid nohup bash $CODE/scripts/probes/popkey/smoke_B69.sh > runs/probes/popkey/logs/smoke_B69.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?CODE must name the code snapshot}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/smoke_B69.log
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
log "smoke B69: code $CODE ($(cat $CODE/COMMIT)); PID $$, session $(ps -o sid= -p $$); disk $(free_gb) GB free"
for out in B_s69 B_s69_dep; do
  [ -e $P/smoke/$out ] && { log "smoke/$out exists: stop"; exit 1; }
done
for out in B_s69 B_s69_dep; do
  [ "$(free_gb)" -lt 15 ] && { log "disk $(free_gb) GB free < 15 GB: stop before smoke/$out"; exit 3; }
  extra=(); [ $out = B_s69 ] && extra=(--arms)
  flock /tmp/casmi_gpu.lock env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
    CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_smoke_$out.json 108 -- \
    $PY -u $CODE/scripts/probes/popkey/pipe_run.py --bundle outputs/bundles/casmi-v3-v16sv-c22 --gated-low outputs/bundles/casmi-v3-x17c-c22 \
    --data-dir data/raw --out $P/smoke/$out --smoke 20 --threads 36 --alias outputs/datasets/casmi-popularity-alias "${extra[@]}" \
    > $P/logs/run_smoke_$out.log 2>&1
  log "smoke $out exit $?"
done
$PY -I $CODE/scripts/probes/popkey/smoke_check_b.py $P/smoke/B_s69 $P/smoke/B_s69_dep > $P/logs/smoke_check_B69.log 2>&1
log "smoke check exit $? ($P/smoke/B_s69/smoke_check_b.json)"
