#!/bin/bash
# POPKEY P2, final A only (registration section 6.3; B' follows 6.4 later): the external batches of runs/z1_deploy_checks/r4 and
# casmi22_exam, each with the alias off and on, the same reviewed code (this checkout's src), bundle and session. Two lanes in
# parallel under one hold of the shared GPU lock (each pipeline ~9 GB of GPU memory, 25-45 GB of RSS), 20 threads each (CPU budget 40),
# every run under the container-memory guard (total_rss <= 105 GB). Then the gates (the answer-raised list first) and the reading.
cd /root/Enveda-CASMI-2026 || exit 1
P=runs/probes/popkey
L=$P/logs/ext_chain_p2.log
PY=/root/Enveda-CASMI-2026/.venv/bin/python
RUN=/root/wt-popkey/scripts/probes/popkey/pipe_run.py
ALIAS=outputs/datasets/casmi-popularity-alias
A=outputs/bundles/casmi-v3-s3t17c-nn
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
  CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=20
data() { case $1 in r2) echo runs/probes/casmi22_exam/data/all;; *) echo data/external_val/v2_$1;; esac; }
step() {   # step <name> <args...>
  local name=$1; shift
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name start" >> $L
  $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_$name.json 105 -- env PYTHONPATH=/root/wt-popkey/src $PY -u $RUN "$@" > $P/logs/run_$name.log 2>&1
  local rc=$?
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name exit $rc" >> $L
  return $rc
}
lane_off() { for b in e180 otherlight othernp r2; do step A_off_$b --bundle $A --data-dir $(data $b) --out $P/ext/A_off_$b --threads $T --dump || return 1; done; }
lane_on() { for b in e180 otherlight othernp r2; do step A_on_$b --bundle $A --data-dir $(data $b) --out $P/ext/A_on_$b --threads $T --alias $ALIAS --arms || return 1; done; }
run_lanes() { lane_off & local a=$!; lane_on & local b=$!; wait $a; local ra=$?; wait $b; local rb=$?; return $((ra + rb)); }
export -f step lane_off lane_on run_lanes data
export P L PY RUN ALIAS A T
flock /tmp/casmi_gpu.lock bash -c run_lanes || { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] a run failed" >> $L; exit 1; }
cd /root/wt-popkey || exit 1
$PY -I scripts/probes/popkey/ext_gates.py > /root/Enveda-CASMI-2026/$P/logs/ext_gates.log 2>&1 || { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] gates stopped" >> /root/Enveda-CASMI-2026/$L; exit 1; }
$PY -I scripts/probes/popkey/ext_read.py > /root/Enveda-CASMI-2026/$P/logs/ext_read.log 2>&1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] P2 done (exit $?)" >> /root/Enveda-CASMI-2026/$L
