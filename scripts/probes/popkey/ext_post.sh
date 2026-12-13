#!/bin/bash
# POPKEY P2 / P1 after the external runs (registration runs/probes/popkey/adoption_decisions.md 6.8 M5): the revised gates, the reading
# and the world models, from the code snapshot of the commit recorded in the registration's appendix. Waits for the scheduler (SCHED_PID)
# to finish; the scheduler's own call of the pre-6.8 gates (untagged ext_gates.json / raised.parquet) is superseded by these (tag s68).
#     CODE=<snapshot> SCHED_PID=<pid> ext_post.sh
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?}" "${SCHED_PID:?}"
P=runs/probes/popkey
L=$P/logs/ext_post.log
PY=/root/Enveda-CASMI-2026/.venv/bin/python
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] waiting for the scheduler (PID $SCHED_PID); code $CODE ($(cat $CODE/COMMIT))" >> $L
while kill -0 $SCHED_PID 2>/dev/null; do sleep 30; done
if ! grep -q "all runs finished: 8 done" $P/logs/ext_sched.log; then echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] not all eight runs finished: stop" >> $L; exit 1; fi
$PY -I $CODE/scripts/probes/popkey/ext_gates.py --tag s68 > $P/logs/ext_gates_s68.log 2>&1
rc=$?; echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] gates (s68) exit $rc" >> $L
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/ext_read.py --tag s68 > $P/logs/ext_read_s68.log 2>&1
rc=$?; echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] reading (s68) exit $rc" >> $L
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/world.py > $P/logs/world.log 2>&1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] world models exit $?" >> $L
