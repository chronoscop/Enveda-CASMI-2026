#!/bin/bash
# POPKEY registration 6.9 / appendix Q: after the four alias-on runs (ext_sched.py --tag s69), the gates (s69), the reading (s69) and the world
# models, from the code snapshot recorded in the registration's appendix. Waits for the scheduler (SCHED_PID).
#     CODE=<snapshot> ON_SRC=<reviewed src commit> SCHED_PID=<pid> ext_post_s69.sh
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?}" "${ON_SRC:?}" "${SCHED_PID:?}"
P=runs/probes/popkey
L=$P/logs/ext_post_s69.log
PY=/root/Enveda-CASMI-2026/.venv/bin/python
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
log "waiting for the scheduler (PID $SCHED_PID); code $CODE ($(cat $CODE/COMMIT))"
while kill -0 $SCHED_PID 2>/dev/null; do sleep 30; done
if ! grep -q "all runs finished: 4 done, 0 given up" $P/logs/ext_sched_s69.log; then log "not all four on runs finished: stop"; exit 1; fi
$PY -I $CODE/scripts/probes/popkey/ext_gates.py --tag s69 --on-name A_on69 --on-src $ON_SRC > $P/logs/ext_gates_s69.log 2>&1
rc=$?; log "gates (s69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/ext_read.py --tag s69 --on-name A_on69 > $P/logs/ext_read_s69.log 2>&1
rc=$?; log "reading (s69) exit $rc"
[ $rc -eq 0 ] || exit 1
$PY -I $CODE/scripts/probes/popkey/world.py --ext $P/ext_rr_alias_s69.parquet --out $P/world_s69.json > $P/logs/world_s69.log 2>&1
log "world models exit $?"
