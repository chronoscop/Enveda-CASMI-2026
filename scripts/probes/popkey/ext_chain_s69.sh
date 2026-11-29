#!/bin/bash
# POPKEY registration 6.9 / appendix Q, step 4 (after the smoke): the four alias-on runs of the revised code in arms mode (ext/A_on69_<batch>;
# the earlier ext/A_on_<batch> stay sealed), at most two GPU lanes under the shared GPU lock (ext_sched.py; control file
# logs/ext_sched_control.json), the four off runs reused; then ext_post_s69.sh: gates (s69: identity gate 4, the list regenerated before any
# on-arm rank is read) -> reading (s69) -> world models.
#     CODE=<snapshot of the reviewed commit> ON_SRC=<its src commit> setsid nohup bash $CODE/scripts/probes/popkey/ext_chain_s69.sh \
#         > runs/probes/popkey/logs/ext_chain_s69.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?CODE must name the code snapshot}" "${ON_SRC:?ON_SRC must name the reviewed src commit}"
P=runs/probes/popkey
PY=/root/Enveda-CASMI-2026/.venv/bin/python
L=$P/logs/ext_chain_s69.log
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $*" >> $L; }
log "chain s69: code $CODE ($(cat $CODE/COMMIT)), on-run src $ON_SRC; PID $$, session $(ps -o sid= -p $$)"
for b in e180 otherlight othernp r2; do
  [ -e $P/ext/A_on69_$b ] && { log "ext/A_on69_$b exists: stop"; exit 1; }
done
flock /tmp/casmi_gpu.lock env CODE=$CODE $PY -u $CODE/scripts/probes/popkey/ext_sched.py --arms on --on-name A_on69 --tag s69 --gates none \
  >> $P/logs/ext_sched_s69.out 2>&1 &
SCHED=$!
log "scheduler started (flock PID $SCHED); the post chain waits for it"
CODE=$CODE ON_SRC=$ON_SRC SCHED_PID=$SCHED bash $CODE/scripts/probes/popkey/ext_post_s69.sh
log "post chain exit $?"
