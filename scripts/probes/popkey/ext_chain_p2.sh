#!/bin/bash
# POPKEY P2, final A only (registration runs/probes/popkey/adoption_decisions.md section 6.3; B' follows 6.4 later): the eight external
# runs (v2 e180 / otherlight / othernp and R2, alias off and on) of one code snapshot, under one hold of the shared GPU lock, scheduled as
# parallel lanes by ext_sched.py within the coordinator's limits (RSS <= 115 GB, CPU <= 56, the 4090's 24 GB), then ext_gates.py. The
# reading (ext_read.py) waits for the reviewer.
#     CODE=<snapshot: git archive <commit> src scripts/probes/popkey, plus a COMMIT file> ext_chain_p2.sh
cd /root/Enveda-CASMI-2026 || exit 1
: "${CODE:?CODE must name the code snapshot}"
P=runs/probes/popkey
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] P2 chain: code $CODE ($(cat $CODE/COMMIT 2>/dev/null)), waiting for the GPU lock" >> $P/logs/ext_chain_p2.log
flock /tmp/casmi_gpu.lock env CODE=$CODE /root/Enveda-CASMI-2026/.venv/bin/python -u $CODE/scripts/probes/popkey/ext_sched.py >> $P/logs/ext_sched.out 2>&1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] P2 chain exit $?" >> $P/logs/ext_chain_p2.log
