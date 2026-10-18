#!/bin/bash
# Blend equivalence check (the submission's blended M3 path against the blended CV ranks), started once the k_p 200 gate
# chain (screen kp200g) has finished, so that it gets the whole machine.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "\.kp200g"; do sleep 120; done
log "blend equivalence check: v16 + split seed 0 with v17 seed 0, weight 0.5"
python -u scripts/check_m3_equivalence.py runs/m3_20261017T112800Z --blend-run runs/m3_20261016T213118Z_3 --blend-weight 0.5 \
  --reference runs/probes/blend/m3_20261017T112800Z_x_m3_20261016T213118Z_3_w0.5 --per-stratum 50 > runs/logs/blend_eq_m3.log 2>&1
echo "exit $?" >> runs/logs/blend_eq_m3.log
log "blend equivalence check done: $(grep -E '^OK|differs' runs/logs/blend_eq_m3.log | head -1)"
