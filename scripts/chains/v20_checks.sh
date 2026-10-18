#!/bin/bash
# v20 = blend + post-hoc veto (docs/experiments.md 2026-10-18 12:20 UTC): the submission path's M3 ranks with the veto against the
# vetoed blended CV ranks (equivalence), and the local dry run of the bundle, in parallel.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "v20 checks: equivalence (blend + veto) and dry run"
(python -u scripts/check_m3_equivalence.py runs/m3_20261017T112800Z --blend-run runs/m3_20261016T213118Z_3 --blend-weight 0.5 \
  --reference runs/probes/blend/m3_20261017T112800Z_x_m3_20261016T213118Z_3_w0.5_veto --veto 0.6 --per-stratum 50 > runs/logs/v20_eq_m3.log 2>&1;
 echo "exit $?" >> runs/logs/v20_eq_m3.log) &
P1=$!
(python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-blendveto --threads 4 --out outputs/dryrun_blendveto_gpu > runs/logs/v20_dryrun.log 2>&1;
 echo "exit $?" >> runs/logs/v20_dryrun.log) &
P2=$!
wait $P2
log "v20 dry run done: $(tail -1 runs/logs/v20_dryrun.log)"
wait $P1
log "v20 equivalence done: $(grep -E '^OK|differs' runs/logs/v20_eq_m3.log | head -1)"
