#!/bin/bash
# FragForward support v2, step 2 after the registered deviation (docs/experiments.md 2026-10-18 00:0x UTC; the user agreed):
# fold-0 CV scores on v17's candidate runs, then the stacking probe against v17 seed 0 with the v1 FragForward scores as --other.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
RUN=runs/ffwd_20261017T224057Z
log "fold-0 CV scores with support v2 ($RUN)"
python -u scripts/forward_cv.py --models 0=$RUN --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261015T043315Z \
  --workers 22 > runs/logs/ffwd_v2_cv0.log 2>&1
echo "exit $?" >> runs/logs/ffwd_v2_cv0.log
grep -q "^exit 0" runs/logs/ffwd_v2_cv0.log || { log "fold-0 scoring failed"; exit 1; }
CV=$(grep -m1 "Run directory" runs/logs/ffwd_v2_cv0.log | awk '{print $3}')
log "stacking probe: $CV against v17 seed 0"
python -u scripts/probes/stack_probe.py runs/m3_20261016T213118Z_3 $CV --other runs/fwdcv_20261015T091326Z > runs/logs/ffwd_v2_stack.log 2>&1
echo "exit $?" >> runs/logs/ffwd_v2_stack.log
log "step 2 done (runs/logs/ffwd_v2_stack.log)"
