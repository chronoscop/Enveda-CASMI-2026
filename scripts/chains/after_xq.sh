#!/bin/bash
# Overnight follow-up of the extra-query chain (2026-10-23): when it ends, the full arm if its fold-0 premise passed
# (scripts/chains/extra_queries_full.sh checks the pass flag itself), then the min_data_in_leaf 50 arm (scripts/chains/mdl_arm.sh).
# A failed chain stops here (to be fixed and resumed by hand).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "failed|extra queries done" runs/logs/xq_chain.log 2>/dev/null; do sleep 300; done
grep -q "extra queries done" runs/logs/xq_chain.log || { log "extra-query chain failed: nothing started"; exit 1; }
PASS=$(python -c "import json; print(int(bool(json.load(open('runs/probes/extra_queries_premise.json'))['pass'])))" 2>/dev/null || echo 0)
log "fold-0 premise pass = $PASS"
if [ "$PASS" = 1 ]; then
  log "full arm (scripts/chains/extra_queries_full.sh)"
  bash scripts/chains/extra_queries_full.sh > runs/logs/xq_full_chain.log 2>&1
  log "full arm ended: $(tail -1 runs/logs/xq_full_chain.log)"
fi
log "min_data_in_leaf 50 arm (scripts/chains/mdl_arm.sh)"
bash scripts/chains/mdl_arm.sh > runs/logs/mdl_chain.log 2>&1
log "after_xq done: $(tail -1 runs/logs/mdl_chain.log)"
