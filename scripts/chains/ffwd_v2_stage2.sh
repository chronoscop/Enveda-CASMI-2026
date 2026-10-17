#!/bin/bash
# FragForward support v2 premise, step 2 (docs/experiments.md 2026-10-17 21:34 UTC): once the fold-0 training of
# ffwd_v2_premise.sh has finished, check the registered first gate (best-epoch dev same-formula MRR >= 0.814 and its null
# share <= 0.38); if it holds, score fold 0's CV candidates (v17's PubChem and generated runs) and run the stacking probe
# against v17 seed 0 (base OOF with the v1 ffwd features), with the v1 FragForward scores as --other (redundancy).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "^exit" runs/logs/ffwd_v2_f0.log 2>/dev/null; do sleep 60; done
grep -q "^exit 0" runs/logs/ffwd_v2_f0.log || { log "v2 training failed: $(tail -1 runs/logs/ffwd_v2_f0.log)"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/ffwd_v2_f0.log | awk '{print $3}')
GATE=$(python - "$RUN" <<'PY'
import json, sys
h = [r for r in json.load(open(f"{sys.argv[1]}/history.json")) if r["epoch"] >= 0]
best = max(h, key=lambda r: r["dev_mrr"])
ok = best["dev_mrr"] >= 0.814 and best["dev_null"] <= 0.38
print(f"{'PASS' if ok else 'FAIL'} best epoch {best['epoch']}: dev MRR {best['dev_mrr']:.4f} (>= 0.814), null {best['dev_null']:.4f} (<= 0.38)")
PY
)
log "gate 1: $GATE"
case "$GATE" in PASS*) ;; *) log "stop: gate 1 not met"; exit 0;; esac
log "fold-0 CV scores with support v2"
python -u scripts/forward_cv.py --models 0=$RUN --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261015T043315Z \
  --workers 22 > runs/logs/ffwd_v2_cv0.log 2>&1
echo "exit $?" >> runs/logs/ffwd_v2_cv0.log
grep -q "^exit 0" runs/logs/ffwd_v2_cv0.log || { log "fold-0 scoring failed"; exit 1; }
CV=$(grep -m1 "Run directory" runs/logs/ffwd_v2_cv0.log | awk '{print $3}')
log "stacking probe: $CV against v17 seed 0"
python -u scripts/probes/stack_probe.py runs/m3_20261016T213118Z_3 $CV --other runs/fwdcv_20261015T091326Z > runs/logs/ffwd_v2_stack.log 2>&1
echo "exit $?" >> runs/logs/ffwd_v2_stack.log
log "step 2 done: $(grep -m3 -iE 'pooled|gate|overall' runs/logs/ffwd_v2_stack.log | tr '\n' ' ' | cut -c1-300)"
