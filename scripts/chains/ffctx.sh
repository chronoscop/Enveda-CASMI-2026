#!/bin/bash
# FragForward with piece context (docs/experiments.md 2026-10-19 08:30 UTC, registered before the run): one ISAB block (16 learned
# summaries) over each structure's pieces before scoring, fold 0, otherwise v1's settings (8 epochs). Gate 1: best-epoch dev
# same-formula MRR >= 0.8294 (v1 0.8194 + 0.010); then fold-0 CV scores (v17's PubChem and generated runs) and the stacking probe
# against v17 seed 0 with v1's scores as --other (line +0.003).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "FragForward + piece context, fold 0"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 \
  --context 1 --inducing 16 --workers 2 > runs/logs/ffctx_f0.log 2>&1
echo "exit $?" >> runs/logs/ffctx_f0.log
grep -q "^exit 0" runs/logs/ffctx_f0.log || { log "training failed: $(tail -2 runs/logs/ffctx_f0.log | head -1)"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/ffctx_f0.log | awk '{print $3}')
GATE=$(python - "$RUN" <<'PY'
import json, sys
h = [r for r in json.load(open(f"{sys.argv[1]}/history.json")) if r["epoch"] >= 0]
best = max(h, key=lambda r: r["dev_mrr"])
ok = best["dev_mrr"] >= 0.8294
print(f"{'PASS' if ok else 'FAIL'} best epoch {best['epoch']}: dev MRR {best['dev_mrr']:.4f} (>= 0.8294; v1 0.8194)")
PY
)
log "gate 1: $GATE"
case "$GATE" in PASS*) ;; *) log "stop: gate 1 not met"; exit 0;; esac
log "fold-0 CV scores with the piece-context model"
python -u scripts/forward_cv.py --models 0=$RUN --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261015T043315Z \
  --workers 4 > runs/logs/ffctx_cv0.log 2>&1
echo "exit $?" >> runs/logs/ffctx_cv0.log
grep -q "^exit 0" runs/logs/ffctx_cv0.log || { log "fold-0 scoring failed"; exit 1; }
CV=$(grep -m1 "Run directory" runs/logs/ffctx_cv0.log | awk '{print $3}')
log "stacking probe: $CV against v17 seed 0"
python -u scripts/probes/stack_probe.py runs/m3_20261016T213118Z_3 $CV --other runs/fwdcv_20261015T091326Z > runs/logs/ffctx_stack.log 2>&1
echo "exit $?" >> runs/logs/ffctx_stack.log
log "step 2 done: $(grep -m3 -iE 'pooled|gate|overall' runs/logs/ffctx_stack.log | tr '\n' ' ' | cut -c1-300)"
