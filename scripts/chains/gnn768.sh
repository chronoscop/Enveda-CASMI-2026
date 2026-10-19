#!/bin/bash
# GNN forward model one size up (docs/experiments.md 2026-10-19 19:35 UTC, registered before the run): 768 x 10 against the current
# 512 x 8 (fold 0 dev NLL 3.6635; the previous step 384 x 6 -> 512 x 8 lowered dev NLL by 0.034 and gave the ranker +0.004),
# fold 0, otherwise the same settings, on the GPU that the CPU-bound jobs leave idle. Gate 1: best dev NLL <= 3.6465 (half the
# previous step); then fold-0 CV scores (v17's PubChem and generated runs) and the stacking probe against v17 seed 0 with the
# current GNN scores as --other (line +0.002).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "GNN 768 x 10, fold 0"
if [ -n "$GNN_RESUME" ]; then   # after the pod reboot of 2026-10-19 ~13:44 AZ: continue from the last epoch checkpoint
  OMP_NUM_THREADS=2 python -u scripts/train_forward.py --resume $GNN_RESUME >> runs/logs/gnn768_f0.log 2>&1
else
  OMP_NUM_THREADS=2 python -u scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 \
    --encoder gnn --dim 768 --gnn-layers 10 > runs/logs/gnn768_f0.log 2>&1
fi
echo "exit $?" >> runs/logs/gnn768_f0.log
grep -q "^exit 0" runs/logs/gnn768_f0.log || { log "training failed: $(tail -2 runs/logs/gnn768_f0.log | head -1)"; exit 1; }
RUN=$(grep -m1 "Run directory" runs/logs/gnn768_f0.log | awk '{print $3}')
GATE=$(python - "$RUN" <<'PY'
import json, sys
h = [r for r in json.load(open(f"{sys.argv[1]}/history.json")) if r.get("epoch", -1) >= 0]
best = min(h, key=lambda r: r["dev_nll"])
ok = best["dev_nll"] <= 3.6465
print(f"{'PASS' if ok else 'FAIL'} best epoch {best['epoch']}: dev NLL {best['dev_nll']:.4f} (<= 3.6465; 512 x 8: 3.6635)")
PY
)
log "gate 1: $GATE"
case "$GATE" in PASS*) ;; *) log "stop: gate 1 not met"; exit 0;; esac
log "fold-0 CV scores with the 768 x 10 model"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models 0=$RUN --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261015T043315Z \
  --workers 4 > runs/logs/gnn768_cv0.log 2>&1
echo "exit $?" >> runs/logs/gnn768_cv0.log
grep -q "^exit 0" runs/logs/gnn768_cv0.log || { log "fold-0 scoring failed"; exit 1; }
CV=$(grep -m1 "Run directory" runs/logs/gnn768_cv0.log | awk '{print $3}')
log "stacking probe: $CV against v17 seed 0"
python -u scripts/probes/stack_probe.py runs/m3_20261016T213118Z_3 $CV --other runs/fwdcv_20261015T083846Z > runs/logs/gnn768_stack.log 2>&1
echo "exit $?" >> runs/logs/gnn768_stack.log
log "step 2 done: $(grep -m3 -iE 'pooled|gate|overall' runs/logs/gnn768_stack.log | tr '\n' ' ' | cut -c1-300)"
