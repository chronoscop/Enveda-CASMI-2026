#!/bin/bash
# Set-3 parent window premise, second start (docs/experiments.md 2026-10-19 12:20 UTC): the first start's chunk of the heaviest
# queries ran for hours (relaxed edits at every site of 300 large parents), so the generator now cuts the relaxed edits to the
# first 70 parents (20 analogs + 50 learned parents) and stops a query at 20,000 products. The parents run of the first start is
# reused (ranking does not depend on these options). Rerank against set 3 with the current parents (the registered gate) and
# against edit set 2 (A1's generator).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
Q=runs/probes/product_search/queries.parquet
PCV=runs/pcv_20261019T085710Z
log "set-3 generation from $PCV (relaxed edits on the first 70 parents, budget 20,000 products)"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents $PCV --top-parents 300 --edit-set 3 --stereo-free \
  --relaxed-top 70 --product-budget 20000 --queries $Q --chunk-size 5 --workers 16 > runs/logs/set3w2_gen.log 2>&1
echo "exit $?" >> runs/logs/set3w2_gen.log
grep -q "^exit 0" runs/logs/set3w2_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3w2_gen.log | awk '{print $3}')
MODELS=$(python -c "import json; c = json.load(open('runs/fwdcv_20261015T091326Z/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
log "FragForward scores ($GEN)"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --generated-queries \
  --base runs/fwdcv_20261015T091326Z --workers 16 > runs/logs/set3w2_fwd.log 2>&1
echo "exit $?" >> runs/logs/set3w2_fwd.log
grep -q "^exit 0" runs/logs/set3w2_fwd.log || { log "forward scoring failed"; exit 1; }
FWD=$(grep -m1 "Run directory" runs/logs/set3w2_fwd.log | awk '{print $3}')
python -u scripts/probes/product_rerank.py --base-gen runs/gen_20261019T065802Z --base-fwd runs/fwdcv_20261019T082052Z --new-gen $GEN --new-fwd $FWD \
  --out set3w_rerank > runs/logs/set3w2_rerank.log 2>&1
echo "exit $?" >> runs/logs/set3w2_rerank.log
log "set-3 window vs set 3 current parents: $(grep -m1 'Gate' runs/logs/set3w2_rerank.log | cut -c1-140)"
python -u scripts/probes/product_rerank.py --base-gen runs/gen_20261018T063909Z --base-fwd runs/fwdcv_20261018T070527Z --new-gen $GEN --new-fwd $FWD \
  --out set3w_vs_set2_rerank > runs/logs/set3w2_rerank_set2.log 2>&1
echo "exit $?" >> runs/logs/set3w2_rerank_set2.log
log "set-3 window vs set 2 (A1): $(grep -m1 'Gate' runs/logs/set3w2_rerank_set2.log | cut -c1-140)"
