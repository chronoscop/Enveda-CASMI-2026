#!/bin/bash
# Edit set 3 (relaxed sites) premise on the A1 sample (docs/experiments.md 2026-10-19 08:00 UTC): after the v21 equivalence check and
# dry run, generate with edit set 3 (learned parents top 300, stereo-free), score the generated rows with FragForward and compare the
# learned pre-ranker's generated-only MRR@25 with edit set 2's wide run (scripts/probes/product_rerank.py).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "^exit" runs/logs/v21_eq_m3.log 2>/dev/null && grep -q "^exit" runs/logs/v21_stress.log 2>/dev/null; do sleep 60; done
log "set 3 generation on the 500 truly new answers"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 \
  --edit-set 3 --stereo-free --queries runs/probes/product_search/queries.parquet --chunk-size 10 --workers 22 > runs/logs/set3_gen.log 2>&1
echo "exit $?" >> runs/logs/set3_gen.log
grep -q "^exit 0" runs/logs/set3_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3_gen.log | awk '{print $3}')
MODELS=$(python -c "import json; c = json.load(open('runs/fwdcv_20261015T091326Z/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
log "FragForward scores ($GEN)"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --generated-queries \
  --base runs/fwdcv_20261015T091326Z --workers 20 > runs/logs/set3_fwd.log 2>&1
echo "exit $?" >> runs/logs/set3_fwd.log
grep -q "^exit 0" runs/logs/set3_fwd.log || { log "forward scoring failed"; exit 1; }
FWD=$(grep -m1 "Run directory" runs/logs/set3_fwd.log | awk '{print $3}')
python -u scripts/probes/product_rerank.py --base-gen runs/gen_20261018T063909Z --base-fwd runs/fwdcv_20261018T070527Z --new-gen $GEN --new-fwd $FWD \
  --out set3_rerank > runs/logs/set3_rerank.log 2>&1
echo "exit $?" >> runs/logs/set3_rerank.log
log "set 3 premise: $(grep -m1 'Gate' runs/logs/set3_rerank.log | cut -c1-160)"
