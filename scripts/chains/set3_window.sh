#!/bin/bash
# Set-3 parent window premise (docs/experiments.md 2026-10-19 09:15 UTC, registered before the run): the learned parent ranker's
# fold models (trained with edit set 1) rank a window built from edit set 3's 28 mass changes (set 1 has 16: parents at
# +-C2H4, +-CH2O, +-CO2, +-O-2H were never in the window) with set-3 feasibility counts; set-3 generation on the 500 truly new
# answers from those parents; FragForward; product_rerank against set 3 with the current parents.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
Q=runs/probes/product_search/queries.parquet
log "parents over the set-3 window (500 queries)"
OMP_NUM_THREADS=2 python -u scripts/parent_cv.py --prank runs/prank_20261015T042015Z --views B --queries $Q --edit-set 3 --workers 12 \
  > runs/logs/set3w_parents.log 2>&1
echo "exit $?" >> runs/logs/set3w_parents.log
grep -q "^exit 0" runs/logs/set3w_parents.log || { log "parent ranking failed"; exit 1; }
PCV=$(grep -m1 "Run directory" runs/logs/set3w_parents.log | awk '{print $3}')
log "set-3 generation from $PCV"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents $PCV --top-parents 300 \
  --edit-set 3 --stereo-free --queries $Q --chunk-size 10 --workers 16 > runs/logs/set3w_gen.log 2>&1
echo "exit $?" >> runs/logs/set3w_gen.log
grep -q "^exit 0" runs/logs/set3w_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3w_gen.log | awk '{print $3}')
MODELS=$(python -c "import json; c = json.load(open('runs/fwdcv_20261015T091326Z/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
log "FragForward scores ($GEN)"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --generated-queries \
  --base runs/fwdcv_20261015T091326Z --workers 16 > runs/logs/set3w_fwd.log 2>&1
echo "exit $?" >> runs/logs/set3w_fwd.log
grep -q "^exit 0" runs/logs/set3w_fwd.log || { log "forward scoring failed"; exit 1; }
FWD=$(grep -m1 "Run directory" runs/logs/set3w_fwd.log | awk '{print $3}')
python -u scripts/probes/product_rerank.py --base-gen runs/gen_20261019T065802Z --base-fwd runs/fwdcv_20261019T082052Z --new-gen $GEN --new-fwd $FWD \
  --out set3w_rerank > runs/logs/set3w_rerank.log 2>&1
echo "exit $?" >> runs/logs/set3w_rerank.log
log "set-3 window premise: $(grep -m1 'Gate' runs/logs/set3w_rerank.log | cut -c1-160)"
