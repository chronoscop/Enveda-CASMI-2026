#!/bin/bash
# A1 premise (docs/experiments.md 2026-10-18 03:4x UTC): generate the wide
# products for the 500 truly new class-3 answers, score the generated rows with the FragForward fold models (--base copies the
# pool / PubChem rows), and compare with the current generator.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
# Runs alongside the blend equivalence check (screen blendeq), which uses about 1.5 CPUs and part of the GPU.
log "A1 premise: wide generation (learned parents top 300, edit set 2, stereo-free) on 500 truly new answers"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 \
  --edit-set 2 --stereo-free --queries runs/probes/product_search/queries.parquet --chunk-size 10 --workers 22 > runs/logs/a1_gen.log 2>&1
echo "exit $?" >> runs/logs/a1_gen.log
grep -q "^exit 0" runs/logs/a1_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/a1_gen.log | awk '{print $3}')
MODELS=$(python -c "import json; c = json.load(open('runs/fwdcv_20261015T091326Z/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
log "FragForward scores of the generated rows ($GEN)"
python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --generated-queries \
  --base runs/fwdcv_20261015T091326Z --workers 22 > runs/logs/a1_fwd.log 2>&1
echo "exit $?" >> runs/logs/a1_fwd.log
grep -q "^exit 0" runs/logs/a1_fwd.log || { log "forward scoring failed"; exit 1; }
FWD=$(grep -m1 "Run directory" runs/logs/a1_fwd.log | awk '{print $3}')
python -u scripts/probes/product_search.py --base-gen runs/gen_20261015T043315Z --base-fwd runs/fwdcv_20261015T091326Z \
  --wide-gen $GEN --wide-fwd $FWD > runs/logs/a1_premise.log 2>&1
log "A1 premise: $(grep -m1 'Gate' runs/logs/a1_premise.log | cut -c1-160)"
