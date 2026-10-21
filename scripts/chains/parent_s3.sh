#!/bin/bash
# Parent ranker on set-3 labels, premise (registered in docs/experiments.md 2026-10-21 07:27 UTC): forward-only set-3 reachability audit
# of a per-band sample of B queries (the labels) -> set-3 window parents' features -> parent ranker cross-fitted over the folds of
# the sample -> recall of the verified parents vs the production lists -> two-stage set-3 generation with the new lists on the
# sample -> coverage against the production full run. Waits for the f3 run to free the CPU.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "\.f3040"; do sleep 60; done
log "set-3 forward audit (labels), 500 per maxT band"
python -u scripts/probes/generation_reach.py --gen runs/gen_20261020T084817Z --edit-set 3 --forward-only --per-band 500 --workers 25 \
  --tag s3 > runs/logs/prs3_audit.log 2>&1 || { log "audit failed"; exit 1; }
python -c "
import pandas as pd
a = pd.read_parquet('runs/probes/generation_reach_set3_s3.parquet', columns=['qidx', 'w'])
a.rename(columns={'w': 'w_B_all'}).to_parquet('runs/probes/prs3_queries.parquet', index=False)
print(len(a), 'sample queries')
" >> runs/logs/prs3_audit.log 2>&1
log "audit done: $(tail -1 runs/logs/prs3_audit.log)"
log "set-3 window parents' features"
python -u scripts/parent_cv.py --features-tag s3 --edit-set 3 --views B --queries runs/probes/prs3_queries.parquet \
  --audit runs/probes/generation_reach_set3_s3.parquet --workers 16 > runs/logs/prs3_features.log 2>&1 || { log "features failed"; exit 1; }
log "parent ranker cross-fitted on the sample"
python -u scripts/parent_lists.py --rank s3 --train s3 --top 300 > runs/logs/prs3_lists.log 2>&1 || { log "parent lists failed"; exit 1; }
PRANK=$(grep -m1 "Run directory" runs/logs/prs3_lists.log | awk '{print $3}')
python scripts/probes/parent_recall.py --new $PRANK --base runs/prank_20261015T042015Z --audit runs/probes/generation_reach_set3_s3.parquet \
  > runs/logs/prs3_recall.log 2>&1
log "parent lists $PRANK; recall table in runs/logs/prs3_recall.log"
log "two-stage set-3 generation with the new lists on the sample"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents $PRANK --top-parents 300 --edit-set 3 --stereo-free \
  --count-known --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z \
  --queries runs/probes/prs3_queries.parquet --chunk-size 5 --workers 25 > runs/logs/prs3_gen.log 2>&1
echo "exit $?" >> runs/logs/prs3_gen.log
grep -q "^exit 0" runs/logs/prs3_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/prs3_gen.log | awk '{print $3}')
python scripts/probes/window_compare.py --base runs/gen_20261020T084817Z --new $GEN --queries runs/probes/prs3_queries.parquet > runs/logs/prs3_compare.log 2>&1
log "prs3 done: $GEN"
