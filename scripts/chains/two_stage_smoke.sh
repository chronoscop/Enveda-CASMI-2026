#!/bin/bash
# Two-stage generation smoke (2026-10-20): the same 240 random CV queries through the set-3 generator one-stage and two-stage
# (--canon-top 500 --prune-top 350, the set-3 pruned run's fold pre-rankers), side by side with 4 workers each so that both see the
# same CPU contention; then scripts/probes/two_stage_compare.py.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
Q=runs/probes/two_stage_smoke_queries.parquet
ARGS="--pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 --edit-set 3 --stereo-free --count-known --product-budget 20000 --chunk-size 10 --workers 4 --queries $Q"
(python -u scripts/generation_cv.py $ARGS > runs/logs/ts_smoke_exact.log 2>&1; echo "exit $?" >> runs/logs/ts_smoke_exact.log) &
P1=$!
(python -u scripts/generation_cv.py $ARGS --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z > runs/logs/ts_smoke_two.log 2>&1; echo "exit $?" >> runs/logs/ts_smoke_two.log) &
P2=$!
wait $P1 $P2
