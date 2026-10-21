#!/bin/bash
# Set-3 parent window with the two-stage generator (registered in docs/experiments.md 2026-10-21 05:16 UTC): the 500 sample queries'
# set-3 window parents of 10-19 (runs/pcv_20261019T085710Z), generated with the current two-stage set-3 channel (no relaxed-edit cut),
# compared with the current full run on the same queries. Waits for the engine-2 check to free the CPU.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "\.engine2"; do sleep 30; done
Q=runs/probes/product_search/queries.parquet
log "set-3 window parents, two-stage generation on the 500 sample queries"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/pcv_20261019T085710Z --top-parents 300 \
  --edit-set 3 --stereo-free --count-known --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z \
  --queries $Q --chunk-size 5 --workers 25 > runs/logs/set3win_gen.log 2>&1
echo "exit $?" >> runs/logs/set3win_gen.log
grep -q "^exit 0" runs/logs/set3win_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3win_gen.log | awk '{print $3}')
python scripts/probes/window_compare.py --base runs/gen_20261020T084817Z --new $GEN --queries $Q > runs/logs/set3win_compare.log 2>&1
log "set3win done: $GEN"
cat runs/logs/set3win_compare.log
