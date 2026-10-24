#!/bin/bash
# GNN forward two-seed average (wrap-up, 2026-10-24; the next small gain after FragForward's): the seed-1 GNN fold models (runs/fwd_20261021T*,
# folds 0-4) score every CV candidate of the set3tss / v25 candidate set (PubChem pcx_20261014T172314Z, generated gen_20261020T084817Z), then the
# mean with the production GNN scores (F2 = runs/fwdcv_20261020T132042Z_2). 6 workers: the ranker arms use ~20 of the 27 cores meanwhile.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
MODELS=0=runs/fwd_20261021T121549Z,1=runs/fwd_20261021T132643Z,2=runs/fwd_20261021T180535Z,3=runs/fwd_20261021T185308Z,4=runs/fwd_20261021T195031Z
log "seed-1 GNN scores of the set3tss candidates"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z \
  --generated-run /root/Enveda-CASMI-2026/runs/gen_20261020T084817Z --workers 6 > runs/logs/gnn2_scores.log 2>&1 || { log "scoring failed"; exit 1; }
S1=$(grep -m1 "Run directory" runs/logs/gnn2_scores.log | awk '{print $NF}')
log "scored: $S1"
F2=$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt | grep "^F2=" | cut -d= -f2)
python scripts/average_forward_scores.py $F2 $S1 > runs/logs/gnn2_average.log 2>&1 || { log "averaging failed"; exit 1; }
tail -1 runs/logs/gnn2_average.log > runs/logs/gnn2_avg_run.txt
log "averaged: $(cat runs/logs/gnn2_avg_run.txt)"
log "gnn2 scores done"
