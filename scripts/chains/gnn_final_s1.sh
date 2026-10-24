#!/bin/bash
# GNN forward all-data model, seed 1 (wrap-up: the second model of the GNN two-seed average, needed at submission if scripts/chains/gnn2_arms.sh
# passes): the production final's recipe (runs/fwd_20261011T034525Z) with --seed 1. Waits for the seed-1 GNN CV scoring (the GPU).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "gnn2 scores done|failed" runs/logs/gnn2_chain.log 2>/dev/null; do sleep 60; done
log "GNN final, seed 1"
python -u scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261008T190411Z --fold -1 --k 30000 --encoder gnn \
  --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 8 --min-explained 0.5 \
  --min-vocab-share 0.3 --seed 1 > runs/logs/gnn_final_s1.log 2>&1 || { log "training failed"; exit 1; }
log "trained: $(grep -m1 'Run directory' runs/logs/gnn_final_s1.log | awk '{print $NF}')"
log "gnn final s1 done"
