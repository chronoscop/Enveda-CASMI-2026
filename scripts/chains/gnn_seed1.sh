#!/bin/bash
# Second GNN forward-model seed (five folds, the production settings of runs/fwd_20261011T101809Z.., --seed 1), an ingredient for
# forward-model seed averaging at the final fusion (docs/experiments.md 2026-10-21 12:15 UTC), used only if the FragForward average helps.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for k in 0 1 2 3 4; do
  log "fold $k"
  python -u scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $k --k 30000 \
    --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 8 \
    --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1 > runs/logs/gnn_s1_f$k.log 2>&1 || { log "fold $k failed"; exit 1; }
  log "fold $k done: $(grep -m1 'Run directory' runs/logs/gnn_s1_f$k.log)"
done
log "gnn seed 1 done"
