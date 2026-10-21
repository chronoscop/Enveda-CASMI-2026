#!/bin/bash
# The rest of the second GNN forward seed (scripts/chains/gnn_seed1.sh), paused at fold 1 to keep the GPU free for the full parent arm's
# parent lists; resumes when that arm reaches its CPU-only generation step: fold 1 from its last.pt, then folds 2-4.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -q "2 two-stage set-3 generation" runs/logs/pfull_chain.log; do sleep 120; done
log "fold 1 (resume runs/fwd_20261021T132643Z)"
python -u scripts/train_forward.py --resume runs/fwd_20261021T132643Z > runs/logs/gnn_s1_f1_resume.log 2>&1 || { log "fold 1 failed"; exit 1; }
log "fold 1 done: Run directory: /root/Enveda-CASMI-2026/runs/fwd_20261021T132643Z"
for k in 2 3 4; do
  log "fold $k"
  python -u scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $k --k 30000 \
    --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 8 \
    --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1 > runs/logs/gnn_s1_f$k.log 2>&1 || { log "fold $k failed"; exit 1; }
  log "fold $k done: $(grep -m1 'Run directory' runs/logs/gnn_s1_f$k.log)"
done
log "gnn seed 1 done"
