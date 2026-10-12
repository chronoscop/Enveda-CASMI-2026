#!/bin/bash
# Second seed of the big-GNN forward fold models (folds 1-4; fold 0 is runs/fwd_20261012T062233Z), for the fold-level
# seed ensemble: fold-0 probe 2026-10-12 (scripts/probes/forward_ensemble.py) gave +0.013..+0.034 list MRR for two models.
# Training is not seeded (model init and batch order come from torch's process RNG), so a rerun is a new seed.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
C="--annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --encoder gnn --dim 512 --gnn-layers 8"
for F in 1 2 3 4; do
  python -u scripts/train_forward.py $C --fold $F > runs/logs/seed2_f$F.log 2>&1 || exit 1
done
