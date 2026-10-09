#!/usr/bin/env bash
# One-variable ablations of the M2 MLP on fold 0 (each its own runs/m2_<UTC>), compared by fold-0 dev MRR
# with runs/m2_20261008T210853Z (fold 0: dev MRR 0.4691, selection 0.4357, best epoch 18 of 20).
#   screen -dmS mlp bash -c "bash scripts/queue_m2_ablations.sh 2>&1 | tee runs/logs/m2_ablations.log"
# A failed run does not stop the queue. About 1 h on an idle A40.
cd "$(dirname "$0")/.." && source .venv/bin/activate
M1=runs/m1_20261008T190411Z
run() { echo "=== $(date -u +%FT%TZ) $*"; python scripts/train_m2.py --m1-run "$M1" --folds 0 "$@" || echo "FAILED: $*"; }
run --max-epochs 60 --patience 100     # still improving at epoch 19 of 20: longer cosine schedule
run --hidden 4096                       # wider
run --layers 3                          # deeper
run --dropout 0.1                       # less dropout
run --lr 0.002                          # higher learning rate
echo "=== done $(date -u +%FT%TZ)"
