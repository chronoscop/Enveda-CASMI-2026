#!/usr/bin/env bash
# One-variable ablations of the M5 peak transformer on fold 0 (each its own runs/m2_<UTC>), compared by fold-0
# dev MRR with runs/m2_20261009T031250Z (fold 0: dev MRR 0.5183, coconut 0.3582, other 0.5855, best epoch 17 of 20;
# the MLP baseline on the same dev set: 0.4691).
#   screen -dmS m5x bash -c "bash scripts/queue_m5_ablations.sh 2>&1 | tee runs/logs/m5_ablations.log"
# A failed run does not stop the queue. About 6-7 h on an A40 shared with another job.
cd "$(dirname "$0")/.." && source .venv/bin/activate
M1=runs/m1_20261008T190411Z
BASE=(--arch transformer --layers 4 --hidden 1024 --dropout 0.1 --lr 3e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 20 --patience 100)
run() { echo "=== $(date -u +%FT%TZ) $*"; python scripts/train_m2.py --m1-run "$M1" --folds 0 "${BASE[@]}" "$@" || echo "FAILED: $*"; }
run --peak-floor 0.001 --max-peaks 128                          # more peaks: timsTOF spectra carry ~200, ~17 reach 1%
run --d-model 512 --layers 6 --hidden 2048                      # bigger model
run --max-epochs 40                                             # longer schedule (fold 0 was flat at epochs 17-19)
run --lr 6e-4                                                   # higher learning rate
echo "=== done $(date -u +%FT%TZ)"
