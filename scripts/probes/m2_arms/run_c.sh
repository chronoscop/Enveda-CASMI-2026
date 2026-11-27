#!/bin/bash
# Arm C: a fresh run, then --resume from its last checkpoint after any failure (a shared GPU can run out of memory), at most 12 attempts.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/probes/m2_arms/train_c.py --steps 25000 && exit 0
R=$(ls -dt runs/m2armC_2* | head -1)
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
  echo "[$(date -u +%H:%M:%S)] attempt $attempt: resume $R"
  sleep 60
  python -u scripts/probes/m2_arms/train_c.py --resume "$R" && exit 0
done
exit 1
