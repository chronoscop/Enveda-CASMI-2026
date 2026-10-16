#!/bin/bash
# FragForward isomer fine-tune, fold 0, made-up relatives (the user's idea; pool relatives gave 0.39 same-scaffold decoys per
# structure, the made-up positional isomers of scripts/build_relatives.py about 4): same settings as the scaffold / random arms,
# then gate (i) on the same held-out pairs for base, scaffold arm, random control and this arm (line: >= base + 0.04 and clearly
# above the random control's 0.725).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "fine-tune (generated relatives)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 python -u scripts/train_fragforward.py --init runs/ffwd_20261013T194211Z \
  --listwise 1.0 --decoys 7 --decoy-mode generated --relatives artifacts/relatives/5af2c82e445b5e69_m12.parquet --train-max 200000 \
  --batch-size 64 --lr 1e-4 --epochs 2 --log-steps 1000 --workers 16 > runs/logs/isoft_f0_generated.log 2>&1 || { log "fine-tune generated failed"; exit 1; }
G=$(grep -m1 "Run directory" runs/logs/isoft_f0_generated.log | awk '{print $3}')
log "held-out pair evaluation: base, scaffold, random, generated ($G)"
PYTHONPATH=scripts OMP_NUM_THREADS=4 python -u scripts/probes/isomer_pairs_eval.py --fold 0 \
  --models runs/ffwd_20261013T194211Z,runs/ffwd_20261016T162322Z,runs/ffwd_20261016T165950Z,$G --pairs 3000 > runs/logs/isoft_f0_eval2.log 2>&1
log "generated-relatives fine-tune fold 0 done (exit $?)"
