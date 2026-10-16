#!/bin/bash
# DreaMS whole-model fine-tuning on fold 0 (review section 31: 6 in 10 class-2 wrong first candidates have no library spectra),
# once the batch d18 chain has released the GPU; then M2-style scores of the contrastive probe's 1,500 queries and the
# stacking probe on the v15 OOF. Gate (fixed before the run, as the frozen probe): pooled B + B_pc + C_gen lower bound > 0 and
# point >= +0.001; shuffled control near 0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]batchd18[[:space:]]"; do sleep 60; done
log "DreaMS fine-tuning, fold 0 (3 epochs)"
OMP_NUM_THREADS=4 nice -n 5 /root/ext/dreams_venv/bin/python -I scripts/probes/dreams_finetune.py artifacts/dreams/export.npz artifacts/dreams/targets.npz \
    /root/ext/dreams_weights/ssl_model.ckpt artifacts/dreams/ft 3 > runs/logs/dreams_finetune.log 2>&1 || { log "fine-tuning failed"; exit 1; }
nice -n 5 python -u scripts/probes/dreams_head.py --emb artifacts/dreams/ssl_emb.npy --logits artifacts/dreams/ft/logits_query.npy \
    --probe-scores runs/fwdcv_20261015T220300Z > runs/logs/dreams_ft_scores.log 2>&1 || { log "scoring failed"; exit 1; }
R=$(grep -m1 "Run directory" runs/logs/dreams_ft_scores.log | awk '{print $3}')
OOF=runs/m3_20261015T190122Z
nice -n 5 python -u scripts/probes/stack_probe.py $OOF $R --other runs/fwdcv_20261015T083846Z --folds 0 --restrict $R > runs/logs/dreams_ft_stack.log 2>&1
nice -n 5 python -u scripts/probes/stack_probe.py $OOF ${R}_shuffle --folds 0 --restrict ${R}_shuffle > runs/logs/dreams_ft_stack_shuffle.log 2>&1
log "DreaMS fine-tuning probe done: runs/logs/dreams_ft_stack.log, runs/logs/dreams_ft_stack_shuffle.log"
