#!/bin/bash
# FragForward null temperature (external review round 14, GPU-gap item): fold 0 with null_tau 0.02 and 0.1 (0.05 = the
# current model runs/ffwd_20261013T194211Z); read dev NLL and dev same-formula MRR per epoch.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for tau in 0.02 0.1; do
    log "FragForward fold 0, null_tau $tau"
    OMP_NUM_THREADS=4 python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --fold 0 --null-tau $tau --workers 4 \
        > runs/logs/ffwd_tau$tau.log 2>&1 || { log "tau $tau failed"; exit 1; }
    log "tau $tau: $(grep -E '^epoch 7' runs/logs/ffwd_tau$tau.log | grep -oE 'dev NLL [0-9.]+|null share [0-9.]+|dev isomer MRR [0-9.]+' | tr '\n' ' ')"
done
log "null temperature sweep done"
