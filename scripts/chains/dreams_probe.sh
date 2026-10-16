#!/bin/bash
# DreaMS premise check (round 21 draft (e)): frozen self-supervised embeddings -> fingerprint head -> M2-style scores on the
# contrastive probe's 1,500 fold-0 queries -> stacked on the v15 rankers' OOF. Gate (fixed before the run, as the contrastive
# probe): pooled B + B_pc + C_gen stacked gain lower bound > 0 and point >= +0.001; the shuffled control near 0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "^exit" runs/logs/dreams_embed.log 2>/dev/null; do sleep 30; done
grep -q "^exit 0" runs/logs/dreams_embed.log || { log "embedding failed"; exit 1; }
# the GPU stays with the v16 pairing's scoring steps; start once that chain trains its rankers (CPU only) or has ended
until grep -q "rankers, three seeds" runs/logs/v16_subset.log 2>/dev/null || ! screen -ls | grep -q "[.]v16sub[[:space:]]"; do sleep 60; done
log "DreaMS fingerprint head and scores"
OMP_NUM_THREADS=4 nice -n 5 python -u scripts/probes/dreams_head.py --emb artifacts/dreams/ssl_emb.npy --probe-scores runs/fwdcv_20261015T220300Z > runs/logs/dreams_head.log 2>&1 || { log "head failed"; exit 1; }
R=$(grep -m1 "Run directory" runs/logs/dreams_head.log | awk '{print $3}')
OOF=runs/m3_20261015T190122Z
nice -n 5 python -u scripts/probes/stack_probe.py $OOF $R --other runs/fwdcv_20261015T083846Z --folds 0 --restrict $R > runs/logs/dreams_stack.log 2>&1
nice -n 5 python -u scripts/probes/stack_probe.py $OOF ${R}_shuffle --folds 0 --restrict ${R}_shuffle > runs/logs/dreams_stack_shuffle.log 2>&1
log "DreaMS probe done: runs/logs/dreams_stack.log, runs/logs/dreams_stack_shuffle.log"
