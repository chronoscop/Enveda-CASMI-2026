#!/bin/bash
# Second-stage probe (external review section 25): fold 0, top 10 of the v14 seed-0 out-of-fold lists, the fold's
# FragForward model; then the shuffled-spectra control.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
export OMP_NUM_THREADS=4
log "rerank probe, fold 0"
python -u scripts/probes/rerank_probe.py runs/m3_20261014T120551Z --fold 0 --model runs/ffwd_20261013T194211Z --workers 8 \
    > runs/logs/rerank_f0.log 2>&1 || { log "probe failed"; exit 1; }
log "shuffled-spectra control"
python -u scripts/probes/rerank_probe.py runs/m3_20261014T120551Z --fold 0 --model runs/ffwd_20261013T194211Z --workers 8 --shuffle-spectra \
    > runs/logs/rerank_f0_shuffle.log 2>&1 || { log "control failed"; exit 1; }
log "rerank probe done"
