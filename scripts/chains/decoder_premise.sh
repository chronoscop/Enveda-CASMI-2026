#!/bin/bash
# A2' premise (docs/experiments.md 2026-10-18 07:05 UTC): MolForge decoding of the 500 truly new answers' true and M2-predicted
# ECFP4 bits; waits until the A1 premise chain's FragForward scoring (GPU-bound) has finished.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "^exit" runs/logs/a1_fwd.log 2>/dev/null; do sleep 60; done
log "A2' premise: MolForge on the authors' set (300, beam 10), true bits and M2 bits (500, beam 100)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/probes/decoder_premise.py --sets authors,true,pred --batch 4 > runs/logs/decoder_premise.log 2>&1
echo "exit $?" >> runs/logs/decoder_premise.log
log "A2' premise done: $(grep -E '^\| pred' runs/logs/decoder_premise.log | head -1 | cut -c1-160)"
