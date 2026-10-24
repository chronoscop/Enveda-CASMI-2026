#!/bin/bash
# FragForward all-data model, seed 1 (final-fusion candidate "FragForward two-seed average", docs/roadmap.md; CV evidence docs/experiments.md
# 2026-10-22 12:22 UTC): the production final's recipe (runs/ffwd_20261014T060138Z: fold -1, --all-structures, 8 epochs) with --seed 1.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
log "FragForward final, seed 1"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold -1 --all-structures \
  --seed 1 --workers 4 > runs/logs/ffwd_final_s1.log 2>&1 || { log "training failed"; exit 1; }
log "trained: $(grep -m1 'Run directory' runs/logs/ffwd_final_s1.log | awk '{print $NF}')"
log "ffwd final s1 done"
