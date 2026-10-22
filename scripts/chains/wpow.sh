#!/bin/bash
# FragForward with square-root peak weights in the log-likelihood (docs/experiments.md 2026-10-22 18:3x UTC): fold 0 with the
# production recipe, seed 2, then its held-out evaluation and the novelty table against the two production seeds.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
BASES="runs/probes/b1/ffwd_20261013T194211Z.parquet runs/probes/b1/ffwd_20261021T071312Z.parquet"
log "FragForward --weight-power 0.5, fold 0"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --seed 2 \
  --weight-power 0.5 --workers 6 > runs/logs/wpow_f0.log 2>&1 || { log "training failed"; exit 1; }
R=$(grep -m1 'Run directory' runs/logs/wpow_f0.log | awk '{print $NF}')
log "trained: $R; best dev $(grep -E '^epoch' runs/logs/wpow_f0.log | grep -oE 'dev isomer MRR [0-9.]+' | awk '{print $NF}' | sort -r | head -1)"
python -u scripts/train_fragforward.py --resume "$R" --eval-only "runs/probes/b1/$(basename "$R").parquet" --eval-set heldout --eval-max 30000 \
  --workers 6 > runs/logs/wpow_eval.log 2>&1 || { log "held-out evaluation failed"; exit 1; }
python -u scripts/probes/b1_novelty.py --base $BASES --new "runs/probes/b1/$(basename "$R").parquet" --out runs/probes/wpow_novelty \
  > runs/logs/wpow_novelty.log 2>&1 || { log "novelty table failed"; exit 1; }
log "held-out: $(grep -E '^\| (all|COCONUT|COCONUT novel \(< 0.4\)) \|' runs/probes/wpow_novelty.md | cut -d'|' -f2,6,7 | tr '\n' ' ')"
log "wpow done"
