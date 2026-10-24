#!/bin/bash
# Experiment C (docs/experiments.md 2026-10-24 02:30 UTC): FragForward with the MS2Mol preprint's Figure 3d superclass mix in the
# training loss (--class-weight 0.5), fold 0, production recipe, seed 2; then its held-out evaluation and the superclass table
# against the three production-recipe fold-0 seeds.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
LAMBDA=${LAMBDA:-0.5}
SEED=${SEED:-2}
TAG=${TAG:-clsw}
BASES="runs/probes/b1/ffwd_20261013T194211Z.parquet runs/probes/b1/ffwd_20261021T071312Z.parquet runs/probes/b1/ffwd_20261022T015624Z.parquet"
log "FragForward --class-weight $LAMBDA, fold 0, seed $SEED"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --seed $SEED \
  --class-weight $LAMBDA --workers 4 > runs/logs/${TAG}_f0.log 2>&1 || { log "training failed"; exit 1; }
R=$(grep -m1 'Run directory' runs/logs/${TAG}_f0.log | awk '{print $NF}')
log "trained: $R; best dev $(grep -E '^epoch' runs/logs/${TAG}_f0.log | grep -oE 'dev isomer MRR [0-9.]+' | awk '{print $NF}' | sort -r | head -1)"
python -u scripts/train_fragforward.py --resume "$R" --eval-only "runs/probes/b1/$(basename "$R").parquet" --eval-set heldout --eval-max 30000 \
  --workers 4 > runs/logs/${TAG}_eval.log 2>&1 || { log "held-out evaluation failed"; exit 1; }
python -u scripts/probes/ac_heldout.py --base $BASES --new "runs/probes/b1/$(basename "$R").parquet" --out runs/probes/${TAG}_heldout \
  > runs/logs/${TAG}_heldout.log 2>&1 || { log "superclass table failed"; exit 1; }
log "held-out: $(grep -E '^\| (16 superclasses|16 superclasses, AC-weighted|other superclasses|no superclass) ' runs/probes/${TAG}_heldout.md | cut -d'|' -f2,7,8 | tr '\n' ' ')"
log "$TAG done"
