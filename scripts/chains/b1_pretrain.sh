#!/bin/bash
# B1 (2026-10-21; docs/experiments.md 10-21 19:30 UTC): structure-only pretraining of FragForward's graph encoder, then the fold-0
# premise. Corpus with 4 workers while pfull generates; pretraining in the GPU gap between the second GNN seed (gnnrest) and pfull's
# scoring (EPOCHS sized from the smoke run to end by ~17:00 Arizona); FragForward fold 0 from the pretrained encoder (production
# settings, --seed 2) once pfull is done, so the main line keeps the GPU; reciprocal ranks of it and the two baseline fold-0
# runs on the same spectra of fold 0's completely held-out structures (at most 2 per structure, up to 30,000; the MIST probe's
# verdict set); the split by the nearest training structure and COCONUT (view-B-like) rows.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
EPOCHS=${EPOCHS:-6}
log "1 corpus"
python -u scripts/pretrain_encoder.py --build-only --workers 4 > runs/logs/b1_corpus.log 2>&1 || { log "corpus failed"; exit 1; }
log "corpus done: $(grep -m1 '^corpus ' runs/logs/b1_corpus.log | cut -c1-240)"
while ! grep -qE "gnn seed 1 done|failed" runs/logs/gnn_seed1_rest_chain.log; do sleep 60; done
log "2 pretraining ($EPOCHS epochs)"
python -u scripts/pretrain_encoder.py --epochs "$EPOCHS" --workers 4 > runs/logs/b1_pretrain.log 2>&1 || { log "pretraining failed"; exit 1; }
GPRE=$(grep -m1 'Run directory' runs/logs/b1_pretrain.log | awk '{print $NF}')
log "pretraining done: $GPRE"
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 120; done
log "3 FragForward fold 0 from the pretrained encoder"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --seed 2 \
  --init-encoder "$GPRE/encoder.pt" --workers 6 > runs/logs/b1_ffwd_f0.log 2>&1 || { log "fine-tune failed"; exit 1; }
FF=$(grep -m1 'Run directory' runs/logs/b1_ffwd_f0.log | awk '{print $NF}')
log "fine-tune done: $FF"
log "4 reciprocal ranks on fold 0's held-out structures"
for r in runs/ffwd_20261013T194211Z runs/ffwd_20261021T071312Z "$FF"; do
  [ -f "runs/probes/b1/$(basename "$r").parquet" ] && continue
  python -u scripts/train_fragforward.py --resume "$r" --eval-only "runs/probes/b1/$(basename "$r").parquet" --eval-set heldout \
    --eval-max 30000 --workers 6 >> runs/logs/b1_eval.log 2>&1 || { log "eval $r failed"; exit 1; }
  log "eval $(basename "$r"): $(grep 'eval-only' runs/logs/b1_eval.log | tail -1 | cut -c1-120)"
done
log "5 novelty split"
python -u scripts/probes/b1_novelty.py --base runs/probes/b1/ffwd_20261013T194211Z.parquet runs/probes/b1/ffwd_20261021T071312Z.parquet \
  --new "runs/probes/b1/$(basename "$FF").parquet" > runs/logs/b1_novelty.log 2>&1 || { log "novelty failed"; exit 1; }
log "b1 done"
