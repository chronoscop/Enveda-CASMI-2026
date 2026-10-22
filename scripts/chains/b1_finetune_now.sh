#!/bin/bash
# B1 second half, started at once (2026-10-21 17:40 Arizona): pfull's FragForward scoring turned out CPU-bound (GPU utilization ~22%),
# so the fold-0 fine-tune shares the GPU instead of waiting for the scoring to end (scripts/chains/b1_finetune.sh waited for it); the
# resident-memory guard stays. Then the held-out evaluation of the new run (the two baselines are done) and the novelty split.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
rss_gb() { awk '/^total_rss /{print int($2 / 1e9)}' /sys/fs/cgroup/memory/memory.stat; }
GPRE=runs/gpre_20261021T205328Z
log "starting now: pfull's FragForward scoring is CPU-bound (GPU utilization ~22%)"
while [ "$(rss_gb)" -gt 150 ]; do sleep 120; done
log "3 FragForward fold 0 from the pretrained encoder (resident memory $(rss_gb) GB)"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --seed 2 \
  --init-encoder "$GPRE/encoder.pt" --workers 6 > runs/logs/b1_ffwd_f0.log 2>&1 || { log "fine-tune failed"; exit 1; }
FF=$(grep -m1 'Run directory' runs/logs/b1_ffwd_f0.log | awk '{print $NF}')
log "fine-tune done: $FF; $(grep -E '^epoch 7' runs/logs/b1_ffwd_f0.log | cut -c1-120)"
log "4 reciprocal ranks on fold 0's held-out structures"
python -u scripts/train_fragforward.py --resume "$FF" --eval-only "runs/probes/b1/$(basename "$FF").parquet" --eval-set heldout \
  --eval-max 30000 --workers 6 >> runs/logs/b1_eval.log 2>&1 || { log "eval failed"; exit 1; }
log "eval: $(grep 'eval-only' runs/logs/b1_eval.log | tail -1 | cut -c1-120)"
log "5 novelty split"
python -u scripts/probes/b1_novelty.py --base runs/probes/b1/ffwd_20261013T194211Z.parquet runs/probes/b1/ffwd_20261021T071312Z.parquet \
  --new "runs/probes/b1/$(basename "$FF").parquet" > runs/logs/b1_novelty.log 2>&1 || { log "novelty failed"; exit 1; }
log "b1 done"
