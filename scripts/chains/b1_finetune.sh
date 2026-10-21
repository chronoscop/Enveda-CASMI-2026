#!/bin/bash
# B1 second half (replaces steps 3-5 of scripts/chains/b1_pretrain.sh, which waited for the whole pfull chain): the pretraining is
# done (runs/gpre_20261021T205328Z); FragForward fold 0 from its encoder starts once pfull's GPU work is over (its second FragForward
# seed scoring, runs/logs/pfull_fwd_s1.log, has exited; the rest of pfull is CPU rankers) and the container's resident memory leaves
# room next to the rankers; then the held-out evaluation of the new run (the two baselines are done) and the novelty split.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
rss_gb() { awk '/^total_rss /{print int($2 / 1e9)}' /sys/fs/cgroup/memory/memory.stat; }
GPRE=runs/gpre_20261021T205328Z
log "waiting for pfull's GPU scoring to end"
while ! grep -q "^exit" runs/logs/pfull_fwd_s1.log 2>/dev/null; do sleep 120; done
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
