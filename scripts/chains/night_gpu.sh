#!/bin/bash
# Night GPU queue, 2026-10-22 (docs/experiments.md 01:55 UTC rows): (1) the shallow FragForward (--gnn-layers 3) fold 0 and its held-out
# evaluation against the two production-setting fold-0 runs; (2) once pfull's second FragForward seed scoring has exited (its CPU
# workers free), the second GNN seed scoring every candidate of pfull's generation (material for GNN seed averaging if pfull's arm B
# shows that averaging helps); (3) the regularized network ranker on the cold inputs, blended with cold tree c0, against c0 + c1.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
BASES="runs/probes/b1/ffwd_20261013T194211Z.parquet runs/probes/b1/ffwd_20261021T071312Z.parquet"

log "1 shallow FragForward fold 0"
python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --seed 2 \
  --gnn-layers 3 --workers 4 > runs/logs/shallow_ffwd_f0.log 2>&1 || { log "shallow fine-tune failed"; exit 1; }
SF=$(grep -m1 'Run directory' runs/logs/shallow_ffwd_f0.log | awk '{print $NF}')
log "shallow: $SF; best dev $(grep -E '^epoch' runs/logs/shallow_ffwd_f0.log | grep -oE 'dev isomer MRR [0-9.]+' | awk '{print $NF}' | sort -r | head -1)"
python -u scripts/train_fragforward.py --resume "$SF" --eval-only "runs/probes/b1/$(basename "$SF").parquet" --eval-set heldout --eval-max 30000 \
  --workers 4 > runs/logs/shallow_eval.log 2>&1 || { log "shallow eval failed"; exit 1; }
python -u scripts/probes/b1_novelty.py --base $BASES --new "runs/probes/b1/$(basename "$SF").parquet" --out runs/probes/shallow_novelty \
  > runs/logs/shallow_novelty.log 2>&1 || { log "shallow novelty failed"; exit 1; }
log "shallow held-out: $(grep -E '^\| (all|COCONUT) \|' runs/probes/shallow_novelty.md | cut -d'|' -f2,6,7,8 | tr '\n' ' ')"

log "2 second GNN seed scoring (after pfull's seed-1 FragForward scoring)"
while ! grep -q "^exit" runs/logs/pfull_fwd_s1.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/pfull_inputs.txt)"   # GEN FR F1 F2 F3 PCV
G1MODELS="0=runs/fwd_20261021T121549Z,1=runs/fwd_20261021T132643Z,2=runs/fwd_20261021T180535Z,3=runs/fwd_20261021T185308Z,4=runs/fwd_20261021T195031Z"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $G1MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
  --workers 8 > runs/logs/gnn_s1_scoring.log 2>&1 || { log "GNN seed-1 scoring failed"; exit 1; }
log "GNN seed-1 scores: $(grep -m1 'Run directory' runs/logs/gnn_s1_scoring.log | awk '{print $3}')"

log "3 regularized network ranker (cold inputs)"
python -u scripts/train_nn_ranker.py --inputs runs/probes/nnr/coldset3s_s0_inputs.parquet --tree runs/m3_20261020T221648Z_3 --seed 0 \
  --hidden 128 --dropout 0.3 > runs/logs/nnr_reg_cold_train.log 2>&1 || { log "regularized network failed"; exit 1; }
NR=$(grep -m1 "Run directory" runs/logs/nnr_reg_cold_train.log | awk '{print $NF}')
C0=runs/m3_20261020T221648Z_3; C1=runs/m3_20261020T221648Z
SHARES=$(cat runs/logs/f3_shares.txt)
CN=$(python scripts/probes/blend_rankers.py $C0 $NR --weight 0.5 | tail -1 | awk '{print $NF}')
CC=runs/probes/blend/m3_20261020T221648Z_3_x_m3_20261020T221648Z_w0.5
python scripts/scenario_table.py $CN $CC $SHARES > runs/logs/nnr_reg_cold_vs_coldtrees.log 2>&1
log "regularized cold blend vs c0 + c1: $(grep -m1 'main cell S1 × dm' runs/logs/nnr_reg_cold_vs_coldtrees.log | cut -c1-100); B_tims_np $(grep -E '^\| B_tims_np ' runs/logs/nnr_reg_cold_vs_coldtrees.log | cut -d'|' -f6)"
log "night gpu done"
