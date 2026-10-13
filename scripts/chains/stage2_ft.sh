#!/bin/bash
# Two-stage discriminative fine-tuning of the graph forward model, fold 0 (external review rounds 9-12: the outpost of the
# re-ranker project). Stage 1 = runs/fwd_20261013T164037Z (80% of the training structures, generative). Stage 2 here:
# its held-out 20% of structures, NLL + list-wise ranking loss over the own structure and 15 same-formula pool isomers,
# scores standardised within the candidate set, lr 1e-4, 3 epochs; rank weight 1 and 0.3. Then the PubChem-list
# retrieval probe of fold 0 for the stage-1 model and both fine-tuned models, compared with the current fold-0 model
# (runs/fwd_20261011T101809Z, all structures). Pass: cold band >= +0.02 and no band below -0.01 against the current model.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
S1=runs/fwd_20261013T164037Z
CUR=runs/fwd_20261011T101809Z
log "probe of the stage-1 model"
python -u scripts/probes/forward_retrieval.py $S1 > runs/logs/stage1_probe.log 2>&1 || { log "probe failed"; exit 1; }
python scripts/probes/compare_probes.py $S1 $CUR > runs/logs/stage1_vs_current.log 2>&1
for w in 1 0.3; do
    log "stage 2, rank weight $w"
    python -u scripts/train_forward.py --init $S1 --stage2-only --rank-weight $w --decoys 15 --standardize --tau 0.5 --lr 1e-4 --epochs 3 \
        --batch-size 128 > runs/logs/stage2_w$w.log 2>&1 || { log "stage 2 failed"; exit 1; }
    S2=$(grep -m1 "Run directory" runs/logs/stage2_w$w.log | awk '{print $3}')
    python -u scripts/probes/forward_retrieval.py $S2 > runs/logs/stage2_w${w}_probe.log 2>&1 || { log "probe failed"; exit 1; }
    python scripts/probes/compare_probes.py $S2 $CUR > runs/logs/stage2_w${w}_vs_current.log 2>&1
    python scripts/probes/compare_probes.py $S2 $S1 > runs/logs/stage2_w${w}_vs_stage1.log 2>&1
done
log "two-stage fine-tuning probe done"
