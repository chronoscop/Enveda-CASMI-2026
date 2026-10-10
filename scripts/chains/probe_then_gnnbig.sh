#!/bin/bash
# After the GPU dry run of casmi-v3-fwd2 (one CPU-heavy job at a time):
#   1. PubChem pass-1 forward recall probe (CPU workers + light GPU scoring);
#   2. GPU: bigger GNN forward model, fold 0 (dim 512, 8 message-passing layers; baseline runs/fwd_20261010T061637Z =
#      dim 384, 6 layers: dev NLL 3.6852, matched cosine 0.4808) in its own screen;
#   (the CPU-only dry run is replaced by a micro-benchmark of the two forward scorers on the CPU, run by hand)
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "probe: PubChem pass-1 forward recall (fold-0 MLP forward model)"
python scripts/probes/pubchem_forward_recall.py runs/fwd_20261010T013242Z --per-band 120 2>&1 | tee runs/logs/probe_pc_fwd_recall.log
log "probe done"
log "GPU: bigger GNN forward model, fold 0"
screen -dmS gnnbig bash -c "python scripts/train_forward.py --annot runs/annot_full_20261010T012540Z --fold 0 --encoder gnn --dim 512 --gnn-layers 8 2>&1 | tee runs/logs/fwd_gnnbig_fold0.log"
until grep -q "Model .* parameters\|Traceback" runs/logs/fwd_gnnbig_fold0.log 2>/dev/null; do sleep 20; done
log "GNN run loaded: $(grep -m1 'Model' runs/logs/fwd_gnnbig_fold0.log)"
