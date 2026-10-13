#!/bin/bash
# FragForward, fold 0 (external review rounds 9-13). After the training in screen ffwd0: the PubChem-list retrieval probe,
# paired with the current fold-0 GNN (diagnostic); the scores of every fold-0 CV candidate (pool, PubChem, generated); the
# stacking probe on the v12 ranker's out-of-fold scores (runs/m3_20261013T194644Z = v12's fold models, --save-oof).
# Gate, fixed beforehand (round 11): over B + B_pc + C_gen, all >= +0.005 and the cold band >= +0.01; then the subset M3.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]ffwd0[[:space:]]"; do sleep 20; done
R=$(grep -m1 "Run directory" runs/logs/ffwd_f0.log | awk '{print $3}')
grep -q "^exit 0" runs/logs/ffwd_f0.log && [ -f "$R/best.pt" ] || { log "training failed"; exit 1; }
if [ ! -f "$R/probe_retrieval_pubchem.md" ]; then
    log "retrieval probe of $R"
    python -u scripts/probes/forward_retrieval.py $R > runs/logs/ffwd_f0_probe.log 2>&1 || { log "probe failed"; exit 1; }
    python scripts/probes/compare_probes.py $R runs/fwd_20261011T101809Z > runs/logs/ffwd_f0_vs_gnn.log 2>&1
fi
log "scores of the fold-0 candidates"
python -u scripts/forward_cv.py --models 0=$R --pubchem-run runs/pcx_20261011T154602Z --generated-run runs/gen_20261012T182146Z --workers 10 \
    > runs/logs/ffwd_f0_cv.log 2>&1 || { log "scoring failed"; exit 1; }
S=$(grep -m1 "Run directory" runs/logs/ffwd_f0_cv.log | awk '{print $3}')
log "stacking probe of $S"
python scripts/probes/stack_probe.py runs/m3_20261013T194644Z $S --other runs/fwdcv_20261013T025553Z > runs/logs/ffwd_f0_stack.log 2>&1 || { log "stacking probe failed"; exit 1; }
log "FragForward fold 0 chain done"
