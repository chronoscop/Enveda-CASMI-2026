#!/bin/bash
# Submission prep for the popularity candidate (runs/m3_20261011T034322Z; bundle outputs/bundles/casmi-v3-pop): after the
# bigger-GNN final frees the GPU, the equivalence check (PubChem pass-1 forward + popularity, live) and the GPU dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
until grep -q "Total .* min\|Traceback" runs/logs/fwd_gnnbig_final.log 2>/dev/null; do sleep 60; done
log "equivalence check runs/m3_20261011T034322Z"
python scripts/check_m3_equivalence.py runs/m3_20261011T034322Z --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/pop_equivalence.log
grep -q "^OK:" runs/logs/pop_equivalence.log || { log "equivalence check did not pass"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-pop --threads 4 --out outputs/dryrun_pop_gpu 2>&1 | tee runs/logs/pop_dryrun_gpu.log
grep -q "submission.csv validated" runs/logs/pop_dryrun_gpu.log || { log "GPU dry run failed"; exit 1; }
log "submission prep (popularity) done"
