#!/bin/bash
# Night 2026-10-10/11: PubChem pass 1 with the forward model (k_f 50 of the top 5,000 by s_m2; probe:
# test-proxy weighted recall 0.57 -> 0.68), then the whole CV chain on the new lists, paired against the combined
# candidate runs/m3_20261010T165451Z (same config otherwise: dual forward, NP share 0.5, M5-base M2, same generation run).
# Starts when the GPU is free (bigger-GNN fold 0 done). One heavy job per resource at a time.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
M="0=runs/fwd_20261010T013242Z,1=runs/fwd_20261010T020611Z,2=runs/fwd_20261010T023542Z,3=runs/fwd_20261010T030414Z,4=runs/fwd_20261010T033221Z"
G="0=runs/fwd_20261010T061637Z,1=runs/fwd_20261010T071110Z,2=runs/fwd_20261010T075500Z,3=runs/fwd_20261010T083843Z,4=runs/fwd_20261010T092229Z"
GEN=runs/gen_20261009T190222Z
log "waiting for the bigger-GNN fold 0 run to finish (GPU)"
until grep -q "Total .* min\|Traceback" runs/logs/fwd_gnnbig_fold0.log 2>/dev/null; do sleep 60; done
log "PubChem CV with forward pass 1 (k_f 50, forward_max 5000)"
python scripts/pubchem_cv.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --k-f 50 --forward-max 5000 \
  --forward-models "$M" 2>&1 | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/pcx_fwd.log
PCX=$(grep -m1 "Run directory" runs/logs/pcx_fwd.log | awk '{print $3}')
[ -f "$PCX/candidates.parquet" ] || { log "pubchem_cv failed"; exit 1; }
log "forward_cv MLP ($PCX)"
python scripts/forward_cv.py --models "$M" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/fwdcv_pcxf_mlp.log
FM=$(grep -m1 "Run directory" runs/logs/fwdcv_pcxf_mlp.log | awk '{print $3}')
log "forward_cv GNN ($PCX)"
python scripts/forward_cv.py --models "$G" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/fwdcv_pcxf_gnn.log
FG=$(grep -m1 "Run directory" runs/logs/fwdcv_pcxf_gnn.log | awk '{print $3}')
[ -f "$FM/scores.parquet" ] && [ -f "$FG/scores.parquet" ] || { log "forward_cv failed"; exit 1; }
log "M3, combined config, new PubChem lists"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem "$PCX" --generated "$GEN" \
  --forward "$FM,$FG" --a-np-share 0.5 --baseline-m3 runs/m3_20261010T165451Z --final 2>&1 | tee runs/logs/m3_pcxf.log
M3=$(grep -m1 "Run directory" runs/logs/m3_pcxf.log | awk '{print $3}')
[ -f "$M3/report.json" ] || { log "train_m3 failed"; exit 1; }
python scripts/loss_by_density.py "$M3" --baseline runs/m3_20261010T165451Z > runs/logs/loss_pcxf.log 2>&1
log "night chain done: $M3"
