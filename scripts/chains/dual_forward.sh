#!/bin/bash
# After the float32 GNN scores of the M5-base candidates: M3 with both forward models (MLP fwd_*, GNN gfwd_*),
# paired against the submitted M3 (MLP forward only), then the density report.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
until grep -q "scores;" runs/logs/fwdcv32_gnn_m5base.log 2>/dev/null; do
  grep -q "Traceback" runs/logs/fwdcv32_gnn_m5base.log 2>/dev/null && { echo "GNN scoring failed"; exit 1; }
  sleep 60
done
G=$(grep -m1 "Run directory" runs/logs/fwdcv32_gnn_m5base.log | awk '{print $3}')
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z \
  --generated runs/gen_20261009T190222Z --forward runs/fwdcv_20261010T112637Z,"$G" --baseline-m3 runs/m3_20261010T113851Z 2>&1 | tee runs/logs/m3_dualfwd.log
D=$(grep -m1 "Run directory" runs/logs/m3_dualfwd.log | awk '{print $3}')
python scripts/loss_by_density.py "$D" --baseline runs/m3_20261010T113851Z > runs/logs/loss_dualfwd.log 2>&1
