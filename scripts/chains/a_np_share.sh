#!/bin/bash
# After the dual-forward M3 (CPU free): the submitted configuration with half of view A's weight on its NP queries.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
until [ -s runs/logs/loss_dualfwd.log ]; do sleep 60; done
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z \
  --generated runs/gen_20261009T190222Z --forward runs/fwdcv_20261010T112637Z --a-np-share 0.5 \
  --baseline-m3 runs/m3_20261010T113851Z 2>&1 | tee runs/logs/m3_anp05.log
