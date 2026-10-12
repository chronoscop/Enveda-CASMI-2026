#!/bin/bash
# X1 retrained after the C_gen popularity fix (train_m3.py 2026-10-12): the baseline for everything that follows.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261011T154602Z --generated runs/gen_20261011T224453Z --forward runs/fwdcv_20261011T230009Z,runs/fwdcv_20261011T231825Z --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --fragments runs/fragcv_20261012T025834Z --reference runs/refcv_20261012T064806Z --drop-features q_tims --baseline-m3 runs/m3_20261012T070128Z --final > runs/logs/x1_fixed.log 2>&1
