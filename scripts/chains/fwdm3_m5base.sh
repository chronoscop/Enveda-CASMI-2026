#!/bin/bash
# Wait for the forward models of folds 0-4, score every CV candidate of the M5-base pipeline, train M3 with forward features.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
until grep -q "Total .* min" runs/logs/fwd_fold4.log 2>/dev/null; do sleep 60; done
M=""
for f in 0 1 2 3 4; do
  d=$(grep -m1 "Run directory" runs/logs/fwd_fold$f.log | awk '{print $3}')
  [ -f "$d/best.pt" ] || { echo "missing forward model for fold $f: $d"; exit 1; }
  M="$M,$f=$d"
done
M=${M#,}
echo "models: $M"
python scripts/forward_cv.py --models "$M" --pubchem-run runs/pcx_20261009T151827Z --generated-run runs/gen_20261009T190222Z 2>&1 | tee runs/logs/fwdcv_m5base.log
FC=$(grep -m1 "Run directory" runs/logs/fwdcv_m5base.log | awk '{print $3}')
[ -f "$FC/scores.parquet" ] || { echo "forward_cv failed"; exit 1; }
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z \
  --generated runs/gen_20261009T190222Z --forward "$FC" --baseline-m3 runs/m3_20261009T191654Z --final 2>&1 | tee runs/logs/m3_fwd_m5base.log
