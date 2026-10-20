#!/bin/bash
# v23 low-branch checks after scripts/chains/v23_package.sh's gated dry run (GPU memory): the low bundle alone on the whole placeholder
# (the gated dry run routes every placeholder molecule to the high branch, s* = 1), then the local twin of the Kaggle commit's smoke
# (each branch 10 molecules), to compare with the Kaggle smoke output.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
until grep -q "^exit" runs/logs/v23_dryrun.log 2>/dev/null; do sleep 30; done
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3ts --threads 4 --out outputs/dryrun_s3ts_gpu > runs/logs/v23_low_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v23_low_dryrun.log
python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3ts --gate 0.8 --threads 4 --smoke 20 \
  --out outputs/smoke_v23 > runs/logs/v23_smoke_local.log 2>&1
echo "exit $?" >> runs/logs/v23_smoke_local.log
