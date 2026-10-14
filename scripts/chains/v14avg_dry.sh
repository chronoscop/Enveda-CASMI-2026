#!/bin/bash
# Check of the ranker-averaging path: v14 with its three seeds' final rankers (export_bundle --m3-extra), GPU dry run on
# the placeholder test, compared with the single-seed v14 dry run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
python scripts/export_bundle.py outputs/bundles/casmi-v3-v14avg --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run runs/m3_20261014T074131Z --m3-extra runs/m3_20261014T082425Z,runs/m3_20261014T091727Z --forward-final runs/fwd_20261010T040025Z \
  --forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z --slug casmi-v3-m0 2>&1 | tail -1
log "dry run"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-v14avg --threads 4 --out outputs/dryrun_v14avg_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-400
log "averaging dry run done"
