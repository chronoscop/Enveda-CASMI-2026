#!/bin/bash
# Shortcut control for FragForward (external review round 12: the largest risk is a structure-only signal): 1,000 fold-0
# queries scored with another query's spectra, then the stacking probe for the shuffled and the real scores on those queries.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
R=runs/ffwd_20261013T194211Z
REAL=runs/fwdcv_20261013T205323Z
BASE=runs/m3_20261013T194644Z
log "shuffled-spectra scores"
python -u scripts/forward_cv.py --models 0=$R --pubchem-run runs/pcx_20261011T154602Z --generated-run runs/gen_20261012T182146Z --workers 10 \
    --sample-queries 1000 --shuffle-spectra > runs/logs/ffwd_shuffle_cv.log 2>&1 || { log "scoring failed"; exit 1; }
S=$(grep -m1 "Run directory" runs/logs/ffwd_shuffle_cv.log | awk '{print $3}')
python scripts/probes/stack_probe.py $BASE $S --restrict $S > runs/logs/ffwd_shuffle_stack.log 2>&1 || { log "probe failed"; exit 1; }
python scripts/probes/stack_probe.py $BASE $REAL --restrict $S --out runs/logs/ffwd_real_on_sample.md > runs/logs/ffwd_real_on_sample.log 2>&1 || { log "probe failed"; exit 1; }
log "shuffle control done"
