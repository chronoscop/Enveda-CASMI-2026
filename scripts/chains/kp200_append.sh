#!/bin/bash
# Filler (review section 26 · addendum: k_p 100/200 when the CPU idles): the PubChem popularity pass with k_p 200 appended to
# the k_p 50 run (only the extra picks are computed; base rows and ids kept), while v15 stage 1 scores parents on the GPU.
# Starts when parent_rank.py has featurized its structures (its CPU phase); downstream scoring and rankers wait for v15.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "structures featurized" runs/logs/parent_rank_full.log 2>/dev/null; do sleep 30; done
log "k_p 200 appended to runs/pcx_20261014T172314Z"
OMP_NUM_THREADS=1 nice -n 5 python -u scripts/pubchem_cv.py --append-to runs/pcx_20261014T172314Z --k-p 200 \
    --index-popularity artifacts/pubchem_index_popularity/8b181373709bfcbe/counts.npy --workers 22 > runs/logs/kp200_append.log 2>&1
echo "exit $?" >> runs/logs/kp200_append.log
log "k_p 200 append done"
