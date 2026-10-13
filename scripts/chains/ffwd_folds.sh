#!/bin/bash
# FragForward folds 1-4 (fold 0 = runs/ffwd_20261013T194211Z), one after the other on the GPU, for the subset M3 test of the
# new score family. Started while the fold-0 stacking probe was still running (the GPU was idle); stop it if that probe says stop.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for f in ${@:-1 2 3 4}; do
    log "FragForward fold $f"
    python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --fold $f --workers 8 > runs/logs/ffwd_f$f.log 2>&1 \
        || { log "fold $f failed"; exit 1; }
    log "fold $f: $(grep -E '^epoch' runs/logs/ffwd_f$f.log | tail -n 1 | cut -c1-60) ... $(grep -oE 'dev isomer MRR [0-9.]+' runs/logs/ffwd_f$f.log | tail -n 1)"
done
log "FragForward folds done"
