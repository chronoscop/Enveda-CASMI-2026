#!/bin/bash
# Early read of the contrastive embedding (review section 30): fold 0's converged model (6 epochs, dev MRR 0.688) on a sample
# of 1,500 fold-0 queries, real and shuffled spectra, stacked on the v15 rankers' out-of-fold scores (scripts/probes/stack_probe.py).
# Gate (review section 30, fixed before the run): pooled B + B_pc + C_gen stacked gain lower bound > 0 and point >= +0.001;
# the shuffled-spectra control near 0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
CL=runs/cl_20261015T183913Z
PCK=runs/pcx_20261014T172314Z
GEN=runs/gen_20261015T043315Z
OOF=runs/m3_20261015T190122Z
run_dir() { grep -m1 "Run directory" "runs/logs/$1.log" | awk '{print $3}'; }
log "contrastive fold 0: scores of a 1,500-query sample"
OMP_NUM_THREADS=2 nice -n 12 python -u scripts/forward_cv.py --models 0=$CL --pubchem-run $PCK --generated-run $GEN --folds 0 --sample-queries 1500 --workers 6 > runs/logs/cl0_scores.log 2>&1 || { log "scores failed"; exit 1; }
OMP_NUM_THREADS=2 nice -n 12 python -u scripts/forward_cv.py --models 0=$CL --pubchem-run $PCK --generated-run $GEN --folds 0 --sample-queries 1500 --workers 6 --shuffle-spectra > runs/logs/cl0_shuffle.log 2>&1 || { log "shuffled scores failed"; exit 1; }
S=$(run_dir cl0_scores); C=$(run_dir cl0_shuffle)
nice -n 12 python -u scripts/probes/stack_probe.py $OOF $S --other runs/fwdcv_20261015T083846Z --folds 0 --restrict $S > runs/logs/cl0_stack.log 2>&1
nice -n 12 python -u scripts/probes/stack_probe.py $OOF $C --folds 0 --restrict $C > runs/logs/cl0_stack_shuffle.log 2>&1
log "contrastive fold-0 probe done: runs/logs/cl0_stack.log, runs/logs/cl0_stack_shuffle.log"
