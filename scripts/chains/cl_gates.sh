#!/bin/bash
# The joint embedding's two gates once fold 0's six epochs are done (2026-10-22; docs/experiments.md 04:54 and 05:30 UTC):
# gate 1 = scripts/probes/contrastive_heldout.py on fold 0's held-out (spectrum, isomer) pairs next to FragForward (needs the pair
# dump of train_fragforward.py --eval-dump), gate 2 = fold 0's CV candidates scored by forward_cv.py with the fold-0 model and
# fused post hoc with the set3tss M3 OOF score (scripts/probes/contrastive_fusion.py; the decision rule is gate 2's).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
CL=runs/cl_20261022T045500Z
while ! grep -qE "^Total|Traceback|Error" runs/logs/cl_f0.log 2>/dev/null; do sleep 120; done
grep -q "^Total" runs/logs/cl_f0.log || { log "contrastive training failed"; exit 1; }
log "training done: $(grep '^Total' runs/logs/cl_f0.log)"
while ! grep -qE "^exit" runs/logs/cl_ffwd_dump.log 2>/dev/null; do sleep 60; done
if grep -q "^exit 0" runs/logs/cl_ffwd_dump.log; then
  python -u scripts/probes/contrastive_heldout.py --cl $CL > runs/logs/cl_gate1.log 2>&1; echo "exit $?" >> runs/logs/cl_gate1.log
  log "gate 1: $(grep -E '^\| COCONUT \|' runs/logs/cl_gate1.log)"
else
  log "pair dump failed: gate 1 skipped"
fi
python -u scripts/forward_cv.py --models 0=$CL --folds 0 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z \
  --workers 6 > runs/logs/cl_gate2_fwdcv.log 2>&1
echo "exit $?" >> runs/logs/cl_gate2_fwdcv.log
grep -q "^exit 0" runs/logs/cl_gate2_fwdcv.log || { log "gate 2 scoring failed"; exit 1; }
FW=$(grep -m1 "Run directory" runs/logs/cl_gate2_fwdcv.log | awk '{print $3}')
python -u scripts/probes/contrastive_fusion.py --scores $FW > runs/logs/cl_gate2.log 2>&1; echo "exit $?" >> runs/logs/cl_gate2.log
log "gate 2: $(grep -E '^\| (A_x|B|B_pc|C_gen) \|' runs/logs/cl_gate2.log | tr '\n' ' ')"
log "cl gates done"
