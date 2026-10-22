#!/bin/bash
# The late-interaction model's two gates once fold 0's six epochs are done (docs/experiments.md 2026-10-22 19:27 and 20:36 UTC):
# gate 1 = scripts/probes/late_heldout.py on fold 0's held-out pairs next to FragForward; gate 2 = fold 0's CV candidates scored
# by forward_cv.py with the fold-0 model, fused post hoc with the M3 OOF score of the hot configuration (xendcg seed 0, v25's
# rankers; set3tss seed 0 reported too).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
CL=runs/cl_20261022T192736Z
while ! grep -qE "^Total|Traceback|Error" runs/logs/late_f0.log 2>/dev/null; do sleep 60; done
grep -q "^Total" runs/logs/late_f0.log || { log "training failed"; exit 1; }
log "training done: $(grep '^Total' runs/logs/late_f0.log)"
python -u scripts/probes/late_heldout.py --cl $CL > runs/logs/late_gate1.log 2>&1; echo "exit $?" >> runs/logs/late_gate1.log
log "gate 1: $(grep -E '^\| COCONUT \|' runs/logs/late_gate1.log)"
python -u scripts/forward_cv.py --models 0=$CL --folds 0 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z \
  --workers 12 > runs/logs/late_gate2_fwdcv.log 2>&1
echo "exit $?" >> runs/logs/late_gate2_fwdcv.log
grep -q "^exit 0" runs/logs/late_gate2_fwdcv.log || { log "gate 2 scoring failed"; exit 1; }
FW=$(grep -m1 "Run directory" runs/logs/late_gate2_fwdcv.log | awk '{print $3}')
echo "$FW" > runs/logs/late_gate2_scores.txt
X0=$(cut -d, -f1 runs/logs/xendcg_runs.txt)
python -u scripts/probes/contrastive_fusion.py --scores $FW --m3-run $X0 > runs/logs/late_gate2.log 2>&1; echo "exit $?" >> runs/logs/late_gate2.log
cp runs/probes/contrastive_fusion.md runs/probes/late_fusion_xendcg.md
python -u scripts/probes/contrastive_fusion.py --scores $FW --m3-run runs/m3_20261020T195007Z_3 > runs/logs/late_gate2_set3tss.log 2>&1
cp runs/probes/contrastive_fusion.md runs/probes/late_fusion_set3tss.md
log "gate 2 (xendcg): $(grep -E '^\| (A_x|B|B_pc|C_gen) \|' runs/logs/late_gate2.log | tr '\n' ' ')"
log "late gates done"
