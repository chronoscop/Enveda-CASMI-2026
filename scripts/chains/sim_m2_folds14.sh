#!/bin/bash
# Debiased forward augmentation, folds 1-4 (2026-10-16 01:30 AZ): fold 0 passed every check but the cold band by 0.002
# (+0.048 vs +0.05; A -0.008, B +0.041, B timsTOF +0.035), so the 5-fold model is built for the ranker-level tests (m2 feature,
# PubChem first pass, class-3 parents). Each fold's own GNN forward model simulates all pool structures into the fold-0
# simulation directory; then the fold-0 run is resumed with folds 0-4 (same recipe; fold 0 is only re-scored).
cd /root/Enveda-CASMI-2026 || exit 1
SIM=runs/sim_20261016T080331Z
RUN=runs/m2_20261016T080725Z
declare -A FWD=([1]=runs/fwd_20261011T112414Z [2]=runs/fwd_20261011T123012Z [3]=runs/fwd_20261011T133530Z [4]=runs/fwd_20261011T144037Z)
for k in 1 2 3 4; do
  echo "[$(TZ=America/Phoenix date +%H:%M:%S)] simulate fold $k (${FWD[$k]})"
  OMP_NUM_THREADS=4 .venv/bin/python -u scripts/simulate_spectra.py --forward "${FWD[$k]}" --floor 0.05 --all-structures \
    --label-instrument simulated --out "$SIM" || { echo "exit 1 (simulation of fold $k failed)"; exit 1; }
done
.venv/bin/python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "config.json"
c = json.loads(p.read_text())
c["folds"] = "0,1,2,3,4"
p.write_text(json.dumps(c, indent=1))
PY
echo "[$(TZ=America/Phoenix date +%H:%M:%S)] M2 folds 1-4 (resume $RUN)"
OMP_NUM_THREADS=4 .venv/bin/python -u scripts/train_m2.py --resume "$RUN"
echo "exit $? [$(TZ=America/Phoenix date +%H:%M:%S)] simulated-spectra M2 folds 1-4 done"
