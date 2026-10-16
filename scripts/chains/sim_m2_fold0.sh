#!/bin/bash
# Forward augmentation premise check (2026-10-16): fold 0's GNN forward model simulates the pool structures without training
# spectra ([M+H]+, timsTOF, 20/40/60 eV; peaks >= 5% of the largest: the real timsTOF peak counts at M2's 1% floor), then M2 fold 0 trains on real + simulated spectra with the v15 M2 recipe at equal
# optimizer steps (12 epochs over ~3.3M rows ~ 20 epochs over the 1.92M real rows). Compare with runs/m2_20261011T051116Z fold 0.
cd /root/Enveda-CASMI-2026 || exit 1
SIM=runs/sim_$(date -u +%Y%m%dT%H%M%SZ)
echo "[$(TZ=America/Phoenix date +%H:%M:%S)] simulate fold 0 -> $SIM"
OMP_NUM_THREADS=4 .venv/bin/python -u scripts/simulate_spectra.py --forward runs/fwd_20261011T101809Z --floor 0.05 --out "$SIM" \
  || { echo "exit 1 (simulation failed)"; exit 1; }
echo "[$(TZ=America/Phoenix date +%H:%M:%S)] M2 fold 0 with the simulated spectra"
OMP_NUM_THREADS=4 .venv/bin/python -u scripts/train_m2.py --m1-run runs/m1_20261011T042236Z --folds 0 --arch transformer \
  --layers 4 --hidden 1024 --dropout 0.1 --lr 3e-4 --weight-decay 1e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 12 \
  --patience 100 --d-model 256 --heads 8 --n-freq 32 --max-peaks 64 --sim "$SIM"
echo "exit $? [$(TZ=America/Phoenix date +%H:%M:%S)] simulated-spectra M2 fold 0 done"
