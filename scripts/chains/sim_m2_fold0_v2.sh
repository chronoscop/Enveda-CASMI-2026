#!/bin/bash
# Forward augmentation, debiased variant (2026-10-16 01:05 AZ; the first variant failed its line: B +0.037 but A -0.065 and
# B timsTOF -0.022, the signature of a "has no real spectra" prior plus simulated spectra posing as real timsTOF): every pool
# structure (100-1,500 Da) is simulated, also those with training spectra, and the simulated spectra carry the 'other'
# instrument one-hot in M2's condition vector (the forward model still simulates timsTOF). Same M2 recipe, equal optimizer
# steps (10 epochs over ~4.0M rows ~ 20 epochs over the 1.92M real rows). Line as before plus B timsTOF >= -0.005.
cd /root/Enveda-CASMI-2026 || exit 1
SIM=runs/sim_$(date -u +%Y%m%dT%H%M%SZ)
echo "[$(TZ=America/Phoenix date +%H:%M:%S)] simulate fold 0 (all structures, labelled other) -> $SIM"
OMP_NUM_THREADS=4 .venv/bin/python -u scripts/simulate_spectra.py --forward runs/fwd_20261011T101809Z --floor 0.05 --all-structures \
  --label-instrument simulated --out "$SIM" || { echo "exit 1 (simulation failed)"; exit 1; }
echo "[$(TZ=America/Phoenix date +%H:%M:%S)] M2 fold 0 with the simulated spectra"
OMP_NUM_THREADS=4 .venv/bin/python -u scripts/train_m2.py --m1-run runs/m1_20261011T042236Z --folds 0 --arch transformer \
  --layers 4 --hidden 1024 --dropout 0.1 --lr 3e-4 --weight-decay 1e-4 --batch-size 512 --warmup-steps 2000 --max-epochs 10 \
  --patience 100 --d-model 256 --heads 8 --n-freq 32 --max-peaks 64 --sim "$SIM"
echo "exit $? [$(TZ=America/Phoenix date +%H:%M:%S)] simulated-spectra M2 fold 0 (v2) done"
