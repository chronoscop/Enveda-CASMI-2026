#!/bin/bash
# Phase 1 (forward training recipe), fold 0, big GNN: R0 current recipe with every epoch saved; R1 library x structure reweighted sampling.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
C="--annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --encoder gnn --dim 512 --gnn-layers 8 --save-epochs"
python -u scripts/train_forward.py $C > runs/logs/p1_r0.log 2>&1
python -u scripts/train_forward.py $C --lib-shares enveda-180=0.40,pluskal_ms2=0.11,rest=0.49 > runs/logs/p1_r1.log 2>&1
