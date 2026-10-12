#!/bin/bash
# Phase 2a: reference-spectrum evidence features (REFERENCE_FEATURES) in the 2 x 2 with the instrument flag q_tims.
# X1: no flag + reference features (vs the no-flag ranker); X2: flag + reference features (vs the submitted v10 ranker);
# each also predicted with every query read as a timsTOF query (reference_cv.py --as-family timstof; X2 with q_tims=1 too).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
REF=$1
python -u scripts/reference_cv.py --m1-run runs/m1_20261011T042236Z --as-family timstof > runs/logs/refcv_tims.log 2>&1 || exit 1
REFT=$(grep -m1 "Run directory" runs/logs/refcv_tims.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261011T154602Z --generated runs/gen_20261011T224453Z --forward runs/fwdcv_20261011T230009Z,runs/fwdcv_20261011T231825Z --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --fragments runs/fragcv_20261012T025834Z --reference $REF"
log "X1: no q_tims + reference features (baseline: no-flag ranker)"
python -u scripts/train_m3.py $COMMON --drop-features q_tims --baseline-m3 runs/m3_20261012T041431Z --final > runs/logs/ref_x1.log 2>&1 || exit 1
X1=$(grep -m1 "Run directory" runs/logs/ref_x1.log | awk '{print $3}')
log "X1 read as timsTOF queries ($X1)"
python -u scripts/train_m3.py $COMMON --drop-features q_tims --reuse-m3 $X1 --reference-predict $REFT --baseline-m3 $X1 > runs/logs/ref_x1_tims.log 2>&1
log "X2: q_tims + reference features (baseline: v10 ranker)"
python -u scripts/train_m3.py $COMMON --baseline-m3 runs/m3_20261012T032540Z --final > runs/logs/ref_x2.log 2>&1 || exit 1
X2=$(grep -m1 "Run directory" runs/logs/ref_x2.log | awk '{print $3}')
log "X2 read as timsTOF queries ($X2)"
python -u scripts/train_m3.py $COMMON --reuse-m3 $X2 --reference-predict $REFT --predict-with q_tims=1 --baseline-m3 $X2 > runs/logs/ref_x2_tims.log 2>&1
log "reference-feature runs done"
