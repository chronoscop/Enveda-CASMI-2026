#!/bin/bash
# Instrument-flag checks (external review round 4): (1) counterfactual flip q_tims=1 at prediction for the control and the
# E-twin rankers; (2) rankers trained without q_tims, with and without E twins. Waits for the E-twin + fragments M3.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
until grep -q "total [0-9.]* min" runs/logs/rb_m3_e03_frag.log 2>/dev/null; do sleep 30; done
M3F=$(grep -m1 "Run directory" runs/logs/rb_m3_e03_frag.log | awk '{print $3}')
FR=$(grep -m1 "Run directory" runs/logs/rb_fragcv.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261011T154602Z --generated runs/gen_20261011T224453Z --forward runs/fwdcv_20261011T230009Z,runs/fwdcv_20261011T231825Z --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights"
log "flip q_tims=1: control ranker (no E twins, no fragments)"
python -u scripts/train_m3.py $COMMON --e-share 0 --reuse-m3 runs/m3_20261012T023000Z --predict-with q_tims=1 --baseline-m3 runs/m3_20261012T023000Z > runs/logs/qt_flip_control.log 2>&1
log "flip q_tims=1: E-twin ranker with fragments ($M3F)"
python -u scripts/train_m3.py $COMMON --e-share 0.3 --fragments $FR --reuse-m3 $M3F --predict-with q_tims=1 --baseline-m3 $M3F > runs/logs/qt_flip_etwin.log 2>&1
log "no q_tims: E twins 0.3 + fragments, with final"
python -u scripts/train_m3.py $COMMON --e-share 0.3 --fragments $FR --drop-features q_tims --baseline-m3 $M3F --final > runs/logs/qt_noflag_e03.log 2>&1
log "no q_tims: no E twins + fragments"
python -u scripts/train_m3.py $COMMON --e-share 0 --fragments $FR --drop-features q_tims --baseline-m3 $M3F > runs/logs/qt_noflag_e0.log 2>&1
log "instrument-flag checks done"
