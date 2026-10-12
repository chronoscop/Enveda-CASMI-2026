#!/bin/bash
# Seed ensemble of the big-GNN forward model in the CV: after the seed-2 fold models (screen seed2) and the generator-v2
# forward scoring (it uses the GPU first), score every CV candidate with the seed-2 fold models, average with the
# seed-1 scores (runs/fwdcv_20261011T231825Z) and train the X1 ranker on the averaged gfwd features (paired with X1).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]seed2[[:space:]]"; do sleep 30; done
until grep -q "total [0-9.]* min" runs/logs/gen_v2_gfwd.log 2>/dev/null || ! screen -ls | grep -q "[.]genv2eval[[:space:]]"; do sleep 30; done
M="0=runs/fwd_20261012T062233Z"
for F in 1 2 3 4; do
  R=$(grep -m1 "Run directory" runs/logs/seed2_f$F.log | awk '{print $3}')
  [ -f "$R/best.pt" ] || { log "seed-2 fold $F missing"; exit 1; }
  M="$M,$F=$R"
done
log "forward CV scores with the seed-2 GNN fold models"
python -u scripts/forward_cv.py --models $M --pubchem-run /root/Enveda-CASMI-2026/runs/pcx_20261011T154602Z --generated-run /root/Enveda-CASMI-2026/runs/gen_20261011T224453Z > runs/logs/seed2_fwdcv.log 2>&1 || exit 1
S2=$(grep -m1 "Run directory" runs/logs/seed2_fwdcv.log | awk '{print $3}')
python scripts/average_forward_scores.py runs/fwdcv_20261011T231825Z $S2 > runs/logs/seed2_average.log 2>&1 || exit 1
AVG=$(tail -n 1 runs/logs/seed2_average.log)
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261011T154602Z --generated runs/gen_20261011T224453Z --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --fragments runs/fragcv_20261012T025834Z --reference runs/refcv_20261012T064806Z --drop-features q_tims"
log "M3 with the two-seed GNN ensemble ($AVG), paired with X1"
python -u scripts/train_m3.py $COMMON --forward runs/fwdcv_20261011T230009Z,$AVG --baseline-m3 runs/m3_20261012T070128Z > runs/logs/seed2_m3.log 2>&1
log "seed-ensemble CV done"
