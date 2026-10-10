#!/bin/bash
# After chain2 (M5-large PubChem -> generation -> M3): forward-model scores of its candidates and M3 with forward features.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
until grep -q "total [0-9.]* min" runs/logs/m3_m5L.log 2>/dev/null && grep -q "Total .* min" runs/logs/fwd_fold4.log 2>/dev/null; do sleep 120; done
PCX=$(grep -m1 "Run directory" runs/logs/pcx_m5L.log | awk '{print $3}')
GEN=$(grep -m1 "Run directory" runs/logs/gen_m5L.log | awk '{print $3}')
M3=$(grep -m1 "Run directory" runs/logs/m3_m5L.log | awk '{print $3}')
[ -f "$PCX/candidates.parquet" ] && [ -f "$GEN/candidates.parquet" ] && [ -f "$M3/results.parquet" ] || { echo "chain2 outputs missing: $PCX $GEN $M3"; exit 1; }
M=""
for f in 0 1 2 3 4; do
  d=$(grep -m1 "Run directory" runs/logs/fwd_fold$f.log | awk '{print $3}')
  [ -f "$d/best.pt" ] || { echo "missing forward model for fold $f: $d"; exit 1; }
  M="$M,$f=$d"
done
M=${M#,}
echo "pcx $PCX gen $GEN m3 $M3 models $M"
python scripts/forward_cv.py --models "$M" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/fwdcv_m5L.log
FC=$(grep -m1 "Run directory" runs/logs/fwdcv_m5L.log | awk '{print $3}')
[ -f "$FC/scores.parquet" ] || { echo "forward_cv failed"; exit 1; }
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T151827Z --pubchem "$PCX" \
  --generated "$GEN" --forward "$FC" --baseline-m3 "$M3" --final 2>&1 | tee runs/logs/m3_fwd_m5L.log
FM3=$(grep -m1 "Run directory" runs/logs/m3_fwd_m5L.log | awk '{print $3}')
python scripts/loss_by_density.py "$FM3" --baseline "$M3" > runs/logs/loss_fwd_m5L.log 2>&1
