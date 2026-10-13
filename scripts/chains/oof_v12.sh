#!/bin/bash
# Per-candidate out-of-fold scores of a ranker of the v12 family (its fold models reused, nothing fitted), the base of the
# stacking probe for new scorers (external review round 11: conditional logit of the answer on the OOF score + the new score).
#   scripts/chains/oof_v12.sh <M3 run whose fold models are reused> <log name> [features to drop, default q_tims]
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 \
    --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
    --drop-features ${3:-q_tims} --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX --ax-share 0.5 --f3 0.25 \
    --reuse-m3 $1 --save-oof > runs/logs/$2.log 2>&1
echo "exit $?" >> runs/logs/$2.log
