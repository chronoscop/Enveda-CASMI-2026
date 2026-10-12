#!/bin/bash
# Generator v2 on the query subset, again, after the C_gen popularity fix (train_m3.py 2026-10-12: a C_gen twin's answer
# component carries no PubChem counts): current generation run against the mass-parent run, same queries.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T141707Z
OLD=$(tail -n 1 runs/logs/gen_v2_subset.log)
FR=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims"
python -u scripts/train_m3.py $COMMON --generated $OLD --forward runs/fwdcv_20261011T230009Z,runs/fwdcv_20261011T231825Z --fragments runs/fragcv_20261012T025834Z > runs/logs/gen_v2_m3_old_fixed.log 2>&1 || exit 1
BASE=$(grep -m1 "Run directory" runs/logs/gen_v2_m3_old_fixed.log | awk '{print $3}')
python -u scripts/train_m3.py $COMMON --generated $GEN --forward $F1,$F2 --fragments $FR --baseline-m3 $BASE > runs/logs/gen_v2_m3_new_fixed.log 2>&1
