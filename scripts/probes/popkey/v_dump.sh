#!/bin/bash
# POPKEY: V's inputs on the high-branch base queries (coldside_oof.sh CFG; the copies in place of the PubChem / generation runs)
cd /root/Enveda-CASMI-2026 || exit 1
GEN=runs/probes/popkey/work/v_hi/gen
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/probes/popkey/work/v_hi/pcx --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
CASMI_CPUS=12 OMP_NUM_THREADS=12 .venv/bin/python -u scripts/train_m3.py $CFG --seed 0 --dump-features runs/probes/popkey/work/v_hi/rows.parquet --dump-ranker-inputs runs/probes/popkey/work/v_hi/inputs.parquet
echo "exit $?"
