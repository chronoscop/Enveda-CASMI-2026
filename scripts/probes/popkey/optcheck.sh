#!/bin/bash
# POPKEY optcheck: this checkout's train_m3.py on V's high-branch inputs, --popularity-alias off and on (12 CPUs each, one after the other)
cd /root/Enveda-CASMI-2026 || exit 1
V=runs/probes/popkey/work/v_hi
O=runs/probes/popkey/work/optcheck
export PYTHONPATH=/root/wt-popkey/src:/root/wt-popkey/scripts CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/$O/runs \
  CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_CPUS=12 OMP_NUM_THREADS=12
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $V/pcx --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $V/gen --family $V/gen --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
.venv/bin/python -u /root/wt-popkey/scripts/train_m3.py $CFG --seed 0 --dump-ranker-inputs $O/off.parquet > $O/off.log 2>&1; echo "off exit $?"
.venv/bin/python -u /root/wt-popkey/scripts/train_m3.py $CFG --seed 0 --popularity-alias runs/probes/popkey --dump-ranker-inputs $O/on.parquet > $O/on.log 2>&1; echo "on exit $?"
cd /root/wt-popkey && /root/Enveda-CASMI-2026/.venv/bin/python -I scripts/probes/popkey/optcheck.py --off /root/Enveda-CASMI-2026/$O/off.parquet --on /root/Enveda-CASMI-2026/$O/on.parquet; echo "check exit $?"
