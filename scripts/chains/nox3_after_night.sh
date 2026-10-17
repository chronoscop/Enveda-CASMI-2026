#!/bin/bash
# The second final submission hedges the X3 axis (review section 34, 7; the user agreed 2026-10-16 18:35 AZ): the v17
# configuration without --x3, three seeds against v17's, run after the night queue (screen night) so it never competes with it.
# Measures the X3 swing on the current configuration; the second submission's final models come later from the main
# configuration (v17 or v18) without --x3.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "\.night"; do sleep 60; done
while pgrep -f "scripts/train_m3.py" > /dev/null; do sleep 60; done
GEN=runs/gen_20261015T043315Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z"
log "v17 without X3: three seeds"
for s in 0 1 2; do (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/nox3_m3_s$s.log 2>&1;
                    echo "exit $?" >> runs/logs/nox3_m3_s$s.log) & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/nox3_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/nox3_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$N" > runs/logs/nox3_runs.txt
python scripts/scenario_table.py $N runs/m3_20261016T195048Z,runs/m3_20261016T195048Z_2,runs/m3_20261016T195048Z_3 > runs/logs/nox3_scenario.log 2>&1
log "v17 without X3 done: runs/logs/nox3_scenario.log"
