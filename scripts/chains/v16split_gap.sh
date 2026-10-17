#!/bin/bash
# Cold-world main candidate (2026-10-16 23:05 AZ, after v17's public 0.394 leaned to the cold world): the v16 configuration
# (with --popularity-weights) plus --popularity-split, three seeds against v16's three seeds. Runs in the CPU gap of the night
# queue (after arm ion_add, while the GPU rescoring for k_p 200 runs), so it competes with nothing.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until [ -f runs/logs/ion_add_scenario.log ] || grep -q "ion_add seed .* failed" runs/logs/night_1017b.log 2>/dev/null; do sleep 60; done
while pgrep -f "scripts/train_m3.py" > /dev/null; do sleep 60; done
GEN=runs/gen_20261015T043315Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
log "v16 + split popularity: three seeds"
for s in 0 1 2; do (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/v16split_m3_s$s.log 2>&1;
                    echo "exit $?" >> runs/logs/v16split_m3_s$s.log) & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v16split_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/v16split_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$N" > runs/logs/v16split_runs.txt
python scripts/scenario_table.py $N runs/m3_20261016T082746Z,runs/m3_20261016T082746Z_2,runs/m3_20261016T082746Z_3 > runs/logs/v16split_scenario.log 2>&1
log "v16 + split done: runs/logs/v16split_scenario.log"
