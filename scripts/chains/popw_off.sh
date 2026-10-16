#!/bin/bash
# The popularity world (2026-10-16): Enveda's class-1 examples have PubChem deposit counts median 470 (90% > 100) while the main
# cell's popularity reference (COCONUT without spectra) has median 8 (2% > 100) and the CV's class-2 answers 51. If the test's
# class-2 molecules are purchasable standards, the dpm yardstick undervalues popularity and --popularity-weights makes the ranker
# too timid with it. One variable: the v16 configuration without --popularity-weights, three seeds against the v16 seeds; read
# the dm / raw columns (a popular test) next to dpm (a cold test).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated runs/gen_20261015T043315Z --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 --structure-prior artifacts/structure_prior/np_scores.parquet"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v16 without popularity weights, three seeds"
for s in 0 1 2; do run_seed popoff_m3_s$s $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/popoff_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/popoff_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $N runs/m3_20261016T082746Z,runs/m3_20261016T082746Z_2,runs/m3_20261016T082746Z_3 > runs/logs/popoff_scenario.log 2>&1
log "popularity weights off done: runs/logs/popoff_scenario.log"
