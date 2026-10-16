#!/bin/bash
# Split popularity (2026-10-16; review section 33, allocation 1; pre-registered in docs/experiments.md, 19:15 UTC): the
# baseline configuration plus --popularity-split (distinct depositing sources by kind replace the total deposit count;
# spectral sources and COCONUT's own deposit are never counted), three seeds against the baseline's three seeds.
#   bash scripts/chains/popsplit.sh "<the baseline's extra flags, e.g. --popularity-weights, or empty>" <baseline runs, comma-separated>
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
EXTRA=$1
BASELINE=$2
[ -n "$BASELINE" ] || { echo "usage: popsplit.sh <extra flags> <baseline runs>"; exit 1; }
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated runs/gen_20261015T043315Z --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 --structure-prior artifacts/structure_prior/np_scores.parquet \
--popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "split popularity, three seeds (extra: '$EXTRA'; baseline: $BASELINE)"
for s in 0 1 2; do run_seed popsplit_m3_s$s $BASE $EXTRA --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/popsplit_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
N=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/popsplit_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
python scripts/scenario_table.py $N $BASELINE > runs/logs/popsplit_scenario.log 2>&1
log "split popularity done: runs/logs/popsplit_scenario.log"
