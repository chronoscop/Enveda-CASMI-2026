#!/bin/bash
# v16 candidate preparation (2026-10-16 05:30 AZ, idle CPU; NOT packaged or submitted before the user decides): the v15
# configuration + --structure-prior (passed its main-cell gate on full data: +0.0047, seed-noise lower bound +0.0021) with
# --final, seeds 0-2. The CV part must reproduce runs/m3_20261016T082746Z{,_2,_3} (same seeds, same threads); checked after.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated runs/gen_20261015T043315Z --family runs/gen_20261015T043315Z \
--forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z \
--class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 --structure-prior artifacts/structure_prior/np_scores.parquet --final"
run_seed() { local name=$1; shift; CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" > runs/logs/$name.log 2>&1; echo "exit $?" >> runs/logs/$name.log; }
log "v16 candidate (v15 + structure prior) with final models, three seeds"
for s in 0 1 2; do run_seed v16f_m3_s$s $BASE --seed $s & done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v16f_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
log "v16 candidate final models done"
