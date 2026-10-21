#!/bin/bash
# Second-engine independence check (registered in docs/experiments.md 2026-10-21 06:10 UTC): the set-3 two-stage ranker of seed 0
# without the forward and fragment evidence (no --forward / --fragments), then the within-query z blend with engine 1 (seed 0) and
# the scenario tables against engine 1.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
E1=runs/m3_20261020T195007Z_3
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
log "engine 2 (no forward / fragment evidence), seed 0"
CASMI_CPUS=27 OMP_NUM_THREADS=27 python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z \
  --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
  --drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
  --structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
  --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --save-oof --f3 0.25 --seed 0 > runs/logs/engine2_m3.log 2>&1 \
  || { log "engine 2 failed"; exit 1; }
E2=$(grep -m1 "Run directory" runs/logs/engine2_m3.log | awk '{print $3}')
log "engine 2: $E2"
python scripts/scenario_table.py $E2 $E1 $SHARES > runs/logs/engine2_alone_vs_e1.log 2>&1
for w in 0.5 0.7; do
  B=$(python scripts/probes/blend_rankers.py $E1 $E2 --weight $w | tail -1 | awk "{print \$NF}")
  python scripts/scenario_table.py $B $E1 $SHARES > runs/logs/engine2_blend${w}_vs_e1.log 2>&1
  log "blend $w vs engine 1: $(grep -m1 'main cell S1 × dm' runs/logs/engine2_blend${w}_vs_e1.log | cut -c1-110)"
done
log "engine 2 alone vs engine 1: $(grep -m1 'main cell S1 × dm' runs/logs/engine2_alone_vs_e1.log | cut -c1-110)"
log "engine2 check done"
