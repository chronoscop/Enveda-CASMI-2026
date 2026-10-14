#!/bin/bash
# Ranker seed averaging checked on OOF scores for the v14 configuration (external review round 14): the three seeds' fold
# models reused with --save-oof, ranks from the mean score, scenario table against the single seeds.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/ffwd_full_cv.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
BASE="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --x3 --drop-features q_tims --generated $GEN --forward $F1,$F2,$F3 --fragments $FR --class1-twins $AX --f3 0.25"
V14="runs/m3_20261014T074131Z runs/m3_20261014T082425Z runs/m3_20261014T091727Z"
OOFS=""
for R in $V14; do
    log "OOF scores of $R"
    OMP_NUM_THREADS=8 python -u scripts/train_m3.py $BASE --ax-share 0.5 --reuse-m3 $R --save-oof > runs/logs/seedavg_$(basename $R).log 2>&1 || { log "OOF export failed"; exit 1; }
    OOFS="$OOFS${OOFS:+,}$(grep -m1 "Run directory" runs/logs/seedavg_$(basename $R).log | awk '{print $3}')"
done
python scripts/probes/seed_average.py $OOFS runs/m3_20261014T074131Z --out runs/m3_seedavg_v14 > runs/logs/seedavg_v14.log 2>&1 || { log "averaging failed"; exit 1; }
python scripts/scenario_table.py runs/m3_seedavg_v14 runs/m3_20261014T074131Z,runs/m3_20261014T082425Z,runs/m3_20261014T091727Z > runs/logs/seedavg_vs_single.log 2>&1
log "seed averaging table done"
