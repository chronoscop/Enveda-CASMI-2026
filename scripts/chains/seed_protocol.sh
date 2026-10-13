#!/bin/bash
# Three ranker seeds per side (external review round 12, question 6): re-verify the two small adoptions on full data with
# the seed noise averaged out — A_x twins in training (ax-share 0.5 against 0) and the class-3 weight (f3 0.25 against
# 0.15). Seed 0 of v12 and of the ax-share 0 run exist; five more runs here, then seeded scenario tables. CPU only.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]class3w2[[:space:]]"; do sleep 60; done
PCX=runs/pcx_20261011T154602Z
GEN=runs/gen_20261012T182146Z
FR=$(grep -m1 "Run directory" runs/logs/v12_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/v12_fwd.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/v12_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --forward $F1,$F2 --fragments $FR --class1-twins $AX"
V12=runs/m3_20261013T055948Z
V0=$(grep -m1 "Run directory" runs/logs/v12_ax0.log | awk '{print $3}')
run() {   # name, extra arguments
    log "$1"
    python -u scripts/train_m3.py $COMMON $2 > runs/logs/seedp_$1.log 2>&1 || { log "$1 failed"; exit 1; }
    grep -m1 "Run directory" runs/logs/seedp_$1.log | awk '{print $3}'
}
A1=$(run v12_s1 "--ax-share 0.5 --f3 0.25 --seed 1" | tail -n 1); A2=$(run v12_s2 "--ax-share 0.5 --f3 0.25 --seed 2" | tail -n 1)
B1=$(run ax0_s1 "--f3 0.25 --seed 1" | tail -n 1); B2=$(run ax0_s2 "--f3 0.25 --seed 2" | tail -n 1)
python scripts/scenario_table.py $V12,$A1,$A2 $V0,$B1,$B2 > runs/logs/seedp_ax05_vs_ax0.log 2>&1
log "ax-share table done"
C0=$(run f015_s0 "--ax-share 0.5 --f3 0.15 --seed 0" | tail -n 1); C1=$(run f015_s1 "--ax-share 0.5 --f3 0.15 --seed 1" | tail -n 1); C2=$(run f015_s2 "--ax-share 0.5 --f3 0.15 --seed 2" | tail -n 1)
python scripts/scenario_table.py $V12,$A1,$A2 $C0,$C1,$C2 > runs/logs/seedp_f025_vs_f015.log 2>&1
python scripts/scenario_table.py $A1 $V12 > runs/logs/seedp_noise_v12.log 2>&1   # two seeds of one configuration: the seed noise itself
log "seed protocol done"
