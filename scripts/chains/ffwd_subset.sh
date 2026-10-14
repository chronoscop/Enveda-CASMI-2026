#!/bin/bash
# FragForward at the ranker level, staged on the subset of 2026-10-12 (all A queries + 20% of the B queries; generator v2
# subset run): scores of the subset's candidates with the five fold models, then the v12 ranker configuration without and
# with the ffwd_* family, three ranker seeds per side (external review round 12: every paired comparison with three seeds).
# Pass (round 11): both main cells >= +0.004, A_np and A_x not significantly negative; then the full data.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]ffwdk[[:space:]]"; do sleep 30; done
M="0=runs/ffwd_20261013T194211Z"
for f in 1 2 3 4; do
    R=$(grep -m1 "Run directory" runs/logs/ffwd_f$f.log | awk '{print $3}')
    grep -q "^Total" runs/logs/ffwd_f$f.log && [ -f "$R/best.pt" ] || { log "fold $f has no model"; exit 1; }
    M="$M,$f=$R"
done
PCX=runs/pcx_20261011T154602Z
OLD=runs/gen_20261012T141707Z
log "scores of the subset's candidates ($M)"
OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $M --pubchem-run $PCX --generated-run $OLD --generated-queries --workers ${WORKERS:-12} \
    > runs/logs/ffwd_subset_cv.log 2>&1 || { log "scoring failed"; exit 1; }
F3=$(grep -m1 "Run directory" runs/logs/ffwd_subset_cv.log | awk '{print $3}')
OF=$(grep -m1 "Run directory" runs/logs/gen_v2_frag.log | awk '{print $3}'); O1=$(grep -m1 "Run directory" runs/logs/gen_v2_fwd.log | awk '{print $3}'); O2=$(grep -m1 "Run directory" runs/logs/gen_v2_gfwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25 --generated $OLD --fragments $OF"
# one ranker job at a time: after the other ranker chains
while screen -ls | grep -q "[.]seedp[[:space:]]\|[.]seedp2[[:space:]]\|[.]genv3a[[:space:]]"; do sleep 60; done
BASES=""; NEWS=""
for seed in 0 1 2; do
    log "subset M3, seed $seed: without and with ffwd_*"
    python -u scripts/train_m3.py $COMMON --forward $O1,$O2 --seed $seed > runs/logs/ffwd_subset_base_s$seed.log 2>&1 || { log "base failed"; exit 1; }
    python -u scripts/train_m3.py $COMMON --forward $O1,$O2,$F3 --seed $seed > runs/logs/ffwd_subset_new_s$seed.log 2>&1 || { log "new failed"; exit 1; }
    BASES="$BASES,$(grep -m1 "Run directory" runs/logs/ffwd_subset_base_s$seed.log | awk '{print $3}')"
    NEWS="$NEWS,$(grep -m1 "Run directory" runs/logs/ffwd_subset_new_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py ${NEWS#,} ${BASES#,} > runs/logs/ffwd_subset_scenario.log 2>&1
log "FragForward subset evaluation done: ${NEWS#,} against ${BASES#,}"
