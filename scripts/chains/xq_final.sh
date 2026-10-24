#!/bin/bash
# Final (all-data) rankers of the extra-query arm (runs/logs/xq_full_runs.txt) for the hot-side final-fusion candidate "v25 with the
# extra-query rankers in its low branch" (docs/roadmap.md; docs/experiments.md 2026-10-24 01:20 UTC). Same arguments and seeds as the CV
# runs with --reuse-m3 <cv run> --final (only the all-data model is fitted), one seed at a time: each needs ~142 GB.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(cat runs/xq_20261023T165039Z/runs.txt)"   # M1 M2 PCX GEN FRAG FWD1 FWD2 FWD3 REF C1TWIN of the all-folds merge
ARGS="--m1-run $M1 --m2-run $M2 --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 \
--reference $REF --drop-features q_tims --generated $GEN --family $GEN --class1-twins $C1TWIN --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 --pubchem $PCX --pc-k-p 50 \
--forward $FWD1,$FWD2,$FWD3 --fragments $FRAG --f3 0.25 --objective rank_xendcg --extra-weight equal"
IFS=, read -r -a CV <<< "$(cat runs/logs/xq_full_runs.txt)"
for s in 0 1 2; do
  log "final ranker seed $s (--reuse-m3 ${CV[$s]})"
  python -u scripts/train_m3.py $ARGS --seed $s --reuse-m3 ${CV[$s]} --final > runs/logs/xq_final_s$s.log 2>&1
  echo "exit $?" >> runs/logs/xq_final_s$s.log
  grep -q "^exit 0" runs/logs/xq_final_s$s.log || { log "final seed $s failed"; exit 1; }
done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/xq_final_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/xq_final_runs.txt
log "extra-query finals: $(cat runs/logs/xq_final_runs.txt)"
log "xq finals done"
