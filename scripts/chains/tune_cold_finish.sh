#!/bin/bash
# A2 cold side, after the search (rule registered 2026-10-24 20:26 UTC; scripts/probes/tune_select.py): seed-1 rerun of the base and the top 3
# on fold 0, the winner rule, and for a winner the full arm (five folds x three seeds, --final, --save-oof; LambdaRank, --popularity-weights,
# the cold side's forward features after the two-seed verdicts) with its LightGBM overrides; then the table against the current cold runs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "tune rankers done|cold arms failed|cold dump failed" runs/logs/tune_chain.log 2>/dev/null; do sleep 120; done
[ -f runs/probes/tune/cold_arms.json ] || { log "cold search failed"; log "cold finish failed"; exit 1; }
T=runs/probes/tune; R0=$(cut -d, -f1 runs/logs/coldset3s_runs.txt)
TOP=$(python scripts/probes/tune_select.py --search $T/cold_arms --print-top3) || { log "cold top3 failed"; exit 1; }
log "cold rerun (seed 1): $TOP"
python -u scripts/probes/ranker_params.py --inputs $T/cold_inputs.parquet --m3-run $R0 --objective lambdarank --arms "$TOP" \
  --seeds 1 --threads 24 --save-scores --out $T/cold_top3 > runs/logs/tune_cold_top3.log 2>&1 || { log "cold rerun failed"; log "cold finish failed"; exit 1; }
W=$(python scripts/probes/tune_select.py --search $T/cold_arms --rerun $T/cold_top3 --m3-run $R0 2> runs/logs/tune_cold_select.log | tail -1)
log "cold winner: $W"
if [ "$W" = none ] || [ -z "$W" ]; then log "cold finish done (no winner)"; exit 0; fi
FAVG=$(cat runs/logs/ffwd2_avg_run.txt); GAVG=$(cat runs/logs/gnn2_avg_run.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
verdict() { python scripts/probes/arm_verdict.py $1 2>/dev/null; }
CF2=$F2; CF3=$F3; BASE=$(cat runs/logs/coldset3s_runs.txt)
[ "$(verdict ffwd2cold)" = PASS ] && { CF3=$FAVG; BASE=$(cat runs/logs/ffwd2cold_runs.txt); }
[ "$(verdict gnn2cold)" = PASS ] && { CF2=$GAVG; BASE=$(cat runs/logs/gnn2cold_runs.txt); }
log "cold forward: $(basename $CF2), $(basename $CF3); base $(echo $BASE | cut -d, -f1 | xargs basename)"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$CF2,$CF3 --fragments $FR --save-oof --f3 0.25 --final --popularity-weights"
for s in 0 1 2; do
  log "cold tuned seed $s"
  python -u scripts/train_m3.py $COMMON --lgb-params "$W" --seed $s > runs/logs/tunedcold_m3_s$s.log 2>&1
  echo "exit $?" >> runs/logs/tunedcold_m3_s$s.log
  grep -q "^exit 0" runs/logs/tunedcold_m3_s$s.log || { log "cold tuned seed $s failed"; log "cold finish failed"; exit 1; }
done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/tunedcold_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/tunedcold_runs.txt
NEW=$(cat runs/logs/tunedcold_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
python scripts/scenario_table.py $NEW $BASE $SHARES > runs/logs/tunedcold_vs_base.log 2>&1
python scripts/probes/lens_rel.py $NEW $BASE --label "tuned cold vs cold" > runs/logs/tunedcold_lens.log 2>&1
log "tuned cold checks: $(grep -E '^- (PASS|FAIL)' runs/logs/tunedcold_vs_base.log | cut -c1-48 | tr '\n' ' ')"
log "cold finish done"
