#!/bin/bash
# A2 hot side, after the search (rule registered 2026-10-24 20:26 UTC; scripts/probes/tune_select.py): seed-1 rerun of the base and the top 3
# on fold 0, the winner rule, and for a winner the full arm (five folds x three seeds, --final, --save-oof) with its LightGBM overrides; then
# the tables: tuned vs untuned xendcg, and the adopted low branch with the tuned xendcg (ens3 tuned + ens3 LambdaRank) vs as adopted
# (ens3 xendcg + ens3 LambdaRank). Waits for the multi-objective step (memory: one hot ranker_params at a time); niced, the cold tuning keeps
# its CPU.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "hot objectives done|hot objectives failed" runs/logs/tune_hot_obj_chain.log 2>/dev/null; do sleep 120; done
T=runs/probes/tune; R0=$(cut -d, -f1 runs/logs/xendcg_runs.txt)
TOP=$(python scripts/probes/tune_select.py --search $T/hot_arms --print-top3) || { log "hot top3 failed"; exit 1; }
log "hot rerun (seed 1): $TOP"
nice -n 19 python -u scripts/probes/ranker_params.py --inputs $T/hot_inputs.parquet --m3-run $R0 --objective rank_xendcg --arms "$TOP" \
  --seeds 1 --threads 24 --save-scores --out $T/hot_top3 > runs/logs/tune_hot_top3.log 2>&1 || { log "hot rerun failed"; log "hot finish failed"; exit 1; }
W=$(python scripts/probes/tune_select.py --search $T/hot_arms --rerun $T/hot_top3 --m3-run $R0 2> runs/logs/tune_hot_select.log | tail -1)
log "hot winner: $W"
if [ "$W" = none ] || [ -z "$W" ]; then log "hot finish done (no winner)"; exit 0; fi
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final --objective rank_xendcg"
for s in 0 1 2; do
  log "hot tuned seed $s"
  nice -n 10 python -u scripts/train_m3.py $COMMON --lgb-params "$W" --seed $s > runs/logs/tunedhot_m3_s$s.log 2>&1
  echo "exit $?" >> runs/logs/tunedhot_m3_s$s.log
  grep -q "^exit 0" runs/logs/tunedhot_m3_s$s.log || { log "hot tuned seed $s failed"; log "hot finish failed"; exit 1; }
done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/tunedhot_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/tunedhot_runs.txt
NEW=$(cat runs/logs/tunedhot_runs.txt); OBJ=$(cat runs/logs/set3tss_runs.txt); B=runs/probes/blend
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
python scripts/scenario_table.py $NEW $(cat runs/logs/xendcg_runs.txt) $SHARES > runs/logs/tunedhot_vs_xendcg.log 2>&1
python scripts/probes/group_blend.py "$NEW" "$OBJ" --out $B/ens3_tunedhot_obj > runs/logs/tunedhot_blend.log 2>&1
python scripts/scenario_table.py $B/ens3_tunedhot_obj $B/ens3_hot_obj $SHARES > runs/logs/tunedhot_blend_vs_base.log 2>&1
python scripts/probes/lens_rel.py $B/ens3_tunedhot_obj $B/ens3_hot_obj --label "tuned hot blend vs adopted blend" > runs/logs/tunedhot_blend_lens.log 2>&1
log "tuned hot blend checks: $(grep -E '^- (PASS|FAIL)' runs/logs/tunedhot_blend_vs_base.log | cut -c1-48 | tr '\n' ' ')"
log "hot finish done"
