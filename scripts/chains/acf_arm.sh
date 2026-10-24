#!/bin/bash
# Ranker-level AnalytiCon features (docs/experiments.md 2026-10-24 05:20 UTC, registered): v25's configuration (set3tss inputs, rank_xendcg) with
# --ac-features (ac_pool, ac_near, ac_q_n) and --ac-mix 0.5,0.5 (training weights in the AnalytiCon hypothesis's mix), three seeds one after
# the other once the cold packaging chain is done (CPU); then the AnalytiCon lens (dm, dpm) and the scenario table against the post-hoc prior
# (runs/logs/acp11_runs.txt = v25 + (1, 1, 0.6)) and against v25.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "acp cold packaging done|failed" runs/logs/acp_cold_chain.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss / v25
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg \
--ac-features artifacts/analyticon_keys/ca7619f085d3827d --ac-mix 0.5,0.5"
for s in 0 1 2; do
  log "AnalytiCon-feature ranker seed $s"
  python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/acf_m3_s$s.log 2>&1
  echo "exit $?" >> runs/logs/acf_m3_s$s.log
  grep -q "^exit 0" runs/logs/acf_m3_s$s.log || { log "seed $s failed"; log "acf arm failed"; exit 1; }
done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/acf_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/acf_runs.txt
NEW=$(cat runs/logs/acf_runs.txt); BASE=$(cat runs/logs/acp11_runs.txt); V25=$(cat runs/logs/xendcg_runs.txt)
python scripts/probes/ac_lens.py $NEW $BASE --label "AnalytiCon features vs v25 + prior" --out runs/probes/ac_lens_acf > /dev/null 2>&1
python scripts/probes/ac_lens.py $NEW $BASE --label "AnalytiCon features vs v25 + prior" --weight w_B_all_pop --out runs/probes/ac_lens_acf_dpm > /dev/null 2>&1
python scripts/scenario_table.py $NEW $BASE $SHARES > runs/logs/acf_vs_acp11.log 2>&1
python scripts/scenario_table.py $NEW $V25 $SHARES > runs/logs/acf_vs_xendcg.log 2>&1
log "lens vs v25 + prior: $(grep -E '^\| (null|p 0.6, class 3 = AC twins|p 0.6, class 3 = all) ' runs/probes/ac_lens_acf.md | cut -d'|' -f2,5 | tr '\n' ' ')"
log "checks vs v25 + prior: $(grep -E '^- (PASS|FAIL)' runs/logs/acf_vs_acp11.log | cut -c1-48 | tr '\n' ' ')"
log "acf arm done"
