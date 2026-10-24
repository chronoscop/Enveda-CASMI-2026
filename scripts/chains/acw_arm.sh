#!/bin/bash
# AnalytiCon class-mix training weights (registered in docs/experiments.md 2026-10-24 02:00 UTC): v25's configuration (set3tss inputs,
# rank_xendcg) with --analyticon-weight 0.5, three seeds one after the other (after the extra-query finals: memory), scenario table
# against v25's rankers (runs/logs/xendcg_runs.txt) with the AnalytiCon columns.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "xq finals done|failed" runs/logs/xq_final_chain.log 2>/dev/null; do sleep 120; done
# memory: after the extra-query packaging (equivalence check, dry run, stress run), not alongside it (10-23 20:40 AZ)
while ! grep -qE "xq packaging done|failed|no final.txt" runs/logs/xq_package_chain.log 2>/dev/null; do sleep 120; done
# 10-23 22:20 AZ: after the ranker-level AnalytiCon-feature arm (scripts/chains/acf_arm.sh), the more direct test of the same hypothesis
while ! grep -qE "acf arm done|acf arm failed" runs/logs/acf_chain.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss / v25
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg \
--analyticon-weight 0.5"
for s in 0 1 2; do
  log "AnalytiCon-weighted ranker seed $s"
  python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/acw_m3_s$s.log 2>&1
  echo "exit $?" >> runs/logs/acw_m3_s$s.log
  grep -q "^exit 0" runs/logs/acw_m3_s$s.log || { log "seed $s failed"; exit 1; }
done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/acw_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/acw_runs.txt
python scripts/scenario_table.py $(cat runs/logs/acw_runs.txt) $(cat runs/logs/xendcg_runs.txt) $SHARES > runs/logs/acw_vs_xendcg.log 2>&1
log "acw vs v25: $(grep -m1 'main cell S1 × dm' runs/logs/acw_vs_xendcg.log | cut -c1-110); AC rows: $(grep -A3 'AnalytiCon-style weightings' runs/logs/acw_vs_xendcg.log | grep -m1 '^| S1' | cut -c1-160)"
log "acw arm done"
