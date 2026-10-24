#!/bin/bash
# FragForward two-seed average in the current hot and cold configurations (docs/experiments.md 2026-10-24 15:1x UTC, registered): strictly one
# heavy job at a time (the 10-24 container restart): (1) GPU: seed-1 fold models score the set3tss candidates and the scores are averaged with
# the production ones (scripts/chains/ffwd2_scores.sh); (2) CPU: the hot configuration (v25: rank_xendcg) with F3 = the average, three seeds one
# after the other, --final; (3) the cold configuration (v24 low branch: LambdaRank, --popularity-weights), same; (4) tables against v25 and the
# cold set-3 rankers: scenario_table.py and the LB-proxy readings (scripts/probes/lens_rel.py).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
bash scripts/chains/ffwd2_scores.sh > runs/logs/ffwd2_chain.log 2>&1
grep -q "ffwd2 scores done" runs/logs/ffwd2_chain.log || { log "scores failed"; log "ffwd2 arms failed"; exit 1; }
AVG=$(cat runs/logs/ffwd2_avg_run.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$AVG --fragments $FR --save-oof --f3 0.25 --final"
arm() {   # name, base runs, extra flags
  local name=$1 base=$2; shift 2
  for s in 0 1 2; do
    log "$name seed $s"
    python -u scripts/train_m3.py $COMMON "$@" --seed $s > runs/logs/${name}_m3_s$s.log 2>&1
    echo "exit $?" >> runs/logs/${name}_m3_s$s.log
    grep -q "^exit 0" runs/logs/${name}_m3_s$s.log || { log "$name seed $s failed"; log "ffwd2 arms failed"; exit 1; }
  done
  for s in 0 1 2; do grep -m1 "Run directory" runs/logs/${name}_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/${name}_runs.txt
  local new=$(cat runs/logs/${name}_runs.txt)
  python scripts/scenario_table.py $new $base $SHARES > runs/logs/${name}_vs_base.log 2>&1
  python scripts/probes/lens_rel.py $new $base --label "$name vs base" > runs/logs/${name}_lens.log 2>&1
  log "$name: $(grep -E '^\| (dm|dpm|RELdpm) ' runs/logs/${name}_lens.log | cut -d'|' -f2,3 | tr '\n' ' ')"
  log "$name checks: $(grep -E '^- (PASS|FAIL)' runs/logs/${name}_vs_base.log | cut -c1-48 | tr '\n' ' ')"
}
arm ffwd2hot "$(cat runs/logs/xendcg_runs.txt)" --objective rank_xendcg
arm ffwd2cold "$(cat runs/logs/coldset3s_runs.txt)" --popularity-weights
log "ffwd2 arms done"
