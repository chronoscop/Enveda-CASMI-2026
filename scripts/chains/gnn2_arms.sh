#!/bin/bash
# GNN forward two-seed average (wrap-up; docs/experiments.md 2026-10-24 20:0x UTC, registered; amended 20:5x UTC before any GNN arm ran): one
# variable against each side's current configuration -- F2 = the averaged GNN scores (scripts/chains/gnn2_scores.sh). Hot: the FragForward
# average failed (A_np), so F3 = the production scores and the base is v25 (xendcg). Cold: F3 and the base follow the ffwd2cold verdict
# (scripts/probes/arm_verdict.py). Waits for the ffwd2 arms (CPU) and the GNN scores; three seeds per side, --final, one at a time.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "ffwd2 arms done|ffwd2 arms failed" runs/logs/ffwd2_arms_chain.log 2>/dev/null; do sleep 120; done
while ! grep -qE "gnn2 scores done|failed" runs/logs/gnn2_chain.log 2>/dev/null; do sleep 120; done
grep -q "gnn2 scores done" runs/logs/gnn2_chain.log || { log "GNN scores failed"; log "gnn2 arms failed"; exit 1; }
GAVG=$(cat runs/logs/gnn2_avg_run.txt); FAVG=$(cat runs/logs/ffwd2_avg_run.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --fragments $FR --save-oof --f3 0.25 --final"
arm() {   # name, base runs, extra flags
  local name=$1 base=$2; shift 2
  for s in 0 1 2; do
    log "$name seed $s"
    python -u scripts/train_m3.py $COMMON "$@" --seed $s > runs/logs/${name}_m3_s$s.log 2>&1
    echo "exit $?" >> runs/logs/${name}_m3_s$s.log
    grep -q "^exit 0" runs/logs/${name}_m3_s$s.log || { log "$name seed $s failed"; log "gnn2 arms failed"; exit 1; }
  done
  for s in 0 1 2; do grep -m1 "Run directory" runs/logs/${name}_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/${name}_runs.txt
  local new=$(cat runs/logs/${name}_runs.txt)
  python scripts/scenario_table.py $new $base $SHARES > runs/logs/${name}_vs_base.log 2>&1
  python scripts/probes/lens_rel.py $new $base --label "$name vs base" > runs/logs/${name}_lens.log 2>&1
  log "$name: $(grep -E '^\| (dm|dpm|RELdpm) ' runs/logs/${name}_lens.log | cut -d'|' -f2,3 | tr '\n' ' ')"
  log "$name checks: $(grep -E '^- (PASS|FAIL)' runs/logs/${name}_vs_base.log | cut -c1-48 | tr '\n' ' ')"
}
arm gnn2hot "$(cat runs/logs/xendcg_runs.txt)" --forward $F1,$GAVG,$F3 --objective rank_xendcg
if [ "$(python scripts/probes/arm_verdict.py ffwd2cold 2>/dev/null)" = PASS ]; then CF3=$FAVG; CBASE=$(cat runs/logs/ffwd2cold_runs.txt)
else CF3=$F3; CBASE=$(cat runs/logs/coldset3s_runs.txt); fi
log "cold: F3 $(basename $CF3), base $(echo $CBASE | cut -d, -f1 | xargs basename)"
arm gnn2cold "$CBASE" --forward $F1,$GAVG,$CF3 --popularity-weights
log "gnn2 arms done"
