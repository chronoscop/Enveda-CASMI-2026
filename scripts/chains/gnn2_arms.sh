#!/bin/bash
# GNN forward two-seed average (wrap-up; docs/experiments.md 2026-10-24 20:0x UTC, registered; amended 20:50 and 20:55 UTC before any GNN arm
# ran): only where the FragForward two-seed average passed, as planned on 10-21 (the GNN average alone was -0.0018 at the ranker level on
# 10-13). Hot: FragForward failed -> no arm. Cold: if ffwd2cold passes (scripts/probes/arm_verdict.py), F2 = the averaged GNN scores
# (scripts/chains/gnn2_scores.sh), F3 = the averaged FragForward scores, three seeds against the ffwd2cold runs, --final; otherwise no arm.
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
V=$(python scripts/probes/arm_verdict.py ffwd2cold 2>/dev/null)
log "ffwd2cold verdict: $V"
if [ "$V" = PASS ]; then arm gnn2cold "$(cat runs/logs/ffwd2cold_runs.txt)" --forward $F1,$GAVG,$FAVG --popularity-weights
else log "no GNN arm (FragForward two-seed did not pass on either side)"; fi
log "gnn2 arms done"
