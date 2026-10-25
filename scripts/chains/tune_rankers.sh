#!/bin/bash
# A2 of the wrap-up (docs/roadmap.md 收尾计划; docs/experiments.md 2026-10-24 20:3x UTC, registered): ranker hyperparameter random search, hot
# (rank_xendcg) then cold (LambdaRank, --popularity-weights), each on its side's forward features after the two-seed verdicts (amended 20:5x
# UTC: the FragForward average failed on the hot side; scripts/probes/arm_verdict.py); one fold (0) with early stopping on the nested dev split
# (scripts/probes/ranker_params.py), 24 random arms + base from runs/probes/tune/arms.txt. Waits for the GNN arms (CPU).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "gnn2 arms done|gnn2 arms failed" runs/logs/gnn2_arms_chain.log 2>/dev/null; do sleep 120; done
# the hot side runs in scripts/chains/tune_hot_now.sh; the cold side runs next to it (2026-10-25: nice gives no priority under the cgroup
# quota, two jobs share the CPU by thread demand and fill each other's serial phases, aggregate ~+30%)
FAVG=$(cat runs/logs/ffwd2_avg_run.txt); GAVG=$(cat runs/logs/gnn2_avg_run.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --fragments $FR --f3 0.25 --seed 0"
ARMS=$(cat runs/probes/tune/arms.txt)
side() {   # name, objective, seed-0 run of the side (views / weights), extra flags
  local name=$1 objective=$2 run=$3; shift 3
  log "$name: dump the ranker inputs"
  python -u scripts/train_m3.py $COMMON "$@" --dump-ranker-inputs runs/probes/tune/${name}_inputs.parquet > runs/logs/tune_${name}_dump.log 2>&1 \
    || { log "$name dump failed"; return 1; }
  log "$name: 25 arms on fold 0"
  python -u scripts/probes/ranker_params.py --inputs runs/probes/tune/${name}_inputs.parquet --m3-run $run --objective $objective \
    --arms "$ARMS" --seeds 0 --threads 24 --save-scores --out runs/probes/tune/${name}_arms > runs/logs/tune_${name}_arms.log 2>&1 || { log "$name arms failed"; return 1; }
  log "$name done"
}
pick() { [ "$(python scripts/probes/arm_verdict.py $1 2>/dev/null)" = PASS ] && echo $2 || echo $3; }
CF2=$(pick gnn2cold $GAVG $F2); CF3=$(pick ffwd2cold $FAVG $F3)
log "cold forward: $(basename $CF2), $(basename $CF3)"
side cold lambdarank $(cut -d, -f1 runs/logs/coldset3s_runs.txt) --forward $F1,$CF2,$CF3 --popularity-weights
log "tune rankers done"
