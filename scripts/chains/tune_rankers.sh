#!/bin/bash
# A2 of the wrap-up (docs/roadmap.md 收尾计划; docs/experiments.md 2026-10-24 20:3x UTC, registered): ranker hyperparameter random search, hot
# (rank_xendcg) then cold (LambdaRank, --popularity-weights), on the FragForward two-seed features; one fold (0) with early stopping on the nested
# dev split (scripts/probes/ranker_params.py), 24 random arms + base from runs/probes/tune/arms.txt. Waits for the GNN arms (CPU).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "gnn2 arms done|gnn2 arms failed" runs/logs/gnn2_arms_chain.log 2>/dev/null; do sleep 120; done
FAVG=$(cat runs/logs/ffwd2_avg_run.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$FAVG --fragments $FR --f3 0.25 --seed 0"
ARMS=$(cat runs/probes/tune/arms.txt)
side() {   # name, objective, seed-0 run of the side (views / weights), extra flags
  local name=$1 objective=$2 run=$3; shift 3
  log "$name: dump the ranker inputs"
  python -u scripts/train_m3.py $COMMON "$@" --dump-ranker-inputs runs/probes/tune/${name}_inputs.parquet > runs/logs/tune_${name}_dump.log 2>&1 \
    || { log "$name dump failed"; return 1; }
  log "$name: 25 arms on fold 0"
  python -u scripts/probes/ranker_params.py --inputs runs/probes/tune/${name}_inputs.parquet --m3-run $run --objective $objective \
    --arms "$ARMS" --seeds 0 --threads 24 --out runs/probes/tune/${name}_arms > runs/logs/tune_${name}_arms.log 2>&1 || { log "$name arms failed"; return 1; }
  log "$name done"
}
side hot rank_xendcg $(cut -d, -f1 runs/logs/ffwd2hot_runs.txt) --objective rank_xendcg
side cold lambdarank $(cut -d, -f1 runs/logs/ffwd2cold_runs.txt) --popularity-weights
log "tune rankers done"
