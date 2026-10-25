#!/bin/bash
# Multi-objective boosters on the hot side (public notebook v7c: a 4-booster LightGBM; docs/experiments.md 2026-10-25 00:10 UTC, registered):
# after the hot tuning arms, the same inputs and fold 0 with LambdaRank and binary (pointwise) objectives, base parameters, seed 0, scores
# saved; then scripts/probes/config_blend.py pools the three outputs: two objectives vs three, and the top-k configurations. Niced (19): the
# cold tuning (scripts/chains/tune_rankers.sh) starts at the same moment and keeps its CPU.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "tune hot done|tune hot failed" runs/logs/tune_hot_chain.log 2>/dev/null; do sleep 120; done
grep -q "tune hot done" runs/logs/tune_hot_chain.log || { log "hot tuning failed"; log "hot objectives failed"; exit 1; }
for obj in lambdarank binary; do
  log "hot objective $obj on fold 0"
  nice -n 19 python -u scripts/probes/ranker_params.py --inputs runs/probes/tune/hot_inputs.parquet --m3-run $(cut -d, -f1 runs/logs/xendcg_runs.txt) \
    --objective $obj --arms "base=" --seeds 0 --threads 24 --save-scores --out runs/probes/tune/hot_obj_$obj > runs/logs/tune_hot_obj_$obj.log 2>&1 \
    || { log "objective $obj failed"; log "hot objectives failed"; exit 1; }
done
T=runs/probes/tune
nice -n 19 python scripts/probes/config_blend.py --arms-out $T/hot_arms,$T/hot_obj_lambdarank,$T/hot_obj_binary --m3-run $(cut -d, -f1 runs/logs/xendcg_runs.txt) \
  --top 2,3,5 --sets "two=hot_arms:base+hot_obj_lambdarank:base;three=hot_arms:base+hot_obj_lambdarank:base+hot_obj_binary:base" \
  > runs/logs/tune_hot_blend.log 2>&1 || { log "config blend failed"; log "hot objectives failed"; exit 1; }
log "three − two (classes 2-3): $(grep -A9 '^## three − two' runs/logs/tune_hot_blend.log | grep 'B ∪' | cut -d'|' -f4,5 | tr -s ' ')"
log "hot objectives done"
