#!/bin/bash
# G1 chain for arm C after its training: scores and candidate tables, fingerprint readings, the PubChem decoy control; then (after the A/B ranker chain) ranker inputs and readings.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
RC=$1
RETRAIN=runs/m2_20261105T054502Z
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f "$RC/done.json" ]; do sleep 30; done
until [ -f runs/probes/m2_arms/wide/gen_sel.npy ]; do sleep 30; done
log "C trained"
python -u scripts/probes/m2_arms/score.py --run "$RC" --name C --tables --memory-gb 10 > runs/logs/m2_arms_score_C.log 2>&1 || { log "score C failed"; exit 1; }
python -u scripts/probes/m2_arms/eval_fp.py --arm C="$RC" --also retrain=$RETRAIN --memory-gb 11 > runs/logs/m2_arms_eval_C.log 2>&1 || log "eval C failed"
log "fingerprint readings of C done"
until [ -f runs/probes/m2_arms/ab_ranker_done ]; do sleep 30; done
python -u scripts/probes/m2_arms/window.py --also C="$RC" --also A=runs/m2armA_20261105T175135Z --workers 12 --tag C > runs/logs/m2_arms_window_C.log 2>&1 || log "window C failed"
log "dump C"
CASMI_CPUS=14 scripts/probes/m2_arms/dump.sh C "$RC" > runs/logs/m2_arms_dump_C.log 2>&1 || { log "dump C failed"; exit 1; }
for config in hot nofwd; do
  log "ranker C $config"
  CASMI_CPUS=14 python -u scripts/probes/m2_arms/ranker.py --name C --inputs runs/probes/m2_arms/C/inputs.parquet --config "$config" --seeds 0 > "runs/logs/m2_arms_ranker_C_$config.log" 2>&1 || log "ranker C $config failed"
done
log "chain end"
touch runs/probes/m2_arms/c_done
