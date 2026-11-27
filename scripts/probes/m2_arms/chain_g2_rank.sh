#!/bin/bash
# G2-C ranker readings of folds 1-4, after the folds 1-4 wide fingerprints: per fold, production M2's ranker inputs (stored m2 kept), C's re-scored PubChem
# and generated tables and ranker inputs, then the cross-fit readings (3 seeds, tuned hot and no forward). CPU only apart from the table scoring.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs/probes/m2_arms
until [ -f runs/probes/m2_arms/wide/pc_rest_ok.npy ] && [ -f runs/probes/m2_arms/wide/gen_rest_ok.npy ]; do sleep 30; done   # written last by wide_fp.py, per source
log "wide fingerprints of folds 1-4 done"
for k in 1 2 3 4; do
  if [ ! -f "$OUT/base_f$k/inputs.parquet" ]; then
    log "fold $k: production inputs"
    python -u scripts/probes/m2_rank_rescore.py --m2-run runs/m2_20261011T051116Z --out "$OUT/base_f$k" --keep-stored --fold $k > "runs/logs/m2_arms_rescore_base_f$k.log" 2>&1 || { log "rescore base f$k failed"; exit 1; }
    CASMI_CPUS=14 scripts/probes/m2_arms/dump.sh "base_f$k" runs/m2_20261011T051116Z > "runs/logs/m2_arms_dump_base_f$k.log" 2>&1 || { log "dump base f$k failed"; exit 1; }
  fi
done
for k in 1 2 3 4; do
  for config in hot nofwd; do   # the production side of the cross-fit while C trains (cached per fold, config and seed)
    if [ ! -f "$OUT/ranker_${config}_base_f${k}_g3_s2.npy" ] && [ ! -f "$OUT/run_C_f$k.txt" ]; then
      log "fold $k: production cross-fit $config"
      CASMI_CPUS=14 python -u scripts/probes/m2_arms/ranker.py --name "base_f$k" --inputs "$OUT/base_f$k/inputs.parquet" --base-inputs "$OUT/base_f$k/inputs.parquet" --fold $k --config $config --seeds 0,1,2 --skip-stack > "runs/logs/m2_arms_ranker_base_f${k}_$config.log" 2>&1 || log "base cross-fit f$k $config failed"
    fi
  done
done
for k in 1 2 3 4; do
  until [ -f "$OUT/run_C_f$k.txt" ]; do sleep 60; done
  R=$(cat "$OUT/run_C_f$k.txt")
  if [ ! -f "$OUT/C_f$k/inputs.parquet" ]; then
    log "fold $k: C tables and inputs ($R)"
    python -u scripts/probes/m2_arms/score.py --run "$R" --fold $k --name "C_f$k" --tables-only --memory-gb 6 > "runs/logs/m2_arms_tables_C_f$k.log" 2>&1 || { log "tables C f$k failed"; exit 1; }
    CASMI_CPUS=14 scripts/probes/m2_arms/dump.sh "C_f$k" "$R" > "runs/logs/m2_arms_dump_C_f$k.log" 2>&1 || { log "dump C f$k failed"; exit 1; }
  fi
  for config in hot nofwd; do
    log "fold $k: ranker $config"
    CASMI_CPUS=14 python -u scripts/probes/m2_arms/ranker.py --name "C_f$k" --inputs "$OUT/C_f$k/inputs.parquet" --base-inputs "$OUT/base_f$k/inputs.parquet" --fold $k --config $config --seeds 0,1,2 > "runs/logs/m2_arms_ranker_C_f${k}_$config.log" 2>&1 || log "ranker f$k $config failed"
  done
  log "fold $k done"
done
log "chain end"
touch "$OUT/g2_rank_done"
