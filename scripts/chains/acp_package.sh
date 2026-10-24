#!/bin/bash
# Hot-side final candidate "v25 + AnalytiCon-collection prior" (docs/experiments.md 2026-10-24 02:48 UTC: beta_pool 1, beta_gen 1, tau 0.6,
# low branch only): export outputs/bundles/casmi-v3-s3tx-ac (v25's low bundle casmi-v3-s3tx plus the prior), then the stress run of the
# low bundle (after experiment C frees the GPU) and its comparison with v25's stress run (outputs/stress_s3tx). The gated dry run on the
# placeholder test is not repeated: all 400 placeholder molecules take the high branch (v17 + veto), which the prior does not touch.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
IFS=, read -r R0 R1 R2 < runs/logs/xendcg_final_runs.txt   # v25's xendcg final rankers
log "export: $R0 + $R1, $R2 with --ac-prior 1,1,0.6"
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3tx-ac --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 --ac-prior 1,1,0.6 > runs/logs/acp_export.log 2>&1 || { log "export failed"; exit 1; }
while ! grep -qE "clsw done|failed" runs/logs/clsw_chain.log 2>/dev/null; do sleep 60; done
log "stress run of the low bundle"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3tx-ac --data-dir runs/stress/data --threads 4 --out outputs/stress_s3tx_ac \
  > runs/logs/acp_stress.log 2>&1
echo "exit $?" >> runs/logs/acp_stress.log
grep -q "^exit 0" runs/logs/acp_stress.log || { log "stress run failed"; exit 1; }
python -u scripts/probes/ac_stress_compare.py outputs/stress_s3tx outputs/stress_s3tx_ac > runs/logs/acp_stress_compare.log 2>&1
log "stress compare: $(tail -3 runs/logs/acp_stress_compare.log | tr '\n' ' ' | cut -c1-300)"
log "acp packaging done"
