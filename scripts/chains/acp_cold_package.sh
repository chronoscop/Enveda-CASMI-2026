#!/bin/bash
# Cold-side final candidate with the AnalytiCon prior (docs/experiments.md 2026-10-24 04:55 UTC: (1, 1, 0.6) passes on the coldset3s runs):
# v24's cold low bundle (casmi-v3-cs3ts) re-exported with --ac-prior 1,1,0.6 as casmi-v3-cs3ts-ac (same arguments as scripts/chains/v24_package.sh),
# then its stress run and the comparison with v24's low-bundle stress output. Waits for the extra-query packaging (CPU). No upload.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "xq packaging done|failed|no final.txt" runs/logs/xq_package_chain.log 2>/dev/null; do sleep 60; done
IFS=, read -r C0 C1 C2 < runs/logs/coldset3s_runs.txt
FINALS="--m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z --forward-final runs/fwd_20261010T040025Z \
--forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6"   # as scripts/chains/v24_package.sh
log "export casmi-v3-cs3ts-ac: $C0 + $C1, $C2; $FINALS"
python scripts/export_bundle.py outputs/bundles/casmi-v3-cs3ts-ac --m3-run $C0 --m3-extra $C1,$C2 $FINALS --ac-prior 1,1,0.6 \
  > runs/logs/acpc_export.log 2>&1 || { log "export failed"; exit 1; }
STRESS_BASE=$(ls -d outputs/stress_cs3ts 2>/dev/null)
log "stress run (base for the comparison: ${STRESS_BASE:-none})"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-cs3ts-ac --data-dir runs/stress/data --threads 4 --out outputs/stress_cs3ts_ac \
  > runs/logs/acpc_stress.log 2>&1
echo "exit $?" >> runs/logs/acpc_stress.log
grep -q "^exit 0" runs/logs/acpc_stress.log || { log "stress run failed"; exit 1; }
[ -n "$STRESS_BASE" ] && python -u scripts/probes/ac_stress_compare.py $STRESS_BASE outputs/stress_cs3ts_ac > runs/logs/acpc_stress_compare.log 2>&1
log "stress compare: $(tail -3 runs/logs/acpc_stress_compare.log 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
log "acp cold packaging done"
