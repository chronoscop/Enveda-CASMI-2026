#!/bin/bash
# Hot-side final-fusion candidate "v25 with the extra-query rankers in its low branch" (docs/roadmap.md; docs/experiments.md 2026-10-24
# 01:20 UTC): v25's construction (s* >= 0.8 -> v17 + veto, casmi-v3-v17v; else set 3 two-stage generation + post-hoc veto 0.6) with the low
# branch's three final rankers from scripts/chains/xq_final.sh (runs/logs/xq_final_runs.txt). Waits for those finals, then exports the
# bundle outputs/bundles/casmi-v3-s3tq, and runs the equivalence check, the gated dry run and the stress run of the low bundle, as
# scripts/chains/v25_package.sh did. No upload: a candidate only (the public LB, the cold part of the test, cannot show this hot-side gain).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "xq finals done|failed" runs/logs/xq_final_chain.log 2>/dev/null; do sleep 120; done
grep -q "xq finals done" runs/logs/xq_final_chain.log || { log "finals failed: nothing to package"; exit 1; }
IFS=, read -r R0 R1 R2 < runs/logs/xq_final_runs.txt
for r in $R0 $R1 $R2; do [ -f "$r/final.txt" ] || { log "$r has no final.txt"; exit 1; }; done
log "export: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3tq --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 > runs/logs/xqpkg_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check and gated dry run, in parallel"
(python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/xqpkg_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/xqpkg_eq_m3.log) &
P1=$!
python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3tq --gate 0.8 --threads 4 \
  --out outputs/dryrun_s3tq > runs/logs/xqpkg_dryrun.log 2>&1
echo "exit $?" >> runs/logs/xqpkg_dryrun.log
log "gated dry run done: $(grep -m1 'validated' runs/logs/xqpkg_dryrun.log | cut -c1-200)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3tq --data-dir runs/stress/data --threads 4 --out outputs/stress_s3tq \
  > runs/logs/xqpkg_stress.log 2>&1
echo "exit $?" >> runs/logs/xqpkg_stress.log
log "stress run done: $(tail -2 runs/logs/xqpkg_stress.log | head -1 | cut -c1-200)"
wait $P1
log "xq packaging done: equivalence $(grep -E '^OK|differs|agree' runs/logs/xqpkg_eq_m3.log | tail -1 | cut -c1-120)"
