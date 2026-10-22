#!/bin/bash
# v25 = v23 with the low branch's rankers trained with rank_xendcg (docs/experiments.md 2026-10-22 14:12 / 14:21 UTC: the three-seed arm passes every
# standard check, +0.0040 in the v23 construction). Same construction otherwise: s* >= 0.8 -> v17 + veto (casmi-v3-v17v), else set 3 two-stage
# generation + the xendcg rankers (runs/logs/xendcg_final_runs.txt) + post-hoc
# same-family veto 0.6. The two-stage arm's own final models; the bundle (dataset chronoscop/casmi-v3-s3tx); the equivalence check
# (live two-stage generation with the fold pre-rankers) in parallel with the local gated dry run (split mode), then the stress run of
# the low bundle. Launch by hand after reading the two-stage arm's tables; upload and kernel push after reading these logs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
IFS=, read -r R0 R1 R2 < ${RUNS_FILE:-runs/logs/xendcg_final_runs.txt}   # the xendcg final rankers
for r in $R0 $R1 $R2; do [ -f "$r/final.txt" ] || { log "$r has no final.txt"; exit 1; }; done
log "export: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3tx --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 > runs/logs/v25_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check and gated dry run, in parallel"
(python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/v25_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v25_eq_m3.log) &
P1=$!
python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3tx --gate 0.8 --threads 4 \
  --out outputs/dryrun_v25_gpu > runs/logs/v25_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v25_dryrun.log
log "gated dry run done: $(grep -m1 'validated' runs/logs/v25_dryrun.log | cut -c1-200)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3tx --data-dir runs/stress/data --threads 4 --out outputs/stress_s3tx \
  > runs/logs/v25_stress.log 2>&1
echo "exit $?" >> runs/logs/v25_stress.log
log "stress run done: $(tail -2 runs/logs/v25_stress.log | head -1 | cut -c1-200)"
wait $P1
log "v25 packaging done: equivalence $(grep -E '^OK|differs|agree' runs/logs/v25_eq_m3.log | tail -1 | cut -c1-120)"
