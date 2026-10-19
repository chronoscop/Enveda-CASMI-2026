#!/bin/bash
# v21b = v17 configuration + A1 (the fixed arm, docs/experiments.md 2026-10-19 08:15 UTC: complete NP-likeness table, f3 0.25)
# + post-hoc same-family veto 0.6. The arm's own final models (trained with --final), the bundle (dataset chronoscop/casmi-v3-v21b),
# the equivalence check (live pruning with the fold pre-rankers; the veto code was checked with v20) in parallel with the GPU dry
# run, then the stress copy. Launch by hand after reading the arm's tables; upload and kernel push after reading these logs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
IFS=, read -r R0 R1 R2 < runs/logs/a1fix_runs.txt
for r in $R0 $R1 $R2; do [ -f "$r/final.txt" ] || { log "$r has no final.txt"; exit 1; }; done
log "export: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v21b --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 > runs/logs/v21b_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check and dry run, in parallel"
(python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/v21b_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v21b_eq_m3.log) &
P1=$!
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-v21b --threads 4 --out outputs/dryrun_v21b_gpu > runs/logs/v21b_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v21b_dryrun.log
log "dry run done: $(tail -2 runs/logs/v21b_dryrun.log | head -1 | cut -c1-200)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-v21b --data-dir runs/stress/data --threads 4 --out outputs/stress_v21b \
  > runs/logs/v21b_stress.log 2>&1
echo "exit $?" >> runs/logs/v21b_stress.log
log "stress run done: $(tail -2 runs/logs/v21b_stress.log | head -1 | cut -c1-200)"
wait $P1
log "v21b packaging done: equivalence $(grep -E '^OK|differs|agree' runs/logs/v21b_eq_m3.log | tail -1 | cut -c1-120)"
