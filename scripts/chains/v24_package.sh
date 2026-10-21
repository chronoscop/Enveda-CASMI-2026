#!/bin/bash
# v24 = the cold-side candidate (docs/experiments.md 2026-10-21 01:06 UTC): query-gated, s* >= 0.8 -> 'v16 + split' + veto (the final models
# of runs/m3_20261017T112800Z{,_2,_3}, bundle casmi-v3-v16sv), else cold set 3 (two-stage generation, SMILES structure prior, popularity
# weights; runs/logs/coldset3s_runs.txt) + veto (bundle casmi-v3-cs3ts). Exports, then the low bundle's equivalence check beside the gated
# dry run (the placeholder routes every molecule to the high branch: s* = 1), then the low bundle alone on the placeholder, its stress
# run and the local twin of the Kaggle commit's smoke.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
IFS=, read -r C0 C1 C2 < runs/logs/coldset3s_runs.txt
FINALS="--m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z --forward-final runs/fwd_20261010T040025Z \
--forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6"
log "export the high bundle ('v16 + split' + veto) and the low bundle (cold set 3 + veto)"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v16sv --m3-run runs/m3_20261017T112800Z --m3-extra runs/m3_20261017T112800Z_2,runs/m3_20261017T112800Z_3 \
  $FINALS > runs/logs/v24_export_high.log 2>&1 || { log "high export failed"; exit 1; }
python scripts/export_bundle.py outputs/bundles/casmi-v3-cs3ts --m3-run $C0 --m3-extra $C1,$C2 $FINALS > runs/logs/v24_export_low.log 2>&1 \
  || { log "low export failed"; exit 1; }
log "low-bundle equivalence check and gated dry run, in parallel"
(CASMI_CPUS=18 python -u scripts/check_m3_equivalence.py $C0 --per-stratum 50 > runs/logs/v24_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v24_eq_m3.log) &
P1=$!
python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v16sv --low outputs/bundles/casmi-v3-cs3ts --gate 0.8 --threads 4 \
  --out outputs/dryrun_v24_gpu > runs/logs/v24_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v24_dryrun.log
log "gated dry run: $(grep -m1 'gated submission.csv validated' runs/logs/v24_dryrun.log | cut -c1-160)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-cs3ts --threads 4 --out outputs/dryrun_cs3ts_gpu > runs/logs/v24_low_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v24_low_dryrun.log
log "low dry run: $(grep -m1 'validated' runs/logs/v24_low_dryrun.log | cut -c1-160)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-cs3ts --data-dir runs/stress/data --threads 4 --out outputs/stress_cs3ts \
  > runs/logs/v24_stress.log 2>&1
echo "exit $?" >> runs/logs/v24_stress.log
log "stress run: $(grep -m1 'validated' runs/logs/v24_stress.log | cut -c1-160)"
python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v16sv --low outputs/bundles/casmi-v3-cs3ts --gate 0.8 --threads 4 --smoke 20 \
  --out outputs/smoke_v24 > runs/logs/v24_smoke_local.log 2>&1
echo "exit $?" >> runs/logs/v24_smoke_local.log
log "local smoke: $(grep -m1 'gated submission.csv validated' runs/logs/v24_smoke_local.log | cut -c1-160)"
wait $P1
log "v24 packaging done: equivalence $(grep -E 'agree [0-9]+/' runs/logs/v24_eq_m3.log | tail -1)"
