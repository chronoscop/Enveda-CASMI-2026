#!/bin/bash
# Submission packages for the new set-3 parents (2026-10-22): for each side whose verdict flag exists (runs/logs/subm_hot.ok after pfull's
# arm A tables, runs/logs/subm_cold.ok after pcold's, written by hand once read), once pcold has released CPU and memory: the all-data
# rankers of the side's three CV runs (train_m3.py --reuse-m3 <run> --final, same arguments and seed), the low bundle (set-3 parent window,
# final parent ranker runs/prank_20261022T021900Z), its equivalence check beside the gated dry run with the side's existing high bundle
# (hot: casmi-v3-v17v as v23; cold: casmi-v3-v16sv as v24), the low bundle alone on the placeholder and the local twin of the Kaggle smoke.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "pcold done|failed" runs/logs/pcold_chain.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/pfull_inputs.txt)"   # GEN FR F1 F2 F3 PCV
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25"
FINALS="--m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z --forward-final runs/fwd_20261010T040025Z \
--forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 --parent-final runs/prank_20261022T021900Z"
for side in hot cold; do
  [ -f runs/logs/subm_$side.ok ] || { log "$side: no verdict flag, skipped"; continue; }
  if [ $side = hot ]; then CV=$(cat runs/logs/pfull_A_runs.txt); EXTRA=""; LOW=casmi-v3-s3p; HIGH=casmi-v3-v17v
  else CV=$(cat runs/logs/pcold_runs.txt); EXTRA="--popularity-weights"; LOW=casmi-v3-cs3p; HIGH=casmi-v3-v16sv; fi
  IFS=, read -r R0 R1 R2 <<< "$CV"
  log "$side: all-data rankers on top of $CV (three seeds x 9 threads)"
  PIDS=()
  for s in 0 1 2; do
    R=$(eval echo \$R$s)
    (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON $EXTRA --seed $s --reuse-m3 $R --final \
      > runs/logs/subm_${side}_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/subm_${side}_m3_s$s.log) &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/subm_${side}_m3_s$s.log || { log "$side final seed $s failed"; continue 2; }; done
  FIN=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/subm_${side}_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
  echo "$FIN" > runs/logs/subm_${side}_final_runs.txt
  IFS=, read -r F0R F1R F2R <<< "$FIN"
  log "$side: export outputs/bundles/$LOW"
  python scripts/export_bundle.py outputs/bundles/$LOW --m3-run $F0R --m3-extra $F1R,$F2R $FINALS > runs/logs/subm_${side}_export.log 2>&1 \
    || { log "$side export failed"; continue; }
  log "$side: equivalence check beside the gated dry run"
  (CASMI_CPUS=18 python -u scripts/check_m3_equivalence.py $F0R --per-stratum 50 > runs/logs/subm_${side}_eq.log 2>&1; echo "exit $?" >> runs/logs/subm_${side}_eq.log) &
  P1=$!
  python -u scripts/predict_gated.py --high outputs/bundles/$HIGH --low outputs/bundles/$LOW --gate 0.8 --threads 4 \
    --out outputs/dryrun_${side}_s3p > runs/logs/subm_${side}_dryrun.log 2>&1; echo "exit $?" >> runs/logs/subm_${side}_dryrun.log
  log "$side gated dry run: $(grep -m1 'gated submission.csv validated' runs/logs/subm_${side}_dryrun.log | cut -c1-160)"
  python -u scripts/predict.py --bundle outputs/bundles/$LOW --threads 4 --out outputs/dryrun_${LOW}_gpu > runs/logs/subm_${side}_low_dryrun.log 2>&1
  echo "exit $?" >> runs/logs/subm_${side}_low_dryrun.log
  log "$side low dry run: $(grep -m1 'validated' runs/logs/subm_${side}_low_dryrun.log | cut -c1-160)"
  python -u scripts/predict_gated.py --high outputs/bundles/$HIGH --low outputs/bundles/$LOW --gate 0.8 --threads 4 --smoke 20 \
    --out outputs/smoke_${side}_s3p > runs/logs/subm_${side}_smoke.log 2>&1; echo "exit $?" >> runs/logs/subm_${side}_smoke.log
  log "$side local smoke: $(grep -m1 'gated submission.csv validated' runs/logs/subm_${side}_smoke.log | cut -c1-160)"
  wait $P1
  log "$side packaging done: equivalence $(grep -E 'agree [0-9]+/' runs/logs/subm_${side}_eq.log | tail -1)"
done
log "subm prep done"
