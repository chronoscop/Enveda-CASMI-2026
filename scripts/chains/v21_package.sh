#!/bin/bash
# v21 = v17 configuration + A1 (wide generation pruned by the learned pre-ranker) + post-hoc same-family veto
# (docs/experiments.md 2026-10-18 18:45 UTC arm; launch only after its registered gates pass). Final rankers (three seeds, the
# arm's configuration + --final), the bundle, the equivalence check (live pruning with the fold pre-rankers), the GPU dry run on
# the placeholder test and on the stress copy. Upload and kernel push follow after reading the logs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
source <(sed 's/ /\n/g' runs/logs/a1full_inputs.txt | sed 's/^/export /')   # WIDE GEN FR F1 F2 F3 of the arm
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --final"
log "v21 final rankers, three seeds"
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/v21f_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/v21f_m3_s$s.log) &
done
wait
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v21f_m3_s$s.log || { log "final seed $s failed"; exit 1; }; done
R0=$(grep -m1 "Run directory" runs/logs/v21f_m3_s0.log | awk '{print $3}')
R1=$(grep -m1 "Run directory" runs/logs/v21f_m3_s1.log | awk '{print $3}')
R2=$(grep -m1 "Run directory" runs/logs/v21f_m3_s2.log | awk '{print $3}')
log "export: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v21 --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6 --slug casmi-v3-m0 > runs/logs/v21_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check (M3 path with the A1 pruning; the veto code was checked with v20) and dry run, in parallel"
(python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/v21_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v21_eq_m3.log) &
P1=$!
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-v21 --threads 4 --out outputs/dryrun_v21_gpu > runs/logs/v21_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v21_dryrun.log
log "dry run done: $(tail -2 runs/logs/v21_dryrun.log | head -1 | cut -c1-200)"
python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-v21 --data-dir runs/stress/data --threads 4 --out outputs/stress_v21 \
  > runs/logs/v21_stress.log 2>&1
echo "exit $?" >> runs/logs/v21_stress.log
wait $P1
log "v21 packaging done: equivalence $(grep -E '^OK|differs|agreement' runs/logs/v21_eq_m3.log | tail -1 | cut -c1-120)"
