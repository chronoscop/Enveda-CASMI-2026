#!/bin/bash
# v17 packaging (2026-10-16): the bundle from the v17 final rankers (three seeds; scripts/chains/v17_final.sh), the equivalence
# check (the submission's M3 path must reproduce the CV ranks), the GPU dry run on the placeholder test, and the stress copy of
# test.parquet (scripts/stress_test_set.py: rare official adducts, 12-16 spectra, negative only, > 950 Da, empty spectra).
# Upload and kernel push follow by hand after reading the logs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
for s in 0 1 2; do grep -q "^exit 0" runs/logs/v17f_m3_s$s.log || { log "final seed $s not finished"; exit 1; }; done
R0=$(grep -m1 "Run directory" runs/logs/v17f_m3_s0.log | awk '{print $3}')
R1=$(grep -m1 "Run directory" runs/logs/v17f_m3_s1.log | awk '{print $3}')
R2=$(grep -m1 "Run directory" runs/logs/v17f_m3_s2.log | awk '{print $3}')
log "export: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v17 --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --slug casmi-v3-m0 > runs/logs/v17_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check"
python scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/v17_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v17_eq_m3.log
log "dry run (placeholder)"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-v17 --threads 4 --out outputs/dryrun_v17_gpu > runs/logs/v17_dryrun.log 2>&1
echo "exit $?" >> runs/logs/v17_dryrun.log
log "dry run (stress copy)"
python scripts/predict.py --bundle outputs/bundles/casmi-v3-v17 --data-dir runs/stress/data --threads 4 --out outputs/stress_v17 \
  > runs/logs/v17_stress.log 2>&1
echo "exit $?" >> runs/logs/v17_stress.log
log "v17 packaging done"
