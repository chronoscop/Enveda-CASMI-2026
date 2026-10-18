#!/bin/bash
# Same-family mismatch arm (docs/experiments.md 2026-10-18 08:25 UTC): v17 configuration + --ref-mismatch 0.6, three seeds x 9
# threads, against the v17 finals; waits for the f3 arm (screen f3arm) and for runs/logs/refmis_go.txt, written by hand once the
# stacking probe (runs/logs/ref_mismatch_stack.log) has passed its registered gate.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
# Rerun of the 08:25 arm with --save-oof (2026-10-18 16:55 UTC registration: source offset needs the out-of-fold scores).
GEN=runs/gen_20261015T043315Z
V17="runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z"
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --ref-mismatch 0.6 --save-oof"
log "arm refmis_06_oof: three seeds x 9 threads (seed 0 first)"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/refmis2_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/refmis2_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/refmis2_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/refmis2_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/refmis2_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
log "source offset (cross-fitted) + veto on the new runs"
python -u scripts/probes/source_offset.py $RUNS > runs/logs/source_offset_refmis.log 2>&1
OFF=$(for r in ${RUNS//,/ }; do echo "${r}_offset"; done | paste -sd,)
python scripts/scenario_table.py $OFF runs/m3_20261016T213118Z_3_veto,runs/m3_20261016T213118Z_2_veto,runs/m3_20261016T213118Z_veto $SHARES > runs/logs/refmis_offset_vs_v17veto.log 2>&1
log "refmis + offset + veto vs v17 + veto: $(grep -m1 'main cell S1 × dm' runs/logs/refmis_offset_vs_v17veto.log | cut -c1-110)"
