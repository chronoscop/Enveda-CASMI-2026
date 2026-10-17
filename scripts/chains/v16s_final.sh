#!/bin/bash
# Cold-world main candidate 'v16 + split popularity' (adopted 2026-10-17 04:30 AZ, every registered gate): final models (three
# seeds, --final --save-oof), bundle outputs/bundles/casmi-v3-v16s, equivalence check and dry run side by side -- prepared, not
# submitted (the user decides the final pair with the probe results). Then its X3 hedge: the same configuration without --x3,
# three seeds against the 'v16 + split' CV runs (the second final submission hedges X3, review section 34, 7).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
GEN=runs/gen_20261015T043315Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
seeds() {   # seeds <name> <args...>: three seeds, waiting for these processes only
  local name=$1; shift; local pids=()
  for s in 0 1 2; do (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py "$@" --seed $s > runs/logs/${name}_m3_s$s.log 2>&1;
                      echo "exit $?" >> runs/logs/${name}_m3_s$s.log) & pids+=($!); done
  wait "${pids[@]}"
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/${name}_m3_s$s.log || { log "$name seed $s failed"; return 1; }; done
}
run_of() { grep -m1 "Run directory" runs/logs/$1_m3_s$2.log | awk '{print $3}'; }
log "v16 + split: final models"
seeds v16sf $CFG --x3 --final --save-oof || exit 1
R0=$(run_of v16sf 0); R1=$(run_of v16sf 1); R2=$(run_of v16sf 2)
log "export $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v16s --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --slug casmi-v3-m0 > runs/logs/v16s_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check and dry run, side by side"
(CASMI_CPUS=21 python scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/v16s_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v16s_eq_m3.log) & P1=$!
(python scripts/predict.py --bundle outputs/bundles/casmi-v3-v16s --threads 4 --out outputs/dryrun_v16s_gpu > runs/logs/v16s_dryrun.log 2>&1;
 echo "exit $?" >> runs/logs/v16s_dryrun.log) & P2=$!
wait $P1 $P2
log "v16s packaged: $(grep -E '^OK|^exit' runs/logs/v16s_eq_m3.log | tr '\n' ' ') / dry run $(tail -1 runs/logs/v16s_dryrun.log)"
log "X3 hedge: v16 + split without --x3"
seeds v16snox3 $CFG || exit 1
N=$(for s in 0 1 2; do run_of v16snox3 $s; done | paste -sd,)
python scripts/scenario_table.py $N $(cat runs/logs/v16split_runs.txt) > runs/logs/v16snox3_scenario.log 2>&1
log "v16 + split without X3 done: runs/logs/v16snox3_scenario.log"
