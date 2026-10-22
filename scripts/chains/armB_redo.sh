#!/bin/bash
# pfull's arm B again (registered in docs/experiments.md 2026-10-21 10:49 UTC): the first run (10-21 22:59) trained without FragForward
# because scripts/average_forward_scores.py refused the seed-1 scores (the same candidates in another order) and the chain went on with an
# empty third forward run; its outputs are kept as runs/logs/pfull_noffwd_* (a FragForward ablation). The average now aligns by key:
# runs/fwdcv_20261022T075233Z = mean of the new F3 (seed 0) and the seed-1 scores. Waits for the night queue (night_1022b.sh) to end.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -q "night queue done" runs/logs/night_1022b.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/pfull_inputs.txt)"   # GEN FR F1 F2 F3 PCV of the new parents' generation
AVG=runs/fwdcv_20261022T075233Z
A=$(cat runs/logs/pfull_A_runs.txt)
BASE=$(cat runs/logs/set3tss_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$AVG --fragments $FR --save-oof --f3 0.25"
log "arm B rankers (3 x 9 threads): FragForward seeds averaged $AVG"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/pfull_B_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/pfull_B_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/pfull_B_m3_s$s.log || { log "arm B seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/pfull_B_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/pfull_B_runs.txt
B=$(cat runs/logs/pfull_B_runs.txt)
python scripts/scenario_table.py $B $A $SHARES > runs/logs/pfull_B_vs_A.log 2>&1
python scripts/scenario_table.py $B $BASE $SHARES > runs/logs/pfull_B_vs_set3tss.log 2>&1
log "arm B vs arm A: $(grep -m1 'main cell S1 × dm' runs/logs/pfull_B_vs_A.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/pfull_B_vs_A.log)"
log "arm B redo done"
