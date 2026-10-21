#!/bin/bash
# f3 0.40 under the set-3 two-stage hot configuration (registered in docs/experiments.md 2026-10-21 07:17 UTC), read with the
# fitted-share row FIT 0.16 / 0.17 / 0.15 / 0.52 (Fable round 29; the six-point public fit, reading only). Three seeds, OOF only.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
BASE=$(cat runs/logs/set3tss_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.40"
log "f3 0.40: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/f3040_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/f3040_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/f3040_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/f3040_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/f3040_runs.txt
RUNS=$(cat runs/logs/f3040_runs.txt)
python scripts/scenario_table.py $RUNS $BASE $SHARES > runs/logs/f3040_vs_set3tss.log 2>&1
log "f3 0.40 vs 0.25: $(grep -m1 'main cell S1 × dm' runs/logs/f3040_vs_set3tss.log | cut -c1-110)"
log "FIT row: $(grep -m1 '^| FIT' runs/logs/f3040_vs_set3tss.log | cut -c1-120)"
log "f3040 done"
