#!/bin/bash
# A1 on the cold side of the world axis (docs/experiments.md 2026-10-19 15:55 UTC, registered before the run): the fixed A1 arm's
# configuration with --popularity-weights (the 'v16 + split' = v18 configuration), three seeds with --final, against the
# 'v16 + split' three seeds (seed 0 = runs/m3_20261017T085258Z, seed 1 = _3, seed 2 = _2), ungated and s* >= 0.8 gated.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/a1full_inputs.txt)"   # WIDE GEN FR F1 F2 F3
V16S=runs/m3_20261017T085258Z,runs/m3_20261017T085258Z_3,runs/m3_20261017T085258Z_2
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
log "A1 + popularity weights: three seeds x 3 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=3 OMP_NUM_THREADS=3 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/a1popw_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/a1popw_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/a1popw_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/a1popw_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/a1popw_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $V16S $SHARES > runs/logs/a1popw_scenario.log 2>&1
log "A1 + weights vs 'v16 + split': $(grep -m1 'main cell S1 × dm' runs/logs/a1popw_scenario.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/a1popw_scenario.log)"
GATED=$(python scripts/probes/gate_runs.py $RUNS $V16S | tail -1)
python scripts/scenario_table.py $GATED $V16S $SHARES > runs/logs/a1popw_gate08_scenario.log 2>&1
log "gated vs 'v16 + split': $(grep -m1 'main cell S1 × dm' runs/logs/a1popw_gate08_scenario.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/a1popw_gate08_scenario.log)"
log "a1popw done"
