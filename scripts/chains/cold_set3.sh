#!/bin/bash
# Cold side with set 3 (2026-10-20): set 3 replaced set 2 on the hot side (docs/experiments.md 08:48 UTC); the cold-side candidate is
# gated ('v16 + split' + veto for s* >= 0.8, cold A1 + veto otherwise; 2026-10-20 14:48 UTC). This trains the cold ranker configuration
# (popularity weights) on the two-stage set-3 inputs (runs/logs/set3ts_inputs.txt), three seeds with --final, once the set-3 two-stage
# arm's rankers are done, then the veto pseudo-runs, the gate and the tables. Registered (as for the hot side): gated cold set 3 vs gated
# cold A1 (both with the veto): S1 dm > 0 with the seed-noise lower bound > 0, dpm >= 0, B / B_pc dm >= -0.003, A_np >= -0.005.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while [ ! -s runs/logs/set3ts_runs.txt ]; do
  screen -ls | grep -q "\.set3ts" || { sleep 30; [ -s runs/logs/set3ts_runs.txt ] || { log "the set-3 two-stage chain ended without rankers"; exit 1; }; }
  sleep 120
done
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
log "cold set 3: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/coldset3_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/coldset3_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/coldset3_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/coldset3_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/coldset3_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
V16SO=$(cat runs/logs/v16split_oof_runs.txt)
V16SV=$(echo "$V16SO" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
python scripts/probes/posthoc_veto.py $RUNS --penalty runs/probes/ref_mismatch_t06 > runs/logs/coldset3_veto.log 2>&1 || { log "veto failed"; exit 1; }
RUNSV=$(echo "$RUNS" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
GATED=$(python scripts/probes/gate_runs.py $RUNSV $V16SV | tail -1)
echo "$GATED" > runs/logs/coldset3_gated_runs.txt
COLDG=$(cat runs/logs/coldside_gated_runs.txt)
python scripts/scenario_table.py $GATED $COLDG $SHARES > runs/logs/coldset3_gated_vs_coldgated.log 2>&1
python scripts/scenario_table.py $GATED $V16SO $SHARES > runs/logs/coldset3_gated_vs_v16s.log 2>&1
for f in gated_vs_coldgated gated_vs_v16s; do
  log "cold set 3 $f: $(grep -m1 'main cell S1 × dm' runs/logs/coldset3_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/coldset3_$f.log)"
done
log "coldset3 done"
