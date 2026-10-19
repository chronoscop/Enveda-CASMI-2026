#!/bin/bash
# A1 arm redone (docs/experiments.md 2026-10-19 08:15 UTC, registered before the run): the first arm scored NP-likeness from a
# table that lacked the wide generator's products (missing for 14% of rows, the A1-only products; the submission computes them,
# so live and CV disagreed: equivalence 86%) and ran the default f3 0.15 instead of v17's 0.25. Same inputs otherwise; the table
# now covers the wide run. Three seeds (3 threads each while the set-3 chain runs), the table against v17, then the s* >= 0.8
# gated pseudo-runs and their table. --final (the OOF ranks are identical with or without it, checked on the first arm) so that a
# pass goes straight to packaging.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/a1full_inputs.txt)"   # WIDE GEN FR F1 F2 F3
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
log "A1 fixed arm: three seeds x 3 threads ($GEN, family $WIDE)"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=3 OMP_NUM_THREADS=3 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/a1fix_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/a1fix_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/a1fix_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/a1fix_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/a1fix_runs.txt
log "structure prior coverage: $(grep -h 'Structure prior' runs/logs/a1fix_m3_s0.log | cut -c1-120)"
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $V17 $SHARES > runs/logs/a1fix_scenario.log 2>&1
log "A1 fixed vs v17: $(grep -m1 -E 'PASS|FAIL' runs/logs/a1fix_scenario.log | cut -c1-160)"
GATED=$(python scripts/probes/gate_runs.py $RUNS $V17 | tail -1)
python scripts/scenario_table.py $GATED $V17 $SHARES > runs/logs/a1fix_gate08_scenario.log 2>&1
log "A1 fixed, gated vs v17: $(grep -m1 -E 'PASS|FAIL' runs/logs/a1fix_gate08_scenario.log | cut -c1-160)"
log "a1fix done"
