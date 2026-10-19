#!/bin/bash
# Second resume of the A1 full arm (docs/experiments.md 2026-10-18 18:45 UTC gates): pruning, fragments and the MLP forward scores
# are done; the GNN forward scoring ran without --workers (structure featurization in one process: GPU idle, 1 core busy) and was
# stopped. GNN and FragForward scores now run in parallel with 12 featurization workers each, then the ranker arm and the table.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
WIDE=runs/gen_20261018T190454Z
GEN=runs/gen_20261019T001140Z
FR=runs/fragcv_20261019T001833Z
F1=runs/fwdcv_20261019T001834Z
PIDS=()
for spec in "gnn:runs/fwdcv_20261015T083846Z" "ffwd:runs/fwdcv_20261015T091326Z"; do
  name=${spec%%:*}; base=${spec#*:}
  MODELS=$(python -c "import json; c = json.load(open('$base/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  log "forward scores $name (12 workers)"
  (OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
    --base $base --workers 12 > runs/logs/a1full_fwd_$name.log 2>&1; echo "exit $?" >> runs/logs/a1full_fwd_$name.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for name in gnn ffwd; do grep -q "^exit 0" runs/logs/a1full_fwd_$name.log || { log "forward $name failed"; exit 1; }; done
F2=$(grep -m1 "Run directory" runs/logs/a1full_fwd_gnn.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/a1full_fwd_ffwd.log | awk '{print $3}')
echo "WIDE=$WIDE GEN=$GEN FR=$FR F1=$F1 F2=$F2 F3=$F3" > runs/logs/a1full_inputs.txt
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof"
log "M3 arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/a1full_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/a1full_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/a1full_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/a1full_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/a1full_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z $SHARES > runs/logs/a1full_scenario.log 2>&1
log "A1 full vs v17: $(grep -m1 -E 'PASS|FAIL' runs/logs/a1full_scenario.log | cut -c1-160)"
