#!/bin/bash
# A1 full arm (docs/experiments.md 2026-10-18 18:45 UTC, registered before the run): wide generation (learned parents top 300,
# edit set 2, stereo-free, --count-known) over all CV queries -> learned pre-ranker pruning to 350 rows per query
# (scripts/prune_generated.py) -> fragment and forward scores of the new generated rows -> the v17 ranker configuration with
# --generated <pruned> --family <wide>, three seeds x 9 threads, --save-oof -> scenario table against v17.
# Waits for the refmis2 arm (CPU) before generating and for the FragForward 16-epoch premise (GPU) before forward scoring.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]refmis2[[:space:]]"; do sleep 60; done
log "A1 full: wide generation over all CV queries"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 \
  --edit-set 2 --stereo-free --count-known --chunk-size 10 --workers 25 > runs/logs/a1full_gen.log 2>&1
echo "exit $?" >> runs/logs/a1full_gen.log
grep -q "^exit 0" runs/logs/a1full_gen.log || { log "generation failed"; exit 1; }
WIDE=$(grep -m1 "Run directory" runs/logs/a1full_gen.log | awk '{print $3}')
log "prune ($WIDE)"
python -u scripts/prune_generated.py --gen-run $WIDE --top 350 > runs/logs/a1full_prune.log 2>&1 || { log "prune failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/a1full_prune.log | awk '{print $3}')
log "fragment scores ($GEN) alongside the forward scores"
(python -u scripts/fragment_cv.py --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --base runs/fragcv_20261015T080213Z \
  --workers 16 > runs/logs/a1full_frag.log 2>&1; echo "exit $?" >> runs/logs/a1full_frag.log) &
FRAG_PID=$!
while screen -ls | grep -q "[.]ffwd16[[:space:]]"; do sleep 60; done
for spec in "mlp:runs/fwdcv_20261015T082829Z" "gnn:runs/fwdcv_20261015T083846Z" "ffwd:runs/fwdcv_20261015T091326Z"; do
  name=${spec%%:*}; base=${spec#*:}
  MODELS=$(python -c "import json; c = json.load(open('$base/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  log "forward scores $name"
  OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
    --base $base > runs/logs/a1full_fwd_$name.log 2>&1
  echo "exit $?" >> runs/logs/a1full_fwd_$name.log
  grep -q "^exit 0" runs/logs/a1full_fwd_$name.log || { log "forward $name failed"; exit 1; }
done
wait $FRAG_PID
grep -q "^exit 0" runs/logs/a1full_frag.log || { log "fragments failed"; exit 1; }
FR=$(grep -m1 "Run directory" runs/logs/a1full_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/a1full_fwd_mlp.log | awk '{print $3}')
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
log "A1 full vs v17: $(grep -m1 'main cell S1 × dm' runs/logs/a1full_scenario.log | cut -c1-120)"
