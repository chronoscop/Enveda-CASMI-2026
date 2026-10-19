#!/bin/bash
# Edit set 3 full arm (docs/experiments.md 2026-10-19 13:20 UTC, registered before the run): A1's pipeline with edit set 3 on the
# current learned parents (set-1 window, top 300; the set-3 window with a relaxed-edit cut failed its premise) and a 20,000-product
# budget per query as a safety net (it never binds on the premise sample: max 9,805). Wide generation over all CV queries ->
# NP-likeness table extended with the new products (2026-10-19 lesson) -> learned pre-ranker pruning to 350 -> fragment and
# forward scores (forward_cv with --workers) -> the A1-fix ranker configuration (f3 0.25, --final), three seeds -> tables
# against v17 and against the fixed A1 arm, ungated and s* >= 0.8 gated.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
A1=$(cat runs/logs/a1fix_runs.txt)
log "set 3 full: wide generation over all CV queries"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 \
  --edit-set 3 --stereo-free --count-known --product-budget 20000 --chunk-size 10 --workers 25 ${GEN_RESUME:+--resume $GEN_RESUME} >> runs/logs/set3full_gen.log 2>&1
echo "exit $?" >> runs/logs/set3full_gen.log
grep -q "^exit 0" runs/logs/set3full_gen.log || { log "generation failed"; exit 1; }
WIDE=$(grep -m1 "Run directory" runs/logs/set3full_gen.log | awk '{print $3}')
log "NP-likeness of the new products ($WIDE)"
OMP_NUM_THREADS=1 python -u scripts/structure_prior.py --tables $WIDE/structures.parquet --workers 16 > runs/logs/set3full_sp.log 2>&1 \
  || { log "structure prior failed"; exit 1; }
log "prune ($WIDE)"
python -u scripts/prune_generated.py --gen-run $WIDE --top 350 > runs/logs/set3full_prune.log 2>&1 || { log "prune failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3full_prune.log | awk '{print $3}')
log "fragment and forward scores ($GEN)"
(python -u scripts/fragment_cv.py --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --base runs/fragcv_20261015T080213Z \
  --workers 6 > runs/logs/set3full_frag.log 2>&1; echo "exit $?" >> runs/logs/set3full_frag.log) &
PIDS=($!)
for spec in "mlp:runs/fwdcv_20261015T082829Z:4" "gnn:runs/fwdcv_20261015T083846Z:9" "ffwd:runs/fwdcv_20261015T091326Z:9"; do
  IFS=: read -r name base workers <<< "$spec"
  MODELS=$(python -c "import json; c = json.load(open('$base/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  (OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
    --base $base --workers $workers > runs/logs/set3full_fwd_$name.log 2>&1; echo "exit $?" >> runs/logs/set3full_fwd_$name.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for name in frag fwd_mlp fwd_gnn fwd_ffwd; do grep -q "^exit 0" runs/logs/set3full_$name.log || { log "$name failed"; exit 1; }; done
FR=$(grep -m1 "Run directory" runs/logs/set3full_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/set3full_fwd_mlp.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/set3full_fwd_gnn.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/set3full_fwd_ffwd.log | awk '{print $3}')
echo "WIDE=$WIDE GEN=$GEN FR=$FR F1=$F1 F2=$F2 F3=$F3" > runs/logs/set3full_inputs.txt
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
log "M3 arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/set3full_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/set3full_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/set3full_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/set3full_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/set3full_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $V17 $SHARES > runs/logs/set3full_vs_v17.log 2>&1
python scripts/scenario_table.py $RUNS $A1 $SHARES > runs/logs/set3full_vs_a1.log 2>&1
GATED=$(python scripts/probes/gate_runs.py $RUNS $V17 | tail -1)
A1G=$(echo "$A1" | tr ',' '\n' | sed 's/$/_gate08/' | paste -sd,)
python scripts/scenario_table.py $GATED $V17 $SHARES > runs/logs/set3full_gated_vs_v17.log 2>&1
python scripts/scenario_table.py $GATED $A1G $SHARES > runs/logs/set3full_gated_vs_a1gated.log 2>&1
for f in vs_v17 vs_a1 gated_vs_v17 gated_vs_a1gated; do
  log "set 3 full $f: $(grep -m1 'main cell S1 × dm' runs/logs/set3full_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/set3full_$f.log)"
done
log "set3full done"
