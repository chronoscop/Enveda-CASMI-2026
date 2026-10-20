#!/bin/bash
# Set 3 with two-stage generation (2026-10-20, docs/experiments.md 05:20 UTC): the set-3 generator canonicalizes only the pre-ranker's
# top 500 products and prunes to 350 itself (the set-3 pruned run's fold pre-rankers), then the set-3 arm's fragment / forward scores
# and ranker configuration (three seeds, --final) -> tables against the exact set-3 arm (runs/logs/set3full_runs.txt), plain and gated.
# Registered: S1 dm >= -0.002, A_np >= -0.003, B dm >= -0.003, every one of the 12 cells' lower bounds >= -0.003; generation CPU <= 45%.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
EXACT=$(cat runs/logs/set3full_runs.txt)
log "set 3 two-stage: generation over all CV queries"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents runs/prank_20261015T042015Z --top-parents 300 \
  --edit-set 3 --stereo-free --count-known --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z \
  --chunk-size 10 --workers 25 ${GEN_RESUME:+--resume $GEN_RESUME} >> runs/logs/set3ts_gen.log 2>&1
echo "exit $?" >> runs/logs/set3ts_gen.log
grep -q "^exit 0" runs/logs/set3ts_gen.log || { log "generation failed"; exit 1; }
GEN=$(grep -m1 "Run directory" runs/logs/set3ts_gen.log | awk '{print $3}')
log "NP-likeness of any new product ($GEN)"
OMP_NUM_THREADS=1 python -u scripts/structure_prior.py --tables $GEN/structures.parquet --workers 16 > runs/logs/set3ts_sp.log 2>&1 \
  || { log "structure prior failed"; exit 1; }
log "fragment and forward scores ($GEN)"
(python -u scripts/fragment_cv.py --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN --base runs/fragcv_20261015T080213Z \
  --workers 7 > runs/logs/set3ts_frag.log 2>&1; echo "exit $?" >> runs/logs/set3ts_frag.log) &
PIDS=($!)
for spec in "mlp:runs/fwdcv_20261015T082829Z:4" "gnn:runs/fwdcv_20261015T083846Z:8" "ffwd:runs/fwdcv_20261015T091326Z:8"; do
  IFS=: read -r name base workers <<< "$spec"
  MODELS=$(python -c "import json; c = json.load(open('$base/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  (OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
    --base $base --workers $workers > runs/logs/set3ts_fwd_$name.log 2>&1; echo "exit $?" >> runs/logs/set3ts_fwd_$name.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for name in frag fwd_mlp fwd_gnn fwd_ffwd; do grep -q "^exit 0" runs/logs/set3ts_$name.log || { log "$name failed"; exit 1; }; done
FR=$(grep -m1 "Run directory" runs/logs/set3ts_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/set3ts_fwd_mlp.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/set3ts_fwd_gnn.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/set3ts_fwd_ffwd.log | awk '{print $3}')
echo "GEN=$GEN FR=$FR F1=$F1 F2=$F2 F3=$F3" > runs/logs/set3ts_inputs.txt
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
log "M3 arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG --seed $s > runs/logs/set3ts_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/set3ts_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/set3ts_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/set3ts_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/set3ts_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $EXACT $SHARES > runs/logs/set3ts_vs_exact.log 2>&1
GATED=$(python scripts/probes/gate_runs.py $RUNS $V17 | tail -1)
EXACTG=$(echo "$EXACT" | tr ',' '\n' | sed 's/$/_gate08/' | paste -sd,)
python scripts/scenario_table.py $GATED $EXACTG $SHARES > runs/logs/set3ts_gated_vs_exactgated.log 2>&1
python scripts/scenario_table.py $GATED $V17 $SHARES > runs/logs/set3ts_gated_vs_v17.log 2>&1
for f in vs_exact gated_vs_exactgated gated_vs_v17; do
  log "set 3 two-stage $f: $(grep -m1 'main cell S1 × dm' runs/logs/set3ts_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/set3ts_$f.log)"
done
log "set3ts done"
