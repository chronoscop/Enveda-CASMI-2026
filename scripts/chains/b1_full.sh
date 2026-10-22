#!/bin/bash
# B1 full arm, to launch only if the fold-0 premise passes (docs/experiments.md 2026-10-21 19:30 UTC): FragForward folds 1-4 from the
# pretrained encoder (the corpus holds no train.parquet structure, so one encoder serves every fold; --seed 2 as fold 0), the five
# B1 models scoring every candidate of pfull's generation (forward_cv.py), then pfull's arm A rankers with only the FragForward
# scores swapped (three seeds, after pfull and pcold have released the CPUs) against arm A. BASE_INPUTS / BASE_RUNS override the
# base (default runs/logs/pfull_inputs.txt and runs/logs/pfull_A_runs.txt).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
GPRE=runs/gpre_20261021T205328Z
FF0=$(grep -m1 'Run directory' runs/logs/b1_ffwd_f0.log | awk '{print $NF}')
[ -n "$FF0" ] || { log "no fold-0 run"; exit 1; }
MODELS="0=$FF0"
for k in 1 2 3 4; do
  log "FragForward fold $k from the pretrained encoder"
  python -u scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $k --seed 2 \
    --init-encoder "$GPRE/encoder.pt" --workers 6 > runs/logs/b1_ffwd_f$k.log 2>&1 || { log "fold $k failed"; exit 1; }
  MODELS="$MODELS,$k=$(grep -m1 'Run directory' runs/logs/b1_ffwd_f$k.log | awk '{print $NF}')"
done
echo "$MODELS" > runs/logs/b1_models.txt
eval "$(tr ' ' '\n' < "${BASE_INPUTS:-runs/logs/pfull_inputs.txt}")"   # GEN FR F1 F2 F3 PCV
log "scoring every candidate with the B1 models"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models "$MODELS" --pubchem-run runs/pcx_20261014T172314Z --generated-run "$GEN" \
  --workers 8 > runs/logs/b1_fwdcv.log 2>&1 || { log "scoring failed"; exit 1; }
F3B=$(grep -m1 "Run directory" runs/logs/b1_fwdcv.log | awk '{print $3}')
log "B1 FragForward scores: $F3B"
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 300; done
while ! grep -qE "pcold done|failed" runs/logs/pcold_chain.log; do sleep 300; done
log "rankers: three seeds x 6 threads (as arm A)"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=6 OMP_NUM_THREADS=6 python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z \
    --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
    --drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
    --structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
    --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3B --fragments $FR --save-oof --f3 0.25 --seed $s \
    > runs/logs/b1_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/b1_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/b1_m3_s$s.log || { log "ranker seed $s failed"; exit 1; }; done
RUNS=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/b1_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$RUNS" > runs/logs/b1_runs.txt
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
python scripts/scenario_table.py $RUNS "$(cat "${BASE_RUNS:-runs/logs/pfull_A_runs.txt}")" $SHARES > runs/logs/b1_vs_base.log 2>&1
log "B1 vs base: $(grep -m1 'main cell S1 × dm' runs/logs/b1_vs_base.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/b1_vs_base.log)"
log "b1 full done"
