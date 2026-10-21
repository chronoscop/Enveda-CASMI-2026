#!/bin/bash
# FragForward seed averaging (registered in docs/experiments.md 2026-10-21 07:22 UTC): after scripts/chains/ffwd_seed1.sh, score every
# CV candidate with the seed-1 fold models, average with the production FragForward scores (F3 of runs/logs/set3ts_inputs.txt), and
# train the set-3 two-stage hot rankers (three seeds, OOF only) on the averaged ffwd features; scenario table against set3tss.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "\.ffwds1"; do sleep 60; done
while screen -ls | grep -q "\.f3040"; do sleep 60; done
while screen -ls | grep -q "\.prs3"; do sleep 60; done
grep -q "ffwd seed 1 done" runs/logs/ffwd_seed1_chain.log || { log "seed training incomplete"; exit 1; }
MODELS=$(for k in 0 1 2 3 4; do echo "$k=$(grep -m1 'Run directory' runs/logs/ffwd_s1_f$k.log | awk '{print $3}')"; done | paste -sd,)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
log "FragForward seed-1 CV scores: $MODELS"
OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $GEN \
  --workers 16 > runs/logs/ffwds1_cv.log 2>&1 || { log "scoring failed"; exit 1; }
FWD1=$(grep -m1 "Run directory" runs/logs/ffwds1_cv.log | awk '{print $3}')
AVG=$(python scripts/average_forward_scores.py $F3 $FWD1 | tail -1 | awk '{print $NF}')
log "seed-1 scores $FWD1; averaged $AVG"
BASE=$(cat runs/logs/set3tss_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$AVG --fragments $FR --save-oof --f3 0.25"
log "rankers on the averaged ffwd: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/ffavg_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/ffavg_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/ffavg_m3_s$s.log || { log "ranker seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/ffavg_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/ffavg_runs.txt
python scripts/scenario_table.py $(cat runs/logs/ffavg_runs.txt) $BASE $SHARES > runs/logs/ffavg_vs_set3tss.log 2>&1
log "ffwd seed average vs set3tss: $(grep -m1 'main cell S1 × dm' runs/logs/ffavg_vs_set3tss.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/ffavg_vs_set3tss.log)"
log "ffavg done"
