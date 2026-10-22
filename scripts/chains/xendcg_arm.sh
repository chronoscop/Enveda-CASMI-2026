#!/bin/bash
# The three-seed rank_xendcg arm on the set3tss configuration as a final-fusion candidate measurement (docs/experiments.md 2026-10-22
# 08:25 UTC: the fold-0 premise was +0.0035 on classes 2-3, consistent across views but 0.0005 under its registered line, so it is not
# an adoption test). Runs in the CPU slot after pfull's arm B redo (scripts/chains/armB_redo.sh), same inputs and arguments as set3tss
# without --final, then the scenario table against set3tss.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "arm B redo done|failed" runs/logs/armB_redo_chain.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
BASE=$(cat runs/logs/set3tss_runs.txt)
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg"
log "xendcg arm: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/xendcg_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/xendcg_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/xendcg_m3_s$s.log || { log "xendcg seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/xendcg_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/xendcg_runs.txt
python scripts/scenario_table.py $(cat runs/logs/xendcg_runs.txt) $BASE $SHARES > runs/logs/xendcg_vs_set3tss.log 2>&1
log "xendcg vs set3tss: $(grep -m1 'main cell S1 × dm' runs/logs/xendcg_vs_set3tss.log | cut -c1-120); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/xendcg_vs_set3tss.log)"
log "xendcg arm done"
