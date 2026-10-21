#!/bin/bash
# The new set-3 parent ranker on the cold configuration (registered in docs/experiments.md 2026-10-21 15:58 UTC): after the full parent arm
# (scripts/chains/parent_full.sh) has made the new generation and its scores, the cold rankers (set3tss configuration + --popularity-weights,
# as coldset3s) on the new candidates, three seeds paired with coldset3s; tables ungated and gated + veto (v24's construction).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "pfull done|failed" runs/logs/pfull_chain.log; do sleep 120; done
grep -q "pfull done" runs/logs/pfull_chain.log || { log "pfull failed"; exit 1; }
eval "$(tr ' ' '\n' < runs/logs/pfull_inputs.txt)"   # GEN FR F1 F2 F3 PCV (new generation and its scores)
BASE=$(cat runs/logs/coldset3s_runs.txt)
V16SO=$(cat runs/logs/v16split_oof_runs.txt)
V16SV=$(echo "$V16SO" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --popularity-weights"
log "cold rankers on the new parents' generation: three seeds x 9 threads"
PIDS=()
for s in 0 1 2; do
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s > runs/logs/pcold_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/pcold_m3_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/pcold_m3_s$s.log || { log "seed $s failed"; exit 1; }; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/pcold_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/pcold_runs.txt
RUNS=$(cat runs/logs/pcold_runs.txt)
python scripts/scenario_table.py $RUNS $BASE $SHARES > runs/logs/pcold_vs_coldset3s.log 2>&1
log "cold new parents vs coldset3s: $(grep -m1 'main cell S1 × dm' runs/logs/pcold_vs_coldset3s.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/pcold_vs_coldset3s.log)"
python scripts/probes/posthoc_veto.py $RUNS --penalty runs/probes/ref_mismatch_t06 > runs/logs/pcold_veto.log 2>&1 || { log "veto failed"; exit 1; }
RUNSV=$(echo "$RUNS" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
GATED=$(python scripts/probes/gate_runs.py $RUNSV $V16SV | tail -1)
python scripts/scenario_table.py $GATED $(cat runs/logs/coldset3s_gated_runs.txt) $SHARES > runs/logs/pcold_gated_vs_v24cfg.log 2>&1
log "cold new parents gated + veto vs v24's construction: $(grep -m1 'main cell S1 × dm' runs/logs/pcold_gated_vs_v24cfg.log | cut -c1-110)"
log "pcold done"
