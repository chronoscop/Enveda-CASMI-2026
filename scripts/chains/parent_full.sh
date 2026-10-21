#!/bin/bash
# Full arm of the set-3 parent ranker + FragForward seed averaging on top (registered in docs/experiments.md 2026-10-21 10:49 UTC).
# 1 parent lists for every CV query (set-3 window; the fold models of runs/prank_20261021T102024Z, each trained without its fold)
# 2 two-stage set-3 generation   3 fragments + three forward models on the new candidates (the production scores reused)
# 4 arm A rankers (three seeds) with the new generation, alongside 5 the second FragForward seed scoring every candidate
# 6 arm B rankers: arm A + the two FragForward seeds averaged. Tables against set3tss, v17 (gated) and arm A.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
fail() { log "$1 failed"; exit 1; }
PRANK=runs/prank_20261021T102024Z
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
BASE=$(cat runs/logs/set3tss_runs.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # production GEN FR F1 F2 F3
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"

log "1 parent lists for every CV query (set-3 window, new ranker)"
python -u scripts/parent_cv.py --prank $PRANK --edit-set 3 --views A,pc_only,B --top 300 --workers 20 > runs/logs/pfull_parents.log 2>&1 || fail "parents"
PCV=$(grep -m1 "Run directory" runs/logs/pfull_parents.log | awk '{print $3}')
log "parents: $PCV"

log "2 two-stage set-3 generation"
python -u scripts/generation_cv.py --pubchem-run runs/pcx_20261011T154602Z --parents $PCV --top-parents 300 --edit-set 3 --stereo-free \
  --count-known --product-budget 20000 --canon-top 500 --prune-top 350 --prerank-run runs/gen_20261020T034716Z \
  --chunk-size 10 --workers 25 > runs/logs/pfull_gen.log 2>&1
echo "exit $?" >> runs/logs/pfull_gen.log
grep -q "^exit 0" runs/logs/pfull_gen.log || fail "generation"
NGEN=$(grep -m1 "Run directory" runs/logs/pfull_gen.log | awk '{print $3}')
log "generation: $NGEN; $(grep -m1 -i 'generated' $NGEN/report.md 2>/dev/null | head -1 | cut -c1-80)"

log "3 fragments and three forward models on the new candidates"
(python -u scripts/fragment_cv.py --pubchem-run runs/pcx_20261014T172314Z --generated-run $NGEN --base $FR --workers 7 \
  > runs/logs/pfull_frag.log 2>&1; echo "exit $?" >> runs/logs/pfull_frag.log) &
PIDS=($!)
for spec in "mlp:$F1:4" "gnn:$F2:8" "ffwd:$F3:8"; do
  IFS=: read -r name base workers <<< "$spec"
  MODELS=$(python -c "import json; c = json.load(open('$base/config.json')); print(','.join(f'{k}={v}' for k, v in sorted(c['models'].items())))")
  (OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $NGEN \
    --base $base --workers $workers > runs/logs/pfull_fwd_$name.log 2>&1; echo "exit $?" >> runs/logs/pfull_fwd_$name.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for name in frag fwd_mlp fwd_gnn fwd_ffwd; do grep -q "^exit 0" runs/logs/pfull_$name.log || fail "$name"; done
NFR=$(grep -m1 "Run directory" runs/logs/pfull_frag.log | awk '{print $3}')
NF1=$(grep -m1 "Run directory" runs/logs/pfull_fwd_mlp.log | awk '{print $3}')
NF2=$(grep -m1 "Run directory" runs/logs/pfull_fwd_gnn.log | awk '{print $3}')
NF3=$(grep -m1 "Run directory" runs/logs/pfull_fwd_ffwd.log | awk '{print $3}')
echo "GEN=$NGEN FR=$NFR F1=$NF1 F2=$NF2 F3=$NF3 PCV=$PCV" > runs/logs/pfull_inputs.txt
log "inputs: $(cat runs/logs/pfull_inputs.txt)"

common() {   # forward runs
  echo "--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $NGEN --family $NGEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $1 --fragments $NFR --save-oof --f3 0.25"
}
arm() {   # name, threads per seed, forward runs
  local name=$1 threads=$2 fwd=$3 PIDS=()
  for s in 0 1 2; do
    (CASMI_CPUS=$threads OMP_NUM_THREADS=$threads python -u scripts/train_m3.py $(common $fwd) --seed $s > runs/logs/pfull_${name}_m3_s$s.log 2>&1; \
     echo "exit $?" >> runs/logs/pfull_${name}_m3_s$s.log) &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/pfull_${name}_m3_s$s.log || return 1; done
  for s in 0 1 2; do grep -m1 "Run directory" runs/logs/pfull_${name}_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/pfull_${name}_runs.txt
}

log "4 arm A rankers (3 x 6 threads) and 5 the second FragForward seed scoring (8 workers), in parallel"
while screen -ls | grep -q "\.ffwds1"; do sleep 60; done
grep -q "ffwd seed 1 done" runs/logs/ffwd_seed1_chain.log || fail "FragForward seed 1 training"
S1MODELS=$(for k in 0 1 2 3 4; do echo "$k=$(grep -m1 'Run directory' runs/logs/ffwd_s1_f$k.log | awk '{print $3}')"; done | paste -sd,)
(OMP_NUM_THREADS=2 python -u scripts/forward_cv.py --models $S1MODELS --pubchem-run runs/pcx_20261014T172314Z --generated-run $NGEN \
  --workers 8 > runs/logs/pfull_fwd_s1.log 2>&1; echo "exit $?" >> runs/logs/pfull_fwd_s1.log) &
SPID=$!
arm A 6 $NF1,$NF2,$NF3 || fail "arm A rankers"
A=$(cat runs/logs/pfull_A_runs.txt)
python scripts/scenario_table.py $A $BASE $SHARES > runs/logs/pfull_A_vs_set3tss.log 2>&1
AG=$(python scripts/probes/gate_runs.py $A $V17 | tail -1)
python scripts/scenario_table.py $AG $V17 $SHARES > runs/logs/pfull_A_gated_vs_v17.log 2>&1
log "arm A vs set3tss: $(grep -m1 'main cell S1 × dm' runs/logs/pfull_A_vs_set3tss.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/pfull_A_vs_set3tss.log)"
log "arm A FIT row: $(grep -m1 '^| FIT' runs/logs/pfull_A_vs_set3tss.log | cut -c1-120)"

wait $SPID
grep -q "^exit 0" runs/logs/pfull_fwd_s1.log || fail "seed-1 scoring"
FS1=$(grep -m1 "Run directory" runs/logs/pfull_fwd_s1.log | awk '{print $3}')
AVG=$(python scripts/average_forward_scores.py $NF3 $FS1 | tail -1 | awk '{print $NF}')
log "6 arm B rankers (3 x 9 threads): FragForward seeds averaged $AVG"
arm B 9 $NF1,$NF2,$AVG || fail "arm B rankers"
B=$(cat runs/logs/pfull_B_runs.txt)
python scripts/scenario_table.py $B $A $SHARES > runs/logs/pfull_B_vs_A.log 2>&1
python scripts/scenario_table.py $B $BASE $SHARES > runs/logs/pfull_B_vs_set3tss.log 2>&1
log "arm B vs arm A: $(grep -m1 'main cell S1 × dm' runs/logs/pfull_B_vs_A.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/pfull_B_vs_A.log)"
log "pfull done"
