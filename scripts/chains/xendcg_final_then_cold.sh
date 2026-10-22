#!/bin/bash
# After the cold xendcg fold-0 premise (scripts/chains/xendcg_cold_premise.sh): (1) the all-data rankers of the hot xendcg arm
# (train_m3.py --reuse-m3 <xendcg run> --final, same arguments and seed; ready in case the user adopts xendcg early, docs/experiments.md
# 2026-10-22 14:12 / 14:21 UTC), then (2) the cold three-seed xendcg arm if the cold premise is positive on classes 2-3
# (scripts/chains/xendcg_cold_arm.sh, which this chain runs once the cold premise is done; it re-checks the premise itself).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "cold xendcg premise done|failed" runs/logs/xendcg_cold_chain.log 2>/dev/null; do sleep 120; done
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3 of set3tss
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --objective rank_xendcg"
IFS=, read -r R0 R1 R2 <<< "$(cat runs/logs/xendcg_runs.txt)"
log "hot xendcg final rankers (three seeds x 9 threads, --reuse-m3)"
PIDS=()
for s in 0 1 2; do
  R=$(eval echo \$R$s)
  (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON --seed $s --reuse-m3 $R --final > runs/logs/xendcg_final_s$s.log 2>&1; \
   echo "exit $?" >> runs/logs/xendcg_final_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/xendcg_final_s$s.log || log "final seed $s failed"; done
for s in 0 1 2; do grep -m1 "Run directory" runs/logs/xendcg_final_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/xendcg_final_runs.txt
log "hot xendcg finals: $(cat runs/logs/xendcg_final_runs.txt)"
bash scripts/chains/xendcg_cold_arm.sh > runs/logs/xendcg_cold_arm_chain.log 2>&1
log "xendcg finals and cold arm done"
