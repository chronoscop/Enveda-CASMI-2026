#!/bin/bash
# Ranker inputs of a G1 arm: scripts/train_m3.py --dump-ranker-inputs on fold 0's rows, the tuned hot configuration (forward, fragments), candidate sets unchanged, only the m2 columns differ.
#   scripts/probes/m2_arms/dump.sh <name> <m2 run>     needs runs/probes/m2_arms/<name>/{pcx,gen} (score.py --tables)
set -u
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
NAME=$1; RUN=$2
OUT=runs/probes/m2_arms/$NAME
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
export OMP_NUM_THREADS=${CASMI_CPUS:-12} CASMI_CPUS=${CASMI_CPUS:-12}
python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run "$RUN" --a-np-share 0.5 \
  --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
  --drop-features q_tims --generated "$OUT/gen" --family "$OUT/gen" --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
  --structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
  --pubchem "$OUT/pcx" --pc-k-p 50 --fragments "$FR" --f3 0.25 --seed 0 --forward "$F1,$F2,$F3" --objective rank_xendcg \
  --dump-ranker-inputs "$OUT/inputs.parquet"
