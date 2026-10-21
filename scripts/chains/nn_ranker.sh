#!/bin/bash
# Neural listwise ranker premise (docs/experiments.md 2026-10-21 19:36 UTC): the inputs of the set3tss seed-0 ranker dumped
# (train_m3.py --dump-ranker-inputs, the arguments of scripts/chains/set3ts_smiles.sh without --final), the network per fold, then
# the blends and scenario tables: tree s0 + network against tree s0 + tree s1 (the verdict); the network alone and tree s0 + network
# against tree s0 (reported).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
T0=runs/m3_20261020T195007Z_3
T1=runs/m3_20261020T195007Z
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
DUMP=runs/probes/nnr/set3tss_s0_inputs.parquet
mkdir -p runs/probes/nnr
log "1 ranker inputs"
CASMI_CPUS=4 OMP_NUM_THREADS=4 python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z \
  --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
  --drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
  --structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
  --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --f3 0.25 --seed 0 \
  --dump-ranker-inputs $DUMP > runs/logs/nnr_dump.log 2>&1 || { log "dump failed"; exit 1; }
log "inputs: $(grep -m1 'Ranker inputs' runs/logs/nnr_dump.log | cut -c1-160)"
log "2 network"
python -u scripts/train_nn_ranker.py --inputs $DUMP --tree $T0 --seed 0 > runs/logs/nnr_train.log 2>&1 || { log "network failed"; exit 1; }
NN=$(grep -m1 "Run directory" runs/logs/nnr_train.log | awk '{print $NF}')
log "network: $NN"
log "3 blends and tables"
BNN=$(python scripts/probes/blend_rankers.py $T0 $NN --weight 0.5 | tail -1 | awk '{print $NF}')
BTT=$(python scripts/probes/blend_rankers.py $T0 $T1 --weight 0.5 | tail -1 | awk '{print $NF}')
NNA=$(python scripts/probes/blend_rankers.py $T0 $NN --weight 0 | tail -1 | awk '{print $NF}')
python scripts/scenario_table.py $BNN $BTT $SHARES > runs/logs/nnr_blend_vs_treeblend.log 2>&1
python scripts/scenario_table.py $BNN $T0 $SHARES > runs/logs/nnr_blend_vs_tree.log 2>&1
python scripts/scenario_table.py $NNA $T0 $SHARES > runs/logs/nnr_alone_vs_tree.log 2>&1
for f in blend_vs_treeblend blend_vs_tree alone_vs_tree; do
  log "$f: $(grep -m1 'main cell S1 × dm' runs/logs/nnr_$f.log | cut -c1-110)"
done
log "nnr done"
