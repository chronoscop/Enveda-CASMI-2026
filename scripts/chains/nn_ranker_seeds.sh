#!/bin/bash
# Neural ranker after its premise passed (docs/experiments.md 2026-10-21 19:36 UTC; result row 20:21 UTC): network seeds 1 and 2 on the
# hot set3tss inputs, the three-seed paired tables (tree s + network s against tree s + tree s+1, and against the trees alone, with
# seed noise), then the cold configuration (coldset3s: the same arguments + --popularity-weights): its inputs dumped, network
# seed 0, tree c0 + network against tree c0 + tree c1 and against tree c0.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
T0=runs/m3_20261020T195007Z_3; T1=runs/m3_20261020T195007Z; T2=runs/m3_20261020T195007Z_2
C0=runs/m3_20261020T221648Z_3; C1=runs/m3_20261020T221648Z
N0=runs/nnr_20261021T200008Z
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
blend() { python scripts/probes/blend_rankers.py "$1" "$2" --weight "$3" | tail -1 | awk '{print $NF}'; }
for s in 1 2; do
  log "network seed $s (hot)"
  python -u scripts/train_nn_ranker.py --inputs runs/probes/nnr/set3tss_s0_inputs.parquet --tree $T0 --seed $s > runs/logs/nnr_train_s$s.log 2>&1 \
    || { log "network seed $s failed"; exit 1; }
done
N1=$(grep -m1 "Run directory" runs/logs/nnr_train_s1.log | awk '{print $NF}')
N2=$(grep -m1 "Run directory" runs/logs/nnr_train_s2.log | awk '{print $NF}')
echo "$N0,$N1,$N2" > runs/logs/nnr_hot_runs.txt
log "hot tables (three seeds)"
TN=$(blend "$T0,$T1,$T2" "$N0,$N1,$N2" 0.5)
TT=$(blend "$T0,$T1,$T2" "$T1,$T2,$T0" 0.5)
NA=$(blend "$T0,$T1,$T2" "$N0,$N1,$N2" 0)
python scripts/scenario_table.py $TN $TT $SHARES > runs/logs/nnr3_blend_vs_treeblend.log 2>&1
python scripts/scenario_table.py $TN "$T0,$T1,$T2" $SHARES > runs/logs/nnr3_blend_vs_tree.log 2>&1
python scripts/scenario_table.py $NA "$T0,$T1,$T2" $SHARES > runs/logs/nnr3_alone_vs_tree.log 2>&1
for f in blend_vs_treeblend blend_vs_tree alone_vs_tree; do
  log "hot $f: $(grep -m1 'main cell S1 × dm' runs/logs/nnr3_$f.log | cut -c1-110); $(grep -m1 -A2 'difference, CI with seed noise' runs/logs/nnr3_$f.log | tail -1 | cut -c1-90)"
done
log "cold inputs"
CASMI_CPUS=6 OMP_NUM_THREADS=6 python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z \
  --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 \
  --reference runs/refcv_20261012T064806Z --drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z \
  --ax-share 0.5 --x3 --structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
  --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --f3 0.25 --seed 0 \
  --dump-ranker-inputs runs/probes/nnr/coldset3s_s0_inputs.parquet > runs/logs/nnr_cold_dump.log 2>&1 || { log "cold dump failed"; exit 1; }
log "network seed 0 (cold)"
python -u scripts/train_nn_ranker.py --inputs runs/probes/nnr/coldset3s_s0_inputs.parquet --tree $C0 --seed 0 > runs/logs/nnr_cold_train.log 2>&1 \
  || { log "cold network failed"; exit 1; }
NC=$(grep -m1 "Run directory" runs/logs/nnr_cold_train.log | awk '{print $NF}')
CN=$(blend $C0 $NC 0.5)
CC=$(blend $C0 $C1 0.5)
python scripts/scenario_table.py $CN $CC $SHARES > runs/logs/nnr_cold_blend_vs_treeblend.log 2>&1
python scripts/scenario_table.py $CN $C0 $SHARES > runs/logs/nnr_cold_blend_vs_tree.log 2>&1
for f in blend_vs_treeblend blend_vs_tree; do
  log "cold $f: $(grep -m1 'main cell S1 × dm' runs/logs/nnr_cold_$f.log | cut -c1-110)"
done
log "nnr seeds done"
