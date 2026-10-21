#!/bin/bash
# Neural ranker with query-relative inputs (docs/experiments.md 2026-10-21 21:05 UTC): three seeds on the hot set3tss inputs
# (train_nn_ranker.py --relative), then tree s + relative network s against tree s + tree s+1 and against tree s + global network s,
# the relative network alone against the trees, and the timsTOF breakdown (scripts/probes/nnr_tims.py) of the global and relative
# blends and the tree pairs.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
TREES=runs/m3_20261020T195007Z_3,runs/m3_20261020T195007Z,runs/m3_20261020T195007Z_2
TREES_NEXT=runs/m3_20261020T195007Z,runs/m3_20261020T195007Z_2,runs/m3_20261020T195007Z_3
GLOBAL=$(cat runs/logs/nnr_hot_runs.txt)
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
blend() { python scripts/probes/blend_rankers.py "$1" "$2" --weight "$3" | tail -1 | awk '{print $NF}'; }
REL=()
for s in 0 1 2; do
  log "relative network seed $s"
  python -u scripts/train_nn_ranker.py --inputs runs/probes/nnr/set3tss_s0_inputs.parquet --tree runs/m3_20261020T195007Z_3 --seed $s \
    --relative > runs/logs/nnrrel_train_s$s.log 2>&1 || { log "relative seed $s failed"; exit 1; }
  REL+=($(grep -m1 "Run directory" runs/logs/nnrrel_train_s$s.log | awk '{print $NF}'))
done
RELS=$(IFS=,; echo "${REL[*]}")
echo "$RELS" > runs/logs/nnr_rel_runs.txt
log "tables"
TR=$(blend $TREES $RELS 0.5)
TN=$(blend $TREES $GLOBAL 0.5)
TT=$(blend $TREES $TREES_NEXT 0.5)
RA=$(blend $TREES $RELS 0)
python scripts/scenario_table.py $TR $TT $SHARES > runs/logs/nnrrel_blend_vs_treeblend.log 2>&1
python scripts/scenario_table.py $TR $TN $SHARES > runs/logs/nnrrel_blend_vs_globalblend.log 2>&1
python scripts/scenario_table.py $RA $TREES $SHARES > runs/logs/nnrrel_alone_vs_tree.log 2>&1
python scripts/probes/nnr_tims.py --trees $TREES --runs "global=$TN" --runs "relative=$TR" --runs "tree+tree=$TT" > runs/logs/nnrrel_tims.log 2>&1
for f in blend_vs_treeblend blend_vs_globalblend alone_vs_tree; do
  log "$f: $(grep -m1 'main cell S1 × dm' runs/logs/nnrrel_$f.log | cut -c1-110)"
done
log "relative done"
