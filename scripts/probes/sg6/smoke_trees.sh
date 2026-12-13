#!/bin/bash
# S_g6 tree smoke (appendix D): one tree model of S_g6's H6 group (hot_base seed 0, fold 0) trained very briefly (--rounds 5; 16 threads
# instead of the driver's 27, so it is not an S_g6 model) by the driver's train_c_rankers.py command on the five equivalence tables
# (= S_g5's inputs bit for bit), then the fold-0 build smoke (trees only) with S_g6's groups read from S_g6's model folder (the other five
# tree models: links to S_g5's RAM fold models, read only), and gate G-c6 run on them (expected to fail on the smoke model's rounds /
# threads and on the links' dumps: the code path is what is exercised). Rows, keys and gates only; no construction, no rank, no metric.
# Needs ~37 GB RSS + 9.5 GB RAM tables: run when (total_rss + total_shmem) + 47 GB <= 115 and no S_g5 build is on.
cd /root/Enveda-CASMI-2026 || exit 1
R=/root/Enveda-CASMI-2026; H=/root/wt-sg6/scripts/probes/sg6; PY=.venv/bin/python; TP="$PY $H/treepeak.py"
E=runs/probes/sg6/equiv; L=$E/logs; A="--tag equiv --mlp PROD --gnn L24"
SHM=/dev/shm/casmi_sg6/equiv; RK=$SHM/models/rankers
HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z,runs/probes/ffadd/s2/hot85/m3_20261025T092355Z,runs/probes/ffadd/s2/hot85/m3_20261025T130019Z
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
step() { echo "[$(date -u +%FT%TZ)] $*" >> runs/probes/sg6/smoke_trees.out; }
step "tree smoke start PID $$"
for k in 0 1 2 3 4; do $PY -I $H/s6_inputs.py $A --fold $k --keep-table >> $L/smoke_trees_inputs.log 2>&1 || { step "inputs fold $k FAILED"; exit 1; }; done
step "five equivalence tables present (rebuilt from their records where missing)"
mkdir -p $RK
rm -rf $RK/hot_base_s0
$TP --out $L/peak_tree_smoke.json -- env PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm base --seed 0 --folds 0 --threads 16 \
  --rounds 5 --hot-runs $HOT --m1-run runs/m1_20261011T042236Z --base-dumps $BASE --out-root $RK > $L/tree_smoke.log 2>&1
rc=$?; step "train_c_rankers --rounds 5 fold 0 rc=$rc"; [ $rc -eq 0 ] || exit 1
for d in hot_base_s1 hot_base_s2 hot_C_s0 hot_C_s1 hot_C_s2; do rm -f $RK/$d; ln -s /dev/shm/casmi_ffadd/models/rankers/$d $RK/$d; done
S6_BUILD_THREADS=8 $TP --out $L/peak_build_smoke_s6trees.json -- $PY -I $H/build_s6.py $A --stage build --fold 0 --smoke --trees-only \
  > $L/build_smoke_s6trees.log 2>&1; step "build smoke with S_g6's model folder (trees only, fold 0) rc=$?"
$PY -I - "$H" << 'PYEOF' > $L/gate_c6_smoke.json 2> $L/gate_c6_smoke.err
import json, sys
sys.path.insert(0, sys.argv[1])
import g6c as Q
import build_s6 as BS6
ctx = Q.Ctx("equiv", "PROD", "L24")
BS6.setup(ctx)
rec = BS6.gate_c6(0)
print(json.dumps({k: {x: v[x] for x in ("differing_keys_vs_s5", "differing_keys_vs_sg", "features_ok", "hot_runs_ok", "dumps_ok", "weights_identical", "folds_trained", "pass")}
                  for k, v in rec["models"].items() if k.startswith("H")} | {"pass": rec["pass"], "s5_reference_root": rec["s5_reference_root"]}, indent=1))
PYEOF
step "gate_c6 on the smoke folder rc=$? (expected fail: smoke model rounds / threads, links' dumps)"
for d in hot_base_s1 hot_base_s2 hot_C_s0 hot_C_s1 hot_C_s2; do rm -f $RK/$d; done
sz=$(du -sh $RK/hot_base_s0 | cut -f1); rm -rf $RK/hot_base_s0
printf '%s S_g6 (smoke_trees.sh) deleted %s (%s RAM: the 5-round smoke tree model, not an S_g6 model; record in %s/tree_smoke.log)\n' "$(date -u +%FT%TZ)" $RK/hot_base_s0 "$sz" $L >> deletions.log
for k in 1 2 3 4; do
  t=$SHM/inputs/base_f$k/inputs.parquet
  [ -f $t ] && rm -f $t && printf '%s S_g6 (smoke_trees.sh) deleted %s (1.9 GB RAM: equivalence table of fold %s, sha256 in %s/gates/inputs6_f%s.json; regenerable)\n' "$(date -u +%FT%TZ)" $t $k $E $k >> deletions.log
done
step "TREE_SMOKE_END"
