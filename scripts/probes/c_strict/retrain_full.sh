#!/bin/bash
# C-STRICT-R full run (decisions section 9): every low-branch group retrained on the strict dumps; resumable (fold models, net
# checkpoints); at most two tree jobs (27 threads each), a new one only while the container's RSS leaves room (<= 110 GB total).
#   nohup setsid bash retrain_full.sh > runs/logs/cstrictr_full.log 2>&1 &
set -u
REPO=/root/Enveda-CASMI-2026
WT=/root/wt-cstrict
PY=$REPO/.venv/bin/python
cd $REPO || exit 1
export PYTHONPATH=$WT/src CASMI_RUNS_DIR=$REPO/runs/probes/c_strict/runs
log() { echo "[$(TZ=America/Phoenix date +%m-%d\ %H:%M:%S)] $*"; }
F=runs/probes/c_strict/retrain/full
D=runs/probes/c_strict/retrain/dumps
mkdir -p $F/trees $F/nets
BASE=$(ls $D/base_f{0,1,2,3,4}.parquet | paste -sd,)
CD=$(ls $D/C_f{0,1,2,3,4}.parquet | paste -sd,)
HOTR=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
COLDR=runs/m3_20261025T083525Z,runs/m3_20261025T113450Z,runs/m3_20261025T135415Z
M1=runs/m1_20261011T042236Z
rss_gb() { awk '/^total_rss /{printf "%d", $2/1e9}' /sys/fs/cgroup/memory/memory.stat; }
log "start"
for T in M2 C; do
  extra=""; [ $T = C ] && extra="--c-dumps $CD"
  nohup $PY -u $WT/scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --final --hot-runs $HOTR --m1-run $M1 \
    --base-dumps $BASE $extra --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $F/nets \
    > runs/logs/cstrictr_full_net$T.log 2>&1 &
  echo $! > $F/net_$T.pid
done
JOBS=()
for s in 0 1 2; do JOBS+=("hot base $s" "hot C $s" "cold C $s"); done
pids=()
for job in "${JOBS[@]}"; do
  set -- $job; cfg=$1; arm=$2; s=$3
  name=$([ $cfg = hot ] && echo hot_${arm}_s$s || echo ${arm}_s$s)
  if [ -f $F/trees/$name/final.txt ] && [ -f $F/trees/$name/oof_f4.npy ]; then log "$name done before"; continue; fi
  while true; do
    alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=$((alive + 1)); done
    [ $alive -lt 2 ] && [ "$(rss_gb)" -le 72 ] && break
    sleep 60
  done
  runs=$HOTR; opt="--config hot --hot-runs $HOTR"; [ $cfg = cold ] && opt="--cold-runs $COLDR"
  cdump=""; [ $arm = C ] && cdump="--c-dumps $CD"
  log "tree $name (RSS $(rss_gb) GB)"
  nohup $PY -u $WT/scripts/train_c_rankers.py $opt --arm $arm --seed $s --folds 0,1,2,3,4 --final --threads 27 --m1-run $M1 \
    --base-dumps $BASE $cdump --out-root $F/trees > runs/logs/cstrictr_full_tree_$name.log 2>&1 &
  pids+=($!)
  sleep 300   # let it load before the next memory check
done
for p in "${pids[@]}"; do wait $p; done
for T in M2 C; do wait $(cat $F/net_$T.pid) 2>/dev/null; done
ok=1
for s in 0 1 2; do for name in hot_base_s$s hot_C_s$s C_s$s; do [ -f $F/trees/$name/final.txt ] && [ -f $F/trees/$name/oof_f4.npy ] || { log "missing $name"; ok=0; }; done
  for T in M2 C; do [ -f $F/nets/${T}_s$s/final.pt ] && [ -f $F/nets/${T}_s$s/oof_f4.npy ] || { log "missing net ${T}_s$s"; ok=0; }; done; done
[ $ok = 1 ] || { touch $F/FITS_FAILED; log "fits incomplete"; exit 1; }
touch $F/FITS_DONE
log "fits done; full readout"
OMP_NUM_THREADS=8 $PY -u $WT/scripts/probes/c_strict/retrain_read.py --mode full --new-root $F > runs/logs/cstrictr_full_read.log 2>&1 \
  && touch $F/READ_DONE || { touch $F/READ_FAILED; log "read failed"; exit 1; }
log "done"
