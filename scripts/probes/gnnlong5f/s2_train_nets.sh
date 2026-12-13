#!/bin/bash
# GNN-long five-fold arm, stage 2 (registration runs/probes/gnnlong/registration_5fold.md sha256 622f7cae..., section 1; appendix C):
# the network groups of S. NMS / NCS = scripts/train_nn_rankers.py (main tree, unchanged) with NNR-LONG's command
# (scripts/probes/nnrlong/train_5fold.sh, step A: tables M2 and C, seeds 0, 1, 2, folds 0-4, 24 epochs, the same --hot-runs, --m1-run,
# --c-dumps, --check-weights, 8 threads) with only --base-dumps (the swapped dumps of s2_swap_inputs.py, gate G-b) and --out-root changed.
# After each table: scripts/probes/nnrlong/strip_test_key.py on its history.json files (the fold-k test metric is removed unread;
# only nested dev is looked at before the reading).
# Refuses to start unless appendix C exists with its sha256 file matching and the five G-b records pass.
# Each process starts only with cgroup total_rss < 70 GiB, >= 10 GiB free disk and /tmp/casmi_gpu.lock free (non-blocking try every
# 30 s); the lock is held for the whole process.
#     setsid nohup bash scripts/probes/gnnlong5f/s2_train_nets.sh > runs/probes/gnnlong/5fold/s2/logs/nets_driver.out 2>&1 < /dev/null &
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}   # was /root/Enveda-CASMI-2026 (2026-12-04)
cd $REPO || exit 1
S2=runs/probes/gnnlong/5fold/s2
L=$S2/logs
mkdir -p $L $S2/nets
PY=${CASMI_PY:-$REPO/.venv/bin/python}
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
GIB=$((1024*1024*1024))
STRIP=$REPO/scripts/probes/nnrlong/strip_test_key.py
HOT=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $S2/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
APPX=runs/probes/gnnlong/registration_5fold_appendix_C.md
echo $$ > $L/nets_driver.pid
log() { echo "[$(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/nets_driver.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }

[ -f $APPX ] && [ "$(sha256sum $APPX | cut -d' ' -f1)" = "$(head -1 ${APPX%.md}.sha256 | cut -d' ' -f1)" ] || { log "appendix C missing or its sha256 differs: not started"; exit 1; }
for k in 0 1 2 3 4; do
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$S2/gates/b_f$k.json'))['pass'] else 1)" 2>/dev/null || { log "G-b fold $k not passed: not started"; exit 1; }
done
log "driver start PID $$; HEAD $(git rev-parse --short HEAD); train_nn_rankers.py $(sha256sum scripts/train_nn_rankers.py | cut -c1-16); nn.py $(sha256sum src/casmi/ranker/nn.py | cut -c1-16); appendix C $(sha256sum $APPX | cut -c1-16)"

run_admitted() {
  local name=$1; shift
  local n=0
  while true; do
    local r=$(rss) f=$(free_disk)
    if [ "$r" -lt $((70*GIB)) ] && [ "$f" -ge $((10*GIB)) ]; then
      flock -n -E 75 $LOCK "$@"
      local rc=$?
      if [ $rc -ne 75 ]; then
        log "$name: ran under the GPU lock (admitted at total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB), rc=$rc"
        return $rc
      fi
    fi
    [ $((n % 20)) -eq 0 ] && log "$name: waiting (total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB, or the GPU lock is busy)"
    n=$((n + 1)); sleep 30
  done
}

for T in M2 C; do
  [ -f $S2/nets/$T.done ] && { log "nets $T already done"; continue; }
  tries=0
  while true; do
    log "nets $T: command: train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $S2/nets"
    run_admitted nets_$T env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$REPO/src \
      $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 \
      --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $S2/nets \
      >> $L/nets_$T.log 2>&1
    rc=$?
    log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
    $PY $STRIP $S2/nets/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/nets_driver.log
    log "nets $T: test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
    [ $rc -eq 0 ] && { touch $S2/nets/$T.done; break; }
    tries=$((tries + 1))
    [ $tries -ge 3 ] && { log "NETS_FAILED $T"; touch $L/NETS_FAILED; exit 1; }
  done
done
log "NETS_DONE"
touch $L/NETS_DONE
