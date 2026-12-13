#!/bin/bash
# NMSTACK build, GPU chain 2 (registration 1, 2.4; gate E8). One GPU job at a time: each job takes /tmp/casmi_gpu.lock (shared with
# chain_gpu_n.sh), and waits while the cgroup's total_rss is above 60 GB (the probe's budget is 90 GB; the network trainer peaks near 21 GB).
#   g1_f<k>   g1 scores of the C_strict residual generated rows of fold k + the gate-E8 rescoring (g1/g1_score_rows.py)
#   nn_M2     NM_g1: train_nn_rankers_g1.py --table M2, seeds 0, 1, 2, folds 0-4 (no final)
#   nn_C      NC_g1: the same with --table C (the C dumps' M2-family columns)
set -u
REPO=/root/Enveda-CASMI-2026
NM=/root/wt-nmstack/scripts/probes/nmstack
L=$REPO/runs/probes/nmstack/logs
cd $REPO || exit 1
echo $$ > $L/chain_gpu_g1nn.pid
log() { echo "[$(TZ=America/Phoenix date +%m-%d\ %H:%M:%S)] $*" >> $L/chain_gpu_g1nn.log; }
wait_rss() {
  while true; do
    local rss=$(awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat)
    [ "$rss" -le $((60*1024*1024*1024)) ] && break
    log "waiting: total_rss $((rss / 1024 / 1024 / 1024)) GB"; sleep 60
  done
}
fail() { log "FAILED $1"; touch $L/CHAIN_G1NN_FAILED; exit 1; }
for k in 0 1 2 3 4; do
  name=g1_f$k
  if [ -f $L/$name.done ]; then log "$name already done"; continue; fi
  wait_rss
  log "$name waiting for the GPU lock"
  NUMBA_CACHE_DIR=/root/ext/massformer/numba_cache NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/casmi_gpu.lock /root/ext/massformer/.venv/bin/python -u $NM/g1/g1_score_rows.py \
    --fold $k --out $REPO/runs/probes/nmstack/g1_cstrict --workers 12 > $L/$name.log 2>&1
  rc=$?
  log "$name rc=$rc"
  [ $rc -eq 0 ] && touch $L/$name.done || fail $name
done
DUMPS=$(echo runs/repro_x17c/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CDUMPS=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
G1=$(echo runs/probes/nmstack/assets/g1_feats/g1_f{0,1,2,3,4}.parquet | tr ' ' ',')
HOT=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
for table in M2 C; do
  name=nn_$table
  if [ -f $L/$name.done ]; then log "$name already done"; continue; fi
  wait_rss
  log "$name waiting for the GPU lock"
  cd_args=""
  [ "$table" = "C" ] && cd_args="--c-dumps $CDUMPS"
  PYTHONPATH=/root/wt-nmstack/src:/root/wt-nmstack/scripts OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
    flock /tmp/casmi_gpu.lock $REPO/.venv/bin/python -u $NM/train_nn_rankers_g1.py --table $table --seeds 0,1,2 --folds 0,1,2,3,4 \
    --hot-runs $HOT --m1-run runs/m1_20261011T042236Z --base-dumps $DUMPS $cd_args --g1-features $G1 \
    --out-root $REPO/runs/probes/nmstack/nets_g1 >> $L/$name.log 2>&1
  rc=$?
  log "$name rc=$rc"
  [ $rc -eq 0 ] && touch $L/$name.done || fail $name
done
log CHAIN_G1NN_DONE
touch $L/CHAIN_G1NN_DONE
