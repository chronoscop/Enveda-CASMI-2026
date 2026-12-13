#!/bin/bash
# NMSTACK build, GPU chain 1 (registration runs/probes/nmstack/registration.md 2.1, 2.4; gate E5). One GPU job at a time: every
# forward_cv.py run takes /tmp/casmi_gpu.lock and writes runs/probes/nmstack/runs/fwdcv_<UTC>. UPBAG's code (/root/wt-upbag, branch
# upbag 6d61315: forward_cv.py --query-list) through fwd_capped.py (GPU memory fraction .8). Same arguments as UPBAG's chain_gpu.sh.
#   n_*   REPRO-UP fold models on lists/nscore.parquet (21,216 base queries: pool, PubChem and GEN3 generated rows)
#   e5_*  published fold models on lists/e5.parquet (200 S2 base queries; gate E5 against the production scores)
#   r_*   REPRO-UP fold models on the residual rows of the masked C_strict low-branch run (lists/cs.parquet), --base = the n_* run
set -u
REPO=/root/Enveda-CASMI-2026
WT=/root/wt-upbag
NM=/root/wt-nmstack/scripts/probes/nmstack
cd $REPO || exit 1
export PYTHONPATH=$WT/src CASMI_RUNS_DIR=$REPO/runs/probes/nmstack/runs CASMI_ARTIFACTS_DIR=$REPO/artifacts CASMI_DATA_DIR=$REPO/data/raw
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=${NM_WORKERS:-30}
L=$REPO/runs/probes/nmstack/logs
mkdir -p $L $CASMI_RUNS_DIR
echo $$ > $L/chain_gpu_n.pid
PCK=runs/pcx_20261014T172314Z
GEN3=$REPO/runs/gen_20261020T084817Z
RES=$REPO/runs/probes/c_strict/work/batch/res_low
LS=$REPO/runs/probes/nmstack/lists
RU=/root/repro_up/clone/runs
RU_MLP="0=$RU/fwd_20261127T060707Z,1=$RU/fwd_20261127T080722Z,2=$RU/fwd_20261127T095126Z,3=$RU/fwd_20261127T135425Z,4=$RU/fwd_20261127T153858Z"
RU_GNN="0=$RU/fwd_20261127T053015Z,1=$RU/fwd_20261127T073030Z,2=$RU/fwd_20261127T091434Z,3=$RU/fwd_20261127T122056Z,4=$RU/fwd_20261127T150206Z"
RU_FF="0=$RU/ffwd_20261127T045204Z,1=$RU/ffwd_20261127T065218Z,2=$RU/ffwd_20261127T083601Z,3=$RU/ffwd_20261127T110117Z,4=$RU/ffwd_20261127T142333Z"
PUB_MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
PUB_GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
PUB_FF="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
log() { echo "[$(TZ=America/Phoenix date +%m-%d\ %H:%M:%S)] $*" >> $L/chain_gpu_n.log; }
( while true; do echo "$(date -u +%FT%TZ) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) rss=$(awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat)"; sleep 60; done ) >> $L/gpumem_n.txt 2>&1 &
SAMPLER=$!
echo $SAMPLER > $L/gpumem_n_sampler.pid
run() {
  local name=$1; shift
  if [ -f $L/$name.done ]; then log "$name already done"; return 0; fi
  local rss=$(awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat)
  log "$name waiting for the GPU lock (total_rss $((rss / 1024 / 1024 / 1024)) GB)"
  flock /tmp/casmi_gpu.lock .venv/bin/python -u $NM/fwd_capped.py "$@" > $L/$name.log 2>&1
  local rc=$?
  grep "^Run directory:" $L/$name.log | awk '{print $3}' > $L/$name.dir
  log "$name rc=$rc $(cat $L/$name.dir)"
  [ $rc -eq 0 ] && touch $L/$name.done
  return $rc
}
fail() { log "FAILED $1"; touch $L/CHAIN_N_FAILED; kill $SAMPLER; exit 1; }
run n_mlp --models "$RU_MLP" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/nscore.parquet --workers $W || fail n_mlp
run n_gnn --models "$RU_GNN" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/nscore.parquet --workers $W || fail n_gnn
run n_ffwd --models "$RU_FF" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/nscore.parquet --workers $W || fail n_ffwd
run e5_mlp --models "$PUB_MLP" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/e5.parquet --workers $W || fail e5_mlp
run e5_gnn --models "$PUB_GNN" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/e5.parquet --workers $W || fail e5_gnn
run e5_ffwd --models "$PUB_FF" --pubchem-run $PCK --generated-run $GEN3 --query-list $LS/e5.parquet --workers $W || fail e5_ffwd
run r_mlp --models "$RU_MLP" --pubchem-run $PCK --generated-run $RES --generated-queries --base "$(cat $L/n_mlp.dir)" \
  --query-list $LS/cs.parquet --workers $W || fail r_mlp
run r_gnn --models "$RU_GNN" --pubchem-run $PCK --generated-run $RES --generated-queries --base "$(cat $L/n_gnn.dir)" \
  --query-list $LS/cs.parquet --workers $W || fail r_gnn
run r_ffwd --models "$RU_FF" --pubchem-run $PCK --generated-run $RES --generated-queries --base "$(cat $L/n_ffwd.dir)" \
  --query-list $LS/cs.parquet --workers $W || fail r_ffwd
log CHAIN_N_DONE
touch $L/CHAIN_N_DONE
kill $SAMPLER
