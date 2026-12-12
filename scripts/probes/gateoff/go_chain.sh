#!/bin/bash
# R50 GATE-OFF local deployment gates on the GPU (xenc-deploy 61f5842, the v60 code dataset and overlay), modelled on v60_chain.sh:
# one chain that waits for /tmp/casmi_gpu.lock (/tmp/casmi_gpu_priority respected) and holds it on fd 9 until every GPU step is done.
# Steps, each skipped when its exit_code exists (resumable):
#   G3  local notebook smoke of the v61 notebook (build_v61 = build_v60 byte for byte) with the -go bundle, the v60 overlay and code
#       dataset: v58's local_nb_smoke_x.sh copied as local_nb_smoke_go.sh with only its free-disk guard as a parameter (MIN_FREE_GB=8
#       here: the disk has ~12 GB; the run needs ~3.1 GB of /tmp/casmi_work)
#   G2  two full runs of the placeholder test (smoke 0, 400 molecules, not strict, the bundle's gate) through local_full_go.py, the v60
#       bundle (gate .8) on CPUs 0-7 and the v61 bundle (gate inf) on CPUs 8-15, concurrently, each CASMI_CPUS 4 / NUMBA 4 as v60's local
#       runs, each with its own work folder (deleted afterwards, logged). Memory admission +30 GB <= 90 (rss + shmem) before each start;
#       a watcher logs memory / GPU every 30 s and, above 115 GB, stops the v61 run's process group (started here with setsid) and reruns it
#       after the v60 run.
#     setsid nohup bash scripts/probes/gateoff/go_chain.sh > runs/probes/gateoff/deploy/logs/go_chain.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
D=runs/probes/gateoff/deploy; L=$D/logs
OV=runs/probes/v60/overlay; C22=outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22; GO=outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go
SPEC_WANT=2286baa0ec21f857f6a5bcd4e7a9382576f928a9e906b0b25e70614216d8f778
NB_WANT=000fd56e838da80d433ef8509cec376608755ed289d0c537795a094e9cc6e29d
GO_JSON=e66d5e3b23cd45efc5e050ee8698e5298b346148e79847127a74ebbbdf454188
C22_JSON=1658f796da128d7d80f5973ee5c323fcc6d64ee3ea1d510d6d1d220e06a8ed31
PKG_WANT=935f7e2fc980d9c52a44dbb150985025af8a30a60b5fa39bfcd3af275f0f38ff
mkdir -p $L
export NUMPY_MADVISE_HUGEPAGE=0
log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" | tee -a $L/chain.log; }
mem() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem) + 30 )) -gt 90 ]; do sleep 30; done; log "admitted $1 at $(mem) GB (rss + shmem)"; }
echo "$(TZ=America/Phoenix date '+%F %T') AZ go_chain pid $$ started" >> $L/pids.txt
[ "$(sha256sum $OV/xenc_spec.json | cut -d' ' -f1)" = $SPEC_WANT ] || { log "ABORT: overlay spec"; exit 2; }
[ "$(sha256sum $D/build_v61/kaggle_submission.ipynb | cut -d' ' -f1)" = $NB_WANT ] || { log "ABORT: notebook"; exit 2; }
[ "$(sha256sum $GO/casmi_bundle.json | cut -d' ' -f1)" = $GO_JSON ] || { log "ABORT: -go bundle json"; exit 2; }
[ "$(sha256sum $C22/casmi_bundle.json | cut -d' ' -f1)" = $C22_JSON ] || { log "ABORT: -c22 bundle json"; exit 2; }
grep -q '"passes": true' $D/g1_bundle.json || { log "ABORT: G1 has not passed"; exit 2; }
grep -q "\"package_sha256\": \"$PKG_WANT\"" runs/probes/v60/code_ds/MANIFEST.json || { log "ABORT: code dataset"; exit 2; }
head=$(git -C /root/wt-xenc-deploy rev-parse --short HEAD); dirty=$(git -C /root/wt-xenc-deploy status --porcelain -- src)
[ "$head" = 61f5842 ] && [ -z "$dirty" ] || { log "ABORT: worktree HEAD $head, dirty '$dirty'"; exit 2; }

# ---- the GPU lock (held to the end of the GPU steps)
exec 9>>/tmp/casmi_gpu.lock
log "waiting for /tmp/casmi_gpu.lock"
while true; do
  while [ -e /tmp/casmi_gpu_priority ]; do sleep 15; done
  flock 9
  if [ -e /tmp/casmi_gpu_priority ]; then flock -u 9; sleep 5; continue; fi
  break
done
log "GPU lock acquired (fd 9); disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB free; memory $(mem) GB"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a $L/chain.log

# ---- G3: the v61 notebook, local notebook smoke (gate closed by smoke_gate_closed, as v60's G4k)
if [ ! -f $D/g3_nb_smoke/exit_code ]; then
  admit G3
  log "G3: start (notebook $(sha256sum $D/build_v61/kaggle_submission.ipynb | cut -c1-16), bundle $GO)"
  MIN_FREE_GB=8 bash scripts/probes/gateoff/local_nb_smoke_go.sh $D/build_v61/kaggle_submission.ipynb $GO casmi-v3-s3t17c-nn-g6p-c22-go \
    $D/g3_nb_smoke $OV casmi-xenc-m-g6p-k runs/probes/v60/code_ds casmi-src-xenc-m-c22k > $L/g3_nb_smoke.out 2>&1
  log "G3: exit $? (exit_code $(cat $D/g3_nb_smoke/exit_code 2>/dev/null)); disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB free"
fi

# ---- G2: two full runs
frun() {   # <name> <bundle> <out> <cpus>: one full v3 run through local_full_go.py, in the background (its own session / process group)
  local name=$1 bundle=$2 out=$3 cpus=$4
  local work=$PWD/$D/work_$name
  [ -e $work ] && { log "ABORT $name: $work exists"; echo 2 > $out/exit_code; return 2; }
  mkdir -p $out
  log "$name: start (bundle $bundle, CPUs $cpus)"
  date +%s > $out/start_epoch
  env CASMI_ARTIFACTS_DIR=$PWD/artifacts CASMI_DATA_DIR=$PWD/data/raw CASMI_RUNS_DIR=$PWD/runs CASMI_CPUS=4 NUMBA_NUM_THREADS=4 \
      PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 setsid taskset -c $cpus \
    .venv/bin/python -u -I -B $PWD/scripts/probes/gateoff/local_full_go.py --bundle $bundle --expect-head 61f5842 -- \
      --overlay $OV --out $out --work $work --smoke 0 > $out/run.log 2>&1 &
  local pid=$!
  echo $pid > $out/pid
  echo "$(TZ=America/Phoenix date '+%F %T') AZ go_chain $name pid / pgid $pid" >> $L/pids.txt
  wait $pid
  local rc=$?
  date +%s > $out/end_epoch
  local sz; sz=$(du -sh $work 2>/dev/null | cut -f1)
  case "$name" in
    v60) rm -rf /root/Enveda-CASMI-2026/runs/probes/gateoff/deploy/work_v60 ;;
    v61) rm -rf /root/Enveda-CASMI-2026/runs/probes/gateoff/deploy/work_v61 ;;
  esac
  echo "$(TZ=America/Phoenix date '+%F %T') AZ | go_chain $name | deleted /root/Enveda-CASMI-2026/$D/work_$name (${sz:-absent}; the run's library work folder; regenerable)" >> $L/deletions.log
  echo $rc > $out/exit_code
  log "$name: exit $rc ($(grep -m1 -E '"seconds"' $out/run.log | cut -c1-160))"
  return $rc
}
watch_mem() {   # logs memory / GPU while either run is alive; above 115 GB stops the v61 run's process group (pgid = its pid)
  local peak=0
  while [ -n "$(jobs -rp)" ] || [ "$1" = once ]; do
    local m; m=$(mem); [ $m -gt $peak ] && peak=$m
    echo "$(TZ=America/Phoenix date '+%F %T') rss+shmem ${m} GB peak ${peak} GB gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' ') disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB" >> $L/mem.log
    if [ $m -gt 115 ] && [ -f $D/g2_v61_full/pid ] && [ ! -f $D/g2_v61_full/exit_code ]; then
      local p; p=$(cat $D/g2_v61_full/pid)
      log "memory ${m} GB > 115: stopping the v61 run (process group $p, started by this chain)"
      kill -TERM -- -$p; touch $D/g2_v61_full/stopped_for_memory
    fi
    [ "$1" = once ] && break
    sleep 30
  done
  log "memory watcher: peak ${peak} GB (rss + shmem)"
}
if [ ! -f $D/g2_v60_full/exit_code ] || [ ! -f $D/g2_v61_full/exit_code ]; then
  mkdir -p $D/g2_v60_full $D/g2_v61_full
  [ ! -f $D/g2_v60_full/exit_code ] && { admit G2_v60; frun v60 $C22 $D/g2_v60_full 0-7 & }
  sleep 120
  [ ! -f $D/g2_v61_full/exit_code ] && { admit G2_v61; frun v61 $GO $D/g2_v61_full 8-15 & }
  watch_mem
  wait
  if [ -f $D/g2_v61_full/stopped_for_memory ]; then   # sequential rerun after the v60 run
    mv $D/g2_v61_full $D/g2_v61_full_stopped; mkdir -p $D/g2_v61_full
    admit G2_v61_rerun; frun v61 $GO $D/g2_v61_full 8-15
  fi
fi
flock -u 9
log "GPU lock released; GO_CHAIN_DONE"
echo "$(TZ=America/Phoenix date '+%F %T') AZ go_chain pid $$ done" >> $L/pids.txt
