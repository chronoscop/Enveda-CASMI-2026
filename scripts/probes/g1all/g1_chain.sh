#!/bin/bash
# R52 supplement 3 (G1-ALL) local deployment gates on the GPU (branch g1all b287ae7, the v62 code dataset folder, the v60 overlay),
# modelled on scripts/probes/gateoff/go_chain.sh: one chain that waits for /tmp/casmi_gpu.lock (/tmp/casmi_gpu_priority respected) and
# holds it on fd 9 until every GPU step is done. Steps, each skipped when its exit_code exists (resumable):
#   G3  full run of the external e180 batch (data/external_val/v2_e180: 486 molecules, s* mixed: 82 gate-in) with the v62 bundle (-go-g1)
#       through local_full_g1.py --mode g3 --twin (the v61 counterfactual S arm + XENC in the same process; shadow of every
#       SourceShift.apply against 61f5842's module), CPUs 0-15, CASMI_CPUS 8
#   G2  full run of the same batch with the v61 bundle (-go, key absent) and the new code through local_full_g1.py --mode g2 (shadow:
#       every call bit for bit = 61f5842's), CPUs 16-31, CASMI_CPUS 8, started 120 s after G3
#   G4  local notebook smoke of build_v62 (the -go-g1 bundle, the v62 code dataset folder), then G4c: build_v61's smoke rerun in the same
#       session (control: run-to-run drift); scripts/probes/gateoff/local_nb_smoke_go.sh unchanged (MIN_FREE_GB 8)
# Memory: admission +35 GB <= 90 (rss + shmem) before each full run; a watcher logs memory / GPU every 30 s and, above 118 GB, stops the
# G2 run's process group (started here with setsid) and reruns it after G3. Work folders deleted after each run (logged).
#     setsid nohup bash scripts/probes/g1all/g1_chain.sh > runs/probes/g1all/deploy/logs/g1_chain.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
D=runs/probes/g1all/deploy; L=$D/logs
OV=runs/probes/v60/overlay; GO=outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go; G1=outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1
DATA=/root/Enveda-CASMI-2026/data/external_val/v2_e180
HEAD=b287ae7
SPEC_WANT=2286baa0ec21f857f6a5bcd4e7a9382576f928a9e906b0b25e70614216d8f778
NB62_WANT=4f86e1ce145c73b5fccb613b5208f24eab7291d83f468632618b462a7b5e0b4e
NB61_WANT=000fd56e838da80d433ef8509cec376608755ed289d0c537795a094e9cc6e29d
GO_JSON=e66d5e3b23cd45efc5e050ee8698e5298b346148e79847127a74ebbbdf454188
G1_JSON=81ec758b643bb1142abf206af266a7ebf28dabe9220b3a6cd6c996c53939d7a3
PKG_WANT=5a5816f75dddebfa59f283d4284d3c511480952d9abe7aa19fde333c08ba968e
PKG61=935f7e2fc980d9c52a44dbb150985025af8a30a60b5fa39bfcd3af275f0f38ff
mkdir -p $L
export NUMPY_MADVISE_HUGEPAGE=0
log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" | tee -a $L/chain.log; }
mem() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem) + 35 )) -gt 90 ]; do sleep 30; done; log "admitted $1 at $(mem) GB (rss + shmem)"; }
echo "$(TZ=America/Phoenix date '+%F %T') AZ g1_chain pid $$ started" >> $L/pids.txt
[ "$(sha256sum $OV/xenc_spec.json | cut -d' ' -f1)" = $SPEC_WANT ] || { log "ABORT: overlay spec"; exit 2; }
[ "$(sha256sum $D/build_v62/kaggle_submission.ipynb | cut -d' ' -f1)" = $NB62_WANT ] || { log "ABORT: v62 notebook"; exit 2; }
[ "$(sha256sum runs/probes/gateoff/deploy/build_v61/kaggle_submission.ipynb | cut -d' ' -f1)" = $NB61_WANT ] || { log "ABORT: v61 notebook"; exit 2; }
[ "$(sha256sum $GO/casmi_bundle.json | cut -d' ' -f1)" = $GO_JSON ] || { log "ABORT: -go bundle json"; exit 2; }
[ "$(sha256sum $G1/casmi_bundle.json | cut -d' ' -f1)" = $G1_JSON ] || { log "ABORT: -go-g1 bundle json"; exit 2; }
grep -q '"passes": true' $D/g1_bundle.json || { log "ABORT: G1 has not passed"; exit 2; }
grep -q "\"package_sha256\": \"$PKG_WANT\"" $D/code_ds/MANIFEST.json || { log "ABORT: v62 code dataset"; exit 2; }
grep -q "\"package_sha256\": \"$PKG61\"" runs/probes/v60/code_ds/MANIFEST.json || { log "ABORT: v61 code dataset"; exit 2; }
head=$(git -C /root/wt-g1all rev-parse --short HEAD); dirty=$(git -C /root/wt-g1all status --porcelain -- src)
[ "$head" = $HEAD ] && [ -z "$dirty" ] || { log "ABORT: g1all worktree HEAD $head, dirty '$dirty'"; exit 2; }
head=$(git -C /root/wt-xenc-deploy rev-parse --short HEAD); dirty=$(git -C /root/wt-xenc-deploy status --porcelain -- src)
[ "$head" = 61f5842 ] && [ -z "$dirty" ] || { log "ABORT: xenc-deploy worktree HEAD $head, dirty '$dirty'"; exit 2; }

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

frun() {   # <name> <bundle> <out> <cpus> <mode args...>: one full v3 run through local_full_g1.py, in the background (own process group)
  local name=$1 bundle=$2 out=$3 cpus=$4; shift 4
  local work=$PWD/$D/work_$name
  [ -e $work ] && { log "ABORT $name: $work exists"; echo 2 > $out/exit_code; return 2; }
  mkdir -p $out
  log "$name: start (bundle $bundle, CPUs $cpus, $*)"
  date +%s > $out/start_epoch
  env CASMI_ARTIFACTS_DIR=$PWD/artifacts CASMI_DATA_DIR=$PWD/data/raw CASMI_RUNS_DIR=$PWD/runs CASMI_CPUS=8 NUMBA_NUM_THREADS=8 \
      PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 setsid taskset -c $cpus \
    .venv/bin/python -u -I -B $PWD/scripts/probes/g1all/local_full_g1.py --bundle $bundle --expect-head $HEAD "$@" -- \
      --overlay $OV --out $out --work $work --smoke 0 --data $DATA > $out/run.log 2>&1 &
  local pid=$!
  echo $pid > $out/pid
  echo "$(TZ=America/Phoenix date '+%F %T') AZ g1_chain $name pid / pgid $pid" >> $L/pids.txt
  wait $pid
  local rc=$?
  date +%s > $out/end_epoch
  local sz; sz=$(du -sh $work 2>/dev/null | cut -f1)
  case "$name" in
    g3) rm -rf /root/Enveda-CASMI-2026/runs/probes/g1all/deploy/work_g3 ;;
    g2) rm -rf /root/Enveda-CASMI-2026/runs/probes/g1all/deploy/work_g2 ;;
  esac
  echo "$(TZ=America/Phoenix date '+%F %T') AZ | g1_chain $name | deleted /root/Enveda-CASMI-2026/$D/work_$name (${sz:-absent}; the run's library work folder; regenerable)" >> $L/deletions.log
  echo $rc > $out/exit_code
  log "$name: exit $rc ($(grep -m1 -E '"seconds"' $out/run.log | cut -c1-160))"
  return $rc
}
watch_mem() {   # logs memory / GPU while a run is alive; above 118 GB stops the G2 run's process group (pgid = its pid)
  local peak=0
  while [ -n "$(jobs -rp)" ]; do
    local m; m=$(mem); [ $m -gt $peak ] && peak=$m
    echo "$(TZ=America/Phoenix date '+%F %T') rss+shmem ${m} GB peak ${peak} GB gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' ') disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB" >> $L/mem.log
    if [ $m -gt 118 ] && [ -f $D/g2_e180/pid ] && [ ! -f $D/g2_e180/exit_code ]; then
      local p; p=$(cat $D/g2_e180/pid)
      log "memory ${m} GB > 118: stopping the G2 run (process group $p, started by this chain)"
      kill -TERM -- -$p; touch $D/g2_e180/stopped_for_memory
    fi
    sleep 30
  done
  log "memory watcher: peak ${peak} GB (rss + shmem)"
}
if [ ! -f $D/g3_e180/exit_code ] || [ ! -f $D/g2_e180/exit_code ]; then
  mkdir -p $D/g3_e180 $D/g2_e180
  [ ! -f $D/g3_e180/exit_code ] && { admit G3; frun g3 $G1 $D/g3_e180 0-15 --mode g3 --twin & }
  sleep 120
  [ ! -f $D/g2_e180/exit_code ] && { admit G2; frun g2 $GO $D/g2_e180 16-31 --mode g2 & }
  watch_mem
  wait
  if [ -f $D/g2_e180/stopped_for_memory ]; then
    mv $D/g2_e180 $D/g2_e180_stopped; mkdir -p $D/g2_e180
    admit G2_rerun; frun g2 $GO $D/g2_e180 16-31 --mode g2
  fi
fi

# ---- G4: the v62 notebook, local notebook smoke; G4c: the v61 notebook, same session (control)
if [ ! -f $D/g4_nb_smoke/exit_code ]; then
  admit G4
  log "G4: start (notebook $(sha256sum $D/build_v62/kaggle_submission.ipynb | cut -c1-16), bundle $G1)"
  MIN_FREE_GB=8 bash scripts/probes/gateoff/local_nb_smoke_go.sh $D/build_v62/kaggle_submission.ipynb $G1 casmi-v3-s3t17c-nn-g6p-c22-go-g1 \
    $D/g4_nb_smoke $OV casmi-xenc-m-g6p-k $D/code_ds casmi-src-xenc-m-c22k-g1 > $L/g4_nb_smoke.out 2>&1
  log "G4: exit $? (exit_code $(cat $D/g4_nb_smoke/exit_code 2>/dev/null)); disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB free"
fi
if [ ! -f $D/g4c_v61_nb_smoke_rerun/exit_code ]; then
  admit G4c
  log "G4c: start (v61 notebook $(sha256sum runs/probes/gateoff/deploy/build_v61/kaggle_submission.ipynb | cut -c1-16), bundle $GO)"
  MIN_FREE_GB=8 bash scripts/probes/gateoff/local_nb_smoke_go.sh runs/probes/gateoff/deploy/build_v61/kaggle_submission.ipynb $GO \
    casmi-v3-s3t17c-nn-g6p-c22-go $D/g4c_v61_nb_smoke_rerun $OV casmi-xenc-m-g6p-k runs/probes/v60/code_ds casmi-src-xenc-m-c22k \
    > $L/g4c_nb_smoke.out 2>&1
  log "G4c: exit $? (exit_code $(cat $D/g4c_v61_nb_smoke_rerun/exit_code 2>/dev/null)); disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB free"
fi
flock -u 9
log "GPU lock released; G1_CHAIN_DONE"
echo "$(TZ=America/Phoenix date '+%F %T') AZ g1_chain pid $$ done" >> $L/pids.txt
