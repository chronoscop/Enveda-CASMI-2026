#!/bin/bash
# R50 GATE-OFF, G3 control (same-configuration noise floor): v60's local notebook smoke G4k rerun as it was (build_v60 notebook, the -c22
# bundle, the v60 overlay and code dataset) through the same local_nb_smoke_go.sh. G3 (v61) and this rerun against G4k tell whether the
# G3-vs-G4k differences are the bundle's or the rerun's. Waits for /tmp/casmi_gpu.lock (go_chain.sh holds it until its G2 runs end).
#     setsid nohup bash scripts/probes/gateoff/go_chain2.sh > runs/probes/gateoff/deploy/logs/go_chain2.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
D=runs/probes/gateoff/deploy; L=$D/logs
OV=runs/probes/v60/overlay; C22=outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22
NB_WANT=000fd56e838da80d433ef8509cec376608755ed289d0c537795a094e9cc6e29d
export NUMPY_MADVISE_HUGEPAGE=0
log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" | tee -a $L/chain2.log; }
mem() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
echo "$(TZ=America/Phoenix date '+%F %T') AZ go_chain2 pid $$ started" >> $L/pids.txt
[ "$(sha256sum runs/probes/v60/build_v60/kaggle_submission.ipynb | cut -d' ' -f1)" = $NB_WANT ] || { log "ABORT: notebook"; exit 2; }
exec 9>>/tmp/casmi_gpu.lock
log "waiting for /tmp/casmi_gpu.lock"
while true; do
  while [ -e /tmp/casmi_gpu_priority ]; do sleep 15; done
  flock 9
  if [ -e /tmp/casmi_gpu_priority ]; then flock -u 9; sleep 5; continue; fi
  break
done
log "GPU lock acquired (fd 9); disk $(df -BG --output=avail / | tail -1 | tr -dc '0-9') GB free; memory $(mem) GB"
if [ ! -f $D/g3c_v60_nb_smoke_rerun/exit_code ]; then
  log "G3c: start (v60 notebook, bundle $C22)"
  MIN_FREE_GB=8 bash scripts/probes/gateoff/local_nb_smoke_go.sh runs/probes/v60/build_v60/kaggle_submission.ipynb $C22 casmi-v3-s3t17c-nn-g6p-c22 \
    $D/g3c_v60_nb_smoke_rerun $OV casmi-xenc-m-g6p-k runs/probes/v60/code_ds casmi-src-xenc-m-c22k > $L/g3c_nb_smoke.out 2>&1
  log "G3c: exit $? (exit_code $(cat $D/g3c_v60_nb_smoke_rerun/exit_code 2>/dev/null))"
fi
flock -u 9
log "GPU lock released; GO_CHAIN2_DONE"
echo "$(TZ=America/Phoenix date '+%F %T') AZ go_chain2 pid $$ done" >> $L/pids.txt
