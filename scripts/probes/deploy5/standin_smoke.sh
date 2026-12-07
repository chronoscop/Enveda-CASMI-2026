#!/bin/bash
# S_g5 deployment (runs/probes/deploy5/design.md section 6): the deployment-form local smokes with STAND-IN finals (path test only; the
# stand-in bundle's S groups are S_g5 fold-0 models and its ffwdl slot the FF-L24 fold-0 model; never uploaded). Three runs on the GPU,
# one at a time, each taking /tmp/casmi_gpu.lock only in a gap (never while another job's /tmp/casmi_gpu_priority exists; no priority file
# of its own; non-blocking attempts every 30 s), each <= ~8 min:
#   SK_g5     the stand-in bundle, placeholder, --smoke 20 --threads 4, alias on, no dump (the Kaggle smoke's form)
#   SK_gl5    S_g's bundle (outputs/bundles/casmi-v3-s3t17c-nn-gl) through this code, the same arguments (backward compatibility and the
#             runtime reference)
#   D3_g5ref  the stand-in's research variant with S_g's groups as "ref", masked placeholder (s* spread), --smoke 40 --gl-arms
#             --threads 8 (the gate rule on both sides, the ref arm's path, the S arm's seconds at low s*)
# then check_gate_gl.py (SK_g5 / SK_gl5: --expect a_prime; D3_g5ref: --expect rule --dumps --min-each 5) and smoke_check_g5.py.
# Resources: (total_rss + total_shmem) + 16 GB <= 115 GB before a run; 8 cores (taskset); the memory guard (100 GB total_rss).
# Deadline DEADLINE_AZ (default 2026-12-07 23:30): a run not started by then is left to the main session (SMOKE_END = "DEFERRED").
#     cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy5/scripts/probes/deploy5/standin_smoke.sh \
#         > runs/probes/deploy5/standin/smoke.out 2>&1 < /dev/null &
set -u
REPO=/root/Enveda-CASMI-2026
CODE=$(cd "$(dirname "$0")/../../.." && pwd)            # this checkout (src with the slot-aware gl_arm)
cd $REPO || exit 1
S=runs/probes/deploy5/standin
DG=$S/dgates
L=$S/logs
mkdir -p $DG $L
PY=$REPO/.venv/bin/python
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
B5=$S/bundles/casmi-v3-s3t17c-nn-g5-standin
B5R=$S/bundles/casmi-v3-s3t17c-nn-g5-standin-ref
BGL=outputs/bundles/casmi-v3-s3t17c-nn-gl
ALIAS=outputs/datasets/casmi-popularity-alias
X=$CODE/scripts/probes/gnnlong_step2
D=$CODE/scripts/probes/deploy5
CORES=${SMOKE_CORES:-100-107}
MYLOCK=/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad/deploy5/deploy5_jobs.lock   # with finals_smoke.sh
DEADLINE=$(date -d "${DEADLINE_AZ:-2026-12-07 23:30} -0700" +%s)
DIRS="CASMI_ARTIFACTS_DIR=$REPO/artifacts CASMI_DATA_DIR=$REPO/data/raw CASMI_RUNS_DIR=$REPO/runs"
PENV="env $DIRS CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
CPUENV="env $DIRS CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/smoke.log; }
gb() { awk -v k="$1" '$1 == k {printf "%d", $2 / 1e9}' /sys/fs/cgroup/memory/memory.stat; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
echo $$ > $L/smoke.pid
log "smoke start PID $$, code $CODE ($(git -C $CODE rev-parse --short HEAD), dirty $(git -C $CODE status --porcelain --untracked-files=no | wc -l)), cores $CORES"

if [ ! -f $B5R/casmi_bundle.json ]; then
  $CPUENV $PY $D/variant_bundle_g5.py --bundle $B5 --out $B5R --ref-bundle $BGL >> $L/variants.log 2>&1 || { log "STOP: ref variant"; echo FAIL > $S/SMOKE_END; exit 1; }
fi

gpu_run() {   # gpu_run <name> <bundle> <threads> <args...>: one run in a gap of the GPU lock
  local name=$1 b=$2 thr=$3; shift 3
  local out=$DG/$name n=0 clear_since=0
  if [ -f $out/submission_manifest.json ]; then log "$name: done earlier"; return 0; fi
  while true; do
    if [ $(date +%s) -ge $DEADLINE ]; then log "$name: deadline reached before a GPU gap: DEFERRED"; return 2; fi
    if [ -e $PRIO ]; then clear_since=0; elif [ $clear_since = 0 ]; then clear_since=$(date +%s); fi
    # a gap = no priority file for >= 60 s (queued jobs claim theirs within 5 s), room in memory, >= 12 GB free on the GPU
    if [ $clear_since -gt 0 ] && [ $(( $(date +%s) - clear_since )) -ge 60 ] && [ $(( $(gb total_rss) + $(gb total_shmem) + 16 )) -le 115 ] \
       && [ "$(gpu_free)" -ge 12000 ]; then
      exec 8> $LOCK
      if flock -n 8; then
        exec 7> $MYLOCK                # this pipeline's own jobs one at a time (<= 8 CPU threads in all): non-blocking
        if [ -e $PRIO ]; then flock -u 8; exec 8>&- 7>&-; log "$name: a priority file appeared; released"
        elif flock -n 7; then break
        else flock -u 8; exec 8>&- 7>&-; fi
      else
        exec 8>&-
      fi
    fi
    [ $((n % 40)) -eq 0 ] && log "$name: waiting for a GPU gap (priority file: $([ -e $PRIO ] && head -c 80 $PRIO || echo none); rss $(gb total_rss) GB, shmem $(gb total_shmem) GB, GPU free $(gpu_free) MiB)"
    n=$((n + 1)); sleep 30
  done
  log "$name: GPU lock held (GPU free $(gpu_free) MiB; rss $(gb total_rss) GB, shmem $(gb total_shmem) GB); $b, threads $thr, $*"
  taskset -c $CORES $PENV $PY -u $REPO/scripts/probes/ext_v2/guard.py $DG/guard_$name.json 100 -- \
    $PY -u $X/gl_pipe_run.py --bundle $b --data-dir data/raw --out $out --threads $thr --mem-fraction 0.5 --alias $ALIAS "$@" \
    > $L/$name.log 2>&1 8>&- 7>&-
  local rc=$?
  flock -u 8; exec 8>&-
  flock -u 7; exec 7>&-
  log "$name: exit $rc; GPU lock released"
  [ -d ${out}_work ] && rm -rf ${out}_work
  return $rc
}
check() {   # check <name> <check_gate_gl.py arguments...>
  local name=$1; shift
  $CPUENV $PY -u $X/check_gate_gl.py "$@" --out $DG/check_$name.json > $L/check_$name.log 2>&1
  local rc=$?
  log "check $name: exit $rc"
  return $rc
}
status=DONE
gpu_run SK_g5 $B5 4 --smoke 20; rc=$?
[ $rc = 2 ] && { echo DEFERRED > $S/SMOKE_END; exit 0; }
[ $rc = 0 ] && check SK_g5 run $DG/SK_g5 --expect a_prime --threshold 0.8 || status=FAIL
gpu_run SK_gl5 $BGL 4 --smoke 20; rc=$?
[ $rc = 2 ] && { echo DEFERRED > $S/SMOKE_END; exit 0; }
[ $rc = 0 ] && check SK_gl5 run $DG/SK_gl5 --expect a_prime --threshold 0.8 || status=FAIL
gpu_run D3_g5ref $B5R 8 --smoke 40 --gl-arms --mask-structures; rc=$?
[ $rc = 2 ] && { echo "DEFERRED (SK done)" > $S/SMOKE_END; exit 0; }
[ $rc = 0 ] && check D3_g5ref run $DG/D3_g5ref --expect rule --threshold 0.8 --dumps --min-each 5 || status=FAIL
$CPUENV $PY -u $D/smoke_check_g5.py --g5 $DG/SK_g5 --g5-bundle $B5 --gl $DG/SK_gl5 --d3 $DG/D3_g5ref --out $DG/smoke_check.json \
  > $L/smoke_check.log 2>&1 || status=FAIL
log "SMOKE_END $status"
echo $status > $S/SMOKE_END
