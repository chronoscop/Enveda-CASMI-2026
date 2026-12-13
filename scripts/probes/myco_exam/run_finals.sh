#!/bin/bash
# MycoMSBase exam: the two finals in deployment form on runs/probes/myco_exam/data (popularity alias on, candidate dumps on), from the
# deployment src snapshot (runs/probes/myco_exam/code_f67691d: f67691d, src tree = a2557df, the src of Kaggle kernels v52 / v53).
#   A' (Kaggle 59092181): casmi-v3-s3t17c-nn, ungated.
#   B' (Kaggle 59101065): run_gated(high casmi-v3-v16sv-c22, low casmi-v3-x17c-c22, threshold 0.8).
# One run at a time; each takes the shared GPU lock (flock /tmp/casmi_gpu.lock) only for itself, starts only with total_rss <= START_GB
# and >= 12 GB free disk, and runs under the container-memory guard (total_rss <= 100 GB: above it the run's own tree is killed).
# 16 CPU threads (--threads 16, CASMI_CPUS 16, 4 PubChem GPU workers inside that budget). A finished run is skipped.
#     setsid nohup bash /root/wt-mycoexam/scripts/probes/myco_exam/run_finals.sh > runs/probes/myco_exam/logs/chain.out 2>&1 &
cd /root/Enveda-CASMI-2026 || exit 1
E=runs/probes/myco_exam
CODE=$E/code_f67691d
PY=/root/Enveda-CASMI-2026/.venv/bin/python
RUN=/root/wt-mycoexam/scripts/probes/myco_exam/pipe_run.py
GUARD=/root/Enveda-CASMI-2026/scripts/probes/ext_v2/guard.py
ALIAS=outputs/datasets/casmi-popularity-alias
DATA=$E/data
START_GB=${START_GB:-55}
L=$E/logs/chain.log
mkdir -p $E/logs $E/runs
log() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L; }
free_gb() { df -BG --output=avail /root | tail -1 | tr -dc '0-9'; }
rss_gb() { awk '/^total_rss /{printf "%d", $2/1e9}' /sys/fs/cgroup/memory/memory.stat; }
ENV="env CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs \
  CASMI_CPUS=16 CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"

run_one() {   # run_one <name> <pipe_run args...>
  local name=$1; shift
  if [ -f $E/runs/$name/submission_manifest.json ] && [ -f $E/runs/run_$name.json ]; then log "$name: done earlier, skipped"; return 0; fi
  while [ "$(free_gb)" -lt 12 ] || [ "$(rss_gb)" -gt $START_GB ]; do
    log "$name: waiting (disk $(free_gb) GB free, total_rss $(rss_gb) GB)"; sleep 300
  done
  log "$name: waiting for the GPU lock"
  exec 9>/tmp/casmi_gpu.lock
  flock 9
  log "$name: GPU lock held; start (disk $(free_gb) GB free, total_rss $(rss_gb) GB)"
  $ENV $PY -u $GUARD $E/logs/guard_$name.json 100 -- $PY -u $RUN "$@" --out $E/runs/$name > $E/logs/run_$name.log 2>&1
  local rc=$?
  flock -u 9
  exec 9>&-
  log "$name: exit $rc; GPU lock released (disk $(free_gb) GB free)"
  return $rc
}

log "chain start: PID $$, code $(head -1 $CODE/COMMIT), data sha $(sha256sum $DATA/test.parquet | cut -c1-16)"
run_one A --bundle outputs/bundles/casmi-v3-s3t17c-nn --data-dir $DATA --threads 16 --alias $ALIAS || { log "A failed; chain stopped"; exit 1; }
run_one B --bundle outputs/bundles/casmi-v3-v16sv-c22 --gated-low outputs/bundles/casmi-v3-x17c-c22 --threshold 0.8 --data-dir $DATA --threads 16 \
  --alias $ALIAS || { log "B failed; chain stopped"; exit 1; }
log "CHAIN_DONE"
