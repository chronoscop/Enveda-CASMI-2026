#!/bin/bash
# GNN-long five-fold arm, stage 2 (appendix C.1.3 and gate G-r): the L24 scores of the C_strict residual generated rows.
#   1. waits for the network training (s2/logs/NETS_DONE), then holds /tmp/casmi_gpu.lock (blocking) for both runs
#   2. r1: scripts/forward_cv.py with the production fold models, the production residual run's arguments (runs/probes/c_strict/runs/
#      fwdcv_20261124T070506Z: --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/probes/c_strict/work/batch/res_low
#      --generated-queries --base runs/fwdcv_20261020T132042Z_2) and --sample-queries 40; s2_gate_r.py --r1
#   3. only if r1 passes: the same command with the L24 fold models and --base runs/fwdcv_gnnlong24_20261203 (all queries);
#      s2_gate_r.py --r2
# The r1 run directory is deleted after its gate passes (logged in deletions.log). 8 featurizing workers + 2 torch threads.
#     setsid nohup bash scripts/probes/gnnlong5f/s2_residual.sh > runs/probes/gnnlong/5fold/s2/logs/residual_driver.out 2>&1 < /dev/null &
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}   # was /root/Enveda-CASMI-2026 (2026-12-04)
cd $REPO || exit 1
S2=runs/probes/gnnlong/5fold/s2
L=$S2/logs
PY=${CASMI_PY:-$REPO/.venv/bin/python}
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
GIB=$((1024*1024*1024))
PROD=0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z
L24=0=runs/probes/upstream_f0/gnnlong/models/l24,1=runs/fwd_20261203T030137Z,2=runs/fwd_20261203T030336Z,3=runs/fwd_20261203T081525Z,4=runs/fwd_20261203T081915Z
COMMON="--workers 8 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/probes/c_strict/work/batch/res_low --generated-queries"
echo $$ > $L/residual_driver.pid
log() { echo "[$(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/residual_driver.log; }
log "driver start PID $$; forward_cv.py $(sha256sum scripts/forward_cv.py | cut -c1-16); s2_gate_r.py $(sha256sum scripts/probes/gnnlong5f/s2_gate_r.py | cut -c1-16)"
until [ -f $L/NETS_DONE ]; do
  [ -f $L/NETS_FAILED ] && { log "nets failed: not started"; exit 1; }
  sleep 60
done
f=$(df --output=avail -B1 / | tail -1)
[ "$f" -ge $((11*GIB)) ] || { log "free disk $((f / GIB)) GiB < 11: not started"; exit 1; }
exec 9>$LOCK
flock 9
log "GPU lock held"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$REPO/src
if [ ! -f $S2/gates/r1.json ]; then
  $PY -u scripts/forward_cv.py --models $PROD $COMMON --base runs/fwdcv_20261020T132042Z_2 --sample-queries 40 > $L/residual_r1.log 2>&1
  rc=$?
  R1=$(grep -m1 "Run directory:" $L/residual_r1.log | awk '{print $3}')
  log "r1 forward_cv rc=$rc run $R1"
  [ $rc -eq 0 ] || { log "R1_RUN_FAILED"; exit 1; }
  echo "$R1" > $S2/gates/r1.rundir
  $PY -I scripts/probes/gnnlong5f/s2_gate_r.py --r1 $R1 > $L/gate_r1.log 2>&1
  rc=$?
  log "gate r1 rc=$rc"
  [ $rc -eq 0 ] || { log "GATE_R1_FAILED (run kept: $R1)"; exit 1; }
  sz=$(du -sh $R1 | cut -f1)
  rm -rf $R1 && printf '%s AZ\tGNNLONG-5F stage 2 deleted %s (%s): gate G-r r1 sample run (production models re-scoring 200 residual queries), gate passed and recorded in %s/gates/r1.json; regenerable\n' \
    "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$R1" "$sz" "$S2" >> $REPO/deletions.log
fi
python_ok=$($PY -c "import json; print(json.load(open('$S2/gates/r1.json'))['pass'])")
[ "$python_ok" = "True" ] || { log "r1 not passed"; exit 1; }
$PY -u scripts/forward_cv.py --models $L24 $COMMON --base runs/fwdcv_gnnlong24_20261203 > $L/residual_l24.log 2>&1
rc=$?
R2=$(grep -m1 "Run directory:" $L/residual_l24.log | awk '{print $3}')
log "L24 residual forward_cv rc=$rc run $R2"
[ $rc -eq 0 ] || { log "L24_RUN_FAILED"; exit 1; }
echo "$R2" > $S2/gates/r2.rundir
$PY -I scripts/probes/gnnlong5f/s2_gate_r.py --r2 $R2 > $L/gate_r2.log 2>&1
rc=$?
log "gate r2 rc=$rc"
[ $rc -eq 0 ] || { log "GATE_R2_FAILED"; exit 1; }
flock -u 9
log "RESIDUAL_DONE"
touch $L/RESIDUAL_DONE
