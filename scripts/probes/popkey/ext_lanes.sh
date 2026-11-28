#!/bin/bash
# SUPERSEDED (2026-11-28 15:10 AZ): stopped when the coordinator relayed the registration's section 6.3 (separate alias-off / alias-on runs of the
# reviewed code, final A first); kept as the record of what ran (the A smokes); the P2 runs are ext_chain_p2.sh
# POPKEY deployment checks, part 2 (after ext_chain.sh's smokes and ext_A_e180): two lanes in parallel under one hold of the shared GPU
# lock (each pipeline ~9 GB of GPU memory, 25-45 GB of RSS), 20 threads each (CPU budget 40), every run under the container-memory guard
# (total_rss <= 105 GB). Lane A: final A's remaining external subsets. Lane B: final B's gated smoke (alias off, alias on without the
# research arms: the production path's timing) and its external runs (the bundles of FINAL-PAIR's external dumps; s* split stored).
cd /root/Enveda-CASMI-2026 || exit 1
P=runs/probes/popkey
L=$P/logs/ext_chain.log
PY=/root/Enveda-CASMI-2026/.venv/bin/python
RUN=/root/wt-popkey/scripts/probes/popkey/pipe_run.py
ALIAS=outputs/datasets/casmi-popularity-alias
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
  CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/root/wt-popkey/src
T=20
step() {   # step <name> <args...>   (inside the lock)
  local name=$1; shift
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name start" >> $L
  $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_$name.json 105 -- env PYTHONPATH=$WT $PY -u $RUN "$@" > $P/logs/run_$name.log 2>&1
  local rc=$?
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name exit $rc" >> $L
  return $rc
}
lane_a() {
  local A=outputs/bundles/casmi-v3-s3t17c-nn
  step ext_A_otherlight --bundle $A --data-dir data/external_val/v2_otherlight --out $P/ext/A_otherlight --threads $T --alias $ALIAS --arms || return 1
  step ext_A_othernp --bundle $A --data-dir data/external_val/v2_othernp --out $P/ext/A_othernp --threads $T --alias $ALIAS --arms || return 1
  step ext_A_r2 --bundle $A --data-dir runs/probes/casmi22_exam/data/all --out $P/ext/A_r2 --threads $T --alias $ALIAS --arms || return 1
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] lane A done" >> $L
}
lane_b() {
  local BH=outputs/bundles/casmi-v3-v16sv-c22 BL=outputs/bundles/casmi-v3-x17c-c22
  step smoke_B_off --bundle $BH --gated-low $BL --data-dir data/raw --out $P/smoke/B_off --smoke 20 --threads $T || return 1
  step smoke_B_on --bundle $BH --gated-low $BL --data-dir data/raw --out $P/smoke/B_on --smoke 20 --threads $T --alias $ALIAS || return 1
  for S in e180 otherlight othernp; do
    step ext_Blow_$S --bundle outputs/bundles/casmi-v3-x17c --data-dir data/external_val/v2_$S --molecules $P/ext/mols/${S}_low.txt \
      --out $P/ext/Blow_$S --threads $T --alias $ALIAS --arms || return 1
  done
  step ext_Blow_r2 --bundle outputs/bundles/casmi-v3-x17c --data-dir runs/probes/casmi22_exam/data/all --molecules $P/ext/mols/r2_low.txt \
    --out $P/ext/Blow_r2 --threads $T --alias $ALIAS --arms || return 1
  step ext_Bhigh_ext86 --bundle outputs/bundles/casmi-v3-v16sv --data-dir runs/probes/src_shift_ext/f3/data_high86 \
    --out $P/ext/Bhigh_ext86 --threads $T --alias $ALIAS --arms || return 1
  step ext_Bhigh_r2 --bundle outputs/bundles/casmi-v3-v16sv --data-dir runs/probes/casmi22_exam/data/all --molecules $P/ext/mols/r2_high.txt \
    --out $P/ext/Bhigh_r2 --threads $T --alias $ALIAS --arms || return 1
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] lane B done" >> $L
}
lane_a & lane_b &
wait
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] lanes done" >> $L
