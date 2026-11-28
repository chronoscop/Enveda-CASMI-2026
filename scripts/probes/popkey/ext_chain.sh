#!/bin/bash
# SUPERSEDED (2026-11-28 15:10 AZ): stopped when the coordinator relayed the registration's section 6.3 (separate alias-off / alias-on runs of the
# reviewed code, final A first); kept as the record of what ran (the A smokes); the P2 runs are ext_chain_p2.sh
# POPKEY deployment checks (2026-11-28): smoke timings (placeholder test, 20 molecules) and the external-set arms of final A and final B.
# One pipeline at a time under the shared GPU lock (flock /tmp/casmi_gpu.lock) and the container-memory guard (total_rss <= 110 GB);
# 36 threads (CPU budget 40). The arms come from one run each (casmi.submission.v3.run(popularity_alias=..., popularity_arms=True):
# candidate_dump = alias on, candidate_dump_alias_off = official keys, same candidate rows and inputs).
cd /root/Enveda-CASMI-2026 || exit 1
P=runs/probes/popkey
L=$P/logs/ext_chain.log
PY=/root/Enveda-CASMI-2026/.venv/bin/python
RUN=/root/wt-popkey/scripts/probes/popkey/pipe_run.py
ALIAS=outputs/datasets/casmi-popularity-alias
export CASMI_ARTIFACTS_DIR=/root/Enveda-CASMI-2026/artifacts CASMI_DATA_DIR=/root/Enveda-CASMI-2026/data/raw \
  CASMI_RUNS_DIR=/root/Enveda-CASMI-2026/runs CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/root/wt-popkey/src
MAIN=/root/Enveda-CASMI-2026/src
step() {   # step <name> <src> <args...>
  local name=$1 src=$2; shift 2
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name start" >> $L
  flock /tmp/casmi_gpu.lock $PY -u scripts/probes/ext_v2/guard.py $P/logs/guard_$name.json 110 -- \
    env PYTHONPATH=$src $PY -u $RUN "$@" > $P/logs/run_$name.log 2>&1
  local rc=$?
  echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] $name exit $rc" >> $L
  return $rc
}
A=outputs/bundles/casmi-v3-s3t17c-nn
# 1. smoke, final A (ungated, as submitted): main's code, this checkout off, this checkout on (+ both arms)
step smoke_A_main $MAIN --bundle $A --data-dir data/raw --out $P/smoke/A_main --smoke 20 --threads 36 || exit 1
step smoke_A_off $WT --bundle $A --data-dir data/raw --out $P/smoke/A_off --smoke 20 --threads 36 || exit 1
step smoke_A_on $WT --bundle $A --data-dir data/raw --out $P/smoke/A_on --smoke 20 --threads 36 --alias $ALIAS --arms || exit 1
# 2. external sets, final A: every molecule through the bundle, each subset its own batch (as runs/z1_deploy_checks/r4 and casmi22_exam)
for S in e180 otherlight othernp; do
  step ext_A_$S $WT --bundle $A --data-dir data/external_val/v2_$S --out $P/ext/A_$S --threads 36 --alias $ALIAS --arms || exit 1
done
step ext_A_r2 $WT --bundle $A --data-dir runs/probes/casmi22_exam/data/all --out $P/ext/A_r2 --threads 36 --alias $ALIAS --arms || exit 1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] A done" >> $L
# 3. smoke, final B (gated c22, as submitted)
BH=outputs/bundles/casmi-v3-v16sv-c22; BL=outputs/bundles/casmi-v3-x17c-c22
step smoke_B_main $MAIN --bundle $BH --gated-low $BL --data-dir data/raw --out $P/smoke/B_main --smoke 20 --threads 36 || exit 1
step smoke_B_off $WT --bundle $BH --gated-low $BL --data-dir data/raw --out $P/smoke/B_off --smoke 20 --threads 36 || exit 1
step smoke_B_on $WT --bundle $BH --gated-low $BL --data-dir data/raw --out $P/smoke/B_on --smoke 20 --threads 36 --alias $ALIAS --arms || exit 1
# 4. external sets, final B (the bundles FINAL-PAIR's external dumps used: casmi-v3-x17c low, casmi-v3-v16sv high; s* split stored)
for S in e180 otherlight othernp; do
  step ext_Blow_$S $WT --bundle outputs/bundles/casmi-v3-x17c --data-dir data/external_val/v2_$S --molecules $P/ext/mols/${S}_low.txt \
    --out $P/ext/Blow_$S --threads 36 --alias $ALIAS --arms || exit 1
done
step ext_Blow_r2 $WT --bundle outputs/bundles/casmi-v3-x17c --data-dir runs/probes/casmi22_exam/data/all --molecules $P/ext/mols/r2_low.txt \
  --out $P/ext/Blow_r2 --threads 36 --alias $ALIAS --arms || exit 1
step ext_Bhigh_ext86 $WT --bundle outputs/bundles/casmi-v3-v16sv --data-dir runs/probes/src_shift_ext/f3/data_high86 \
  --out $P/ext/Bhigh_ext86 --threads 36 --alias $ALIAS --arms || exit 1
step ext_Bhigh_r2 $WT --bundle outputs/bundles/casmi-v3-v16sv --data-dir runs/probes/casmi22_exam/data/all --molecules $P/ext/mols/r2_high.txt \
  --out $P/ext/Bhigh_r2 --threads 36 --alias $ALIAS --arms || exit 1
echo "[$(TZ=America/Phoenix date +%H:%M:%S) AZ] chain done" >> $L
