#!/bin/bash
# FINAL-REVIEW repro check: final A's bundle on SMALLPACK's 12 + 12 smoke molecules, kernel-34 code (76e45d9) vs current main, 30 vs 20 threads
R=/root/Enveda-CASMI-2026
D=$R/runs/probes/final_review/repro
B=$R/outputs/bundles/casmi-v3-s3t17c-nn
E1=$R/runs/probes/smallpack/p1/e1
export CASMI_ARTIFACTS_DIR=$R/artifacts CASMI_DATA_DIR=$R/data/raw CASMI_RUNS_DIR=$R/runs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$R/.venv/bin/python
run() {  # name code threads
  for s in r2 e180; do
    if [ $s = r2 ]; then DD=$R/runs/probes/casmi22_exam/data/all; else DD=$R/data/external_val/v2_e180; fi
    PYTHONPATH=$2/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -u $D/run_one.py $B $DD $E1/$s.txt $3 $D/$1_$s || echo "FAIL $1 $s"
    rm -rf $D/$1_${s}_work
  done
}
run k34_t30 /root/wt-k34 30
run k34_t20 /root/wt-k34 20
run main_t30 $R 30
run k34_t30b /root/wt-k34 30
echo CHAIN_DONE
