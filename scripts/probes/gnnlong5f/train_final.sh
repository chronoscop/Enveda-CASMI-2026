#!/bin/bash
# GNN-long final model (registration runs/probes/gnnlong/registration_5fold.md section 5 / 8: "may be trained early, dev only,
# disclosed, deleted if the arm closes"; appendix A section 8). Starts ONLY when runs/probes/gnnlong/stoploss/read.json says
# "pass": true. Command = the fold-0 L24 command (runs/probes/gnnlong/assets/l24/config.json; the five-fold driver
# scripts/probes/gnnlong_train/train_folds.sh) with the production final's settings (bundle casmi-v3-s3t17c-nn forward2 =
# runs/fwd_20261011T034525Z: --fold -1, --m1-run runs/m1_20261008T190411Z); 24 epochs, seed 1234, GNNLONG_CKPT=1 under the .45 cap
# as the L24 fold runs. Only dev curves are looked at. Holds the GPU lock; a failed run is resumed (--resume) up to 3 times.
#   setsid nohup bash scripts/probes/gnnlong5f/train_final.sh > runs/probes/gnnlong/final/logs/driver.out 2>&1 < /dev/null &
# Paths (2026-12-04, clean-clone rebuild; defaults = the original run's layout):
#   CASMI_REPO   the checkout that runs (default: the one holding this script); its runs/ must hold (or link) the inputs
#                runs/annot_full_20261010T012540Z, runs/m1_20261008T190411Z, runs/m2_20261009T031250Z (train_forward.py's --m2-run
#                default) and the artifacts their records name
#   CASMI_PY     the interpreter (default $CASMI_REPO/.venv/bin/python)
#   GL_FINAL_DIR driver folder (default $CASMI_REPO/runs/probes/gnnlong/final: logs, final.rundir)
#   GL_STOPLOSS  the stop-loss record that must say "pass": true (default $CASMI_REPO/runs/probes/gnnlong/stoploss/read.json);
#                GL_STOPLOSS=none skips the check (a rebuild of the already-adopted model)
#   CASMI_GPU_LOCK  the GPU lock file (default /tmp/casmi_gpu.lock)
# The training process is scripts/probes/gnnlong_train/train_wrap.py (registered copy runs/probes/gnnlong/code/train_wrap.py,
# sha256 7e63ebb9...; the tracked one differs only in finding the repository instead of a written-in path).
set -u
R=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}
PY=${CASMI_PY:-$R/.venv/bin/python}
W=$R/scripts/probes/gnnlong_train/train_wrap.py
G=${GL_FINAL_DIR:-$R/runs/probes/gnnlong/final}
SLR=${GL_STOPLOSS:-$R/runs/probes/gnnlong/stoploss/read.json}
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
L=$G/logs/driver.log
mkdir -p $G/logs
cd $R || exit 1
say() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" >> $L; }
if [ "$SLR" != none ]; then
  grep -q '"pass": true' $SLR 2> /dev/null || { say "stop-loss has not passed: not started"; exit 1; }
fi
say "driver pid $$; waiting for the GPU lock"
exec 9> $LOCK
flock 9
say "GPU lock held (commit $(git rev-parse --short HEAD), disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free)"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 GNNLONG_MEMFRAC=0.45 GNNLONG_THREADS=4 GNNLONG_CKPT=1
epochs_done() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
for a in 1 2 3 4; do
  rd=$(cat $G/final.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then say "final: 24 epochs done ($rd)"; break; fi
  logf=$G/logs/train_final_a$a.log
  if [ -n "$rd" ]; then
    say "final attempt $a: resume $rd"
    $PY $W --resume $rd --seed 1234 > $logf 2>&1
  else
    say "final attempt $a: fresh"
    $PY $W --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261008T190411Z --fold -1 --k 30000 --encoder gnn --dim 512 \
      --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 \
      --min-vocab-share 0.3 --dev-max 5000 --seed 1234 > $logf 2>&1
  fi
  rc=$?
  [ -z "$rd" ] && { rd=$(grep -m1 '^Run directory:' $logf | sed 's/^Run directory: //'); [ -n "$rd" ] && echo "$rd" > $G/final.rundir; }
  say "final attempt $a rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0)"
  [ $rc -ne 0 ] && sleep 60
done
say "FINAL_DRIVER_END"
