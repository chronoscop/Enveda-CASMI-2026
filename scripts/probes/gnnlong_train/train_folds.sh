#!/bin/bash
# GNN-long five-fold arm (M5L registration section 9: M5L closed -> GNN-long heads the queue; its fold 1-4 training produces only nested
# dev and may start now; its reading needs its own rules first). Fold models 1-4 with the fold-0 L24 configuration (runs/probes/gnnlong/
# assets/l24/config.json: gnn 512 x 8, hidden 2048, layers 3, dropout .1, lr 1e-3, batch 1024, k 30000, 24 epochs, seed 1234, the same
# annot / m1_run), only --fold changes; GNNLONG_CKPT=1 as the L24 run (activation checkpointing under the .45 memory cap; same numbers).
# Started after the G2-CONFIRM external lanes had finished (LANES_DONE or the launcher's exit line), then holds the GPU lock; two lanes
# (folds 1 then 3; folds 2 then 4), each .45 of the card and 4 threads. A failed run is resumed (--resume) up to 3 times.
# Registered copy: runs/probes/gnnlong/5fold/train_folds.sh (sha256 b3d69c8d...). Changes for a clean clone (2026-12-04), the
# training command untouched:
#   CASMI_REPO  the checkout that runs (default: the one holding this script); CASMI_PY the interpreter (default $CASMI_REPO/.venv/bin/python)
#   GL_5FOLD_DIR  driver folder (default runs/probes/gnnlong/5fold: logs, f<k>.rundir)
#   train_wrap.py from scripts/probes/gnnlong_train/ (was runs/probes/gnnlong/code/, the registered copy)
#   GL_WAIT_LANES=1 waits for the G2-CONFIRM lanes as the original did (a scheduling dependency of that night; default: no wait)
#   GL_FOLDS lane plan (default "1,3 2,4": two lanes, folds 1 then 3 and 2 then 4, as the original); fold 0 = the screening's L24 model
#            (scripts/probes/gnnlong_train/pipeline.sh, arm l24: the same command with --fold 0), e.g. GL_FOLDS="0" retrains it alone
#   CASMI_GPU_LOCK the lock file (default /tmp/casmi_gpu.lock)
R=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}
cd $R || exit 1
G=${GL_5FOLD_DIR:-runs/probes/gnnlong/5fold}
PY=${CASMI_PY:-$R/.venv/bin/python}
W=scripts/probes/gnnlong_train/train_wrap.py
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
mkdir -p $G/logs
L=$G/logs/driver.log
say() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L; }
if [ "${GL_WAIT_LANES:-0}" = 1 ]; then
  say "waiting for the G2-CONFIRM lanes: PID $$"
  until grep -q 'LANES_DONE' runs/probes/g2/step2/ext/logs/lanes.log 2> /dev/null || grep -q 'lanes script exit' runs/probes/g2/step2/ext/logs/launch_after.log 2> /dev/null; do sleep 60; done
  say "lanes finished; taking the GPU lock"
fi
exec 9> $LOCK
flock 9
say "GPU lock held (commit $(git rev-parse --short HEAD), disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free)"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 GNNLONG_MEMFRAC=0.45 GNNLONG_THREADS=4 GNNLONG_CKPT=1
epochs_done() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
fold() {
  local f=$1 rd a logf rc
  for a in 1 2 3 4; do
    rd=$(cat $G/f$f.rundir 2> /dev/null || true)
    if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then say "fold $f: 24 epochs done ($rd)"; return 0; fi
    logf=$G/logs/train_f${f}_a$a.log
    if [ -n "$rd" ]; then
      say "fold $f attempt $a: resume $rd"
      $PY $W --resume $rd --seed 1234 > $logf 2>&1
    else
      say "fold $f attempt $a: fresh"
      $PY $W --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $f --k 30000 --encoder gnn --dim 512 \
        --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 \
        --min-vocab-share 0.3 --dev-max 5000 --seed 1234 > $logf 2>&1
    fi
    rc=$?
    [ -z "$rd" ] && { rd=$(grep -m1 '^Run directory:' $logf | sed 's/^Run directory: //'); [ -n "$rd" ] && echo "$rd" > $G/f$f.rundir; }
    say "fold $f attempt $a rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0)"
    [ $rc -ne 0 ] && sleep 60
  done
  say "fold $f: not finished after 4 attempts"
  return 1
}
lane() { local f; for f in ${1//,/ }; do fold $f; done; }   # as the original "( fold 1; fold 3 ) &"
PIDS=()
first=1
for plan in ${GL_FOLDS:-1,3 2,4}; do
  [ $first = 1 ] || sleep 120
  first=0
  lane $plan &
  PIDS+=($!)
done
wait "${PIDS[@]}"
say "TRAIN_DONE"
