#!/bin/bash
# GNN-long five-fold arm (M5L registration section 9: M5L closed -> GNN-long heads the queue; its fold 1-4 training produces only nested
# dev and may start now; its reading needs its own rules first). Fold models 1-4 with the fold-0 L24 configuration (runs/probes/gnnlong/
# assets/l24/config.json: gnn 512 x 8, hidden 2048, layers 3, dropout .1, lr 1e-3, batch 1024, k 30000, 24 epochs, seed 1234, the same
# annot / m1_run), only --fold changes; GNNLONG_CKPT=1 as the L24 run (activation checkpointing under the .45 memory cap; same numbers).
# Starts after the G2-CONFIRM external lanes have finished (LANES_DONE or the launcher's exit line), then holds the GPU lock; two lanes
# (folds 1 then 3; folds 2 then 4), each .45 of the card and 4 threads. A failed run is resumed (--resume) up to 3 times.
cd /root/Enveda-CASMI-2026 || exit 1
G=runs/probes/gnnlong/5fold
PY=/root/Enveda-CASMI-2026/.venv/bin/python
W=runs/probes/gnnlong/code/train_wrap.py
L=$G/logs/driver.log
say() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L; }
say "waiting for the G2-CONFIRM lanes: PID $$"
until grep -q 'LANES_DONE' runs/probes/g2/step2/ext/logs/lanes.log 2> /dev/null || grep -q 'lanes script exit' runs/probes/g2/step2/ext/logs/launch_after.log 2> /dev/null; do sleep 60; done
say "lanes finished; taking the GPU lock"
exec 9> /tmp/casmi_gpu.lock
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
( fold 1; fold 3 ) &
P1=$!
sleep 120
( fold 2; fold 4 ) &
P2=$!
wait $P1 $P2
say "TRAIN_DONE"
