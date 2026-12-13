#!/bin/bash
# GNN768 as an ADDITIONAL forward family (hypothesis from the GNN768-L24 premise's report-only fuse3 +.0062 on fold 0): fold models 1-4
# with the fold-0 L768 configuration (runs/fwd_20261204T214905Z/config.json: gnn 768 x 10, 24 epochs, seed 1234), only --fold changes.
# Training produces only nested dev; nothing is scored or read before the arm's rules are frozen (runs/probes/gnn768/5fold/registration.md).
# Two lanes (1 then 3; 2 then 4), GNNLONG_CKPT=1, memory cap .48 each (fold-0 peak 10.19 GB). Resumable: rerun the script.
cd /root/Enveda-CASMI-2026 || exit 1
G=runs/probes/gnn768/5fold; PY=.venv/bin/python; W=runs/probes/gnnlong/code/train_wrap.py; L=$G/logs/driver.log
say() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L; }
exec 9> /tmp/casmi_gpu.lock; flock 9; say "GPU lock held (PID $$)"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 GNNLONG_MEMFRAC=0.48 GNNLONG_THREADS=4 GNNLONG_CKPT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ep() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
fold() {
  local f=$1 rd a logf rc
  for a in 1 2 3 4; do
    rd=$(cat $G/f$f.rundir 2> /dev/null || true)
    if [ -n "$rd" ] && [ "$(ep $rd)" -ge 24 ]; then say "fold $f: 24 epochs done ($rd)"; [ -f $rd/last.pt ] && rm -f $rd/last.pt && echo -e "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ\tmain session (gnn768 5fold): deleted $rd/last.pt (resume checkpoint of a finished fold run; best.pt kept)" >> deletions.log; return 0; fi
    logf=$G/logs/train_f${f}_a$a.log
    if [ -n "$rd" ]; then say "fold $f attempt $a: resume $rd"; $PY $W --resume $rd --seed 1234 > $logf 2>&1
    else
      say "fold $f attempt $a: fresh"
      $PY $W --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $f --k 30000 --encoder gnn --dim 768 \
        --gnn-layers 10 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 \
        --min-vocab-share 0.3 --dev-max 5000 --seed 1234 > $logf 2>&1
      rd=$(grep -m1 '^Run directory:' $logf | sed 's/^Run directory: //'); [ -n "$rd" ] && echo "$rd" > $G/f$f.rundir
    fi
    rc=$?; say "fold $f attempt $a rc $rc; epochs $( [ -n "$rd" ] && ep $rd || echo 0)"
    [ $rc -ne 0 ] && sleep 60
  done
}
( fold 1; fold 3 ) & P1=$!
sleep 120
( fold 2; fold 4 ) & P2=$!
wait $P1 $P2; say "TRAIN_DONE"
