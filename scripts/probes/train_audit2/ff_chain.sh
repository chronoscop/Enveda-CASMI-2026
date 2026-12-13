#!/bin/bash
# TRAIN-AUDIT2 / FF-LEN chain (registration runs/probes/train_audit2/fragforward/registration.md, sha256 0c7c1aba...).
# Holds /tmp/casmi_gpu.lock for the whole chain: L24 training (resumes from last.pt on failure) -> L24 exam scoring (best.pt and last epoch).
# The production model's gate scoring runs separately (same probe, smaller GPU share) while this chain trains.
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-train-audit2
P=$R/runs/probes/train_audit2/fragforward
PY=$R/.venv/bin/python
exec 9>/tmp/casmi_gpu.lock
flock -n 9 || { echo "GPU lock busy" >&2; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CASMI_RUNS_DIR=$P/runs
export PYTHONPATH=$R/src:$R/scripts
mkdir -p $P/runs $P/logs $P/scores
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date +%H:%M) AZ] $*" >> $P/logs/chain.log; }
cd $R
log "chain start pid $$"
epochs_done() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
for attempt in 1 2 3; do
  rd=$(cat $P/l24.rundir 2>/dev/null || true)
  if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then break; fi
  logf=$P/logs/train_l24_a$attempt.log
  if [ -n "$rd" ]; then
    log "L24 attempt $attempt: resume $rd"
    $PY scripts/train_fragforward.py --resume $rd --workers 12 > $logf 2>&1
  else
    log "L24 attempt $attempt: fresh"
    $PY scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 \
      --dim 512 --gnn-layers 8 --frag-dim 128 --hidden 512 --dropout 0.1 --null-prior 0.45 --null-tau 0.05 --lr 0.001 \
      --batch-size 512 --epochs 24 --min-explained 0.5 --max-peaks 64 --dev-max 5000 --dev-decoys 49 --seed 1234 --workers 12 > $logf 2>&1
  fi
  rc=$?
  echo "rc $rc" >> $logf
  if [ -z "$rd" ]; then
    rd=$(grep -m1 "^Run directory:" $logf | sed 's/^Run directory: //')
    [ -n "$rd" ] && echo "$rd" > $P/l24.rundir
  fi
  log "L24 attempt $attempt rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0)"
  [ $rc -ne 0 ] && sleep 60
done
rd=$(cat $P/l24.rundir 2>/dev/null || true)
if [ -z "$rd" ] || [ "$(epochs_done $rd)" -lt 24 ]; then log "CHAIN_FAIL L24 training did not finish"; echo FAIL > $P/CHAIN_END; exit 1; fi
log "L24 trained: $rd"
while [ ! -f $W/scripts/probes/train_audit2/ff_exam_score.py ]; do sleep 60; done
for wt in best.pt last.pt; do
  tag=l24_${wt%.pt}
  if [ -f $P/scores/$tag/scores.parquet ]; then log "score $tag exists"; continue; fi
  log "scoring $tag"
  $PY $W/scripts/probes/train_audit2/ff_exam_score.py --run $rd --weights $wt --out $P/scores/$tag --device cuda --memfrac 0.6 \
      --workers 14 --threads 2 > $P/logs/score_$tag.log 2>&1
  rc=$?
  echo "rc $rc" >> $P/logs/score_$tag.log
  log "scored $tag rc $rc"
done
log "CHAIN_DONE"
echo DONE > $P/CHAIN_END
