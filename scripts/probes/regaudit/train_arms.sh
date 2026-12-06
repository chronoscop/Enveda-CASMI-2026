#!/bin/bash
# REGAUDIT arms driver (registration runs/probes/regaudit/registration.md, sha a1586bed..., written 2026-12-06T20:15:12Z).
# Waits for the GPU lock (held by FFADD until its fold-4 scoring ends), then holds it for the whole GPU part: starts the arms of
# registration section 1 as soon as the GPU has room (>= 6 GB free for an MLP arm, >= 11 GB for the GNN arm; at most 6 at once),
# then scores each finished arm's best.pt on every fold-0 candidate row (fwd_score_fold.py --fold 0, pinned), deletes last.pt
# (deletions.log), writes runs/probes/regaudit/ARMS_END = SCORE_DONE or FAIL <reason>. Re-runnable: finished arms / scores are skipped.
#   setsid nohup bash /root/wt-regaudit/scripts/probes/regaudit/train_arms.sh > runs/probes/regaudit/logs/driver.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-regaudit
PY=$R/.venv/bin/python
O=$R/runs/probes/regaudit
L=$O/logs/driver.log
SC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
mkdir -p $O/logs $O/runs $O/scores
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
fail() { say "FAIL $*"; echo "FAIL $* ($(date -u +%FT%TZ))" > $O/ARMS_END; exit 1; }
# the registration's frozen part = its first 4142 bytes (appendices may follow)
[ "$(head -c 4142 $O/registration.md | sha256sum | cut -d' ' -f1)" = a1586bed5b8751a83f0d214934bf098eaaf7dae98d60a21a13a3237701611c15 ] || fail "registration changed"
[ "$(sha256sum $SC | cut -d' ' -f1)" = 86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870 ] || fail "scorer changed"
[ "$(sha256sum $W/scripts/train_forward.py | cut -c1-16)" = 5631b1f397e150f5 ] || fail "trainer changed"
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
epochs() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
rm -f $O/ARMS_END
say "driver PID $$ waiting for the GPU lock"
exec 9> /tmp/casmi_gpu.lock
flock 9
say "GPU lock held; free $(free_mib) MiB; disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB"
MLP_BASE="--annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --k 30000 --encoder mlp --hidden 2048 --layers 3 --lr 0.001 --batch-size 1024 --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000"
declare -A CMD NEED EP
CMD[M-C1]="$MLP_BASE --dropout 0.1 --epochs 8 --seed 1234";                                   NEED[M-C1]=6000;  EP[M-C1]=8
CMD[M-C2]="$MLP_BASE --dropout 0.1 --epochs 8 --seed 4321";                                   NEED[M-C2]=6000;  EP[M-C2]=8
CMD[M-R1]="$MLP_BASE --dropout 0.1 --weight-decay 0.05 --epochs 16 --seed 1234";              NEED[M-R1]=6000;  EP[M-R1]=16
CMD[M-R2]="$MLP_BASE --dropout 0.3 --weight-decay 0.05 --epochs 16 --seed 1234";              NEED[M-R2]=6000;  EP[M-R2]=16
CMD[M-R3]="$MLP_BASE --dropout 0.3 --weight-decay 0.05 --input-dropout 0.2 --epochs 24 --seed 1234"; NEED[M-R3]=6000; EP[M-R3]=24
CMD[M-A1]="${MLP_BASE/runs\/annot_full_20261010T012540Z/runs/annot_full_20261206T201339Z} --dropout 0.1 --epochs 8 --seed 1234"; NEED[M-A1]=6000; EP[M-A1]=8
CMD[G-R1]="--annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --k 30000 --encoder gnn --dim 512 --gnn-layers 8 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 --min-vocab-share 0.3 --dev-max 5000 --seed 1234 --weight-decay 0.05"; NEED[G-R1]=11000; EP[G-R1]=24
ORDER="G-R1 M-C1 M-C2 M-R1 M-R2 M-R3 M-A1"
declare -A PID
start_arm() {
  local a=$1 rd log
  rd=$(cat $O/runs/$a.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(epochs $rd)" -ge "${EP[$a]}" ]; then say "$a: done earlier ($rd)"; return 0; fi
  log=$O/logs/train_$a.log
  if [ -n "$rd" ]; then
    say "$a: resume $rd"
    if [ "$a" = G-R1 ]; then
      env CASMI_RUNS_DIR=$O/runs GNNLONG_MEMFRAC=0.45 GNNLONG_THREADS=4 GNNLONG_CKPT=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $W/scripts/probes/regaudit/train_wrap_ra.py --resume $rd >> $log 2>&1 &
    else
      env CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $W/scripts/train_forward.py --resume $rd >> $log 2>&1 &
    fi
  else
    say "$a: start (${CMD[$a]})"
    if [ "$a" = G-R1 ]; then
      env CASMI_RUNS_DIR=$O/runs GNNLONG_MEMFRAC=0.45 GNNLONG_THREADS=4 GNNLONG_CKPT=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $W/scripts/probes/regaudit/train_wrap_ra.py ${CMD[$a]} > $log 2>&1 &
    else
      env CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $W/scripts/train_forward.py ${CMD[$a]} > $log 2>&1 &
    fi
  fi
  PID[$a]=$!
  (sleep 90; r=$(grep -m1 '^Run directory:' $log | sed 's/^Run directory: //'); [ -n "$r" ] && [ ! -f $O/runs/$a.rundir ] && echo "$r" > $O/runs/$a.rundir) &
}
for a in $ORDER; do
  n=0
  until [ "$(free_mib)" -ge "${NEED[$a]}" ] && [ $(jobs -rp | wc -l) -lt 8 ]; do
    [ $((n % 10)) -eq 0 ] && say "$a: waiting for GPU room (free $(free_mib) MiB)"; n=$((n + 1)); sleep 60
  done
  start_arm $a
  sleep 120
done
for a in $ORDER; do [ -n "${PID[$a]:-}" ] && { wait ${PID[$a]}; say "$a: training exited rc $?"; }; done
sleep 5
for a in $ORDER; do
  rd=$(cat $O/runs/$a.rundir 2> /dev/null || grep -m1 '^Run directory:' $O/logs/train_$a.log | sed 's/^Run directory: //')
  [ -n "$rd" ] && echo "$rd" > $O/runs/$a.rundir
  [ -n "$rd" ] && [ "$(epochs $rd)" -ge "${EP[$a]}" ] || fail "$a did not finish ${EP[$a]} epochs ($rd)"
done
for a in $ORDER; do
  rd=$(cat $O/runs/$a.rundir); d=$O/scores/$a
  if [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then say "$a: scored earlier"; continue; fi
  say "$a: scoring $rd"
  $PY -I $SC --fold 0 --run $rd --out $d --memfrac 0.30 --workers 14 --threads 2 > $O/logs/score_$a.log 2>&1 || fail "$a scoring"
  say "$a scored: $(grep 'done:' $O/logs/score_$a.log | tail -1)"
  if [ -f $rd/last.pt ]; then sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt; printf '%s AZ\tREGAUDIT driver: deleted %s/last.pt (%s; resume state of a finished arm; best.pt kept)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$rd" "$sz" >> $R/deletions.log; fi
done
say "SCORE_DONE"; echo "SCORE_DONE $(date -u +%FT%TZ)" > $O/ARMS_END
