#!/bin/bash
# REGAUDIT F2 replica (registration runs/probes/regaudit/registration.md, appendix B "F2 复核"; this script and its tests: appendix G,
# written before the F1 reading). The F1 arm chosen by read_ra.py (one of L24 W D B R RL) is retrained once with seed 4321:
#   - training command = train_arms.sh's CMD[<arm>] verbatim (the driver's own assignment lines, evaluated here; the driver is
#     sha-pinned), with only "--seed 1234" replaced by "--seed 4321" (nothing added); environment and CASMI_RUNS_DIR
#     (runs/probes/regaudit/runs) as in train_arms.sh; run pointer runs/<arm>-s4321.rundir, log logs/train_<arm>-s4321.log;
#   - after the last epoch: last.pt deleted (deletions.log); then scored on every fold-0 candidate row by score_gpu.sh's own score_arm
#     function (taken from score_gpu.sh at run time, its text sha-pinned): forward_cv_dev.py on the GPU, the same command and the same
#     provenance heredoc, into runs/probes/regaudit/scores_gpu/<arm>-s4321/ (read by read_ra.py --f2 --scores-set scores_gpu);
#   - end marker runs/probes/regaudit/F2_END: "SCORE_DONE <arm>-s4321 gpu <UTC>" or "FAIL <reason> (<UTC>)".
# GPU: waits while /tmp/casmi_gpu_priority exists and is not its own (5-s polls), creates it atomically (noclobber; content
# "REGAUDIT f2_arm PID <pid> ..."; the EXIT trap removes it only while it is still its own), then holds /tmp/casmi_gpu.lock (blocking
# flock) for the training and the scoring. Room before each process: cgroup total_rss + total_shmem + the process's measured peak
# <= 115 GB (training TRAIN_PEAK_GB, the scorer 48 GB), free disk (>= 12 GiB before the training, >= 11 GiB before the scoring) and
# free GPU memory (>= 7,000 MiB / >= 4,000 MiB); after 15 min of waiting with the lock held, the lock is released (the priority file
# kept) and taken again once there is room.
# Re-runnable: a complete training is not repeated, an incomplete one resumes from its last.pt (--resume), a scored replica is kept.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-regaudit/scripts/probes/regaudit/f2_arm.sh <arm> \
#       > runs/probes/regaudit/logs/f2_arm.out 2>&1 < /dev/null &
#   bash f2_arm.sh <arm> --print-cmd     # the replica's training arguments, one word per line (nothing else runs)
#   bash f2_arm.sh <arm> --check         # pins, the expanded commands, the scoring function (nothing is trained or scored)
set -u
ARM=${1:-}; MODE=${2:-run}
R=/root/Enveda-CASMI-2026; W=/root/wt-regaudit; PY=$R/.venv/bin/python; O=$R/runs/probes/regaudit
HERE=$W/scripts/probes/regaudit
DRIVER=$HERE/train_arms.sh; SGPU=$HERE/score_gpu.sh; SC=$HERE/forward_cv_dev.py; TRAINER=$W/scripts/train_forward.py
PRIO=/tmp/casmi_gpu_priority; LOCK=/tmp/casmi_gpu.lock
TRAIN_PEAK_GB=16; SCORE_PEAK_GB=48; MEM_LIMIT_GB=115
PIN_FROZEN=a1586bed5b8751a83f0d214934bf098eaaf7dae98d60a21a13a3237701611c15      # registration, first 4,142 bytes
PIN_DRIVER=8975f04bb77730dac00af17fae269f43f7de4927b18cbac791193fc7975aa3c2      # train_arms.sh (d4297dc)
PIN_SCORE_ARM=2d5ac72c0fa3faf61210878560dc50a9a72df9e7555b3325839e78844d54a781   # score_gpu.sh's score_arm() text (ad7087a7...)
PIN_SCORER=2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8      # forward_cv_dev.py (appendix E)
PIN_TRAINER=9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6     # train_forward.py (appendix B)
case "$ARM" in L24|W|D|B|R|RL) ;; *) echo "usage: f2_arm.sh <L24|W|D|B|R|RL> [--print-cmd|--check]" >&2; exit 2 ;; esac
case "$MODE" in run|--print-cmd|--check) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
A2=$ARM-s4321
L=$O/logs/f2_arm.log; END=$O/F2_END; TLOG=$O/logs/train_$A2.log
sha() { sha256sum "$1" | cut -d' ' -f1; }
# train_arms.sh's command table (the lines the REGAUDIT self-test also expands): MLP_BASE, L24B, CMD[...] and EP[...]
DRIVER_LINES=$(grep -E '^(MLP_BASE=|declare -A CMD|L24B=|CMD\[)' "$DRIVER")
eval "$DRIVER_LINES"
F1CMD=${CMD[$ARM]}; EPOCHS=${EP[$ARM]}
N_SEED=$(grep -o -- '--seed 1234' <<< "$F1CMD" | wc -l)
F2CMD=${F1CMD/--seed 1234/--seed 4321}
SCORE_ARM_SRC=$(sed -n '/^score_arm() {/,/^}$/p' "$SGPU")
pin_problems() {
  local p=""
  [ "$(head -c 4142 $O/registration.md | sha256sum | cut -d' ' -f1)" = $PIN_FROZEN ] || p="$p registration-frozen-prefix"
  [ "$(sha $DRIVER)" = $PIN_DRIVER ] || p="$p train_arms.sh"
  [ "$(printf '%s\n' "$SCORE_ARM_SRC" | sha256sum | cut -d' ' -f1)" = $PIN_SCORE_ARM ] || p="$p score_gpu.sh:score_arm"
  [ "$(sha $SC)" = $PIN_SCORER ] || p="$p forward_cv_dev.py"
  [ "$(sha $TRAINER)" = $PIN_TRAINER ] || p="$p train_forward.py"
  [ "$N_SEED" -eq 1 ] && [ "${F2CMD/--seed 4321/}" != "$F2CMD" ] && [ "${F2CMD/--seed 1234/}" = "$F2CMD" ] || p="$p seed-substitution($N_SEED)"
  [ "$EPOCHS" -ge 1 ] 2> /dev/null || p="$p epochs"
  echo "$p"
}
if [ "$MODE" = --print-cmd ]; then printf '%s\n' $F2CMD; exit 0; fi
if [ "$MODE" = --check ]; then
  p=$(pin_problems)
  echo "arm $ARM -> replica $A2 ($EPOCHS epochs)"
  echo "F1 arm command (train_arms.sh CMD[$ARM]): $F1CMD"
  echo "replica command: $F2CMD"
  echo "training: env CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $TRAINER $F2CMD > $TLOG"
  echo "run pointer: $O/runs/$A2.rundir; scores: $O/scores_gpu/$A2/; end marker: $END"
  echo "score_arm (from $SGPU, $(sha $SGPU | cut -c1-16)): $(printf '%s\n' "$SCORE_ARM_SRC" | sha256sum | cut -c1-16), $(printf '%s\n' "$SCORE_ARM_SRC" | wc -l) lines"
  echo "pins: ${p:-all ok}"
  [ -z "$p" ]; exit $?
fi

mkdir -p $O/logs $O/runs $O/fwdcv $O/scores_gpu
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
fail() { say "FAIL $*"; echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }   # rss + shmem, GB
disk_gib() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
epochs_of() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
alive() { [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
rm -f $END
p=$(pin_problems); [ -z "$p" ] || fail "pins:$p"
# the main REGAUDIT reading, when it exists, must have chosen this arm (a replica / fresh folds of another arm would be wasted)
F1_SEEN=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('F1', {}).get('arm', '-'))" $O/read.json 2> /dev/null || echo none)
[ "$F1_SEEN" = none ] || [ "$F1_SEEN" = "$ARM" ] || fail "read.json chose F1 arm $F1_SEEN, not $ARM"
eval "$SCORE_ARM_SRC"          # score_arm <arm>: score_gpu.sh's function, verbatim
say "f2_arm PID $$ start: F1 arm $ARM -> replica $A2 ($EPOCHS epochs): $F2CMD"
MINE="REGAUDIT f2_arm PID $$ "
own_prio() { grep -q "$MINE" $PRIO 2> /dev/null; }
claim_prio() { ( set -C; echo "$MINE($(date -u +%FT%TZ)): F2 replica $A2 (training ~1 h, then fold-0 scoring)" > $PRIO ) 2> /dev/null; }
trap 'own_prio && rm -f $PRIO' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
exec 9> $LOCK
HELD=0
acquire_gpu() {   # own priority file (created atomically when absent), then the lock; gives way if the file is not ours after flock
  local n=0
  while true; do
    if ! own_prio; then
      until claim_prio; do
        [ $((n % 120)) -eq 0 ] && say "waiting for the priority file to clear: $(head -c 160 $PRIO 2> /dev/null)"
        n=$((n + 1)); sleep 5
      done
      say "priority file claimed"
    fi
    flock 9
    own_prio && break
    flock -u 9; say "the priority file is not ours after taking the lock: giving way"
  done
  HELD=1; say "GPU lock held (GPU free $(free_mib) MiB, rss + shmem $(mem_gb) GB, disk $(disk_gib) GiB)"
}
room_ok() { [ $(( $(mem_gb) + $1 )) -le $MEM_LIMIT_GB ] && [ "$(disk_gib)" -ge $2 ] && [ "$(free_mib)" -ge $3 ]; }
wait_room() {   # $1 peak GB, $2 min free disk GiB, $3 min free GPU MiB, $4 label: returns with the lock held and room
  local n=0
  while true; do
    if room_ok $1 $2 $3; then
      [ $HELD -eq 1 ] && return 0
      acquire_gpu; n=0; continue
    fi
    [ $((n % 20)) -eq 0 ] && say "$4: waiting (rss + shmem $(mem_gb) GB + $1 <= $MEM_LIMIT_GB; disk $(disk_gib) GiB >= $2; GPU free $(free_mib) MiB >= $3)"
    n=$((n + 1)); sleep 15
    if [ $HELD -eq 1 ] && [ $n -ge 60 ]; then flock -u 9; HELD=0; n=0; say "$4: 15 min waiting with the lock held: lock released (priority file kept)"; fi
  done
}
acquire_gpu
# ---- training (seed 4321), resumable
rd=$(cat $O/runs/$A2.rundir 2> /dev/null || true)
if [ -n "$rd" ] && [ "$(epochs_of $rd)" -ge $EPOCHS ]; then
  say "$A2: trained earlier ($rd)"
else
  wait_room $TRAIN_PEAK_GB 12 7000 "$A2 training"
  if [ -n "$rd" ]; then
    say "$A2: resume $rd"
    env CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY $W/scripts/train_forward.py --resume $rd >> $TLOG 2>&1 &
  else
    say "$A2: start ($F2CMD)"
    env CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY $W/scripts/train_forward.py $F2CMD > $TLOG 2>&1 &
  fi
  TPID=$!; peak=0; n=0
  while alive $TPID; do
    if [ -z "$rd" ]; then
      r=$(grep -m1 '^Run directory:' $TLOG 2> /dev/null | sed 's/^Run directory: //')
      if [ -n "$r" ]; then rd=$r; echo "$rd" > $O/runs/$A2.rundir; say "$A2: run directory $rd"; fi
    fi
    h=$(awk '/^VmHWM:/{print $2}' /proc/$TPID/status 2> /dev/null); [ -n "$h" ] && [ "$h" -gt $peak ] && peak=$h
    [ $((n % 240)) -eq 0 ] && say "$A2: training PID $TPID; $(grep -c '^epoch ' $TLOG 2> /dev/null) epoch lines; peak RSS so far $((peak / 1024)) MiB"
    n=$((n + 1)); sleep 15
  done
  wait $TPID; rc=$?
  say "$A2: training exited rc $rc; peak RSS $((peak / 1024)) MiB (VmHWM, sampled every 15 s)"
  [ -n "$rd" ] || { rd=$(grep -m1 '^Run directory:' $TLOG | sed 's/^Run directory: //'); [ -n "$rd" ] && echo "$rd" > $O/runs/$A2.rundir; }
fi
[ -n "$rd" ] && [ "$(epochs_of $rd)" -ge $EPOCHS ] || fail "$A2 did not finish $EPOCHS epochs ($rd)"
if [ -f $rd/last.pt ]; then
  sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt
  printf '%s AZ\tREGAUDIT f2_arm: deleted %s/last.pt (%s; resume state of the finished F2 replica %s; best.pt kept)\n' \
    "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$rd" "$sz" "$A2" >> $R/deletions.log
  say "$A2: deleted $rd/last.pt ($sz; deletions.log)"
fi
# ---- fold-0 scoring by score_gpu.sh's score_arm (forward_cv_dev.py, RA_DEVICE=cuda) -> scores_gpu/<arm>-s4321/
wait_room $SCORE_PEAK_GB 11 4000 "$A2 scoring"
say "$A2: scoring start (rss + shmem $(mem_gb) GB)"
score_arm $A2 || fail "$A2 scoring"
[ -f $O/scores_gpu/$A2/scores.parquet ] && [ -f $O/scores_gpu/$A2/provenance.json ] || fail "$A2: scores / provenance missing"
flock -u 9; HELD=0; say "GPU lock released"
echo "SCORE_DONE $A2 gpu $(date -u +%FT%TZ)" > $END
say "SCORE_DONE $A2 (scores_gpu/$A2; next: read_ra.py --f2 --scores-set scores_gpu)"
