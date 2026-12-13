#!/bin/bash
# TUNE-1206 wave 2 driver (registration runs/probes/tune1206/registration.md, frozen first 5,289 bytes sha256 b287b1d4...; appendix R:
# the conditional arms opened by the REGAUDIT reading; appendix B = this wave's execution record). Branch tune1206w2, /root/wt-tune2.
# Arms (fold 0, seed 1234, full length; each scored at its LAST epoch, the EMA arms with ema.pt: registration section 1):
#   MLP = REGAUDIT's L24 command (scripts/probes/regaudit/train_arms.sh CMD[L24], evaluated from the pinned copy) with one change:
#     ML48 = --epochs 48; MD0 = --dropout 0; MC = --sched constant --lr 1e-3 --ema-decay 0.9995 (reads ema.pt);
#     MS2 = + --struct-cap 30; MS3 = + --struct-power 1. Trainer: /root/wt-tune2/scripts/train_forward.py (new switches; defaults =
#     regaudit's 9d509591). Scorer: forward_cv_dev.py (RA_DEVICE=cuda; the byte-identical copy in this worktree, sha 2532b836...).
#   GNN = wave 1's GC1 command (--init runs/probes/upstream_f0/gnnlong/models/l24 --lr 0.0005 --batch-size 512 --epochs 8 --seed
#     1234) via train_wrap_t2.py with one change: GC2 = --sched constant --lr 0.0003 --ema-decay 0.9998 (reads ema.pt); GC4 =
#     --encoder-dropout 0. Scorer: scripts/probes/gnnlong5f/fwd_score_fold.py (its gates).
# Order: (1) wait until wave 1 is over (WAVE1_END exists or its driver PID 2981966 is gone); (2) the GPU: priority file claimed
# atomically when absent (content "TUNE1206W2 PID <pid> ..."; the EXIT trap removes it only while it is ours; a foreign file = wait),
# then /tmp/casmi_gpu.lock; (3) SMOKE (task step 2, GPU part) before any arm, one process at a time, each under treepeak.py and
# traj_wrap.py (per-step lr and loss), --max-steps 200: zA / zA2 = the old trainer (byte copy of 9d509591) and zB = the new one on
# the L24 command; gA / gA2 / gB the same on GC1's command (GNN wrapper); MD0, MC, MS2, MS3, GC2, GC4 on their own commands (ML48's
# smoke = zB); MC: tune_ckpt final --ema -> forward_cv_dev.py --max-queries 20 -> read_tune2.py --probe must refuse for rows only;
# GC2: final --ema -> fwd_score_fold.py --sample-bases 20 -> probe must refuse for rows only; report only: --all-structures (fold
# -1, 50 steps); smoke_gate2.py -> w2/smoke/smoke2.json; on failure WAVE2_END = "FAIL smoke ..." and stop. Each smoke run's
# checkpoints are deleted as soon as it has served (deletions.log). (4) Arms one at a time (registration appendix R2-1), in the order
# ML48, MS2, MD0, MC -> GC2 -> GC4 -> MS3: train -> last epoch (tune_ckpt final; --ema for MC / GC2) into runs/probes/tune1206/final/
# <arm>/ -> scored on every fold-0 row into runs/probes/tune1206/scores/<arm>/ (+ provenance.json) -> read_tune2.py --probe -> last.pt
# deleted (deletions.log) -> the next arm; per-arm status in w2/status/<arm> (TRAINING / SCORED / SKIPPED / FAILED).
# No new training starts after 12-07 09:30 AZ (16:30Z; R2-3), checked in every wait before a training or a smoke step: such arms are
# SKIPPED (time) and logged (a cutoff passing during the smoke ends the wave with every arm SKIPPED time).
# Room before each process: cgroup total_rss + total_shmem + the process's measured peak (smoke2.json) <= 115 GB; free disk minus the
# remaining reservations of the running arms >= 10 GB + this arm's reservation (under disk pressure the report-only ema.pt of
# finished non-EMA wave-2 arms is deleted first, logged); free GPU memory per the smoke. After 15 min of waiting with no own GPU
# process, the lock AND the priority file are released and the driver queues again once there is room (R2-2).
# Courtesy (R2-2): before each new training or scoring the loop "courtesy -> wait for room -> back to courtesy if the S_g5 build has
# begun"; the build is on when TREES_DONE is in its train2.log, no RANKS_DONE / RANKS_FAIL exists, and its driver (2943461) is alive
# or the priority file is the S_g5 build watcher's; during it nothing new starts and, with no own GPU process, the lock and the
# priority file are given up until it is over (the waits notice it too).
# Checkpoints (R2-6): an abandoned run's best / last / ema.pt (an interrupted EMA arm retrained, a failed arm, an arm skipped after an
# incomplete training) are deleted (deletions.log); final/<arm> and scores are kept. After an arm's probe ACCEPT its last.pt is deleted
# and, when the free disk is then below 14.5 GB, also its run's best.pt and ema.pt (the scored weights stay in final/<arm>).
# Re-runnable: smoke passed -> skipped; trained arms not retrained (an interrupted non-EMA arm resumes from last.pt, an interrupted EMA
# arm is retrained from scratch: --resume does not restore the EMA); finals / scores / probes kept.
# End marker runs/probes/tune1206/WAVE2_END: "WAVE2_DONE <UTC> scored: ...; skipped: ...; failed: ..." or "FAIL <reason> (<UTC>)".
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-tune2/scripts/probes/tune1206/tune_wave2.sh \
#       > runs/probes/tune1206/w2/logs/driver.out 2>&1 < /dev/null &
#   bash tune_wave2.sh --check      # pins and the expanded commands (nothing runs)
set -u
MODE=${1:-run}
R=/root/Enveda-CASMI-2026; W2=/root/wt-tune2; PY=$R/.venv/bin/python
T=$R/runs/probes/tune1206; O=$T/w2; L=$O/logs/driver.log; END=$T/WAVE2_END; SM=$O/smoke; ST=$O/status
H=$W2/scripts/probes/tune1206
TRAINER=$W2/scripts/train_forward.py; OLDTR=$H/old9d5/train_forward.py; WRAP=$H/train_wrap_t2.py; TRAJ=$H/traj_wrap.py
RADRV=$W2/scripts/probes/regaudit/train_arms.sh
MSC=$W2/scripts/probes/regaudit/forward_cv_dev.py; GSC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
CK=$H/tune_ckpt.py; TP=$H/treepeak.py; RD=$H/read_tune2.py; GATE=$H/smoke_gate2.py; CHK=$O/check_switches.json
S2=$R/runs/probes/ffadd/s2; S2DRV=2943461; W1DRV=2981966; W1END=$T/WAVE1_END; W1SMOKE=$T/smoke/smoke.json
PRIO=/tmp/casmi_gpu_priority; LOCK=/tmp/casmi_gpu.lock
MEM_LIMIT_GB=115; DISK_FLOOR_GB=10
KEEP_RUN_CKPT_MIN_GB=14.5   # R2-6: below this free disk after an arm's probe ACCEPT, its run's best.pt / ema.pt are deleted too (10 + 2.2 + 2.3)
CUTOFF_UTC=2026-12-07T16:30:00Z    # 12-07 09:30 AZ (registration appendix R2-3)
PIN_FROZEN=b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275    # registration.md, first 5,289 bytes
PIN_TRAINER=c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451    # wave-2 train_forward.py (CPU check passed on it)
PIN_OLDTR=9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6     # regaudit train_forward.py (byte copy)
PIN_WRAP=20784b8e4942e4e3e2ea5876740b0b8ef24a6ec2b4189b248614b636e264fd55       # train_wrap_t2.py
PIN_TRAJ=9e296c5c2f9a8135f3ef8da82df010e17d5dcb88abe67efd6f96bd1a607ba08c       # traj_wrap.py
PIN_RADRV=8975f04bb77730dac00af17fae269f43f7de4927b18cbac791193fc7975aa3c2      # REGAUDIT train_arms.sh (its CMD[L24])
PIN_MSC=2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8       # forward_cv_dev.py
PIN_GSC=86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870       # fwd_score_fold.py
PIN_CK=afc320210cd7eb7aecc1594f057be7fd18f330fb23f9b79be33d7e8804579c9c        # tune_ckpt.py (wave 1's)
PIN_TP=2830352ad6774aef00d9f0d4af7252359bed741db0e3564ddbe137bb308bfc87        # treepeak.py (wave 1's)
PIN_RD=81bd4f4cee12768422521d1f00756de2c52d7be2aee5a93af21adf6722d50ae5         # read_tune2.py (registration appendix R2-5)
PIN_GATE=f8df6afcf2ccff6764a63a2eab07815800c83069e3b9263de1ec1a683d993d11       # smoke_gate2.py (registration appendix R2-4)
sha() { sha256sum "$1" | cut -d' ' -f1; }
# REGAUDIT's command table, evaluated as wave 1 does (the pinned driver's own assignment lines)
eval "$(grep -E '^(MLP_BASE=|declare -A CMD|L24B=|CMD\[)' "$RADRV")"
L24CMD=${CMD[L24]}
unset CMD EP NEED
declare -A CMD EP KIND READS_EMA RES SMK
GC1CMD="--init runs/probes/upstream_f0/gnnlong/models/l24 --lr 0.0005 --batch-size 512 --epochs 8 --seed 1234"
CMD[ML48]="${L24CMD/--epochs 24/--epochs 48}"
CMD[MD0]="${L24CMD/--dropout 0.1/--dropout 0}"
MCB="${L24CMD/--ema-decay 0.999/--ema-decay 0.9995}"
CMD[MC]="${MCB/--lr 0.001/--lr 1e-3} --sched constant"
CMD[MS2]="$L24CMD --struct-cap 30"
CMD[MS3]="$L24CMD --struct-power 1"
CMD[GC2]="${GC1CMD/--lr 0.0005/--lr 0.0003} --sched constant --ema-decay 0.9998"
CMD[GC4]="$GC1CMD --encoder-dropout 0"
for a in ML48 MD0 MC MS2 MS3; do KIND[$a]=mlp; EP[$a]=24; READS_EMA[$a]=0; RES[$a]=2.4; done
for a in GC2 GC4; do KIND[$a]=gnn; EP[$a]=8; READS_EMA[$a]=0; RES[$a]=2.3; done
# disk reservations (GB): MLP last.pt .9 + best.pt .3 + ema.pt .3 + final .3; GNN last.pt 1.05 + best.pt .35 + final .35 (+ ema.pt .35)
EP[ML48]=48; READS_EMA[MC]=1; READS_EMA[GC2]=1; RES[GC2]=2.7   # appendix B supplement 2: + 0.5 GB each (scoring needs 10.5 GB free)
ARMS_ORDER="ML48 MS2 MD0 MC GC2 GC4 MS3"   # registration appendix R2-1: one arm at a time, in this order
SMOKE_L24="$L24CMD --max-steps 200"
SMOKE_GC1="$GC1CMD --max-steps 200"
for a in MD0 MC MS2 MS3 GC2 GC4; do SMK[$a]="${CMD[$a]} --max-steps 200"; done
SMOKE_ALL="${MLP_BASE/--fold 0/--fold -1} --epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999 --max-steps 50 --all-structures"
MLP_ENV="PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
count() { grep -o -- "$1" <<< "$2" | wc -l; }
pin_problems() {
  local p=""
  [ "$(head -c 5289 $T/registration.md | sha256sum | cut -d' ' -f1)" = $PIN_FROZEN ] || p="$p registration-frozen-prefix"
  [ "$(sha $TRAINER)" = $PIN_TRAINER ] || p="$p train_forward.py"
  [ "$(sha $OLDTR)" = $PIN_OLDTR ] || p="$p old-trainer-copy"
  [ "$(sha $WRAP)" = $PIN_WRAP ] || p="$p train_wrap_t2.py"
  [ "$(sha $TRAJ)" = $PIN_TRAJ ] || p="$p traj_wrap.py"
  [ "$(sha $RADRV)" = $PIN_RADRV ] || p="$p train_arms.sh"
  [ "$(sha $MSC)" = $PIN_MSC ] || p="$p forward_cv_dev.py"
  [ "$(sha $GSC)" = $PIN_GSC ] || p="$p fwd_score_fold.py"
  [ "$(sha $CK)" = $PIN_CK ] || p="$p tune_ckpt.py"
  [ "$(sha $TP)" = $PIN_TP ] || p="$p treepeak.py"
  [ "$(sha $RD)" = $PIN_RD ] || p="$p read_tune2.py"
  [ "$(sha $GATE)" = $PIN_GATE ] || p="$p smoke_gate2.py"
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('pass') is True and d.get('new_trainer_sha256') == sys.argv[2] else 1)" \
    $CHK $PIN_TRAINER 2> /dev/null || p="$p cpu-check(check_switches.json)"
  [[ "$L24CMD" == *"--epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999" ]] || p="$p L24-command"
  for pat in "--epochs 24" "--dropout 0.1" "--ema-decay 0.999" "--lr 0.001"; do [ "$(count "$pat" "$L24CMD")" -eq 1 ] || p="$p L24:$pat"; done
  [ "$(count "--lr 0.0005" "$GC1CMD")" -eq 1 ] || p="$p GC1:lr"
  [[ "${CMD[ML48]}" == *"--epochs 48"* && "${CMD[ML48]}" != *"--epochs 24"* ]] || p="$p ML48"
  [[ "${CMD[MD0]}" == *"--dropout 0 "* && "${CMD[MD0]}" != *"--dropout 0.1"* ]] || p="$p MD0"
  [[ "${CMD[MC]}" == *"--ema-decay 0.9995"* && "${CMD[MC]}" == *"--lr 1e-3"* && "${CMD[MC]}" != *"--lr 0.001"* ]] || p="$p MC"
  [[ "${CMD[GC2]}" == *"--lr 0.0003"* && "${CMD[GC2]}" != *"--lr 0.0005"* ]] || p="$p GC2"
  echo "$p"
}
if [ "$MODE" = --check ]; then
  for a in $ARMS_ORDER; do echo "$a (${KIND[$a]}, ${EP[$a]} epochs, reads EMA ${READS_EMA[$a]}, disk reservation ${RES[$a]} GB): ${CMD[$a]}"; done
  echo "smoke L24: $SMOKE_L24"; echo "smoke GC1: $SMOKE_GC1"; for a in MD0 MC MS2 MS3 GC2 GC4; do echo "smoke $a: ${SMK[$a]}"; done
  echo "smoke ALL (report only): $SMOKE_ALL"
  echo "order (one arm at a time, R2-1): $ARMS_ORDER; no new training after $CUTOFF_UTC = $(TZ=America/Phoenix date -d $CUTOFF_UTC '+%m-%d %H:%M') AZ (R2-3); run best.pt / ema.pt deleted after the probe ACCEPT below $KEEP_RUN_CKPT_MIN_GB GB free (R2-6)"
  p=$(pin_problems); echo "pins: ${p:-all ok}"; [ -z "$p" ]; exit $?
fi
mkdir -p $O/logs $O/runs $O/fwdcv $SM/runs $SM/fwdcv $ST $T/runs $T/final $T/scores
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
disk_gb() { df -B1 --output=avail / | tail -1 | awk '{printf "%.1f", $1/1e9}'; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
last_epoch() { [ -f $1/history.json ] || { echo -9; return; }; $PY -c "import json,sys; h=json.load(open(sys.argv[1])); print(max([int(r['epoch']) for r in h] or [-9]))" $1/history.json; }
before_cutoff() { [ "$(date -u +%s)" -lt "$(date -u -d $CUTOFF_UTC +%s)" ]; }
status() { echo "$2 ($(date -u +%FT%TZ))" > $ST/$1; say "$1: status $2"; }
delete_logged() {   # $1 file, $2 reason
  [ -f "$1" ] || return 0
  local sz lk; sz=$(du -h "$1" | cut -f1); lk=$(stat -c %h "$1"); rm -f "$1"
  printf '%s AZ\tTUNE1206W2 driver: deleted %s (%s, links %s; %s)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$1" "$sz" "$lk" "$2" >> $R/deletions.log
}
FAILS=""
fail() { say "FAIL $*"; release_gpu; echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
if [ -f $O/logs/driver.pid ]; then o=$(cat $O/logs/driver.pid); if [ "$o" != $$ ] && alive $o && grep -q tune_wave2.sh /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $O/logs/driver.pid
rm -f $END
MINE="TUNE1206W2 PID $$ "
own_prio() { grep -q "$MINE" $PRIO 2> /dev/null; }
claim_prio() { ( set -C; echo "$MINE($(date -u +%FT%TZ)): TUNE-1206 wave 2 (smoke ~35 min; ML48 MS2 MD0 MC GC2 GC4 MS3 one at a time; ~5 GPU h; no new training after 09:30 AZ)" > $PRIO ) 2> /dev/null; }
trap 'own_prio && rm -f $PRIO' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
exec 9> $LOCK
HELD=0
p=$(pin_problems); [ -z "$p" ] || fail "pins:$p"
say "driver PID $$ start; pins ok; trainer $(sha $TRAINER | cut -c1-16), reader $(sha $RD | cut -c1-16), gate $(sha $GATE | cut -c1-16)"
for a in $ARMS_ORDER; do say "  $a: ${CMD[$a]}"; done
acquire_gpu() {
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
  HELD=1; say "GPU lock held (GPU free $(free_mib) MiB, rss + shmem $(mem_gb) GB, disk $(disk_gb) GB)"
}
release_gpu() { [ $HELD -eq 1 ] && { flock -u 9; HELD=0; say "GPU lock released"; }; own_prio && rm -f $PRIO && say "priority file removed"; return 0; }
declare -A TPID
own_gpu_procs() { local a n=0; for a in "${!TPID[@]}"; do alive ${TPID[$a]} && n=$((n + 1)); done; echo $n; }
reserved_gb() {   # remaining disk reservations of the running arms: max(0, reservation - (run dir + final dir))
  local a rd used tot=0
  for a in "${!TPID[@]}"; do
    alive ${TPID[$a]} || continue
    rd=$(cat $T/runs/$a.rundir 2> /dev/null || true)
    used=$(du -sb ${rd:-/nonexistent} $T/final/$a 2> /dev/null | awk '{s += $1} END {printf "%.2f", s / 1e9}')
    tot=$(awk -v t=$tot -v r=${RES[$a]} -v u=${used:-0} 'BEGIN {x = r - u; if (x < 0) x = 0; printf "%.2f", t + x}')
  done
  echo $tot
}
disk_ok() { awk -v f=$(disk_gb) -v r=$(reserved_gb) -v n=$1 -v fl=$DISK_FLOOR_GB 'BEGIN {exit !(f - r >= fl + n)}'; }
free_reportonly_ema() {   # disk pressure: the report-only EMA copies of finished non-EMA wave-2 arms (never read by TUNE)
  local a rd
  for a in ML48 MD0 MS2 MS3; do
    grep -q '^SCORED' $ST/$a 2> /dev/null || continue
    rd=$(cat $T/runs/$a.rundir 2> /dev/null) || continue
    [ -f $rd/ema.pt ] || continue
    delete_logged $rd/ema.pt "report-only EMA copy of the finished arm $a under disk pressure; its last epoch is in final/$a"
    say "$a: deleted the report-only $rd/ema.pt (disk pressure; deletions.log)"
  done
}
room_ok() { [ $(( $(mem_gb) + $1 )) -le $MEM_LIMIT_GB ] && disk_ok $2 && [ "$(free_mib)" -ge $3 ]; }
# the S_g5 build (registration appendix R2-2): TREES_DONE in its train2.log, no RANKS_DONE / RANKS_FAIL, and its driver alive or the
# priority file the S_g5 build watcher's (runs/probes/ffadd/s2/watch/build_prio_watch.sh writes "S_g5 build watcher PID <pid> ...")
sg5_build_on() { grep -q TREES_DONE $S2/logs/train2.log 2> /dev/null && [ ! -f $S2/RANKS_DONE ] && [ ! -f $S2/RANKS_FAIL ] \
  && { alive $S2DRV || grep -q '^S_g5 build watcher' $PRIO 2> /dev/null; }; }
give_way() {   # $1 label, $2 why: with no own GPU process, the lock and the priority file are released (queued again later)
  if [ "$(own_gpu_procs)" -eq 0 ] && { [ $HELD -eq 1 ] || own_prio; }; then say "$1: $2: lock and priority file released"; release_gpu; fi
  return 0
}
courtesy() {   # $1 label, $2 1 = before a training / smoke step (the cutoff applies) -> 0 (build off), 3 (the cutoff passed during it)
  sg5_build_on || return 0
  say "$1: S_g5 build in progress (TREES_DONE, no RANKS_*): nothing new starts until it is over"
  while sg5_build_on; do
    give_way "$1" "no own GPU process during the S_g5 build"
    if [ "${2:-0}" = 1 ] && ! before_cutoff; then say "$1: the 09:30 AZ cutoff passed during the S_g5 build"; return 3; fi
    sleep 60
  done
  say "$1: S_g5 build over"
  return 0
}
wait_room() {   # $1 peak GB, $2 disk GB needed above the floor, $3 free GPU MiB, $4 label, $5 1 = training / smoke (the cutoff applies)
  # -> 0 = room and the lock held; 3 = the cutoff passed ($5 = 1); 4 = the S_g5 build is on (the caller goes back to courtesy)
  local n=0
  while true; do
    if [ "${5:-0}" = 1 ] && ! before_cutoff; then say "$4: the 09:30 AZ cutoff passed while waiting"; return 3; fi
    sg5_build_on && return 4
    if room_ok $1 $2 $3; then
      [ $HELD -eq 1 ] && return 0
      acquire_gpu; n=0; continue
    fi
    disk_ok $2 || free_reportonly_ema
    [ $((n % 20)) -eq 0 ] && say "$4: waiting (rss + shmem $(mem_gb) GB + $1 <= $MEM_LIMIT_GB; disk $(disk_gb) GB - running reservations $(reserved_gb) GB >= $DISK_FLOOR_GB + $2; GPU free $(free_mib) MiB >= $3)"
    n=$((n + 1)); sleep 15
    if [ $n -ge 60 ]; then give_way "$4" "15 min waiting for room with no own GPU process (queueing again once there is room)"; n=0; fi
  done
}
prepare() {   # R2-2 loop: courtesy -> wait for room -> back to courtesy if the S_g5 build has begun. $1-$4 as wait_room, $5 1 = training /
  # smoke (the cutoff applies) -> 0 with room and the lock held (build off), 3 = the cutoff passed
  local rc
  while true; do
    courtesy "$4" "${5:-0}" || return 3
    rc=0; wait_room "$1" "$2" "$3" "$4" "${5:-0}" || rc=$?
    case $rc in
      0) sg5_build_on || return 0; say "$4: the S_g5 build is on: back to courtesy" ;;
      4) say "$4: the S_g5 build began while waiting: back to courtesy" ;;
      *) return $rc ;;
    esac
  done
}
drop_ckpts() {   # $1 run dir, $2 reason: an abandoned run's checkpoints deleted (R2-6; config, history and logs kept)
  local f
  [ -n "${1:-}" ] && [ -d "$1" ] || return 0
  for f in last.pt best.pt ema.pt; do [ -f $1/$f ] && { delete_logged $1/$f "$2"; say "deleted $1/$f ($2; deletions.log)"; }; done
  return 0
}
skip_all_time() {   # $1 why: every arm SKIPPED time, WAVE2_DONE written, exit (smoke EMA weights left over are deleted, logged)
  local a
  for a in MC GC2; do delete_logged $SM/final_$a/best.pt "smoke EMA weights left by a smoke ended at the 09:30 AZ cutoff"; done
  for a in $ARMS_ORDER; do status $a "SKIPPED time ($1; no training)"; done
  release_gpu
  say "WAVE2_DONE: every arm skipped (time: $1)"
  echo "WAVE2_DONE $(date -u +%FT%TZ) scored: none; skipped: $ARMS_ORDER (time); failed: none" > $END; exit 0
}
rundir_from_log() { grep -m1 'Run directory:' $1 2> /dev/null | sed 's/^.*Run directory: //'; }
# ---------------------------------------------------------------- (1) wave 1 first
n=0
until [ -f $W1END ] || ! alive $W1DRV; do
  [ $((n % 30)) -eq 0 ] && say "waiting for wave 1 (WAVE1_END: none; driver $W1DRV alive)"
  n=$((n + 1)); sleep 60
done
say "wave 1 over: WAVE1_END = $(cat $W1END 2> /dev/null || echo 'none (driver gone)')"
before_cutoff || skip_all_time "wave 1 ended after 12-07 09:30 AZ; no smoke"
# ---------------------------------------------------------------- (2)-(3) smoke
CKS=0
[ -f $W1SMOKE ] && CKS=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['decisions']['ckpt'])" $W1SMOKE 2> /dev/null || echo 0)
smoke_ok() { [ -f $SM/smoke2.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] is True else 1)" $SM/smoke2.json; }
drop_run() {   # $1 log of a smoke run: delete its checkpoints (the run has served)
  local rd f; rd=$(rundir_from_log $1)
  [ -n "$rd" ] || return 0
  for f in best.pt last.pt ema.pt; do delete_logged $rd/$f "smoke checkpoint, served (trajectory, log, config kept)"; done
}
mlp_smoke() {   # $1 name, $2 trainer, $3 args
  prepare 16 2 7000 "smoke $1" 1 || skip_all_time "the 12-07 09:30 AZ cutoff passed during the smoke (before smoke $1)"
  say "smoke $1: $(basename $(dirname $2))/$(basename $2) $3"
  env $MLP_ENV CASMI_RUNS_DIR=$SM/runs T2_TRAJ=$SM/$1.jsonl $PY $TP --out $SM/peak_$1.json -- $PY $TRAJ $2 $3 > $O/logs/smoke_$1.log 2>&1
  echo $? > $SM/$1.rc
  say "smoke $1: rc $(cat $SM/$1.rc) ($(rundir_from_log $O/logs/smoke_$1.log))"
}
gnn_smoke() {   # $1 name, $2 trainer, $3 args, $4 GNNLONG_CKPT
  prepare 20 2 11775 "smoke $1" 1 || skip_all_time "the 12-07 09:30 AZ cutoff passed during the smoke (before smoke $1)"
  say "smoke $1: $(basename $(dirname $2))/$(basename $2) $3 (GNNLONG_CKPT=$4)"
  env CASMI_RUNS_DIR=$SM/runs T2_TRAJ=$SM/$1.jsonl T2_TRAINER=$2 GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$4 OMP_NUM_THREADS=4 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $TP --out $SM/peak_$1.json -- $PY $TRAJ $WRAP $3 > $O/logs/smoke_$1.log 2>&1
  echo $? > $SM/$1.rc
  say "smoke $1: rc $(cat $SM/$1.rc) ($(rundir_from_log $O/logs/smoke_$1.log))"
}
oom() { grep -qE 'OutOfMemoryError|CUDA out of memory' $O/logs/smoke_$1.log; }
score_mlp() {   # $1 label, $2 scored dir, $3 scores dir, $4 log, $5 peak json, $6 extra args; forward_cv_dev.py on the GPU -> $3
  local r rc
  env RA_DEVICE=cuda CASMI_RUNS_DIR=$O/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
    $PY $TP --out $5 -- $PY $MSC --models 0=$2 --folds 0 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z $6 > $4 2>&1
  rc=$?
  r=$(grep 'Run directory' $4 | tail -1 | awk '{print $3}')
  if [ $rc -ne 0 ] || [ -z "$r" ] || [ ! -f $r/scores.parquet ]; then say "$1: MLP scoring FAILED rc $rc ($(tail -1 $4 | cut -c1-150))"; return 1; fi
  mkdir -p $3 && mv $r/scores.parquet $r/config.json $3/ && rmdir $r
  $PY $CK provenance --arm $1 --scored $2 --scores-dir $3 --scorer $MSC --device cuda >> $4 2>&1 || { say "$1: provenance FAILED"; return 1; }
  say "$1: scored ($(grep -E 'scores; non-finite' $4 | tail -1 | cut -c1-90); peak RSS $($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['peak_tree_rss_gb'])" $5) GB)"
}
score_gnn() {   # $1 label, $2 scored dir, $3 scores dir, $4 log, $5 peak json, $6 extra args; fwd_score_fold.py (its own gates) -> $3
  local rc
  $PY $TP --out $5 -- $PY -I $GSC --fold 0 --run $2 --out $3 --memfrac 0.30 --workers 14 --threads 2 $6 > $4 2>&1
  rc=$?
  if [ $rc -ne 0 ] || [ ! -f $3/scores.parquet ]; then say "$1: GNN scoring FAILED rc $rc ($(tail -1 $4 | cut -c1-150))"; return 1; fi
  $PY $CK provenance --arm $1 --scored $2 --scores-dir $3 --scorer $GSC --device cuda >> $4 2>&1 || { say "$1: provenance FAILED"; return 1; }
  say "$1: scored ($(grep 'done:' $4 | tail -1 | cut -c1-90); peak RSS $($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['peak_tree_rss_gb'])" $5) GB)"
}
if smoke_ok; then
  say "smoke passed earlier ($SM/smoke2.json)"
else
  rm -rf $SM/final_MC $SM/final_GC2 $SM/scores_MC $SM/scores_GC2
  rm -f $SM/*.rc $SM/*.jsonl $SM/smoke2.json $SM/probe_*.json $SM/peak_*.json
  # every smoke step: prepare (courtesy -> room + lock -> courtesy again if the S_g5 build began; the 09:30 AZ cutoff applies)
  # MLP: default equivalence (old, new, old again), then the arms' own commands
  mlp_smoke zA $OLDTR "$SMOKE_L24"; drop_run $O/logs/smoke_zA.log
  mlp_smoke zB $TRAINER "$SMOKE_L24"; drop_run $O/logs/smoke_zB.log
  mlp_smoke zA2 $OLDTR "$SMOKE_L24"; drop_run $O/logs/smoke_zA2.log
  for a in MD0 MS2 MS3; do mlp_smoke $a $TRAINER "${SMK[$a]}"; drop_run $O/logs/smoke_$a.log; done
  mlp_smoke MC $TRAINER "${SMK[MC]}"
  rmc=$(rundir_from_log $O/logs/smoke_MC.log)
  [ -n "$rmc" ] && $PY $CK final --run $rmc --out $SM/final_MC --expect-epoch 0 --ema >> $O/logs/smoke_MC_ckpt.log 2>&1
  drop_run $O/logs/smoke_MC.log
  prepare 54 1 4000 "smoke MC scoring" 1 || skip_all_time "the 12-07 09:30 AZ cutoff passed during the smoke (before the MC smoke scoring)"
  score_mlp MC $SM/final_MC $SM/scores_MC $O/logs/smoke_MC_score.log $SM/peak_MC_score.json "--max-queries 20"; echo $? > $SM/MC_score.rc
  $PY -I $RD --probe $SM/scores_MC --arm MC --smoke > $SM/probe_MC.json 2> $O/logs/smoke_MC_probe.err; echo $? > $SM/MC_probe.rc
  say "smoke MC: scoring rc $(cat $SM/MC_score.rc); probe rc $(cat $SM/MC_probe.rc) (3 = refused, expected)"
  delete_logged $SM/final_MC/best.pt "smoke EMA weights, scored and probed"
  # GNN: default equivalence (once more with GNNLONG_CKPT=1 if any of the three ran out of GPU memory), then the arms
  for z in gA gB gA2; do gnn_smoke $z $([ $z = gB ] && echo $TRAINER || echo $OLDTR) "$SMOKE_GC1" $CKS; drop_run $O/logs/smoke_$z.log; done
  if [ $CKS = 0 ] && { oom gA || oom gB || oom gA2; }; then
    say "smoke GNN: CUDA out of memory with GNNLONG_CKPT=0: the three again with 1"; CKS=1
    for z in gA gB gA2; do mv $O/logs/smoke_$z.log $O/logs/smoke_${z}_ckpt0_oom.log; gnn_smoke $z $([ $z = gB ] && echo $TRAINER || echo $OLDTR) "$SMOKE_GC1" 1; drop_run $O/logs/smoke_$z.log; done
  fi
  gnn_smoke GC4 $TRAINER "${SMK[GC4]}" $CKS
  if [ $CKS = 0 ] && oom GC4; then mv $O/logs/smoke_GC4.log $O/logs/smoke_GC4_ckpt0_oom.log; gnn_smoke GC4 $TRAINER "${SMK[GC4]}" 1; fi
  drop_run $O/logs/smoke_GC4.log
  gnn_smoke GC2 $TRAINER "${SMK[GC2]}" $CKS
  if [ $CKS = 0 ] && oom GC2; then mv $O/logs/smoke_GC2.log $O/logs/smoke_GC2_ckpt0_oom.log; gnn_smoke GC2 $TRAINER "${SMK[GC2]}" 1; fi
  rg2=$(rundir_from_log $O/logs/smoke_GC2.log)
  [ -n "$rg2" ] && $PY $CK final --run $rg2 --out $SM/final_GC2 --expect-epoch 0 --ema >> $O/logs/smoke_GC2_ckpt.log 2>&1
  drop_run $O/logs/smoke_GC2.log
  prepare 24 1 4000 "smoke GC2 scoring" 1 || skip_all_time "the 12-07 09:30 AZ cutoff passed during the smoke (before the GC2 smoke scoring)"
  score_gnn GC2 $SM/final_GC2 $SM/scores_GC2 $O/logs/smoke_GC2_score.log $SM/peak_GC2_score.json "--sample-bases 20"; echo $? > $SM/GC2_score.rc
  $PY -I $RD --probe $SM/scores_GC2 --arm GC2 --smoke > $SM/probe_GC2.json 2> $O/logs/smoke_GC2_probe.err; echo $? > $SM/GC2_probe.rc
  say "smoke GC2: scoring rc $(cat $SM/GC2_score.rc); probe rc $(cat $SM/GC2_probe.rc) (3 = refused, expected)"
  delete_logged $SM/final_GC2/best.pt "smoke EMA weights, scored and probed"
  # report only: --all-structures (fold -1, 50 steps)
  mlp_smoke ALL $TRAINER "$SMOKE_ALL"; drop_run $O/logs/smoke_ALL.log
  $PY -I $GATE --trainer-sha $PIN_TRAINER --ckpt-gnn $CKS > $O/logs/smoke_gate2.log 2>&1
  say "smoke gate: $(tail -1 $O/logs/smoke_gate2.log | cut -c1-300)"
  smoke_ok || fail "smoke (see $O/logs/smoke_gate2.log, $SM/smoke2.json)"
fi
declare -A NEED_T GPU_NEED CKPT
eval "$($PY -c "
import json, sys
d = json.load(open(sys.argv[1]))['decisions']
for a, v in d['need_gb_train'].items(): print(f'NEED_T[{a}]={int(v)}')
for a, v in d['gpu_free_mib'].items(): print(f'GPU_NEED[{a}]={int(v)}')
for a, v in d['ckpt'].items(): print(f'CKPT[{a}]={int(v)}')
print(f\"NEED_MS={int(d['need_gb_score']['mlp'])}; NEED_GS={int(d['need_gb_score']['gnn'])}\")
" $SM/smoke2.json)"
say "smoke decisions: need GB $(for a in $ARMS_ORDER; do printf '%s %s; ' $a ${NEED_T[$a]}; done)GPU MiB $(for a in $ARMS_ORDER; do printf '%s %s; ' $a ${GPU_NEED[$a]}; done)CKPT GC2 ${CKPT[GC2]} GC4 ${CKPT[GC4]}; scoring MLP $NEED_MS GNN $NEED_GS GB"
# ---------------------------------------------------------------- arms
start_train() {   # $1 arm: start / resume its training in the background (TPID); returns 1 when trained earlier, 3 when skipped
  local a=$1 rd log rc
  rd=$(cat $T/runs/$a.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(last_epoch $rd)" -eq $((EP[$a] - 1)) ]; then say "$a: trained earlier ($rd)"; return 1; fi
  if [ -f $T/runs/$a.pid ] && alive $(cat $T/runs/$a.pid) && grep -qE 'train_forward|train_wrap_t2' /proc/$(cat $T/runs/$a.pid)/cmdline 2> /dev/null; then
    TPID[$a]=$(cat $T/runs/$a.pid); say "$a: training of an earlier driver still running (PID ${TPID[$a]}): waiting for it"; return 0
  fi
  if [ -n "$rd" ] && [ "${READS_EMA[$a]}" = 1 ]; then
    say "$a: EMA arm interrupted: a fresh run (--resume does not restore the EMA)"
    drop_ckpts $rd "R2-6: abandoned run of the EMA arm $a (interrupted; retrained from scratch: --resume does not restore the EMA)"
    rm -f $T/runs/$a.rundir; rd=""
  fi
  rc=0; prepare ${NEED_T[$a]} ${RES[$a]} ${GPU_NEED[$a]} "$a training" 1 || rc=$?
  if [ $rc -ne 0 ] || ! before_cutoff; then
    status $a "SKIPPED time (no new training after 12-07 09:30 AZ)"
    drop_ckpts "$rd" "R2-6: abandoned incomplete run of the arm $a (skipped: no new training after 12-07 09:30 AZ)"
    return 3
  fi
  log=$T/logs/train_$a.log
  printf 'trainer %s %s\nwrapper %s %s\n' $TRAINER $(sha $TRAINER) $([ ${KIND[$a]} = gnn ] && echo "$WRAP $(sha $WRAP)" || echo "none -") > $T/runs/$a.trainer
  if [ ${KIND[$a]} = mlp ]; then
    if [ -n "$rd" ]; then say "$a: resume $rd"; env $MLP_ENV CASMI_RUNS_DIR=$T/runs $PY $TP --out $T/logs/peak_train_$a.json -- $PY $TRAINER --resume $rd >> $log 2>&1 &
    else say "$a: start"; env $MLP_ENV CASMI_RUNS_DIR=$T/runs $PY $TP --out $T/logs/peak_train_$a.json -- $PY $TRAINER ${CMD[$a]} > $log 2>&1 &
    fi
  else
    local ck=${GNN_CKPT_OVERRIDE[$a]:-${CKPT[$a]}}
    if [ -n "$rd" ]; then say "$a: resume $rd (GNNLONG_CKPT=$ck)"
      env CASMI_RUNS_DIR=$T/runs T2_TRAINER=$TRAINER GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$ck OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $TP --out $T/logs/peak_train_$a.json -- $PY $WRAP --resume $rd >> $log 2>&1 &
    else say "$a: start (GNNLONG_CKPT=$ck)"
      env CASMI_RUNS_DIR=$T/runs T2_TRAINER=$TRAINER GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$ck OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $TP --out $T/logs/peak_train_$a.json -- $PY $WRAP ${CMD[$a]} > $log 2>&1 &
    fi
  fi
  TPID[$a]=$!; echo ${TPID[$a]} > $T/runs/$a.pid
  status $a "TRAINING (PID ${TPID[$a]})"
  local k r
  for k in $(seq 1 60); do
    [ -f $T/runs/$a.rundir ] && break
    r=$(rundir_from_log $log); [ -n "$r" ] && { echo "$r" > $T/runs/$a.rundir; say "$a: run directory $r (PID ${TPID[$a]})"; break; }
    alive ${TPID[$a]} || break; sleep 5
  done
  return 0
}
declare -A RETRIED GNN_CKPT_OVERRIDE
fail_arm() {   # $1 arm, $2 stage, $3 status text: FAILED; the run's checkpoints are abandoned (R2-6; final/ and scores/ kept)
  local rd; FAILS="$FAILS $1:$2"; status $1 "$3"
  rd=$(cat $T/runs/$1.rundir 2> /dev/null || true)
  if [ "$2" = final ]; then say "$1: final weights failed: the run's checkpoints are kept for inspection (appendix B supplement 2)"; else
  drop_ckpts "$rd" "R2-6: abandoned run of the failed arm $1 ($2); final/$1 and scores/$1 kept where present"; fi
  return 1
}
finish_arm() {   # $1 arm: after its training ended: epochs, final weights, score, probe, delete last.pt (and, low disk, best / ema.pt)
  local a=$1 rd fd sd rc f ema=""
  rd=$(cat $T/runs/$a.rundir 2> /dev/null || rundir_from_log $T/logs/train_$a.log)
  [ -n "$rd" ] && echo "$rd" > $T/runs/$a.rundir
  if [ -z "$rd" ] || [ "$(last_epoch $rd)" -ne $((EP[$a] - 1)) ]; then
    if [ -z "${RETRIED[$a]:-}" ] && [ -n "$rd" ]; then
      RETRIED[$a]=1
      if [ ${KIND[$a]} = gnn ] && grep -qE 'OutOfMemoryError|CUDA out of memory' $T/logs/train_$a.log && [ "${GNN_CKPT_OVERRIDE[$a]:-${CKPT[$a]}}" = 0 ]; then
        GNN_CKPT_OVERRIDE[$a]=1; say "$a: CUDA out of memory with GNNLONG_CKPT=0: again with 1"
      else say "$a: training ended before epoch $((EP[$a] - 1)) (last epoch $(last_epoch $rd)): one more attempt"; fi
      local st=0; start_train $a || st=$?
      [ $st -eq 0 ] && return 2
      return 1
    fi
    fail_arm $a training "FAILED training (last epoch $(last_epoch ${rd:-/nonexistent}))"; return 1
  fi
  fd=$T/final/$a; sd=$T/scores/$a
  [ "${READS_EMA[$a]}" = 1 ] && ema="--ema"
  $PY $CK final --run $rd --out $fd --expect-epoch $((EP[$a] - 1)) $ema >> $T/logs/final_$a.log 2>&1 || { fail_arm $a final "FAILED final weights"; return 1; }
  say "$a: $(tail -1 $T/logs/final_$a.log | cut -c1-200)"
  if [ -f $rd/last.pt ]; then   # appendix B supplement 2 (recheck item 1): training over, final/$a written: free the resume state before scoring
    delete_logged $rd/last.pt "resume state of the finished arm $a, deleted before scoring (TUNE-1206 appendix B supplement 2); its scored weights are final/$a ($([ -n "$ema" ] && echo 'ema.pt' || echo 'last epoch'))"
    say "$a: deleted $rd/last.pt before scoring (deletions.log)"
  fi
  if [ -f $sd/provenance.json ]; then say "$a: scored earlier"; else
    if [ ${KIND[$a]} = mlp ]; then
      prepare $NEED_MS 0.5 4000 "$a scoring" 0; say "$a: scoring (rss + shmem $(mem_gb) GB)"
      score_mlp $a $fd $sd $T/logs/score_$a.log $T/logs/peak_score_$a.json "" || { fail_arm $a scoring "FAILED scoring"; return 1; }
    else
      prepare $NEED_GS 0.5 4000 "$a scoring" 0; say "$a: scoring (rss + shmem $(mem_gb) GB)"
      score_gnn $a $fd $sd $T/logs/score_$a.log $T/logs/peak_score_$a.json "" || { fail_arm $a scoring "FAILED scoring"; return 1; }
    fi
  fi
  $PY -I $RD --probe $sd --arm $a > $sd/probe.json 2> $T/logs/probe_$a.err; rc=$?
  if [ $rc -ne 0 ]; then fail_arm $a probe "FAILED probe (rc $rc; $sd/probe.json)"; return 1; fi
  status $a "SCORED (probe ACCEPT)"
  if [ -f $rd/last.pt ]; then
    delete_logged $rd/last.pt "resume state of the finished arm $a; its scored weights are final/$a ($([ -n "$ema" ] && echo 'ema.pt' || echo 'last epoch'))"
    say "$a: deleted $rd/last.pt (deletions.log)"
  fi
  if awk -v f=$(disk_gb) -v k=$KEEP_RUN_CKPT_MIN_GB 'BEGIN {exit !(f < k)}'; then   # R2-6, by the disk
    for f in best.pt ema.pt; do
      [ -f $rd/$f ] || continue
      delete_logged $rd/$f "R2-6: free disk $(disk_gb) GB < $KEEP_RUN_CKPT_MIN_GB GB after the probe ACCEPT of $a; not read by TUNE; its scored weights stay in final/$a"
      say "$a: deleted $rd/$f (free disk below $KEEP_RUN_CKPT_MIN_GB GB; deletions.log)"
    done
  else say "$a: free disk $(disk_gb) GB >= $KEEP_RUN_CKPT_MIN_GB GB: run's best.pt / ema.pt kept"; fi
  return 0
}
run_arm() {   # registration appendix R2-1: one arm at a time: train -> final -> score -> probe -> last.pt deleted, then the next arm
  local a=$1 st
  st=0; start_train $a || st=$?
  [ $st -eq 3 ] && return 0
  while true; do
    if [ -n "${TPID[$a]:-}" ]; then
      while alive ${TPID[$a]}; do sleep 30; done
      wait ${TPID[$a]} 2> /dev/null; say "$a: training process ended (rc $?)"; unset "TPID[$a]"; rm -f $T/runs/$a.pid
    fi
    st=0; finish_arm $a || st=$?
    [ $st -eq 2 ] || return 0
  done
}
for a in $ARMS_ORDER; do run_arm $a; done
release_gpu
sc=""; sk=""; fl=""
for a in $ARMS_ORDER; do
  case "$(cut -d' ' -f1 $ST/$a 2> /dev/null)" in SCORED) sc="$sc $a" ;; SKIPPED) sk="$sk $a" ;; *) fl="$fl $a" ;; esac
done
say "WAVE2_DONE: scored:${sc:- none}; skipped (time):${sk:- none}; failed:${fl:- none}${FAILS:+ ($FAILS)}; next: the main session's readings (read_tune2.py --family mlp / gnn, once each)"
echo "WAVE2_DONE $(date -u +%FT%TZ) scored:${sc:- none}; skipped:${sk:- none}; failed:${fl:- none}" > $END
