# TUNE-1206 fresh folds 1-4 and finals: shared code of tune_folds.sh and tune_final.sh (branch tune1206folds, /root/wt-tune3;
# registration runs/probes/tune1206/registration.md: frozen first 5,289 bytes sha256 b287b1d4..., section 2 "新鲜折闸", section 3
# S_g6; design research_notes/fable_bottleneck/tune_1206_per_model.md 4.3 "接五折" and 5 E; appendix C = this path's record).
# Sourced (bash reads a sourced file completely before the driver goes on; only definitions here). Not run by itself.
#
# Arms: the fold-0 command tables of the two wave drivers, evaluated from their pinned copies in this worktree (byte-identical to
# the running /root/wt-regaudit / /root/wt-tune2 copies): REGAUDIT train_arms.sh's CMD[L24] (L24CMD), tune_wave1.sh's SHARES /
# GC1CMD / CMD[MS1 MB5 GC1 GC3], tune_wave2.sh's MCB / CMD[ML48 MD0 MC MS2 MS3 GC2 GC4].
#   fold k (1-4): MLP = the arm's command with "--fold 0 " -> "--fold k "; GNN = "--init <fold-0 L24> " -> "--init <fold-k L24> "
#     (runs/fwd_20261203T030137Z / ...030336Z / ...081525Z / ...081915Z: their config.json folds 1 / 2 / 3 / 4, read on 12-07);
#   final: MLP = "--fold 0 " -> "--fold -1 " + " --all-structures"; GNN = "--init <fold-0 L24> " -> "--init runs/fwd_20261203T182200Z "
#     (L24 final: config fold -1, 24 epochs, no --all-structures) + " --all-structures";
#   both: an arm carrying the literal fold-0 share string (MS1, GC3) gets "--pin-lib-shares" in its place (this fold's / the final's own
#     training-row library shares, 5 decimals, the rule that gave the fold-0 string).
#   Trainer: the wave-2 train_forward.py (c9952053..., default-equivalent to regaudit's 9d509591: wave-2 CPU check 136/136 and smoke);
#   GNN through train_wrap_t2.py (20784b8e...) with T2_TRAINER = this worktree's trainer. EMA arms (MC, GC2) are read from ema.pt.
# Review fixes (runs/probes/tune1206/review_folds.md items 3-10, ruling = registration appendix R5; record = appendix C supplement 1):
#   item 4: with the lock not held, the GPU (priority file, lock) is queued for only when a job the loop would start has room (as
#     tune_wave2.sh's wait_room); item 5: a round that starts a scoring starts no training; the reservations (host GB, GPU MiB) of own
#     processes that have not reached their peak count in room_ok (trainings: until their first "epoch N:" line; scorings: the whole
#     run, host = reservation - the process tree's RSS, GPU = reservation - the GNN scorer's logged "GPU peak allocated"); a failed
#     scoring is run once more; item 6: NNRREG = any live process whose command line contains /scripts/probes/nnrreg/nr_driver.sh;
#     item 7: the lock file is not opened before 12-07 09:00 AZ; item 8: a FAILED job's run checkpoints are deleted (deletions.log)
#     while the free disk is below the floor + the largest reservation of this driver's arms; item 10: a priority file whose PID is
#     not alive is stale (taken over, logged; a stale S_g5 build watcher file does not hold the gate); the "Model ... GPU memory"
#     line is looked for only in the part of the training log the new process wrote.
R=/root/Enveda-CASMI-2026; W3=/root/wt-tune3; PY=$R/.venv/bin/python
T=$R/runs/probes/tune1206
H=$W3/scripts/probes/tune1206
TRAINER=$W3/scripts/train_forward.py; WRAP=$H/train_wrap_t2.py
RADRV=$W3/scripts/probes/regaudit/train_arms.sh; WV1=$H/tune_wave1.sh; WV2=$H/tune_wave2.sh
MSC=$W3/scripts/probes/regaudit/forward_cv_dev.py; GSC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
CK=$H/tune_ckpt.py; TP=$H/treepeak.py; CHK=$H/t3_check.py; RD=$H/stoploss_tune.py
PRIO=/tmp/casmi_gpu_priority; LOCK=/tmp/casmi_gpu.lock
S2=$R/runs/probes/ffadd/s2; S2DRV=2943461
NNR=$R/runs/probes/nnrreg; NNR_PAT=/scripts/probes/nnrreg/nr_driver.sh; NNR_LIMIT_UTC=2026-12-07T21:00:00Z     # 12-07 14:00 AZ
LOCK_OPEN_UTC=2026-12-07T16:00:00Z   # 12-07 09:00 AZ (R5-3): before it NNRREG yields to any process holding the lock file open
ARCH_CFG=$R/runs/fwdcv_20261020T132042Z/config.json
INIT0=runs/probes/upstream_f0/gnnlong/models/l24
L24FINAL=runs/fwd_20261203T182200Z
MEM_LIMIT_GB=115; DISK_FLOOR_GB=10; NEED_MS=54; NEED_GS=24
GPU_SCORE_MLP=4000; GPU_SCORE_GNN=7900   # R6: 7,900 >= the scorer cap .30 (7,369 MiB) + CUDA context (recheck item 2)   # free GPU MiB before a scoring: wave 1 measured MLP 1,718 MiB alone; GNN 6,402 MiB (its cap .30 = 7,369)
declare -A L24F L24F_SHA L24F_NLL
L24F[1]=runs/fwd_20261203T030137Z; L24F[2]=runs/fwd_20261203T030336Z; L24F[3]=runs/fwd_20261203T081525Z; L24F[4]=runs/fwd_20261203T081915Z
L24F_SHA[1]=3eb49422757b105dc3bbd137d1c9ae74e6aa5bd1e86934ab449ca46b3e3c181a; L24F_SHA[2]=362da4731813017d14ca7ac778511cd40b0789ac9f0c63ab38fe1fff8fee1b1d
L24F_SHA[3]=2c3b35bd7c57d6d2d76ec5ade55b46f02c6ac12487f1e63db4e19e0f3e05f53d; L24F_SHA[4]=12712cbf26a76f117c4ee6e92ee36d04e510ad1e425208cd656ce3ae0b578dd2
L24F_NLL[1]=3.6180; L24F_NLL[2]=3.6270; L24F_NLL[3]=3.5712; L24F_NLL[4]=3.6164     # the fold's L24 best dev NLL (initial dev NLL +- .001)
L24FINAL_SHA=787589762785d1a9640ee8d839e307cff2c352abe7d3764b48466690d60bdccf
PIN_FROZEN=b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275     # registration.md, first 5,289 bytes
PIN_TRAINER=c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451
PIN_WRAP=20784b8e4942e4e3e2ea5876740b0b8ef24a6ec2b4189b248614b636e264fd55
PIN_RADRV=8975f04bb77730dac00af17fae269f43f7de4927b18cbac791193fc7975aa3c2
PIN_WV1=6e2f912c9ee09e7e0fa2790400469318447370595311e1751b6959c197a93bf8
PIN_WV2=9974b5fcf7277a9e38a48e58466812ab0d40cd2a9126fbf2e7766709b25e4392
PIN_MSC=2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8
PIN_GSC=86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870
PIN_CK=afc320210cd7eb7aecc1594f057be7fd18f330fb23f9b79be33d7e8804579c9c
PIN_TP=2830352ad6774aef00d9f0d4af7252359bed741db0e3564ddbe137bb308bfc87
PIN_ARCH_CFG=436c71c311ceef67c13458eb0668fa3f909649eded67da99355d5604fcbdb5b0
sha() { sha256sum "$1" | cut -d' ' -f1; }
# ---- the fold-0 command tables (as the wave drivers evaluate them)
eval "$(grep -E '^(MLP_BASE=|declare -A CMD|L24B=|CMD\[)' "$RADRV")"
L24CMD=${CMD[L24]}
unset CMD EP NEED
declare -A CMD
eval "$(grep -E '^(SHARES=|GC1CMD=|CMD\[(MS1|MB5|GC1|GC3)\]=)' "$WV1")"
eval "$(grep -E '^(GC1CMD=|MCB=|CMD\[(ML48|MD0|MC|MS2|MS3|GC2|GC4)\]=)' "$WV2")"
MLP_ARMS="MS1 MB5 ML48 MD0 MC MS2 MS3"; GNN_ARMS="GC1 GC3 GC2 GC4"
declare -A KIND EP READS_EMA RES NEED_T GPU_T
for a in $MLP_ARMS; do KIND[$a]=mlp; RES[$a]=2.4; NEED_T[$a]=16; GPU_T[$a]=7000; done
for a in $GNN_ARMS; do KIND[$a]=gnn; RES[$a]=2.3; NEED_T[$a]=20; GPU_T[$a]=11775; done
RES[GC2]=2.7
for a in $MLP_ARMS $GNN_ARMS; do EP[$a]=$(grep -oE -- '--epochs [0-9]+' <<< "${CMD[$a]:-}" | awk '{print $2}'); READS_EMA[$a]=0; done
READS_EMA[MC]=1; READS_EMA[GC2]=1
count() { grep -oF -- "$1" <<< "$2" | wc -l; }
fold_cmd() {   # $1 arm, $2 fold 1-4 -> that fold's training arguments
  local a=$1 k=$2 c=${CMD[$1]}
  if [ "${KIND[$a]}" = mlp ]; then c=${c/--fold 0 /--fold $k }; else c=${c/--init $INIT0 /--init ${L24F[$k]} }; fi
  printf '%s' "${c/--lib-shares $SHARES/--pin-lib-shares}"
}
final_cmd() {  # $1 arm -> its final's training arguments
  local a=$1 c=${CMD[$1]}
  if [ "${KIND[$a]}" = mlp ]; then c="${c/--fold 0 /--fold -1 } --all-structures"; else c="${c/--init $INIT0 /--init $L24FINAL } --all-structures"; fi
  printf '%s' "${c/--lib-shares $SHARES/--pin-lib-shares}"
}
cmd_problems() {   # $1 arm: the fold-0 command has exactly the one token the substitutions replace (and the share string once at most)
  local a=$1 p="" c=${CMD[$1]:-} k f
  [ -n "$c" ] || { echo " $a:no-command"; return; }
  [ -n "${EP[$a]}" ] && [ "$(count "--epochs " "$c")" -eq 1 ] || p="$p $a:epochs"
  if [ "${KIND[$a]}" = mlp ]; then [ "$(count "--fold 0 " "$c")" -eq 1 ] && [ "$(count "--fold " "$c")" -eq 1 ] || p="$p $a:fold"
  else [ "$(count "--init $INIT0 " "$c")" -eq 1 ] && [ "$(count "--init " "$c")" -eq 1 ] || p="$p $a:init"; fi
  [ "$(count "--lib-shares" "$c")" -eq "$(count "--lib-shares $SHARES" "$c")" ] || p="$p $a:lib-shares-not-the-fold-0-string"
  [ "$(count "--lib-shares" "$c")" -le 1 ] || p="$p $a:lib-shares-twice"
  for k in 1 2 3 4; do
    f=$(fold_cmd $a $k)
    if [ "${KIND[$a]}" = mlp ]; then [ "$(count "--fold $k " "$f")" -eq 1 ] && [ "$(count "--fold 0 " "$f")" -eq 0 ] || p="$p $a:f$k"
    else [ "$(count "--init ${L24F[$k]} " "$f")" -eq 1 ] && [ "$(count "--init $INIT0" "$f")" -eq 0 ] || p="$p $a:f$k"; fi
    [ "$(count "--lib-shares" "$f")" -eq 0 ] || p="$p $a:f$k-lib-shares"
  done
  f=$(final_cmd $a)
  [ "$(count "--all-structures" "$f")" -eq 1 ] && [ "$(count "--lib-shares" "$f")" -eq 0 ] || p="$p $a:final"
  if [ "${KIND[$a]}" = mlp ]; then [ "$(count "--fold -1 " "$f")" -eq 1 ] || p="$p $a:final-fold"; else [ "$(count "--init $L24FINAL " "$f")" -eq 1 ] || p="$p $a:final-init"; fi
  echo "$p"
}
pin_problems() {   # code / inputs every run of this path depends on (both drivers)
  local p="" k
  [ "$(head -c 5289 $T/registration.md | sha256sum | cut -d' ' -f1)" = $PIN_FROZEN ] || p="$p registration-frozen-prefix"
  [ "$(sha $TRAINER)" = $PIN_TRAINER ] || p="$p train_forward.py"
  [ "$(sha $WRAP)" = $PIN_WRAP ] || p="$p train_wrap_t2.py"
  [ "$(sha $RADRV)" = $PIN_RADRV ] || p="$p train_arms.sh"
  [ "$(sha $WV1)" = $PIN_WV1 ] || p="$p tune_wave1.sh"
  [ "$(sha $WV2)" = $PIN_WV2 ] || p="$p tune_wave2.sh"
  [ "$(sha $MSC)" = $PIN_MSC ] || p="$p forward_cv_dev.py"
  [ "$(sha $GSC)" = $PIN_GSC ] || p="$p fwd_score_fold.py"
  [ "$(sha $CK)" = $PIN_CK ] || p="$p tune_ckpt.py"
  [ "$(sha $TP)" = $PIN_TP ] || p="$p treepeak.py"
  [ "$(sha $ARCH_CFG)" = $PIN_ARCH_CFG ] || p="$p production-MLP-archive-config"
  [ -n "${PIN_CHK:-}" ] && { [ "$(sha $CHK)" = $PIN_CHK ] || p="$p t3_check.py"; }
  [ -n "${PIN_RD:-}" ] && { [ "$(sha $RD)" = $PIN_RD ] || p="$p stoploss_tune.py"; }
  [ "$L24CMD" = "${MLP_BASE} --epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999" ] || p="$p L24-command"
  echo "$p"
}
init_problems() {   # $1 fold k or "final": the GNN init's config fold and best.pt sha
  local k=$1 p="" d s want
  if [ "$k" = final ]; then d=$L24FINAL; s=$L24FINAL_SHA; want=-1; else d=${L24F[$k]}; s=${L24F_SHA[$k]}; want=$k; fi
  [ "$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['fold'])" $R/$d/config.json 2> /dev/null)" = "$want" ] || p="$p init-$k-fold"
  [ "$(sha $R/$d/best.pt)" = "$s" ] || p="$p init-$k-best.pt"
  echo "$p"
}
# ---- logging, resources
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
disk_gb() { df -B1 --output=avail / | tail -1 | awk '{printf "%.1f", $1/1e9}'; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
tree_rss_gb() {   # $1 PID: the summed RSS (GB) of the process and all its descendants
  ps -e -o pid=,ppid=,rss= 2> /dev/null | awk -v root="$1" '{pp[$1 + 0] = $2 + 0; rs[$1 + 0] = $3 + 0}
    END {for (p in pp) {q = p + 0; n = 0; while (q != root + 0 && (q in pp) && q > 1 && n < 64) {q = pp[q]; n++}; if (q == root + 0) s += rs[p]}
         printf "%.2f", s * 1024 / 1e9}'
}
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
alive_cmd() { alive "$1" && tr '\0' ' ' < /proc/$1/cmdline 2> /dev/null | grep -qF -- "$2"; }   # $1 PID, $2 text of its command line
wait_lock_open() {   # R5-3: a driver started before 12-07 09:00 AZ waits until then before it opens the lock file (fd 9): until 09:00
  # NNRREG yields to any process that holds /tmp/casmi_gpu.lock open (holding or waiting)
  local n=0
  while [ "$(date -u +%s)" -lt "$(date -u -d $LOCK_OPEN_UTC +%s)" ]; do
    [ $((n % 20)) -eq 0 ] && say "before $LOCK_OPEN_UTC (12-07 09:00 AZ, registration appendix R5-3): the lock file is not opened yet"
    n=$((n + 1)); sleep 30
  done
  return 0
}
last_epoch() { [ -f $1/history.json ] || { echo -9; return; }; $PY -c "import json,sys; h=json.load(open(sys.argv[1])); print(max([int(r['epoch']) for r in h] or [-9]))" $1/history.json; }
delete_logged() {   # $1 file, $2 reason
  [ -f "$1" ] || return 0
  local sz lk; sz=$(du -h "$1" | cut -f1); lk=$(stat -c %h "$1"); rm -f "$1"
  printf '%s AZ\tTUNE1206F driver (%s): deleted %s (%s, links %s; %s)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$DRV_NAME" "$1" "$sz" "$lk" "$2" >> $R/deletions.log
}
drop_ckpts() {   # $1 run dir, $2 reason: the run's checkpoints (config, history, vocabulary and logs kept)
  local f
  [ -n "${1:-}" ] && [ -d "$1" ] || return 0
  for f in last.pt best.pt ema.pt; do [ -f $1/$f ] && { delete_logged $1/$f "$2"; say "deleted $1/$f ($2; deletions.log)"; }; done
  return 0
}
# ---- the GPU: priority file (atomic claim "TUNE1206F PID <pid> ...", removed by the EXIT trap only while ours), then the lock
own_prio() { grep -q "$MINE" $PRIO 2> /dev/null; }
claim_prio() { ( set -C; echo "$MINE($(date -u +%FT%TZ)): $PRIO_TEXT" > $PRIO ) 2> /dev/null; }
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }   # $1 the priority file's text -> its first "PID <n>"
prio_live() {   # $1 extended regex the priority file must begin with: present, matching, and its PID alive (a dead owner's file is stale)
  local c p; c=$(cat $PRIO 2> /dev/null) || return 1
  grep -qE "$1" <<< "$c" || return 1
  p=$(prio_pid "$c"); [ -n "$p" ] && alive $p
}
take_stale_prio() {   # review item 10: a priority file whose PID (its first "PID <n>") is not alive is stale: removed (logged) -> 0
  # (a file without a PID, or with a live one, is not touched -> 1)
  local c p
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(prio_pid "$c")
  [ -n "$p" ] || return 1
  alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO || return 1
  say "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"
  return 0
}
HELD=0
acquire_gpu() {
  local n=0
  while true; do
    if ! own_prio; then
      until claim_prio; do
        take_stale_prio && continue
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
# the S_g5 build (as tune_wave2.sh, registration appendix R2-2): TREES_DONE in its train2.log, no RANKS_DONE / RANKS_FAIL, and its
# driver alive or the priority file the S_g5 build watcher's (review item 10: only while the watcher's PID in it is alive)
sg5_build_on() { grep -q TREES_DONE $S2/logs/train2.log 2> /dev/null && [ ! -f $S2/RANKS_DONE ] && [ ! -f $S2/RANKS_FAIL ] \
  && { alive $S2DRV || prio_live '^S_g5 build watcher'; }; }
# NNRREG (task; review item 6, appendix R5-5): this path takes no GPU while NNRREG runs -- no DRIVER_END and a live process whose
# command line contains $NNR_PAT (any PID: the driver may have been restarted) -- until 12-07 14:00 AZ; not applied to the smoke.
# The pattern reaches grep through a pipe, so no process carries it in its own command line (grep cannot match itself).
nnr_driver_alive() { grep -qasF -f <(printf '%s\n' "$NNR_PAT") /proc/[0-9]*/cmdline; }
nnr_open() { [ "${NO_NNR_GATE:-0}" = 1 ] || [ -f $NNR/DRIVER_END ] || ! nnr_driver_alive || [ "$(date -u +%s)" -ge "$(date -u -d $NNR_LIMIT_UTC +%s)" ]; }
gate_reason() { sg5_build_on && { echo "the S_g5 build is on (TREES_DONE, no RANKS_*)"; return; }
  nnr_open || echo "NNRREG not over (no DRIVER_END, a live process running ...$NNR_PAT, before 12-07 14:00 AZ)"; }
# ---- jobs: one job = one training (fold k of an arm, or its final) -> last-epoch weights -> (folds) one scoring -> probe
# state words in $D/status/<job>: PENDING TRAINING TRAINED SCORING DONE FAILED (persisted; a re-run starts from them)
declare -A TPID SPID RETRIED GNN_CKPT SRETRIED
extra_train() { local v="EXTRA_TRAIN_$1"; echo "${!v:-}"; }   # $1 kind: smoke step limits (empty = full run)
job_arm() { echo "${1%%:*}"; }
job_k() { echo "${1##*:}"; }
jdir() { echo "$ROOT/$(job_arm $1)"; }
jtag() { local k; k=$(job_k $1); [ "$k" = final ] && echo final || echo "f$k"; }
jstate() { local s; s=$(cat $(jdir $1)/status/$(jtag $1) 2> /dev/null | cut -d' ' -f1); echo "${s:-PENDING}"; }
setstate() { mkdir -p $(jdir $1)/status; echo "$2 ($(date -u +%FT%TZ))${3:+ $3}" > $(jdir $1)/status/$(jtag $1); say "$1: $2${3:+ ($3)}"; }
jcmd() { local a k; a=$(job_arm $1); k=$(job_k $1); if [ "$k" = final ]; then final_cmd $a; else fold_cmd $a $k; fi; }
own_procs() { local j n=0; for j in "${!TPID[@]}"; do alive ${TPID[$j]} && n=$((n + 1)); done; for j in "${!SPID[@]}"; do alive ${SPID[$j]} && n=$((n + 1)); done; echo $n; }
n_train() { local j n=0; for j in "${!TPID[@]}"; do alive ${TPID[$j]} && { [ -z "${1:-}" ] || [ "${KIND[$(job_arm $j)]}" = "${1:-}" ]; } && n=$((n + 1)); done; echo $n; }
n_score() { local j n=0; for j in "${!SPID[@]}"; do alive ${SPID[$j]} && n=$((n + 1)); done; echo $n; }
reserved_gb() {   # remaining disk reservations of the own running trainings: max(0, reservation - run dir size)
  local j rd used tot=0
  for j in "${!TPID[@]}"; do
    alive ${TPID[$j]} || continue
    rd=$(cat $(jdir $j)/$(jtag $j).rundir 2> /dev/null || true)
    used=$(du -sb ${rd:-/nonexistent} 2> /dev/null | awk '{s += $1} END {printf "%.2f", s / 1e9}')
    tot=$(awk -v t=$tot -v r=${RES[$(job_arm $j)]} -v u=${used:-0} 'BEGIN {x = r - u; if (x < 0) x = 0; printf "%.2f", t + x}')
  done
  echo $tot
}
trained_once() {   # $1 job (its training process running): an "epoch N:" line in the part of its log this process wrote
  local d tag off
  d=$(jdir $1); tag=$(jtag $1); off=$(cat $d/logs/train_$tag.off 2> /dev/null || echo 0)
  tail -c +$((off + 1)) $d/logs/train_$tag.log 2> /dev/null | grep -qE '^epoch [0-9]+: '
}
pre_peak() {   # review item 5 (appendix R5-5): "<host GB> <GPU MiB>" not yet used by the own processes that have not reached their peak.
  # A training is before its peak until its first "epoch N:" line (data loaded, a full pass of batches on the GPU): host = its
  # reservation - its process tree's RSS, GPU = its whole reservation (its use so far is not separable from free_mib: counted twice,
  # on the safe side, for about one epoch). A scoring counts for its whole run (no peak marker): host = reservation - tree RSS; GPU =
  # GNN: reservation - its logged "GPU peak allocated" (<= its memfrac cap), MLP: the whole reservation.
  local j a h=0 g=0 rss x n gn log
  for j in "${!TPID[@]}"; do
    alive ${TPID[$j]} || continue
    trained_once $j && continue
    a=$(job_arm $j); rss=$(tree_rss_gb ${TPID[$j]})
    h=$(awk -v h=$h -v n=${NEED_T[$a]} -v r=$rss 'BEGIN {x = n - r; if (x < 0) x = 0; printf "%.2f", h + x}')
    g=$((g + ${GPU_T[$a]}))
  done
  for j in "${!SPID[@]}"; do
    alive ${SPID[$j]} || continue
    a=$(job_arm $j); log=$(jdir $j)/logs/score_$(jtag $j).log; rss=$(tree_rss_gb ${SPID[$j]})
    if [ ${KIND[$a]} = mlp ]; then n=$NEED_MS; gn=$GPU_SCORE_MLP; x=0
    else n=$NEED_GS; gn=$GPU_SCORE_GNN
      x=$(grep -oE 'GPU peak allocated [0-9.]+ GiB' $log 2> /dev/null | tail -1 | awk '{printf "%d", $4 * 1024}'); x=${x:-0}
    fi
    h=$(awk -v h=$h -v n=$n -v r=$rss 'BEGIN {x = n - r; if (x < 0) x = 0; printf "%.2f", h + x}')
    [ $x -lt $gn ] && g=$((g + gn - x))
  done
  echo "$h $g"
}
room_ok() {   # $1 host GB, $2 disk GB above the floor, $3 free GPU MiB; the own processes before their peak count with what they have left
  local e eh eg
  e=$(pre_peak); eh=${e% *}; eg=${e#* }
  awk -v m=$(mem_gb) -v e=$eh -v n=$1 -v l=$MEM_LIMIT_GB 'BEGIN {exit !(m + e + n <= l)}' \
    && awk -v f=$(disk_gb) -v r=$(reserved_gb) -v n=$2 -v fl=$DISK_FLOOR_GB 'BEGIN {exit !(f - r >= fl + n)}' \
    && [ $(( $(free_mib) - eg )) -ge $3 ]
}
room_text() {   # $1 host GB, $2 disk GB, $3 GPU MiB: the numbers room_ok compares (for the waiting lines)
  local e; e=$(pre_peak)
  echo "rss + shmem $(mem_gb) GB + before-peak own ${e% *} GB + $1 <= $MEM_LIMIT_GB; disk $(disk_gb) GB - running reservations $(reserved_gb) >= $DISK_FLOOR_GB + $2; GPU free $(free_mib) MiB - before-peak own ${e#* } >= $3"
}
max_res() { local j m=0; for j in $JOBS; do m=$(awk -v m=$m -v r=${RES[$(job_arm $j)]} 'BEGIN {print (r > m) ? r : m}'); done; echo $m; }
prune_failed() {   # review item 8 (appendix R5-5): while the free disk is below the floor + the largest reservation of this driver's arms,
  # the run checkpoints (last / best / ema.pt) of FAILED jobs are deleted (deletions.log); their w/<tag> weights are kept
  local j d tag rd f m
  m=$(max_res)
  awk -v f=$(disk_gb) -v fl=$DISK_FLOOR_GB -v m=$m 'BEGIN {exit !(f < fl + m)}' || return 0
  for j in $JOBS; do
    [ "$(jstate $j)" = FAILED ] || continue
    d=$(jdir $j); tag=$(jtag $j); rd=$(cat $d/$tag.rundir 2> /dev/null || true)
    [ -n "$rd" ] && [ -d "$rd" ] || continue
    for f in last.pt best.pt ema.pt; do
      [ -f $rd/$f ] || continue
      delete_logged $rd/$f "checkpoint of the FAILED job $j ($(cut -c1-120 $d/status/$tag 2> /dev/null)); free disk $(disk_gb) GB < floor $DISK_FLOOR_GB + largest reservation $m GB"
      say "deleted $rd/$f (FAILED $j; disk below the floor + $m GB; deletions.log)"
    done
  done
  return 0
}
rundir_from_log() { grep -m1 'Run directory:' $1 2> /dev/null | sed 's/^.*Run directory: //'; }
start_train() {   # $1 job: start (or resume) its training in the background
  local j=$1 a k d tag rd log c ck mode
  a=$(job_arm $j); k=$(job_k $j); d=$(jdir $j); tag=$(jtag $j)
  mkdir -p $d/runs $d/logs
  rd=$(cat $d/$tag.rundir 2> /dev/null || true); log=$d/logs/train_$tag.log
  if [ -n "$rd" ] && [ "${READS_EMA[$a]}" = 1 ]; then
    say "$j: EMA arm interrupted: a fresh run (--resume does not restore the EMA)"
    drop_ckpts $rd "abandoned run of the EMA arm $a ($tag; interrupted, retrained from scratch: --resume does not restore the EMA)"
    rm -f $d/$tag.rundir; rd=""
  fi
  c=$(jcmd $j); [ -n "$(extra_train ${KIND[$a]})" ] && c="$c $(extra_train ${KIND[$a]})"
  printf 'trainer %s %s\nwrapper %s %s\ncommand %s\n' $TRAINER $(sha $TRAINER) $([ ${KIND[$a]} = gnn ] && echo "$WRAP $(sha $WRAP)" || echo "none -") "$c" > $d/$tag.trainer
  rm -f $d/logs/train_$tag.rc
  if [ -n "$rd" ]; then mode="--resume $rd"; say "$j: resume $rd"; else mode=$c; say "$j: start: $c"; : > $log; fi
  local off; off=$(stat -c %s $log 2> /dev/null || echo 0); echo $off > $d/logs/train_$tag.off   # this process's part of the log
  ck=${GNN_CKPT[$j]:-0}
  if [ ${KIND[$a]} = mlp ]; then
    ( env CASMI_RUNS_DIR=$d/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $TP --out $d/logs/peak_train_$tag.json -- $PY $TRAINER $mode >> $log 2>&1; echo $? > $d/logs/train_$tag.rc ) &
  else
    ( env CASMI_RUNS_DIR=$d/runs T2_TRAINER=$TRAINER GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$ck OMP_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $TP --out $d/logs/peak_train_$tag.json -- $PY $WRAP $mode >> $log 2>&1
      echo $? > $d/logs/train_$tag.rc ) &
  fi
  TPID[$j]=$!; echo ${TPID[$j]} > $d/logs/train_$tag.pid
  setstate $j TRAINING "subshell PID ${TPID[$j]}; GNNLONG_CKPT $ck"
  local i r
  for i in $(seq 1 90); do   # the run pointer, and wait until the model is on the GPU (the "Model ... GPU memory" line of THIS process:
    # looked for after the log offset, so a resumed run's earlier line does not count; review item 10)
    if [ ! -f $d/$tag.rundir ]; then r=$(rundir_from_log $log); [ -n "$r" ] && { echo "$r" > $d/$tag.rundir; say "$j: run directory $r"; }; fi
    tail -c +$((off + 1)) $log 2> /dev/null | grep -q '^Model .* GPU memory' && [ -f $d/$tag.rundir ] && { say "$j: model on the GPU (this process's log line)"; break; }
    alive ${TPID[$j]} || break
    sleep 5
  done
}
finish_train() {   # $1 job whose training process ended: epochs, run checks, last-epoch weights, last.pt deleted -> TRAINED / PENDING / FAILED
  local j=$1 a k d tag rd rc ep ema=""
  a=$(job_arm $j); k=$(job_k $j); d=$(jdir $j); tag=$(jtag $j)
  rc=$(cat $d/logs/train_$tag.rc 2> /dev/null || echo "?"); unset "TPID[$j]"
  rd=$(cat $d/$tag.rundir 2> /dev/null || rundir_from_log $d/logs/train_$tag.log); [ -n "$rd" ] && echo "$rd" > $d/$tag.rundir
  ep=$((EP[$a] - 1)); [ -n "$(extra_train ${KIND[$a]})" ] && ep=0
  say "$j: training ended (rc $rc; last epoch $( [ -n "$rd" ] && last_epoch $rd || echo none), expected $ep)"
  if [ -z "$rd" ] || [ "$(last_epoch $rd)" -ne $ep ]; then
    if [ -z "${RETRIED[$j]:-}" ] && [ -n "$rd" ]; then
      RETRIED[$j]=1
      if [ ${KIND[$a]} = gnn ] && grep -qE 'OutOfMemoryError|CUDA out of memory' $d/logs/train_$tag.log && [ "${GNN_CKPT[$j]:-0}" = 0 ]; then
        GNN_CKPT[$j]=1; say "$j: CUDA out of memory with GNNLONG_CKPT=0: once more with 1"
      else say "$j: training ended before epoch $ep: one more attempt"; fi
      setstate $j PENDING "retry"; return 0
    fi
    setstate $j FAILED "training (last epoch $( [ -n "$rd" ] && last_epoch $rd || echo none), rc $rc)"
    [ -n "$rd" ] && drop_ckpts $rd "abandoned run of $j (training failed)"
    return 0
  fi
  [ "${READS_EMA[$a]}" = 1 ] && ema="--ema"
  # the run's own checks (config = the command, vocabulary, init, history, rows): t3_check.py run
  if ! $PY -I $CHK run --job $j --run $rd --kind ${KIND[$a]} --expect-epoch $ep --trainer-record $d/$tag.trainer --log $d/logs/train_$tag.log \
      --out $d/logs/check_$tag.json $CHECK_FLAGS > $d/logs/check_$tag.out 2>&1; then
    setstate $j FAILED "run check ($(tail -1 $d/logs/check_$tag.out | cut -c1-200); checkpoints kept for inspection)"; return 0
  fi
  if ! $PY $CK final --run $rd --out $d/w/$tag --expect-epoch $ep $ema >> $d/logs/final_$tag.log 2>&1; then
    setstate $j FAILED "last-epoch weights (tune_ckpt final; checkpoints kept for inspection)"; return 0
  fi
  say "$j: $(tail -1 $d/logs/final_$tag.log | cut -c1-200)"
  delete_logged $rd/last.pt "resume state of the finished run $j; its last-epoch weights are $d/w/$tag ($([ -n "$ema" ] && echo ema.pt || echo 'last epoch'))"
  setstate $j TRAINED
}
start_score() {   # $1 job (folds only): score fold k's candidates with the family's scorer, in the background
  local j=$1 a k d tag
  a=$(job_arm $j); k=$(job_k $j); d=$(jdir $j); tag=$(jtag $j)
  rm -rf $d/$tag.scoring $d/logs/score_$tag.rc; mkdir -p $d/fwdcv
  if [ ${KIND[$a]} = mlp ]; then
    ( env RA_DEVICE=cuda CASMI_RUNS_DIR=$d/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
        $PY $TP --out $d/logs/peak_score_$tag.json -- $PY $MSC --models $k=$d/w/$tag --folds $k --pubchem-run runs/pcx_20261014T172314Z \
        --generated-run runs/gen_20261020T084817Z $EXTRA_SCORE_MLP > $d/logs/score_$tag.log 2>&1; echo $? > $d/logs/score_$tag.rc ) &
  else
    ( $PY $TP --out $d/logs/peak_score_$tag.json -- $PY -I $GSC --fold $k --run $d/w/$tag --out $d/$tag.scoring --memfrac 0.30 --workers 14 \
        --threads 2 $EXTRA_SCORE_GNN > $d/logs/score_$tag.log 2>&1; echo $? > $d/logs/score_$tag.rc ) &
  fi
  SPID[$j]=$!; echo ${SPID[$j]} > $d/logs/score_$tag.pid
  setstate $j SCORING "subshell PID ${SPID[$j]}; rss + shmem $(mem_gb) GB before"
}
score_failed() {   # $1 job, $2 what: a failed scoring is run once more (review item 5: scoring is idempotent), then FAILED
  local j=$1 d tag r
  d=$(jdir $j); tag=$(jtag $j)
  if [ -z "${SRETRIED[$j]:-}" ]; then
    SRETRIED[$j]=1
    cp $d/logs/score_$tag.log $d/logs/score_$tag.failed1.log 2> /dev/null
    r=$(grep 'Run directory' $d/logs/score_$tag.log 2> /dev/null | tail -1 | awk '{print $3}')   # MLP: the failed forward_cv run (partial)
    case "$r" in "$d"/fwdcv/fwdcv_*) [ -d "$r" ] && rm -rf -- "$r" ;; esac
    rm -rf -- "$d/$tag.scoring"
    setstate $j TRAINED "$2: scored once more (its log kept as logs/score_$tag.failed1.log)"
  else
    setstate $j FAILED "$2 (second attempt)"
  fi
  return 0
}
finish_score() {   # $1 job whose scoring ended: scores into f<k>/, provenance, fold record, probe -> DONE (probe accept) / FAILED
  local j=$1 a k d tag rc r sd sc prc f
  a=$(job_arm $j); k=$(job_k $j); d=$(jdir $j); tag=$(jtag $j); sd=$d/$tag
  rc=$(cat $d/logs/score_$tag.rc 2> /dev/null || echo "?"); unset "SPID[$j]"
  if [ ${KIND[$a]} = mlp ]; then
    sc=$MSC; r=$(grep 'Run directory' $d/logs/score_$tag.log | tail -1 | awk '{print $3}')
    if [ "$rc" != 0 ] || [ -z "$r" ] || [ ! -f $r/scores.parquet ]; then score_failed $j "scoring rc $rc ($(tail -1 $d/logs/score_$tag.log | cut -c1-150))"; return 0; fi
    rm -rf $sd; mkdir -p $sd && mv $r/scores.parquet $r/config.json $sd/ && rmdir $r
  else
    sc=$GSC
    if [ "$rc" != 0 ] || [ ! -f $d/$tag.scoring/scores.parquet ]; then score_failed $j "scoring rc $rc ($(tail -1 $d/logs/score_$tag.log | cut -c1-150))"; return 0; fi
    rm -rf $sd; mv $d/$tag.scoring $sd
  fi
  $PY $CK provenance --arm $a --scored $d/w/$tag --scores-dir $sd --scorer $sc --device cuda >> $d/logs/score_$tag.log 2>&1 \
    || { setstate $j FAILED "provenance"; return 0; }
  cp $d/logs/check_$tag.json $sd/run_check.json
  prc=0; $PY -I $RD --probe $sd --arm $a --fold $k $PROBE_FLAGS > $sd/probe.json 2> $d/logs/probe_$tag.err || prc=$?
  say "$j: scored ($(grep -E 'scores; non-finite|done:' $d/logs/score_$tag.log | tail -1 | cut -c1-90)); probe rc $prc"
  if [ "${SMOKE:-0}" = 1 ]; then setstate $j DONE "smoke: probe rc $prc (3 = refused, expected for partial scores)"; return 0; fi
  if [ $prc -ne 0 ]; then setstate $j FAILED "probe rc $prc ($sd/probe.json; $(tail -1 $d/logs/probe_$tag.err | cut -c1-150))"; return 0; fi
  local rd; rd=$(cat $d/$tag.rundir)
  for f in best.pt ema.pt; do   # not read by this path: the scored weights are w/<fold> (disk is the binding constraint)
    delete_logged $rd/$f "run $f of $j after its probe ACCEPT (not read: the scored weights are $d/w/$tag)"
  done
  setstate $j DONE "probe ACCEPT"
}

finish_final() {   # $1 job (finals): the trained final's provenance record next to its last-epoch weights -> DONE / FAILED
  local j=$1 d tag rd
  d=$(jdir $j); tag=$(jtag $j); rd=$(cat $d/$tag.rundir)
  if $PY -I $CHK final-record --job $j --run $rd --weights $d/w/$tag --trainer-record $d/$tag.trainer --run-check $d/logs/check_$tag.json \
      --folds-root $T/folds --out $d/w/$tag/provenance_final.json >> $d/logs/final_$tag.log 2>&1; then setstate $j DONE "final weights $d/w/$tag ($(tail -1 $d/logs/final_$tag.log | cut -c1-160))"
  else setstate $j FAILED "final record ($(tail -1 $d/logs/final_$tag.log | cut -c1-160))"; fi
}
smoke_cleanup() {   # the smoke's run checkpoints (the last-epoch weights in w/ stay until the probe has been re-run on them)
  local j d tag rd
  for j in $JOBS; do d=$(jdir $j); tag=$(jtag $j); rd=$(cat $d/$tag.rundir 2> /dev/null || true); drop_ckpts "$rd" "smoke run $j, served"; done
}
adopt_states() {   # the states an earlier driver left: its processes still running are waited for, finished runs checked
  local j d tag s pid rd ep
  for j in $JOBS; do
    d=$(jdir $j); tag=$(jtag $j); s=$(jstate $j)
    case $s in
      TRAINING) pid=$(cat $d/logs/train_$tag.pid 2> /dev/null || true)
        if alive "$pid"; then TPID[$j]=$pid; say "$j: training of an earlier driver still running (subshell $pid): waiting for it"
        else setstate $j PENDING "earlier driver's training ended without this driver"; fi ;;
      SCORING) pid=$(cat $d/logs/score_$tag.pid 2> /dev/null || true)
        if alive "$pid"; then SPID[$j]=$pid; say "$j: scoring of an earlier driver still running (subshell $pid): waiting for it"
        else setstate $j TRAINED "earlier driver's scoring ended without this driver: scored again"; fi ;;
      PENDING) rd=$(cat $d/$tag.rundir 2> /dev/null || true)
        if [ -n "$rd" ] && [ -f $d/logs/train_$tag.rc ] && [ "$(last_epoch $rd)" -ge 0 ]; then say "$j: run $rd present (last epoch $(last_epoch $rd))"; fi ;;
    esac
  done
  for j in $JOBS; do   # a PENDING job whose run already finished all epochs: its last-epoch weights already written by an earlier
    # driver (w/<tag>/final.json of this run and epoch) -> TRAINED; else, with last.pt, straight to its checks; else FAILED (no weights)
    d=$(jdir $j); tag=$(jtag $j); rd=$(cat $d/$tag.rundir 2> /dev/null || true)
    ep=$((EP[$(job_arm $j)] - 1)); [ -n "$(extra_train ${KIND[$(job_arm $j)]})" ] && ep=0
    [ "$(jstate $j)" = PENDING ] && [ -n "$rd" ] && [ "$(last_epoch $rd)" -eq $ep ] || continue
    if [ -f $d/w/$tag/final.json ] && $PY -c "import json,sys; from pathlib import Path; d=json.load(open(sys.argv[1])); sys.exit(0 if Path(d['train_run']).resolve() == Path(sys.argv[2]).resolve() and int(d['epoch']) == int(sys.argv[3]) else 1)" $d/w/$tag/final.json $rd $ep; then
      delete_logged $rd/last.pt "resume state of the finished run $j; its last-epoch weights are $d/w/$tag (written by an earlier driver)"
      setstate $j TRAINED "last-epoch weights written by an earlier driver ($d/w/$tag)"
    elif [ -f $rd/last.pt ]; then echo 0 > $d/logs/train_$tag.rc; RETRIED[$j]=1; finish_train $j
    else setstate $j FAILED "run $rd finished but neither its last.pt nor last-epoch weights in $d/w/$tag exist (the main session rules)"; fi
  done
}
run_loop() {   # until every job is DONE or FAILED: reap, prune, gates (S_g5 build, NNRREG), one scoring or else trainings (the GPU
  # queued for only when one of them has room: review item 4)
  local j a need gneed started idle=0 nlog=0 left why held0
  idle=0; nlog=0
  while true; do
    for j in "${!TPID[@]}"; do alive ${TPID[$j]} || finish_train $j; done
    for j in "${!SPID[@]}"; do alive ${SPID[$j]} || finish_score $j; done
    if [ $FINAL_MODE -eq 1 ]; then for j in $JOBS; do [ "$(jstate $j)" = TRAINED ] && finish_final $j; done; fi
    left=""; for j in $JOBS; do case $(jstate $j) in DONE|FAILED) ;; *) left="$left $j" ;; esac; done
    [ -z "$left" ] && [ "$(own_procs)" -eq 0 ] && break
    prune_failed
    why=$(gate_reason)
    if [ -n "$why" ]; then
      if [ "$(own_procs)" -eq 0 ] && { [ $HELD -eq 1 ] || own_prio; }; then say "$why: lock and priority file released"; release_gpu; fi
      [ $((nlog % 20)) -eq 0 ] && say "waiting: $why (own processes $(own_procs))"; nlog=$((nlog + 1)); sleep 30; continue
    fi
    started=0; held0=$HELD
    # one scoring (folds; one at a time). A round that starts a scoring starts no training (review item 5): the next round's room
    # checks count the new scoring's reservation (pre_peak).
    if [ $FINAL_MODE -eq 0 ] && [ "$(n_score)" -eq 0 ] && { [ $SERIAL -eq 0 ] || [ "$(own_procs)" -eq 0 ]; }; then
      for j in $JOBS; do
        [ "$(jstate $j)" = TRAINED ] || continue
        need=$NEED_GS; gneed=$GPU_SCORE_GNN; [ ${KIND[$(job_arm $j)]} = mlp ] && { need=$NEED_MS; gneed=$GPU_SCORE_MLP; }
        if room_ok $need 0.5 $gneed; then
          if [ $HELD -eq 0 ]; then say "$j scoring: room ($(room_text $need 0.5 $gneed)): queueing for the GPU"; acquire_gpu; idle=0; continue 2; fi
          start_score $j; started=1
        elif [ $((nlog % 20)) -eq 0 ]; then say "$j scoring: waiting for room ($(room_text $need 0.5 $gneed); lock held $HELD)"; fi
        break
      done
    fi
    if [ $started -eq 0 ]; then
      for j in $JOBS; do
        [ "$(jstate $j)" = PENDING ] || continue
        a=$(job_arm $j)
        [ $SERIAL -eq 1 ] && [ "$(own_procs)" -gt 0 ] && break
        [ "$(n_train)" -lt $MAX_TRAIN ] || break
        if [ ${KIND[$a]} = gnn ]; then [ "$(n_train gnn)" -lt $MAX_GNN ] || continue; else [ "$(n_train mlp)" -lt $MAX_MLP ] || continue; fi
        if room_ok ${NEED_T[$a]} ${RES[$a]} ${GPU_T[$a]}; then
          if [ $HELD -eq 0 ]; then say "$j training: room ($(room_text ${NEED_T[$a]} ${RES[$a]} ${GPU_T[$a]})): queueing for the GPU"; acquire_gpu; idle=0; continue 2; fi
          start_train $j; started=1
        elif [ $((nlog % 20)) -eq 0 ]; then say "$j training: waiting for room ($(room_text ${NEED_T[$a]} ${RES[$a]} ${GPU_T[$a]}); lock held $HELD)"; fi
      done
    fi
    if [ "$(own_procs)" -eq 0 ] && [ $started -eq 0 ] && [ $held0 -eq 1 ]; then
      idle=$((idle + 1))
      if [ $idle -ge 60 ]; then say "15 min without an own process (waiting for room): lock and priority file released; queued for again only when a job has room"; release_gpu; idle=0; fi
    else idle=0; fi
    nlog=$((nlog + 1)); sleep 15
  done
}
