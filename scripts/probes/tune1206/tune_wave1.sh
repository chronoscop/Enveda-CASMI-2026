#!/bin/bash
# TUNE-1206 wave 1 driver (registration runs/probes/tune1206/registration.md, frozen first 5,289 bytes sha256 b287b1d4...; design
# research_notes/fable_bottleneck/tune_1206_per_model.md sections 4.2 / 4.4 / 5; appendix A = this wave's execution record).
# Arms (fold 0, seed 1234, full length, each scored at its LAST epoch: registration section 1):
#   MS1 = REGAUDIT's L24 MLP command (train_arms.sh CMD[L24], taken verbatim from the pinned driver) + --lib-shares <pinned string>
#   MB5 = the same command with --batch-size 512 instead of 1024
#   GC1 = train_wrap_ra.py --init runs/probes/upstream_f0/gnnlong/models/l24 --lr 0.0005 --batch-size 512 --epochs 8 --seed 1234
#         (env GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=<smoke decision> OMP_NUM_THREADS=4 expandable_segments)
#   GC3 = GC1 + the same --lib-shares
# Order: (1) wait until REGAUDIT's GPU scoring is over (SCORES_GPU_END = SCORE_DONE; else 60 min without score_gpu.sh); (2) the GPU: priority file
# /tmp/casmi_gpu_priority claimed atomically when absent (content "TUNE1206 PID <pid> ..."; the EXIT trap removes it only while it is
# ours; a foreign file = wait, 5-s polls), then /tmp/casmi_gpu.lock (blocking flock; given way if the file is not ours after it);
# (3) SMOKE (design section 5 A / B / real-scores part of D): MS1 + --max-steps 200 -> tune_ckpt final -> forward_cv_dev.py
# --max-queries 20 -> read_tune.py --probe must refuse (rows only); GC1 + --max-steps 300 (GNNLONG_CKPT=0; on CUDA OOM once more with
# 1) -> final -> fwd_score_fold.py --sample-bases 20 -> probe must refuse; smoke_gate.py -> smoke/smoke.json; no arm is trained unless
# it passes; smoke checkpoints deleted after it (deletions.log); (4) MS1 and MB5 in parallel (room permitting), each scored as soon as
# it is done (one MLP scoring at a time); (5) GC1 then GC3, serial (train, score). Every arm: last epoch -> runs/probes/tune1206/final/
# <arm>/ (tune_ckpt.py final), scored on every fold-0 row by its family's scorer into scores/<arm>/ (+ provenance.json), structural
# probe (read_tune.py --probe: provenance, configs, rows; no statistic), then last.pt deleted (deletions.log).
# Pitfalls handled (design section 5, B): --init writes an epoch -1 history record (an arm is done when its history's LAST epoch is
# EP - 1, not when len(history) = EP); best.pt is the continued segment's dev-best epoch (not used: the last epoch is scored);
# --resume does not restore the EMA (no wave-1 arm reads its EMA; READS_EMA arms would be retrained from scratch; MS1 / MB5 keep
# REGAUDIT's --ema-decay .999 as a report-only shadow copy, resumes logged).
# Room before each process: cgroup total_rss + total_shmem + the process's measured peak (smoke) <= 115 GB; free disk >= 12 GiB
# before a training, >= 11 GiB before a scoring; free GPU memory (MLP training 7,000 MiB, GNN training per the smoke, scoring 4,000
# MiB); after 15 min of waiting with the lock and no own GPU process, the lock is released (the priority file kept) and taken again.
# Courtesy: before each new training, if the S_g5 build is on (TREES_DONE in its train2.log, no RANKS_DONE / RANKS_FAIL, its driver
# alive), the lock and the priority file are given up until it is over (its build processes take the lock without the priority file).
# Re-runnable: smoke passed -> skipped; trained arms not retrained (an interrupted one resumes from last.pt); finals / scores / probes
# kept. End marker runs/probes/tune1206/WAVE1_END: "WAVE1_DONE <UTC>" or "FAIL <reason> (<UTC>)".
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-regaudit/scripts/probes/tune1206/tune_wave1.sh \
#       > runs/probes/tune1206/logs/driver.out 2>&1 < /dev/null &
#   bash tune_wave1.sh --check      # pins and the expanded commands (nothing runs)
set -u
MODE=${1:-run}
R=/root/Enveda-CASMI-2026; W=/root/wt-regaudit; PY=$R/.venv/bin/python
T=$R/runs/probes/tune1206; L=$T/logs/driver.log; END=$T/WAVE1_END; SM=$T/smoke
H=$W/scripts/probes/tune1206
TRAINER=$W/scripts/train_forward.py; WRAP=$W/scripts/probes/regaudit/train_wrap_ra.py; RADRV=$W/scripts/probes/regaudit/train_arms.sh
MSC=$W/scripts/probes/regaudit/forward_cv_dev.py; GSC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
CK=$H/tune_ckpt.py; TP=$H/treepeak.py; RD=$H/read_tune.py; GATE=$H/smoke_gate.py
RA=$R/runs/probes/regaudit; S2=$R/runs/probes/ffadd/s2; S2DRV=2943461
PRIO=/tmp/casmi_gpu_priority; LOCK=/tmp/casmi_gpu.lock
MEM_LIMIT_GB=115
PIN_FROZEN=b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275    # registration.md, first 5,289 bytes
PIN_TRAINER=9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6    # regaudit train_forward.py
PIN_WRAP=1498fae11fef96016950670ee5791f95019020f565fa2fdd425d29f2615d0a9f       # train_wrap_ra.py
PIN_RADRV=8975f04bb77730dac00af17fae269f43f7de4927b18cbac791193fc7975aa3c2      # REGAUDIT train_arms.sh (its CMD[L24])
PIN_MSC=2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8       # forward_cv_dev.py
PIN_GSC=86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870       # fwd_score_fold.py
PIN_CK=afc320210cd7eb7aecc1594f057be7fd18f330fb23f9b79be33d7e8804579c9c
PIN_TP=2830352ad6774aef00d9f0d4af7252359bed741db0e3564ddbe137bb308bfc87
PIN_RD=226e2631f1eed08ac901248ec91595abad953ff98d81701e7689163bded17ad2
PIN_GATE=04755e71428386249f7a6641aade3fff620aa060ef918720e92e72ba0e624045
SHARES="enveda-180=0.46328,pluskal_ms2=0.27773,gnps=0.08858,riken=0.07325,massbank=0.03753,mona=0.03189,spectraverse=0.01703,msdial=0.00894,drug_plus=0.00101,enveda-np-examples=0.00051,masaryk=0.00027"
sha() { sha256sum "$1" | cut -d' ' -f1; }
# REGAUDIT's command table, evaluated as f2_arm.sh does (the pinned driver's own assignment lines)
eval "$(grep -E '^(MLP_BASE=|declare -A CMD|L24B=|CMD\[)' "$RADRV")"
L24CMD=${CMD[L24]}
unset CMD EP NEED
declare -A CMD EP KIND READS_EMA
CMD[MS1]="$L24CMD --lib-shares $SHARES"
CMD[MB5]="${L24CMD/--batch-size 1024/--batch-size 512}"
GC1CMD="--init runs/probes/upstream_f0/gnnlong/models/l24 --lr 0.0005 --batch-size 512 --epochs 8 --seed 1234"
CMD[GC1]="$GC1CMD"
CMD[GC3]="$GC1CMD --lib-shares $SHARES"
EP[MS1]=24; EP[MB5]=24; EP[GC1]=8; EP[GC3]=8
KIND[MS1]=mlp; KIND[MB5]=mlp; KIND[GC1]=gnn; KIND[GC3]=gnn
READS_EMA[MS1]=0; READS_EMA[MB5]=0; READS_EMA[GC1]=0; READS_EMA[GC3]=0
SMOKE_A="${CMD[MS1]} --max-steps 200"
SMOKE_B="$GC1CMD --max-steps 300"
MLP_ENV="CASMI_RUNS_DIR=$T/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
pin_problems() {
  local p=""
  [ "$(head -c 5289 $T/registration.md | sha256sum | cut -d' ' -f1)" = $PIN_FROZEN ] || p="$p registration-frozen-prefix"
  [ "$(sha $TRAINER)" = $PIN_TRAINER ] || p="$p train_forward.py"
  [ "$(sha $WRAP)" = $PIN_WRAP ] || p="$p train_wrap_ra.py"
  [ "$(sha $RADRV)" = $PIN_RADRV ] || p="$p train_arms.sh"
  [ "$(sha $MSC)" = $PIN_MSC ] || p="$p forward_cv_dev.py"
  [ "$(sha $GSC)" = $PIN_GSC ] || p="$p fwd_score_fold.py"
  [ "$(sha $CK)" = $PIN_CK ] || p="$p tune_ckpt.py"
  [ "$(sha $TP)" = $PIN_TP ] || p="$p treepeak.py"
  [ "$(sha $RD)" = $PIN_RD ] || p="$p read_tune.py"
  [ "$(sha $GATE)" = $PIN_GATE ] || p="$p smoke_gate.py"
  [ "$(grep -o -- '--batch-size 1024' <<< "$L24CMD" | wc -l)" -eq 1 ] || p="$p batch-size-substitution"
  [[ "${CMD[MB5]}" == *"--batch-size 512"* ]] && [[ "${CMD[MB5]}" != *"--batch-size 1024"* ]] || p="$p MB5"
  [[ "$L24CMD" == *"--epochs 24 --seed 1234 --dropout 0.1 --ema-decay 0.999" ]] || p="$p L24-command"
  echo "$p"
}
if [ "$MODE" = --check ]; then
  for a in MS1 MB5 GC1 GC3; do echo "$a (${KIND[$a]}, ${EP[$a]} epochs): ${CMD[$a]}"; done
  echo "smoke A: $SMOKE_A"; echo "smoke B: $SMOKE_B"
  p=$(pin_problems); echo "pins: ${p:-all ok}"; [ -z "$p" ]; exit $?
fi
mkdir -p $T/logs $T/runs $T/fwdcv $T/final $T/scores $SM/runs $SM/fwdcv
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
disk_gib() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
last_epoch() { [ -f $1/history.json ] || { echo -9; return; }; $PY -c "import json,sys; h=json.load(open(sys.argv[1])); print(max([int(r['epoch']) for r in h] or [-9]))" $1/history.json; }
FAILS=""
fail() { say "FAIL $*"; release_gpu; echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
# one driver at a time
if [ -f $T/logs/driver.pid ]; then o=$(cat $T/logs/driver.pid); if [ "$o" != $$ ] && alive $o && grep -q tune_wave1.sh /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $T/logs/driver.pid
rm -f $END
MINE="TUNE1206 PID $$ "
own_prio() { grep -q "$MINE" $PRIO 2> /dev/null; }
claim_prio() { ( set -C; echo "$MINE($(date -u +%FT%TZ)): TUNE-1206 wave 1 (smoke, MS1 + MB5, GC1, GC3; ~3.5 GPU h)" > $PRIO ) 2> /dev/null; }
trap 'own_prio && rm -f $PRIO' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
exec 9> $LOCK
HELD=0
p=$(pin_problems); [ -z "$p" ] || fail "pins:$p"
say "driver PID $$ start; pins ok; reader $(sha $RD | cut -c1-16), gate $(sha $GATE | cut -c1-16), ckpt $(sha $CK | cut -c1-16)"
for a in MS1 MB5 GC1 GC3; do say "  $a: ${CMD[$a]}"; done
acquire_gpu() {   # own priority file (atomic when absent), then the lock; gives way if the file is not ours after flock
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
release_gpu() { [ $HELD -eq 1 ] && { flock -u 9; HELD=0; say "GPU lock released"; }; own_prio && rm -f $PRIO && say "priority file removed"; return 0; }
declare -A TPID
own_gpu_procs() { local a n=0; for a in "${!TPID[@]}"; do alive ${TPID[$a]} && n=$((n + 1)); done; echo $n; }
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
    if [ $HELD -eq 1 ] && [ $n -ge 60 ] && [ "$(own_gpu_procs)" -eq 0 ]; then flock -u 9; HELD=0; n=0; say "$4: 15 min waiting with the lock and no own GPU process: lock released (priority file kept)"; fi
  done
}
sg5_build_on() { grep -q TREES_DONE $S2/logs/train2.log 2> /dev/null && [ ! -f $S2/RANKS_DONE ] && [ ! -f $S2/RANKS_FAIL ] && alive $S2DRV; }
courtesy() {   # $1 label; before any new process: while the S_g5 build runs, start nothing; once no own GPU process is left, give up
  # the lock and the priority file until the build is over (its processes take the lock without the priority file and hold
  # ~36-38 GB each), then queue again
  sg5_build_on || return 0
  say "$1: S_g5 build in progress (TREES_DONE, no RANKS_*): nothing new starts until it is over"
  while sg5_build_on; do
    if [ $HELD -eq 1 ] && [ "$(own_gpu_procs)" -eq 0 ]; then say "$1: no own GPU process: lock and priority file given up for the S_g5 build"; release_gpu; fi
    sleep 60
  done
  say "$1: S_g5 build over"
  [ $HELD -eq 1 ] || acquire_gpu
}
rundir_from_log() { grep -m1 '^Run directory:' $1 2> /dev/null | sed 's/^Run directory: //'; }
ts_lines() { local line; while IFS= read -r line; do printf '%s %s\n' "$EPOCHREALTIME" "$line"; done; }
# ---------------------------------------------------------------- (1) REGAUDIT's GPU scoring first
# proceed when SCORES_GPU_END says SCORE_DONE; with a FAIL marker or none, only after 60 min without any score_gpu.sh process (room
# for the main session to fix and restart REGAUDIT's scoring first)
n=0; idle=0
until grep -q '^SCORE_DONE' $RA/SCORES_GPU_END 2> /dev/null || [ $idle -ge 120 ]; do
  if pgrep -f 'scripts/probes/regaudit/score_gpu.sh' > /dev/null; then idle=0; else idle=$((idle + 1)); fi
  [ $((n % 20)) -eq 0 ] && say "waiting for REGAUDIT's GPU scoring (SCORES_GPU_END: $(head -c 60 $RA/SCORES_GPU_END 2> /dev/null || echo none); minutes without score_gpu.sh: $((idle / 2)))"
  n=$((n + 1)); sleep 30
done
say "REGAUDIT GPU scoring: $(cat $RA/SCORES_GPU_END 2> /dev/null || echo 'no marker') (minutes without score_gpu.sh: $((idle / 2)))"
# ---------------------------------------------------------------- (2)-(3) smoke
NEED_MT=16; NEED_MS=48; NEED_GT=20; NEED_GS=24; GNN_GPU=8000; CKPT=0
smoke_ok() { [ -f $SM/smoke.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] is True else 1)" $SM/smoke.json; }
score_mlp() {   # $1 label, $2 scored dir, $3 scores dir, $4 log, $5 peak json, $6 extra args; forward_cv_dev.py on the GPU -> $3
  local r rc
  env RA_DEVICE=cuda CASMI_RUNS_DIR=$T/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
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
smoke_b_train() {   # $1 GNNLONG_CKPT
  env CASMI_RUNS_DIR=$SM/runs GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY $TP --out $SM/peak_B_train.json -- $PY $WRAP $SMOKE_B 2>&1 | ts_lines > $T/logs/smoke_B_train.log
  echo ${PIPESTATUS[0]} > $SM/B_train.rc
}
if smoke_ok; then
  say "smoke passed earlier ($SM/smoke.json)"
else
  rm -rf $SM/final_A $SM/final_B $SM/scores_A $SM/scores_B
  rm -f $SM/*.rc $SM/smoke.json $SM/probe_*.json $SM/peak_*.json
  courtesy "smoke"
  acquire_gpu
  # A: MLP
  wait_room 20 12 7000 "smoke A training"
  say "smoke A: training ($SMOKE_A)"
  env $MLP_ENV CASMI_RUNS_DIR=$SM/runs $PY $TP --out $SM/peak_A_train.json -- $PY $TRAINER $SMOKE_A > $T/logs/smoke_A_train.log 2>&1
  echo $? > $SM/A_train.rc
  ra=$(rundir_from_log $T/logs/smoke_A_train.log)
  say "smoke A: training rc $(cat $SM/A_train.rc) ($ra)"
  [ -n "$ra" ] && $PY $CK final --run $ra --out $SM/final_A --expect-epoch 0 >> $T/logs/smoke_A_train.log 2>&1
  wait_room 48 11 4000 "smoke A scoring"
  score_mlp MS1 $SM/final_A $SM/scores_A $T/logs/smoke_A_score.log $SM/peak_A_score.json "--max-queries 20"; echo $? > $SM/A_score.rc
  $PY -I $RD --probe $SM/scores_A --arm MS1 --smoke > $SM/probe_A.json 2> $T/logs/smoke_A_probe.err; echo $? > $SM/A_probe.rc
  say "smoke A: scoring rc $(cat $SM/A_score.rc); probe rc $(cat $SM/A_probe.rc) (3 = refused, expected)"
  # B: GNN (GNNLONG_CKPT=0; once more with 1 on CUDA out-of-memory)
  wait_room 30 12 18000 "smoke B training"
  say "smoke B: training with GNNLONG_CKPT=0 ($SMOKE_B)"
  smoke_b_train 0; CK_USED=0
  if [ "$(cat $SM/B_train.rc)" != 0 ] && grep -qE 'OutOfMemoryError|CUDA out of memory' $T/logs/smoke_B_train.log; then
    say "smoke B: CUDA out of memory with GNNLONG_CKPT=0: again with GNNLONG_CKPT=1"
    mv $T/logs/smoke_B_train.log $T/logs/smoke_B_train_ckpt0_oom.log
    smoke_b_train 1; CK_USED=1
  fi
  rb=$(grep -m1 ' Run directory:' $T/logs/smoke_B_train.log | sed 's/^.* Run directory: //')
  say "smoke B: training rc $(cat $SM/B_train.rc) ($rb; GNNLONG_CKPT=$CK_USED)"
  [ -n "$rb" ] && $PY $CK final --run $rb --out $SM/final_B --expect-epoch 0 >> $T/logs/smoke_B_ckpt.log 2>&1
  wait_room 24 11 4000 "smoke B scoring"
  score_gnn GC1 $SM/final_B $SM/scores_B $T/logs/smoke_B_score.log $SM/peak_B_score.json "--sample-bases 20"; echo $? > $SM/B_score.rc
  $PY -I $RD --probe $SM/scores_B --arm GC1 --smoke > $SM/probe_B.json 2> $T/logs/smoke_B_probe.err; echo $? > $SM/B_probe.rc
  say "smoke B: scoring rc $(cat $SM/B_score.rc); probe rc $(cat $SM/B_probe.rc) (3 = refused, expected)"
  $PY -I $GATE --ckpt-used $CK_USED > $T/logs/smoke_gate.log 2>&1
  say "smoke gate: $(tail -1 $T/logs/smoke_gate.log)"
  smoke_ok || fail "smoke (see $T/logs/smoke_gate.log, $SM/smoke.json)"
  for f in $ra/best.pt $ra/last.pt $ra/ema.pt $SM/final_A/best.pt $rb/best.pt $rb/last.pt $SM/final_B/best.pt; do
    [ -f $f ] || continue
    sz=$(du -h $f | cut -f1); rm -f $f
    printf '%s AZ\tTUNE1206 driver: deleted %s (%s; smoke checkpoint after the smoke gate passed)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$f" "$sz" >> $R/deletions.log
  done
  say "smoke checkpoints deleted (deletions.log)"
fi
eval "$($PY -c "
import json, sys
d = json.load(open(sys.argv[1]))['decisions']
n = d['need_gb']
print(f\"CKPT={d['ckpt']}; NEED_MT={n['mlp_train']}; NEED_MS={n['mlp_score']}; NEED_GT={n['gnn_train']}; NEED_GS={n['gnn_score']}; GNN_GPU={d['gnn_gpu_free_mib']}\")
" $SM/smoke.json)"
say "smoke decisions: GNNLONG_CKPT=$CKPT; need GB: MLP train $NEED_MT, MLP score $NEED_MS, GNN train $NEED_GT, GNN score $NEED_GS; GNN GPU free >= $GNN_GPU MiB"
# ---------------------------------------------------------------- arms
start_train() {   # $1 arm: start or resume its training in the background (TPID); returns 1 when the arm is already trained
  local a=$1 rd log
  rd=$(cat $T/runs/$a.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(last_epoch $rd)" -eq $((EP[$a] - 1)) ]; then say "$a: trained earlier ($rd)"; return 1; fi
  if [ -f $T/runs/$a.pid ] && alive $(cat $T/runs/$a.pid) && grep -qE 'train_forward|train_wrap_ra' /proc/$(cat $T/runs/$a.pid)/cmdline 2> /dev/null; then
    TPID[$a]=$(cat $T/runs/$a.pid); say "$a: training of an earlier driver still running (PID ${TPID[$a]}): waiting for it"; return 0
  fi
  if [ -n "$rd" ] && [ "${READS_EMA[$a]}" = 1 ]; then say "$a: EMA arm interrupted: a fresh run (--resume does not restore the EMA)"; rm -f $T/runs/$a.rundir; rd=""; fi
  log=$T/logs/train_$a.log
  courtesy "$a training"
  if [ ${KIND[$a]} = mlp ]; then
    wait_room $NEED_MT 12 7000 "$a training"
    if [ -n "$rd" ]; then say "$a: resume $rd"; env $MLP_ENV $PY $TP --out $T/logs/peak_train_$a.json -- $PY $TRAINER --resume $rd >> $log 2>&1 &
    else say "$a: start"; env $MLP_ENV $PY $TP --out $T/logs/peak_train_$a.json -- $PY $TRAINER ${CMD[$a]} > $log 2>&1 &
    fi
  else
    wait_room $NEED_GT 12 $GNN_GPU "$a training"
    local ck=${GNN_CKPT_OVERRIDE[$a]:-$CKPT}
    if [ -n "$rd" ]; then say "$a: resume $rd (GNNLONG_CKPT=$ck)"
      env CASMI_RUNS_DIR=$T/runs GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$ck OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $TP --out $T/logs/peak_train_$a.json -- $PY $WRAP --resume $rd >> $log 2>&1 &
    else say "$a: start (GNNLONG_CKPT=$ck)"
      env CASMI_RUNS_DIR=$T/runs GNNLONG_MEMFRAC=0.90 GNNLONG_THREADS=4 GNNLONG_CKPT=$ck OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $PY $TP --out $T/logs/peak_train_$a.json -- $PY $WRAP ${CMD[$a]} > $log 2>&1 &
    fi
  fi
  TPID[$a]=$!; echo ${TPID[$a]} > $T/runs/$a.pid
  local k
  for k in $(seq 1 60); do
    [ -f $T/runs/$a.rundir ] && break
    r=$(rundir_from_log $log); [ -n "$r" ] && { echo "$r" > $T/runs/$a.rundir; say "$a: run directory $r (PID ${TPID[$a]})"; break; }
    alive ${TPID[$a]} || break; sleep 5
  done
  return 0
}
declare -A RETRIED GNN_CKPT_OVERRIDE
finish_arm() {   # $1 arm: after its training process ended: check epochs, final weights, score, probe, delete last.pt
  local a=$1 rd fd sd log rc
  rd=$(cat $T/runs/$a.rundir 2> /dev/null || rundir_from_log $T/logs/train_$a.log)
  [ -n "$rd" ] && echo "$rd" > $T/runs/$a.rundir
  if [ -z "$rd" ] || [ "$(last_epoch $rd)" -ne $((EP[$a] - 1)) ]; then
    if [ -z "${RETRIED[$a]:-}" ] && [ -n "$rd" ]; then
      RETRIED[$a]=1
      if [ ${KIND[$a]} = gnn ] && grep -qE 'OutOfMemoryError|CUDA out of memory' $T/logs/train_$a.log && [ "${GNN_CKPT_OVERRIDE[$a]:-$CKPT}" = 0 ]; then
        GNN_CKPT_OVERRIDE[$a]=1; say "$a: CUDA out of memory with GNNLONG_CKPT=0: resuming with 1"
      else say "$a: training ended before epoch $((EP[$a] - 1)) (last epoch $(last_epoch $rd)): one resume"; fi
      start_train $a; return 2
    fi
    FAILS="$FAILS $a:training"; say "$a: training did not finish ${EP[$a]} epochs ($rd)"; return 1
  fi
  fd=$T/final/$a; sd=$T/scores/$a
  $PY $CK final --run $rd --out $fd --expect-epoch $((EP[$a] - 1)) >> $T/logs/final_$a.log 2>&1 || { FAILS="$FAILS $a:final"; say "$a: final weights FAILED"; return 1; }
  say "$a: $(tail -1 $T/logs/final_$a.log | cut -c1-200)"
  if [ -f $sd/provenance.json ]; then say "$a: scored earlier"; else
    courtesy "$a scoring"
    if [ ${KIND[$a]} = mlp ]; then
      wait_room $NEED_MS 11 4000 "$a scoring"; say "$a: scoring (rss + shmem $(mem_gb) GB)"
      score_mlp $a $fd $sd $T/logs/score_$a.log $T/logs/peak_score_$a.json "" || { FAILS="$FAILS $a:scoring"; return 1; }
    else
      wait_room $NEED_GS 11 4000 "$a scoring"; say "$a: scoring (rss + shmem $(mem_gb) GB)"
      score_gnn $a $fd $sd $T/logs/score_$a.log $T/logs/peak_score_$a.json "" || { FAILS="$FAILS $a:scoring"; return 1; }
    fi
  fi
  $PY -I $RD --probe $sd --arm $a > $sd/probe.json 2> $T/logs/probe_$a.err; rc=$?
  if [ $rc -ne 0 ]; then FAILS="$FAILS $a:probe"; say "$a: probe REFUSED (rc $rc; $sd/probe.json)"; return 1; fi
  say "$a: probe ACCEPT"
  if [ -f $rd/last.pt ]; then
    sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt
    printf '%s AZ\tTUNE1206 driver: deleted %s/last.pt (%s; resume state of the finished arm %s; last-epoch weights in final/%s, best.pt kept)\n' \
      "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$rd" "$sz" "$a" "$a" >> $R/deletions.log
    say "$a: deleted $rd/last.pt ($sz; deletions.log)"
  fi
  return 0
}
run_group() {   # arms trained together (MLP: both at once, room permitting; GNN: one), each finished as soon as it is done
  local a pending="$*" rest st
  for a in $pending; do
    st=0; start_train $a || st=$?
    [ $st -eq 0 ] && sleep 120
  done
  while [ -n "$pending" ]; do
    rest=""
    for a in $pending; do
      if alive ${TPID[$a]:-}; then rest="$rest $a"; continue; fi
      [ -n "${TPID[$a]:-}" ] && { wait ${TPID[$a]} 2> /dev/null; say "$a: training process ended (rc $?)"; unset "TPID[$a]"; rm -f $T/runs/$a.pid; }
      st=0; finish_arm $a || st=$?
      [ $st -eq 2 ] && rest="$rest $a"
    done
    pending=$(echo $rest)
    [ -n "$pending" ] && sleep 30
  done
}
[ $HELD -eq 1 ] || acquire_gpu
run_group MS1 MB5
run_group GC1
run_group GC3
release_gpu
if [ -z "$FAILS" ]; then
  say "WAVE1_DONE: MS1 MB5 GC1 GC3 scored and accepted by the probe; next: the main session's reading (read_tune.py, once)"
  echo "WAVE1_DONE $(date -u +%FT%TZ)" > $END
else
  say "FAIL:$FAILS"; echo "FAIL$FAILS ($(date -u +%FT%TZ))" > $END; exit 1
fi
