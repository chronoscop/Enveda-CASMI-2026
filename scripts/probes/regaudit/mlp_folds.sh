#!/bin/bash
# REGAUDIT fresh-fold stop-loss gate, training and scoring (registration runs/probes/regaudit/registration.md, appendix B: "新鲜第 1–4 折
# 止损闸（同配方，NP n 36,113 ≥ +.010、下界 > 0、逐折 > 0）"; this script, stoploss_ra.py and their tests: appendix G, written before the
# F1 reading). The F1 arm's recipe (one of L24 W D B R RL) is trained on folds 1-4:
#   - training command of fold k = train_arms.sh's CMD[<arm>] verbatim (the driver's own assignment lines, evaluated here; the driver
#     is sha-pinned) with only "--fold 0 " replaced by "--fold k " (the seed stays the F1 arm's 1234; nothing added); environment as in
#     train_arms.sh, CASMI_RUNS_DIR = runs/probes/regaudit/folds/<arm>/runs; run pointer folds/<arm>/f<k>.rundir, log
#     folds/<arm>/logs/train_f<k>.log. Up to MAX_PAR trainings at once (each ~6.3 GB of GPU memory, measured on 12-06 with three
#     MLP arms at once; host peak 7.8 GiB, measured on the data preparation of this command): a training starts only with >= 7,000 MiB
#     free on the GPU, >= 12 GiB + 2 GiB per own training running free disk (a running training may still add ~1.5 GB; the other
#     drivers stop at 10 GB) and cgroup total_rss + total_shmem + TRAIN_PEAK_GB <= 115 GB;
#   - each fold's last.pt deleted as soon as its training is complete (deletions.log); then each fold scored, one at a time, on every
#     candidate row of its fold
#     by forward_cv_dev.py (RA_DEVICE=cuda; score_fold below = score_gpu.sh's score_arm with --models k=<run> --folds k and the fold
#     in the provenance) into folds/<arm>/f<k>/{scores.parquet, config.json (forward_cv's), provenance.json}; each scoring starts only
#     with total_rss + total_shmem + 48 GB <= 115 GB (the scorer's measured peak 45 GiB), >= 11 GiB disk, >= 4,000 MiB GPU;
#   - end marker runs/probes/regaudit/FOLDS_END: "SCORE_DONE <arm> folds 1-4 gpu <UTC>" or "FAIL <reason> (<UTC>)"; then the reading
#     stoploss_ra.py --arm <arm> (once).
# GPU: as f2_arm.sh: waits while /tmp/casmi_gpu_priority exists and is not its own (5-s polls), creates it atomically ("REGAUDIT
# mlp_folds PID <pid> ..."; the EXIT trap removes it only while it is its own), holds /tmp/casmi_gpu.lock (blocking flock); after 15 min
# of waiting for room with the lock held and no own training running, the lock is released (the priority file kept) and taken again.
# Re-runnable: complete trainings are not repeated, incomplete ones resume from last.pt (--resume), scored folds are kept.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-regaudit/scripts/probes/regaudit/mlp_folds.sh <arm> \
#       > runs/probes/regaudit/logs/mlp_folds.out 2>&1 < /dev/null &
#   bash mlp_folds.sh <arm> --print-cmd K               # fold K's training arguments, one word per line (nothing else runs)
#   bash mlp_folds.sh <arm> --check                     # pins and the expanded commands (nothing is trained or scored)
#   bash mlp_folds.sh --test-score RUN K OUTROOT        # path test: score_fold on the CPU (RA_DEVICE=cpu) with --sample-queries 200,
#                                                       # RUN as fold K's model, into OUTROOT/f<K>/ (no lock, no priority file)
set -u
R=/root/Enveda-CASMI-2026; W=/root/wt-regaudit; PY=$R/.venv/bin/python; O=$R/runs/probes/regaudit
HERE=$W/scripts/probes/regaudit
DRIVER=$HERE/train_arms.sh; SC=$HERE/forward_cv_dev.py; TRAINER=$W/scripts/train_forward.py
PRIO=/tmp/casmi_gpu_priority; LOCK=/tmp/casmi_gpu.lock
TRAIN_PEAK_GB=16; SCORE_PEAK_GB=48; MEM_LIMIT_GB=115; MAX_PAR=3
PIN_FROZEN=a1586bed5b8751a83f0d214934bf098eaaf7dae98d60a21a13a3237701611c15      # registration, first 4,142 bytes
PIN_DRIVER=8975f04bb77730dac00af17fae269f43f7de4927b18cbac791193fc7975aa3c2      # train_arms.sh (d4297dc)
PIN_SCORER=2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8      # forward_cv_dev.py (appendix E)
PIN_TRAINER=9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6     # train_forward.py (appendix B)
DEV=cuda; SAMPLE=""
if [ "${1:-}" = --test-score ]; then
  MODE=test; ARM=test; TRUN=${2:?run}; TK=${3:?fold}; OF=${4:?outroot}; DEV=cpu; SAMPLE="--sample-queries 200"
else
  ARM=${1:-}; MODE=${2:-run}
  case "$ARM" in L24|W|D|B|R|RL) ;; *) echo "usage: mlp_folds.sh <L24|W|D|B|R|RL> [--print-cmd K|--check] | --test-score RUN K OUTROOT" >&2; exit 2 ;; esac
  case "$MODE" in run|--print-cmd|--check) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
  OF=$O/folds/$ARM
fi
L=$OF/logs/mlp_folds.log; END=$O/FOLDS_END
sha() { sha256sum "$1" | cut -d' ' -f1; }
# train_arms.sh's command table (the lines the REGAUDIT self-test also expands): MLP_BASE, L24B, CMD[...] and EP[...]
DRIVER_LINES=$(grep -E '^(MLP_BASE=|declare -A CMD|L24B=|CMD\[)' "$DRIVER")
eval "$DRIVER_LINES"
declare -A FCMD TP PEAK
if [ $MODE != test ]; then
  F1CMD=${CMD[$ARM]}; EPOCHS=${EP[$ARM]}
  N_FOLD=$(grep -o -- '--fold 0 ' <<< "$F1CMD" | wc -l)
  for k in 1 2 3 4; do FCMD[$k]=${F1CMD/--fold 0 /--fold $k }; done
fi
pin_problems() {
  local p="" k
  [ "$(head -c 4142 $O/registration.md | sha256sum | cut -d' ' -f1)" = $PIN_FROZEN ] || p="$p registration-frozen-prefix"
  [ "$(sha $DRIVER)" = $PIN_DRIVER ] || p="$p train_arms.sh"
  [ "$(sha $SC)" = $PIN_SCORER ] || p="$p forward_cv_dev.py"
  [ "$(sha $TRAINER)" = $PIN_TRAINER ] || p="$p train_forward.py"
  if [ $MODE != test ]; then
    [ "$N_FOLD" -eq 1 ] || p="$p fold-substitution($N_FOLD)"
    for k in 1 2 3 4; do [ "${FCMD[$k]/--fold $k /}" != "${FCMD[$k]}" ] && [ "${FCMD[$k]/--fold 0 /}" = "${FCMD[$k]}" ] || p="$p fold-$k"; done
    [ "$EPOCHS" -ge 1 ] 2> /dev/null || p="$p epochs"
  fi
  echo "$p"
}
if [ "$MODE" = --print-cmd ]; then k=${3:-}; case "$k" in 1|2|3|4) ;; *) echo "--print-cmd needs a fold 1-4" >&2; exit 2 ;; esac; printf '%s\n' ${FCMD[$k]}; exit 0; fi
if [ "$MODE" = --check ]; then
  p=$(pin_problems)
  echo "arm $ARM: folds 1-4, $EPOCHS epochs each, at most $MAX_PAR trainings at once; directory $OF"
  echo "F1 arm command (train_arms.sh CMD[$ARM]): $F1CMD"
  for k in 1 2 3 4; do echo "fold $k: env CASMI_RUNS_DIR=$OF/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $TRAINER ${FCMD[$k]} > $OF/logs/train_f$k.log"; done
  echo "scoring fold k: env RA_DEVICE=cuda CASMI_RUNS_DIR=$O/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 $PY $SC --models k=<run> --folds k --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z -> $OF/f<k>/"
  echo "end marker: $END"
  echo "pins: ${p:-all ok}"
  [ -z "$p" ]; exit $?
fi

mkdir -p $OF/logs $O/fwdcv
[ $MODE = run ] && mkdir -p $OF/runs
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
fail() { say "FAIL $*"; [ $MODE = run ] && echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }   # rss + shmem, GB
disk_gib() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
free_mib() { if [ $DEV = cpu ]; then echo 999999; else nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; fi; }
epochs_of() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }
alive() { [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
score_fold() {   # $1 fold: score_gpu.sh's score_arm for fold $1 (forward_cv_dev.py --models k=<run> --folds k; the fold in the provenance)
  local k=$1 rd d log r
  rd=$(cat $OF/f$k.rundir); d=$OF/f$k; log=$OF/logs/score_f$k.log
  if [ -f $d/scores.parquet ] && [ -f $d/provenance.json ]; then say "f$k: scored earlier"; return 0; fi
  env RA_DEVICE=$DEV CASMI_RUNS_DIR=$O/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
    $PY $SC --models $k=$rd --folds $k --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z $SAMPLE > $log 2>&1
  local rc=$?
  r=$(grep 'Run directory' $log | tail -1 | awk '{print $3}')
  if [ $rc -ne 0 ] || [ -z "$r" ] || [ ! -f $r/scores.parquet ]; then say "f$k: scoring FAILED rc $rc ($(tail -1 $log | cut -c1-150))"; return 1; fi
  mkdir -p $d && cp $r/scores.parquet $r/config.json $d/ && rm -rf $r
  $PY - "$ARM" "$k" "$rd" "$d" "$SC" "$DEV" <<'PYEOF'
import hashlib, json, sys, torch, time
a, k, rd, d, sc, dev = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
ck = torch.load(f"{rd}/best.pt", map_location="cpu", weights_only=False)
json.dump({"arm": a, "fold": int(k), "run": rd, "weights_sha256": sha(f"{rd}/best.pt"), "epoch": int(ck["epoch"]), "vocab_sha256": sha(f"{rd}/vocab.npz"),
           "scorer": sc, "scorer_sha256": sha(sc), "device": dev, "scores_sha256": sha(f"{d}/scores.parquet"),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{d}/provenance.json", "w"), indent=1)
PYEOF
  say "f$k: scored ($(grep -E 'scores; non-finite' $log | tail -1 | cut -c1-80))"
}
p=$(pin_problems); [ -z "$p" ] || fail "pins:$p"
# the main REGAUDIT reading, when it exists, must have chosen this arm (a replica / fresh folds of another arm would be wasted)
F1_SEEN=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('F1', {}).get('arm', '-'))" $O/read.json 2> /dev/null || echo none)
[ $MODE = test ] || [ "$F1_SEEN" = none ] || [ "$F1_SEEN" = "$ARM" ] || fail "read.json chose F1 arm $F1_SEEN, not $ARM"
if [ $MODE = test ]; then
  [ -f $TRUN/best.pt ] && [ -f $TRUN/vocab.npz ] || fail "test: $TRUN has no best.pt / vocab.npz"
  [ -e $OF/f$TK ] && fail "test: $OF/f$TK exists"
  echo "$TRUN" > $OF/f$TK.rundir
  say "test PID $$: score_fold $TK on the CPU ($SAMPLE) with $TRUN -> $OF/f$TK"
  n=0
  until [ $(( $(mem_gb) + SCORE_PEAK_GB )) -le $MEM_LIMIT_GB ]; do
    [ $((n % 20)) -eq 0 ] && say "test: waiting for host memory (rss + shmem $(mem_gb) GB + $SCORE_PEAK_GB <= $MEM_LIMIT_GB)"; n=$((n + 1)); sleep 15
  done
  say "test: start (rss + shmem $(mem_gb) GB)"
  score_fold $TK || fail "test scoring"
  say "test: done"; exit 0
fi
rm -f $END
say "mlp_folds PID $$ start: arm $ARM, folds 1-4, $EPOCHS epochs; fold 1 command: ${FCMD[1]}"
MINE="REGAUDIT mlp_folds PID $$ "
own_prio() { grep -q "$MINE" $PRIO 2> /dev/null; }
claim_prio() { ( set -C; echo "$MINE($(date -u +%FT%TZ)): fresh folds 1-4 of $ARM (trainings ~2 h, then four fold scorings)" > $PRIO ) 2> /dev/null; }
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
# disk: a running training may still add ~1.5 GB (last.pt 0.9, best.pt 0.3, ema.pt 0.3): the free-disk floor rises by 2 GiB per own
# training alive, so that the other drivers' 10 GB lines are not crossed
room_ok() { [ $(( $(mem_gb) + $1 )) -le $MEM_LIMIT_GB ] && [ "$(disk_gib)" -ge $(( $2 + 2 * $(n_alive) )) ] && [ "$(free_mib)" -ge $3 ]; }
n_alive() { local c=0 k; for k in "${!TP[@]}"; do alive ${TP[$k]} && c=$((c + 1)); done; echo $c; }
sample_peaks() { local k h; for k in "${!TP[@]}"; do h=$(awk '/^VmHWM:/{print $2}' /proc/${TP[$k]}/status 2> /dev/null); [ -n "$h" ] && [ "$h" -gt "${PEAK[$k]:-0}" ] && PEAK[$k]=$h; done; }
declare -A DONE
finish_fold() {   # $1 fold whose training process has ended: exit code, peak, epochs; last.pt deleted at once when complete
  local k=$1 rd rc sz
  wait ${TP[$k]}; rc=$?; DONE[$k]=1
  rd=$(cat $OF/f$k.rundir 2> /dev/null || true)
  say "f$k: training exited rc $rc; $( [ -n "$rd" ] && epochs_of $rd || echo 0) epochs; peak RSS $(( ${PEAK[$k]:-0} / 1024 )) MiB (VmHWM, sampled every 5-15 s)"
  if [ -n "$rd" ] && [ "$(epochs_of $rd)" -ge $EPOCHS ] && [ -f $rd/last.pt ]; then
    sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt
    printf '%s AZ\tREGAUDIT mlp_folds: deleted %s/last.pt (%s; resume state of the finished fold-%s run of %s; best.pt kept)\n' \
      "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$rd" "$sz" "$k" "$ARM" >> $R/deletions.log
    say "f$k: deleted $rd/last.pt ($sz; deletions.log)"
  fi
}
reap() { local k; for k in "${!TP[@]}"; do [ -z "${DONE[$k]:-}" ] && ! alive ${TP[$k]} && finish_fold $k; done; }
wait_room() {   # $1 peak GB, $2 min free disk GiB, $3 min free GPU MiB, $4 label, $5 max own trainings running: returns holding the lock
  local n=0
  while true; do
    sample_peaks; reap
    if [ $(n_alive) -lt $5 ] && room_ok $1 $2 $3; then
      [ $HELD -eq 1 ] && return 0
      acquire_gpu; n=0; continue
    fi
    [ $((n % 20)) -eq 0 ] && say "$4: waiting (own trainings $(n_alive) < $5; rss + shmem $(mem_gb) GB + $1 <= $MEM_LIMIT_GB; disk $(disk_gib) GiB >= $2 + 2 x own trainings; GPU free $(free_mib) MiB >= $3)"
    n=$((n + 1)); sleep 15
    if [ $HELD -eq 1 ] && [ $(n_alive) -eq 0 ] && [ $n -ge 60 ]; then flock -u 9; HELD=0; n=0; say "$4: 15 min waiting with the lock held and no own training: lock released (priority file kept)"; fi
  done
}
start_fold() {   # $1 fold: start (or resume) its training in the background; returns once the model is on the GPU (or after 10 min)
  local k=$1 rd log r i m0 c
  rd=$(cat $OF/f$k.rundir 2> /dev/null || true); log=$OF/logs/train_f$k.log
  m0=$(grep -c '^Model .* GPU memory' $log 2> /dev/null); m0=${m0:-0}
  if [ -n "$rd" ]; then
    say "f$k: resume $rd"
    env CASMI_RUNS_DIR=$OF/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY $W/scripts/train_forward.py --resume $rd >> $log 2>&1 &
  else
    say "f$k: start (${FCMD[$k]})"
    env CASMI_RUNS_DIR=$OF/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY $W/scripts/train_forward.py ${FCMD[$k]} > $log 2>&1 &
  fi
  TP[$k]=$!
  for i in $(seq 1 120); do
    if [ ! -f $OF/f$k.rundir ]; then
      r=$(grep -m1 '^Run directory:' $log 2> /dev/null | sed 's/^Run directory: //')
      [ -n "$r" ] && { echo "$r" > $OF/f$k.rundir; say "f$k: run directory $r"; }
    fi
    c=$(grep -c '^Model .* GPU memory' $log 2> /dev/null); [ "${c:-0}" -gt "$m0" ] && break
    alive ${TP[$k]} || break
    sample_peaks; sleep 5
  done
  say "f$k: training PID ${TP[$k]} ($(grep '^Model .* GPU memory' $log 2> /dev/null | tail -1 | cut -c1-100))"
}
acquire_gpu
# ---- trainings (folds 1-4; at most MAX_PAR at once), resumable
TODO=""
for k in 1 2 3 4; do
  rd=$(cat $OF/f$k.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(epochs_of $rd)" -ge $EPOCHS ]; then say "f$k: trained earlier ($rd)"; else TODO="$TODO $k"; fi
done
for k in $TODO; do
  wait_room $TRAIN_PEAK_GB 12 7000 "f$k training" $MAX_PAR
  start_fold $k
done
n=0
while [ $(n_alive) -gt 0 ]; do
  sample_peaks; reap
  [ $((n % 240)) -eq 0 ] && say "trainings running: $(for k in "${!TP[@]}"; do alive ${TP[$k]} && printf 'f%s (%s epoch lines, peak %s MiB) ' $k "$(grep -c '^epoch ' $OF/logs/train_f$k.log)" $(( ${PEAK[$k]:-0} / 1024 )); done)"
  n=$((n + 1)); sleep 15
done
reap
for k in 1 2 3 4; do
  rd=$(cat $OF/f$k.rundir 2> /dev/null || true)
  [ -n "$rd" ] && [ "$(epochs_of $rd)" -ge $EPOCHS ] || fail "f$k did not finish $EPOCHS epochs ($rd)"
  if [ -f $rd/last.pt ]; then   # a fold completed by an earlier invocation that stopped before its deletion
    sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt
    printf '%s AZ\tREGAUDIT mlp_folds: deleted %s/last.pt (%s; resume state of the finished fold-%s run of %s; best.pt kept)\n' \
      "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M')" "$rd" "$sz" "$k" "$ARM" >> $R/deletions.log
    say "f$k: deleted $rd/last.pt ($sz; deletions.log)"
  fi
done
# ---- scoring, one fold at a time (forward_cv_dev.py on the GPU)
for k in 1 2 3 4; do
  wait_room $SCORE_PEAK_GB 11 4000 "f$k scoring" 1
  say "f$k: scoring start (rss + shmem $(mem_gb) GB)"
  score_fold $k || fail "f$k scoring"
done
for k in 1 2 3 4; do [ -f $OF/f$k/scores.parquet ] && [ -f $OF/f$k/provenance.json ] || fail "f$k: scores / provenance missing"; done
flock -u 9; HELD=0; say "GPU lock released"
echo "SCORE_DONE $ARM folds 1-4 gpu $(date -u +%FT%TZ)" > $END
say "SCORE_DONE (folds/$ARM/f1..f4; next: stoploss_ra.py --arm $ARM, once)"
