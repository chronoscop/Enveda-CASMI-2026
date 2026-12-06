#!/bin/bash
# FFADD step 1 driver (registration runs/probes/ffadd/registration.md, sections 1 and 3; frozen prefix = its first 4,958 bytes,
# sha256 859537ed...; this driver's sha256 is in its appendix A). Re-runnable: finished pieces are skipped, a training run resumes from
# its last.pt. No reading is run here (the main session runs read_ffadd.py once after SCORE_DONE).
#  0) checks: the registration's frozen prefix; the pinned files (pins.sha256: training code of main 5b45970, the FF-LEN recipe, this
#     arm's scorer / gate / check / reader, the production FF fold-1..4 models and archive); gate/prep_cpu.json passed with gate_ff.py.
#  1) waits (polling every 300 s) until runs/probes/gnn768/5fold/s2 has RANKS_DONE and the process in s2/logs/train2.pid (s2_train.sh)
#     has exited (registration section 3: FF training only after RANKS_DONE; a RANKS_FAIL / TRAIN2_END FAIL is logged and waited
#     through, so a re-run of S_g4's step 2 keeps the GPU), or until the main session writes runs/probes/ffadd/GO_WITHOUT_S2;
#     CHAIN_FAIL (time) if neither by 12-07 06:00 AZ (13:00Z, the step-1 reading deadline, which also stops every later step that
#     has not started by then; a fold is not started unless about 3 h remain). Appendix A supplement: review items 1, 2, hint 1.
#     Then waits until registration.md carries appendix A with this driver's sha256 and matches registration.sha256 (same deadline).
#  2) the scoring-path gate, GPU part: waits while /tmp/casmi_gpu_priority exists, holds /tmp/casmi_gpu.lock, re-scores the production
#     FF fold-k models (k = 1..4; runs/fwdcv_20261020T132042Z_3's "models") on 200 sampled base queries of fold k (ff_score_fold.py
#     --sample-bases 200 --sample-seed 20261202) -> gate/prod_f<k>; releases the lock; gate_ff.py --gpu -> gate/gate.json. Not passed
#     -> CHAIN_FAIL, nothing is trained.
#  3) per fold k = 1, 2, 3, 4 (serial: one FragForward training holds about 13 GB of the 24 GB GPU): waits for >= 10 GiB free disk and
#     cgroup total_rss < 70 GiB; waits while /tmp/casmi_gpu_priority exists; holds /tmp/casmi_gpu.lock; trains FF-L24 fold k =
#     scripts/train_fragforward.py (main tree, unchanged) with FF-LEN's fold-0 command and only --fold changed (24 epochs, seed 1234,
#     --workers 12; run directory under runs/probes/ffadd/runs, recorded in f<k>.rundir as soon as it is printed; its config.json must
#     differ from FF-LEN's only in fold, else the run is stopped and the chain fails; up to 3 attempts, resuming from last.pt); deletes
#     the FragForward piece cache the run wrote under artifacts/fragment_sets (deletions.log); scores every candidate row of fold k
#     with the run's best.pt (ff_score_fold.py, memfrac .40, 12 featurizing processes + 2 torch threads; up to 2 attempts) ->
#     scores/ffl24_f<k>; releases the lock; check_ffl24.py (rows, keys, non-finite positions vs the production FF archive's fold k)
#     -> scores/ffl24_f<k>/check.json; on a pass deletes the run's last.pt (deletions.log), on a fail stops (CHAIN_FAIL).
#  4) runs/probes/ffadd/FFADD_CHAIN_END = SCORE_DONE, or CHAIN_FAIL <reason> (<UTC>).
#   setsid nohup bash /root/wt-ffadd/scripts/probes/ffadd/ffadd_chain.sh > runs/probes/ffadd/logs/chain.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-ffadd/scripts/probes/ffadd
PY=$R/.venv/bin/python
P=$R/runs/probes/ffadd
S2=$R/runs/probes/gnn768/5fold/s2
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
CACHE_DIR=$R/artifacts/fragment_sets
DEADLINE_UTC=2026-12-07T13:00:00Z     # 12-07 06:00 AZ
POLL=300
GIB=$((1024 * 1024 * 1024))
REG_LEN0=4958
REG_SHA0=859537ed6958730822895384d58612dbadb7c5197ae938a47b4a539a4033e094
FFLEN_CFG=$R/runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z/config.json
PROTECTED_CACHES="5af2c82e445b5e69_c78c42e424a367c6.npz 5af2c82e445b5e69_6713224a703ecefc.npz"
declare -A PROD=([1]=$R/runs/ffwd_20261013T222450Z [2]=$R/runs/ffwd_20261013T231528Z [3]=$R/runs/ffwd_20261014T000244Z
                 [4]=$R/runs/ffwd_20261014T004957Z)
PINS_FILE=$HERE/pins.sha256           # "<sha256>  <absolute path>" (sha256sum -c format); its own sha256 is in appendix A

log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/chain.log; }
fail() { log "CHAIN_FAIL $*"; echo "CHAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
now() { date -u +%s; }
deadline_ok() { [ "$(now)" -lt "$DEADLINE" ]; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1 | tr -dc 0-9; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc 0-9; }
newlog() { local f=$L/$1.log; [ -e "$f" ] && f=$L/$1_$(date -u +%Y%m%dT%H%M%SZ).log; echo "$f"; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2> /dev/null; }
json_field() { $PY -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))" "$1" "$2" 2> /dev/null; }
del_note() { printf '%s FFADD (ffadd_chain.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }

pins_ok() {
  # the registration's frozen prefix and every pinned file (pins.sha256: "<sha256>  <path>" lines, sha256sum format)
  [ "$(head -c $REG_LEN0 $P/registration.md | sha256sum | cut -d' ' -f1)" = $REG_SHA0 ] || { echo "registration frozen prefix changed"; return 1; }
  local out
  out=$(cd / && sha256sum --quiet -c $PINS_FILE 2>&1) || { echo "pinned files changed: $out"; return 1; }
  echo "pins ok ($(grep -c . $PINS_FILE) files)"
}

appendix_ok() {
  # registration.md carries appendix A with this driver's sha256 (after the frozen prefix) and equals registration.sha256's first line
  tail -c +$((REG_LEN0 + 1)) $P/registration.md 2> /dev/null | grep -q "$SELF_SHA" \
    && [ "$(sha256sum $P/registration.md | cut -d' ' -f1)" = "$(head -1 $P/registration.sha256 2> /dev/null | cut -d' ' -f1)" ]
}

wait_appendix() {
  local n=0
  until appendix_ok; do
    deadline_ok || fail "time: appendix A with this driver's sha256 ($SELF_SHA) not found by 12-07 06:00 AZ"
    [ $((n % 12)) -eq 0 ] && log "waiting for appendix A (registration.md with this driver's sha256 and a matching registration.sha256)"
    n=$((n + 1)); sleep $POLL
  done
  log "appendix A present (driver sha256 $SELF_SHA; registration.md $(sha256sum $P/registration.md | cut -c1-16))"
}

s2_alive() {
  local pid
  pid=$(cat $S2/logs/train2.pid 2> /dev/null)
  [ -n "$pid" ] && [ -r /proc/$pid/cmdline ] && tr '\0' ' ' < /proc/$pid/cmdline 2> /dev/null | grep -q 's2_train.sh'
}

s2_marker() {
  if [ -f $S2/RANKS_DONE ]; then echo "RANKS_DONE ($(head -c 120 $S2/RANKS_DONE | tr '\n' ' '))"
  elif [ -f $S2/RANKS_FAIL ]; then echo "RANKS_FAIL ($(head -c 200 $S2/RANKS_FAIL | tr '\n' ' '))"
  elif [ -f $S2/TRAIN2_END ] && grep -q FAIL $S2/TRAIN2_END; then echo "TRAIN2_END FAIL ($(head -c 200 $S2/TRAIN2_END | tr '\n' ' '))"
  fi
}

wait_s2() {
  local n=0 m
  while true; do
    m=$(s2_marker)
    if [ -f $S2/RANKS_DONE ] && ! s2_alive; then
      log "GNN768-ADD step 2 finished: $m; its driver (PID $(cat $S2/logs/train2.pid 2> /dev/null)) has exited"
      return 0
    fi
    if [ -f $P/GO_WITHOUT_S2 ]; then
      log "GO_WITHOUT_S2 present (main session): $(head -c 200 $P/GO_WITHOUT_S2 | tr '\n' ' '); starting without RANKS_DONE (marker: ${m:-none})"
      return 0
    fi
    deadline_ok || fail "time: GNN768-ADD step 2 RANKS_DONE (with its driver exited) or GO_WITHOUT_S2 not seen by 12-07 06:00 AZ"
    if [ $((n % 12)) -eq 0 ]; then
      log "waiting for GNN768-ADD step 2 (marker: ${m:-none}; driver alive: $(s2_alive && echo yes || echo no); last line: $(tail -1 $S2/logs/train2.log 2> /dev/null | cut -c1-160))"
    fi
    n=$((n + 1))
    sleep $POLL
  done
}

acquire_gpu() {
  # $1: what; waits while the priority file exists, then for the lock (fd 9); fails at the deadline
  local n=0 u
  while true; do
    deadline_ok || fail "time: $1 had not started by 12-07 06:00 AZ"
    if [ -e $PRIO ]; then
      [ $((n % 10)) -eq 0 ] && log "$1: waiting for $PRIO to disappear"
      n=$((n + 1)); sleep 60; continue
    fi
    exec 9> $LOCK
    if flock -w 300 9; then
      if [ -e $PRIO ]; then flock -u 9; exec 9>&-; log "$1: $PRIO appeared while waiting for the lock; giving way"; continue; fi
      break
    fi
    exec 9>&-
    [ $((n % 6)) -eq 0 ] && log "$1: GPU lock busy"
    n=$((n + 1))
  done
  for i in $(seq 1 30); do
    u=$(gpu_used_mib)
    [ -z "$u" ] || [ "$u" -lt 6144 ] && break
    [ $i -eq 1 ] && log "$1: lock held but the GPU shows $u MiB in use; waiting up to 30 min for it to drop below 6 GiB"
    sleep 60
  done
  log "$1: GPU lock held (GPU in use $(gpu_used_mib) MiB; free disk $(( $(free_disk) / GIB )) GiB; cgroup total_rss $(( $(rss) / GIB )) GiB)"
}

release_gpu() { flock -u 9; exec 9>&-; log "GPU lock released"; }

wait_resources() {
  local n=0 r f
  while true; do
    deadline_ok || fail "time: $1 had not started by 12-07 06:00 AZ"
    r=$(rss); f=$(free_disk)
    [ "$r" -lt $((70 * GIB)) ] && [ "$f" -ge $((10 * GIB)) ] && return 0
    [ $((n % 10)) -eq 0 ] && log "$1: waiting for resources (cgroup total_rss $((r / GIB)) GiB < 70, free disk $((f / GIB)) GiB >= 10)"
    n=$((n + 1)); sleep 60
  done
}

epochs_done() {
  [ -f "$1/history.json" ] || { echo 0; return; }
  $PY -c "import json,sys; print(sum(1 for e in json.load(open(sys.argv[1])) if e['epoch'] >= 0))" "$1/history.json" 2> /dev/null || echo 0
}

recipe_ok() {
  # $1 run dir, $2 fold: config.json = FF-LEN's fold-0 recipe with only the fold changed (git keys aside; resume as saved)
  $PY - "$FFLEN_CFG" "$1/config.json" "$2" << 'PYEOF'
import json, sys
ref, cfg, k = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
git = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
diff = sorted(x for x in set(ref) | set(cfg) if ref.get(x) != cfg.get(x) and x not in git)
print(diff)
sys.exit(0 if diff == ["fold"] and cfg["fold"] == k else 1)
PYEOF
}

run_train() {
  # $1 fold, $2 log, $3 run dir to resume ("" = fresh); started in the background of this shell (the caller reads $!)
  if [ -n "$3" ]; then
    env CASMI_RUNS_DIR=$P/runs PYTHONPATH=$R/src:$R/scripts OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      NUMEXPR_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
      $PY scripts/train_fragforward.py --resume $3 --workers 12 > $2 2>&1 < /dev/null &
  else
    env CASMI_RUNS_DIR=$P/runs PYTHONPATH=$R/src:$R/scripts OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      NUMEXPR_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
      $PY scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold $1 \
      --dim 512 --gnn-layers 8 --frag-dim 128 --hidden 512 --dropout 0.1 --null-prior 0.45 --null-tau 0.05 --lr 0.001 \
      --batch-size 512 --epochs 24 --min-explained 0.5 --max-peaks 64 --dev-max 5000 --dev-decoys 49 --seed 1234 --workers 12 \
      > $2 2>&1 < /dev/null &
  fi
}

run_score() {
  # $1 fold, $2 run dir, $3 out dir, $4 log, then extra arguments (the gate's sampling)
  local k=$1 rd=$2 out=$3 lg=$4
  shift 4
  env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -I $HERE/ff_score_fold.py --fold $k --run $rd --out $out --device cuda --memfrac 0.40 --workers 12 --threads 2 "$@" > $lg 2>&1 < /dev/null
}

run_gate_check() { $PY -I $HERE/gate_ff.py --gpu > $1 2>&1 < /dev/null; }
run_check() { $PY -I $HERE/check_ffl24.py --fold $1 --scores $2 --run $3 2>&1 < /dev/null; }

gate_gpu() {
  local k d a rc lg
  if ok_json $P/gate/gate.json && [ "$(json_field $P/gate/gate.json gate_sha256)" = "$(sha256sum $HERE/gate_ff.py | cut -d' ' -f1)" ]; then
    log "scoring-path gate: already passed (gate/gate.json); skipped"
    return 0
  fi
  ok_json $P/gate/prep_cpu.json && [ "$(json_field $P/gate/prep_cpu.json gate_sha256)" = "$(sha256sum $HERE/gate_ff.py | cut -d' ' -f1)" ] \
    || fail "scoring-path gate: the CPU part (gate/prep_cpu.json) has not passed with this gate_ff.py"
  acquire_gpu "scoring-path gate"
  for k in 1 2 3 4; do
    d=$P/gate/prod_f$k
    if [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then log "gate fold $k: re-scores exist"; continue; fi
    rc=1
    for a in 1 2; do
      deadline_ok || { release_gpu; fail "time: the gate re-scores had not finished by 12-07 06:00 AZ"; }
      lg=$(newlog gate_prod_f${k}_a$a)
      log "gate fold $k: re-scoring ${PROD[$k]}/best.pt on 200 sampled base queries (attempt $a)"
      run_score $k ${PROD[$k]} $d $lg --sample-bases 200 --sample-seed 20261202
      rc=$?
      echo "rc $rc" >> $lg
      if [ $rc -eq 0 ] && [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then
        log "gate fold $k: $(grep 'done:' $lg | tail -1)"
        break
      fi
      rc=1
      log "gate fold $k: attempt $a failed (see $lg)"
      sleep 60
    done
    [ $rc -eq 0 ] || { release_gpu; fail "scoring-path gate: re-scoring the production fold-$k model failed twice"; }
  done
  release_gpu
  lg=$(newlog gate_check)
  run_gate_check $lg
  rc=$?
  log "scoring-path gate (gate_ff.py --gpu, rc $rc): $(grep -E '^fold|^GATE' $lg | tr '\n' ' ' | cut -c1-1500)"
  [ $rc -eq 0 ] || fail "scoring-path gate did not pass (gate/gate.json; $lg): nothing is trained"
}

delete_new_caches() {
  # $1 fold, $2 epoch second the fold's first training attempt started: piece caches this run wrote (new names, not protected)
  local f b sz
  [ -d $CACHE_DIR ] || return 0
  for f in $CACHE_DIR/*.npz; do
    [ -e "$f" ] || continue
    b=$(basename $f)
    case " $PROTECTED_CACHES " in *" $b "*) continue ;; esac
    grep -qx "$b" $L/caches_before_f$1.txt 2> /dev/null && continue
    [ "$(stat -c %Y $f)" -ge "$2" ] || continue
    sz=$(du -h $f | cut -f1)
    rm -f $f && del_note $f "$sz; FragForward piece cache written by the FF-L24 fold-$1 training (train_fragforward.py fragment_flat), already loaded by it; regenerated automatically when needed"
    log "fold $1: deleted the piece cache $b ($sz)"
  done
}

train_fold() {
  # $1 fold -> 0 when the run has 24 epochs (f<k>.rundir); fails the chain on a recipe mismatch
  local k=$1 a rd lg tp rc out
  [ -f $L/train_f$k.start ] || now > $L/train_f$k.start
  [ -f $L/caches_before_f$k.txt ] || ls $CACHE_DIR 2> /dev/null > $L/caches_before_f$k.txt
  for a in 1 2 3; do
    rd=$(cat $P/f$k.rundir 2> /dev/null || true)
    if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then return 0; fi
    deadline_ok || return 99
    lg=$(newlog train_f${k}_a$a)
    if [ -n "$rd" ] && [ -f $rd/last.pt ]; then
      log "fold $k: training attempt $a: resume $rd ($(epochs_done $rd) epochs done)"
      run_train $k $lg $rd
      tp=$!
    else
      [ -n "$rd" ] && log "fold $k: $rd has no last.pt (stopped before its first epoch); a fresh run"
      log "fold $k: training attempt $a: fresh run (FF-LEN's command, --fold $k)"
      run_train $k $lg ""
      tp=$!
      rd=""
      while true; do   # until the run directory and its config.json exist, or the process has ended
        rd=$(sed -n 's/^Run directory: //p' $lg | head -1)
        [ -n "$rd" ] && [ -f $rd/config.json ] && break
        kill -0 $tp 2> /dev/null || break
        sleep 2
      done
      if [ -n "$rd" ] && [ -f $rd/config.json ]; then
        echo "$rd" > $P/f$k.rundir
        if ! out=$(recipe_ok $rd $k); then
          if kill -0 $tp 2> /dev/null && tr '\0' ' ' < /proc/$tp/cmdline | grep -q train_fragforward.py; then kill $tp; fi
          wait $tp 2> /dev/null
          fail "fold $k: the run's config.json differs from FF-LEN's recipe in $out ($rd); stopped"
        fi
        log "fold $k: run directory $rd (config = FF-LEN's recipe, fold $k)"
      fi
    fi
    echo $tp > $L/train_f$k.pid
    wait $tp
    rc=$?
    echo "rc $rc" >> $lg
    rd=$(cat $P/f$k.rundir 2> /dev/null || true)
    log "fold $k: training attempt $a rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0); $(grep '^Total' $lg | tail -1)"
    if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then return 0; fi
    sleep 60
  done
  return 1
}

score_fold() {
  # $1 fold, $2 run dir -> scores/ffl24_f<k>
  local k=$1 rd=$2 d=$P/scores/ffl24_f$1 a rc lg
  if [ -f $d/scores.parquet ] && [ -f $d/config.json ] && [ "$(json_field $d/config.json weights_sha256)" = "$(sha256sum $rd/best.pt | cut -d' ' -f1)" ]; then
    log "fold $k: scores exist"
    return 0
  fi
  for a in 1 2; do
    deadline_ok || return 99
    lg=$(newlog score_f${k}_a$a)
    log "fold $k: scoring every candidate row with $rd/best.pt (attempt $a)"
    run_score $k $rd $d $lg
    rc=$?
    echo "rc $rc" >> $lg
    if [ $rc -eq 0 ] && [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then
      log "fold $k scored: $(grep 'done:' $lg | tail -1)"
      return 0
    fi
    log "fold $k: scoring attempt $a rc $rc (see $lg)"
    sleep 60
  done
  return 1
}

fold_step() {
  local k=$1 d=$P/scores/ffl24_f$1 rd out rc sz msg
  rd=$(cat $P/f$k.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && ok_json $d/check.json && [ "$(epochs_done $rd)" -ge 24 ] && [ "$(json_field $d/check.json run)" = "$(readlink -f $rd)" ] \
     && [ "$(json_field $d/check.json best_pt_sha256)" = "$(sha256sum $rd/best.pt | cut -d' ' -f1)" ]; then
    log "fold $k: trained, scored and checked; skipped"
  else
    [ $(( $(now) + 3 * 3600 )) -le $DEADLINE ] || fail "time: fold $k would not finish before 12-07 06:00 AZ (a fold needs about 3 h)"
    msg=$(pins_ok); rc=$?; log "fold $k: $msg"; [ $rc -eq 0 ] || fail "fold $k: $msg"
    wait_resources "fold $k"
    acquire_gpu "fold $k"
    [ $(( $(now) + 3 * 3600 )) -le $DEADLINE ] || { release_gpu; fail "time: fold $k would not finish before 12-07 06:00 AZ (a fold needs about 3 h)"; }
    msg=$(pins_ok); rc=$?; log "fold $k (lock held): $msg"; [ $rc -eq 0 ] || { release_gpu; fail "fold $k: $msg"; }
    train_fold $k
    rc=$?
    [ $rc -eq 99 ] && { release_gpu; fail "time: fold $k training had not finished by 12-07 06:00 AZ"; }
    [ $rc -eq 0 ] || { release_gpu; fail "fold $k: training did not finish 24 epochs in 3 attempts (logs/train_f${k}_a*.log)"; }
    rd=$(cat $P/f$k.rundir)
    log "fold $k: trained ($rd: 24 epochs, best.pt epoch $($PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" $rd/best.pt 2> /dev/null))"
    delete_new_caches $k "$(cat $L/train_f$k.start)"
    score_fold $k $rd
    rc=$?
    release_gpu
    [ $rc -eq 99 ] && fail "time: fold $k scoring had not finished by 12-07 06:00 AZ"
    [ $rc -eq 0 ] || fail "fold $k: scoring failed twice (logs/score_f${k}_a*.log)"
    out=$(run_check $k $d $rd)
    rc=$?
    log "fold $k check (rc $rc): $out"
    [ $rc -eq 0 ] || fail "fold $k: structural check failed (scores/ffl24_f$k/check.json); last.pt kept"
  fi
  if [ -n "$rd" ] && [ -f $rd/last.pt ]; then
    sz=$(du -h $rd/last.pt | cut -f1)
    rm -f $rd/last.pt
    del_note $rd/last.pt "$sz; optimizer + last-epoch state of the finished fold-$k FF-L24 run (24 epochs; best.pt kept; scores in runs/probes/ffadd/scores/ffl24_f$k; re-creatable by re-training with ffadd_chain.sh)"
    log "fold $k: deleted $rd/last.pt ($sz)"
  fi
}

main() {
  L=$P/logs
  END=$P/FFADD_CHAIN_END
  DEADLINE=$(date -u -d $DEADLINE_UTC +%s)
  SELF_SHA=$(sha256sum $HERE/ffadd_chain.sh | cut -d' ' -f1)
  mkdir -p $L $P/runs $P/scores $P/gate
  cd $R || exit 1
  echo $$ > $L/chain.pid
  trap 'log "driver received a signal; exiting (children keep running)"; exit 143' TERM INT
  if [ -f $END ] && grep -q '^SCORE_DONE' $END; then log "FFADD_CHAIN_END is already SCORE_DONE; nothing to do"; exit 0; fi
  rm -f $END
  log "driver start PID $$; branch ffadd $(git -C $HERE rev-parse --short HEAD 2> /dev/null) (dirty: $(git -C $HERE status --porcelain --untracked-files=no 2> /dev/null | wc -l) files); ffadd_chain.sh $SELF_SHA; deadline $DEADLINE_UTC"
  msg=$(pins_ok); rc=$?; log "$msg"; [ $rc -eq 0 ] || fail "$msg"
  wait_s2
  wait_appendix
  msg=$(pins_ok); rc=$?; log "$msg"; [ $rc -eq 0 ] || fail "$msg"
  gate_gpu
  for k in 1 2 3 4; do
    fold_step $k
  done
  msg=$(pins_ok); rc=$?; log "before SCORE_DONE: $msg"; [ $rc -eq 0 ] || fail "$msg"
  log "SCORE_DONE (four folds trained, scored and checked)"
  echo "SCORE_DONE" > $END
}

[ "${FFADD_SOURCE_ONLY:-0}" = 1 ] && return 0
main "$@"; exit $?
