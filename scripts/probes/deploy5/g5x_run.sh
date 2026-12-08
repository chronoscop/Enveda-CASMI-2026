#!/bin/bash
# G5x (TUNE-1206 registration appendix R13 item 4): S_g5's five external batches rerun on this RTX 5090 host with S_g5's deployment
# bundle, the commands of deploy5 step 3 unchanged (s5_step3.sh aba2d94: step6 + pipe(); the 4090 run runs/probes/deploy5/step3/logs/step3.log
# lines 77-96, 12-07 16:06 - 20:06 AZ): the ref variant runs/probes/deploy5/bundles/casmi-v3-s3t17c-nn-g5-ref (S_g5's deployment bundle
# casmi-v3-s3t17c-nn-g5 by hard links + S_g's groups as the research-only gl ref arm; casmi_bundle.json d2fcd837...), gl_pipe_run.py
# --gl-arms --threads 28 --mem-fraction 0.5 --alias outputs/datasets/casmi-popularity-alias, CASMI_GPU_WORKERS=4, BLAS 1 thread, under
# guard.py 100, no taskset; batches e180 otherlight othernp r2 myco. Output runs/probes/deploy5/ext_g5x (names G5_<b>, as the 4090 run;
# never runs/probes/deploy5/ext). Then, as step 6: check_gate_gl.py ext and the Myco run check, and the noise-floor command
# (ext_read_g6.py --dry --runs <G5x> --name G5 --out ext_g5x/noise_dry); then g5x_noise.py record (g5x_record.json) and noise
# (g5x_noise.json: n', threshold max(36, 2 n')). End marker ext_g5x/G5X_END: "DONE n' <n> threshold <t> ..." or "FAIL <reason>".
# Resumable per batch: a finished batch (G5_<b>/submission_manifest.json and run_G5_<b>.json) is skipped; a half-written one (its folder,
# its _work folder or its run json without the other) is refused (FAIL; the main session inspects and removes it).
# GPU: /tmp/casmi_gpu.lock per batch (fd 9, >= 13,000 MiB free); the priority file /tmp/casmi_gpu_priority ("DEPLOY5 G5x rerun PID <pid> ...")
# is claimed before the first batch and held to the end of the last one (a foreign one is waited for, a stale one taken over and logged);
# the EXIT trap removes only ours.
# Memory: a batch starts only when cgroup (total_rss + total_shmem) + 42 GB <= 90 GB and >= 13 GB disk are free (reserve 42 = the largest
# total_rss rise of the 4090 run, otherlight 28.3 -> 69.2 GB; e180 +29.4, othernp +25.2, r2 +32.7, myco +23.0 GB); checks / readers 8 GB.
# Times on the 4090: e180 56.0, otherlight 31.6, othernp 66.2, r2 59.7, myco 26.9 min (4.0 h).
#   check:  bash /root/wt-deploy5/scripts/probes/deploy5/g5x_run.sh --check
#   run:    cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy5/scripts/probes/deploy5/g5x_run.sh \
#               >> runs/probes/deploy5/ext_g5x/driver.out 2>&1 < /dev/null &
#   stop:   kill -TERM -- -<PGID>   (PGID = runs/probes/deploy5/ext_g5x/driver.pid)
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-deploy5
D=$W/scripts/probes/deploy5
X=$W/scripts/probes/gnnlong_step2
ME=$D/g5x_run.sh
PY=$R/.venv/bin/python
GUARD=$R/scripts/probes/ext_v2/guard.py
P=runs/probes/deploy5                       # relative to $R (the driver runs from $R, as s5_step3.sh)
E=$P/ext_g5x
L=$E/logs
LOG=$L/g5x.log
END=$E/G5X_END
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
REF=$P/bundles/casmi-v3-s3t17c-nn-g5-ref
NEW=outputs/bundles/casmi-v3-s3t17c-nn-g5
ALIAS=outputs/datasets/casmi-popularity-alias
SRC_TREE=df4a72357b565d8f6b8ad6ba49aa066f4c8cec79
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp
                 [r2]=runs/probes/casmi22_exam/data/all [myco]=runs/probes/myco_exam/data)
BATCHES="e180 otherlight othernp r2 myco"
DIRS="CASMI_ARTIFACTS_DIR=$R/artifacts CASMI_DATA_DIR=$R/data/raw CASMI_RUNS_DIR=$R/runs"
CAP=90
RESERVE=42
DISK=13
GIB=$((1024*1024*1024))
PINS="76edb558d8d683fb79efdbdc89f5a1f4ff42e0a65c5cfb3dd75d6aaf64037876  $X/gl_pipe_run.py
25c53b6cc63750dd7acde1dc427d46434992d92af042fd90fd2677bb3464ed81  $X/check_gate_gl.py
85d91a282c3d9134e9c14a61013edbe18865995507200a267f8e63801f71303e  $GUARD
a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d  $W/src/casmi/submission/gl_arm.py
16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f  $W/src/casmi/submission/v3.py
af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa  $D/ext_read_g6.py
97b62f0389fac319f9f0ef7dabc4499c244fb29e7b8fdafe9b0d62f4652bd2e6  $D/g5x_noise.py
d2fcd837f578e9c9afb008deda719dde0e8d0cf0da6ad11aa55d0c7aedcbe3e6  $R/$REF/casmi_bundle.json
18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363  $R/$NEW/casmi_bundle.json"

MODE=run
HELD=0
CHECK_BAD=0

az() { TZ=America/Phoenix date '+%m-%d %H:%M:%S'; }
say() { if [ $MODE = check ]; then echo "$*"; else echo "[$(date -u +%FT%TZ) | $(az) AZ] $*" >> $LOG; fi; }
fail() {
  if [ $MODE = check ]; then echo "  !! FAIL: $*"; CHECK_BAD=1; return 0; fi
  say "G5X_END = FAIL $*"; echo "FAIL $* ($(date -u +%FT%TZ) | $(az) AZ)" > $END; exit 1
}
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shm() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc '0-9'; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2> /dev/null; }
mem_now() { echo "total_rss $(( $(rss) / 1000000000 )) GB, shmem $(( $(shm) / 1000000000 )) GB, disk $(free_gb) GB free"; }
admit() {   # admit <what> <reserve GB>: (total_rss + total_shmem) + reserve <= 90 GB and >= 13 GB disk
  if [ $MODE = check ]; then
    local now=$(( ($(rss) + $(shm)) / 1000000000 ))
    echo "    [memory: (total_rss + total_shmem) + $2 GB <= $CAP GB; now $now + $2 = $((now + $2)) GB -> $([ $((now + $2)) -le $CAP ] && echo 'would start' || echo 'would wait'); disk $(free_gb) GB (>= $DISK)]"
    return 0
  fi
  local n=0
  while [ $(( ($(rss) + $(shm)) / 1000000000 + $2 )) -gt $CAP ] || [ "$(free_gb)" -lt $DISK ]; do
    [ $((n % 20)) -eq 0 ] && say "$1: waiting for memory / disk ($(mem_now); reserve $2 GB, cap $CAP GB)"
    n=$((n + 1)); sleep 30
  done
}
prio_mine() { [ -f $PRIO ] && grep -q "^DEPLOY5 G5x rerun PID $$ " $PRIO 2> /dev/null; }
prio_line() { echo "DEPLOY5 G5x rerun PID $$ ($(date -u +%FT%TZ)): $1"; }
prio_claim() {
  if prio_mine; then prio_line "$1" > $PRIO.g5x.$$ && mv -f $PRIO.g5x.$$ $PRIO; return 0; fi
  ( set -o noclobber; prio_line "$1" > $PRIO ) 2> /dev/null
}
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }
take_stale_prio() {
  local c p
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(prio_pid "$c"); [ -n "$p" ] || return 1
  alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO || return 1
  say "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"
}
prio_drop() { if prio_mine; then rm -f $PRIO; say "priority file removed"; fi; }
prio_acquire() {
  if [ $MODE = check ]; then echo "    [priority file $PRIO: \"DEPLOY5 G5x rerun PID <driver> ...: $1\"; now: $(head -c 150 $PRIO 2> /dev/null || echo none)]"; return 0; fi
  local n=0
  until prio_claim "$1"; do
    take_stale_prio && continue
    [ $((n % 300)) -eq 0 ] && say "$1: waiting for another job's priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 2   # review 1.2: poll every 2 s so G5x claims the file before the S_g6' chain (which polls every 30 s)
  done
}
order_guard() {   # TUNE R13 item 4 / review 1.2: G5x before any S_g6' external run; refuse once one exists
  local f
  for f in $P/ext6/G6_*; do
    [ -e "$f" ] && fail "an S_g6' external run exists ($f): G5x must come first (TUNE R13 item 4); the main session rules"
  done
  return 0
}
wait_finals_trees() {   # review 1.1: the S_g6' chain's finals5.sh (trees on the CPU, ~50 GB) ends before any G5x batch starts
  if [ $MODE = check ]; then echo "    [finals5.sh running now: $(pgrep -f '^bash /root/wt-deploy5/scripts/probes/deploy5/finals5.sh' | tr '\n' ' ')]"; return 0; fi
  local n=0
  while pgrep -f '^bash /root/wt-deploy5/scripts/probes/deploy5/finals5.sh' > /dev/null; do
    [ $((n % 20)) -eq 0 ] && say "waiting for the S_g6' chain's finals5.sh to end before a batch ($(mem_now))"
    n=$((n + 1)); sleep 30
  done
}
gpu_lock() {
  if [ $MODE = check ]; then echo "    [GPU lock $LOCK (fd 9), >= $2 MiB free; GPU free now $(gpu_free) MiB]"; return 0; fi
  [ $HELD = 1 ] && return 0
  local n=0 f i
  exec 9> $LOCK
  until flock -w 600 9; do
    [ $((n % 3)) -eq 0 ] && say "$1: GPU lock busy ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB in use)"
    n=$((n + 1))
  done
  HELD=1
  for i in $(seq 1 30); do
    f=$(gpu_free); [ -n "$f" ] && [ "$f" -ge $2 ] && break
    [ $i = 1 ] && say "$1: lock held but $f MiB free (< $2); waiting up to 30 min"
    sleep 60
  done
  say "$1: GPU lock held ($(gpu_free) MiB free; $(mem_now))"
}
gpu_unlock() { if [ $HELD = 1 ]; then flock -u 9; exec 9>&-; HELD=0; fi; }
pins_ok() {
  local out
  out=$(cd / && sha256sum --quiet -c 2>&1 <<< "$PINS") || { say "pins: $out"; return 1; }
  [ "$(git -C $W rev-parse HEAD:src)" = $SRC_TREE ] || { say "pins: deploy5's src tree is $(git -C $W rev-parse HEAD:src), not $SRC_TREE"; return 1; }
  return 0
}
jmeta() {   # jmeta <file> key=value ...: a flat JSON object (values as strings, exit as an int)
  $PY -I -c 'import json, sys
d = {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    d[k] = int(v) if k == "exit" else v
json.dump(d, open(sys.argv[1], "w"), indent=1)' "$@"
}
state() {   # state <b>: done / absent / half
  local out=$E/G5_$1 rj=$E/run_G5_$1.json
  if [ -f $out/submission_manifest.json ] && [ -f $rj ]; then echo done
  elif [ -e $out ] || [ -e ${out}_work ] || [ -e $rj ] || [ -e $L/meta_G5_$1.json ]; then echo half
  else echo absent; fi
}
batch() {   # batch <b>: one external run, the command of s5_step3.sh pipe() with <out> under ext_g5x
  local b=$1 out=$E/G5_$1 name=G5_$1 rc t0 sz st
  st=$(state $b)
  if [ $MODE = run ]; then
    [ $st = done ] && { say "$name: done earlier, skipped"; return 0; }
    [ $st = half ] && fail "$name: half-written ($out, ${out}_work, $E/run_$name.json or $L/meta_$name.json present without a finished run): the main session inspects and removes it"
  else echo "  $name: state $st"; fi
  prio_acquire "G5x (TUNE R13 item 4): $name"
  order_guard
  wait_finals_trees
  gpu_lock "$name" 13000
  admit "$name" $RESERVE   # review 1.1: memory judged after the priority file and the GPU lock are ours
  t0="$(date -u +%FT%TZ)|$(az) AZ|$(mem_now)|GPU free $(gpu_free) MiB"
  [ $MODE = run ] && { say "$name: start ($REF, ${DATA[$b]}, threads 28, --gl-arms; $(mem_now))"; jmeta $L/meta_$name.json batch=$b start_utc="${t0%%|*}" start="$t0" exit=-1; }
  if [ $MODE = check ]; then
    printf '    $ env %s CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=%s OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 %s -u %s %s 100 -- %s -u %s --bundle %s --data-dir %s --out %s --threads 28 --mem-fraction 0.5 --alias %s --gl-arms > %s 2>&1\n' \
      "$DIRS" "$W/src" $PY $GUARD $L/guard_$name.json $PY $X/gl_pipe_run.py $REF ${DATA[$b]} $out $ALIAS $L/$name.log
    [ -d ${DATA[$b]} ] || fail "data folder ${DATA[$b]} missing"
    return 0
  fi
  env $DIRS CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$W/src \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -u $GUARD $L/guard_$name.json 100 -- \
    $PY -u $X/gl_pipe_run.py --bundle $REF --data-dir ${DATA[$b]} --out $out --threads 28 --mem-fraction 0.5 --alias $ALIAS --gl-arms \
    > $L/$name.log 2>&1 < /dev/null
  rc=$?
  gpu_unlock
  say "$name: exit $rc ($(tail -1 $L/$name.log | cut -c1-200); guard $(tr '\n' ' ' < $L/guard_$name.json 2> /dev/null | cut -c1-400))"
  jmeta $L/meta_$name.json batch=$b start_utc="${t0%%|*}" start="$t0" end_utc="$(date -u +%FT%TZ)" end="$(date -u +%FT%TZ)|$(az) AZ|$(mem_now)" \
    exit=$rc command="gl_pipe_run.py --bundle $REF --data-dir ${DATA[$b]} --out $out --threads 28 --mem-fraction 0.5 --alias $ALIAS --gl-arms (guard 100, CASMI_GPU_WORKERS=4, BLAS 1)" \
    guard_sha256="$(sha $L/guard_$name.json 2> /dev/null)"
  if [ -d ${out}_work ]; then
    sz=$(du -sh ${out}_work 2> /dev/null | cut -f1)
    rm -rf ${out}_work
    printf '%s\tDEPLOY5 g5x_run.sh: deleted %s_work (%s; the work folder of run %s, exit %s; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$out" "$sz" "$name" "$rc" >> $R/deletions.log
  fi
  [ $rc = 0 ] && [ -f $out/submission_manifest.json ] && [ -f $E/run_$name.json ] || fail "external run $name (exit $rc; $L/$name.log)"
}
cpu_step() {   # cpu_step <log> <what> <command ...>
  local lg=$1 what=$2 rc; shift 2
  if [ $MODE = check ]; then printf '    $'; printf ' %q' "$@"; printf ' > %s 2>&1\n' "$lg"; return 0; fi
  admit "$what" 8
  "$@" > $lg 2>&1 < /dev/null
  rc=$?
  say "$what: exit $rc ($(tail -c 300 $lg | tr '\n' ' ' | cut -c1-250))"
  [ $rc = 0 ] || fail "$what (exit $rc; $lg)"
}
finish() {
  local b
  for b in $BATCHES; do [ $MODE = check ] || [ "$(state $b)" = done ] || fail "G5_$b not done"; done
  if [ $MODE = check ] || [ ! -f $E/check_ext.json ]; then
    cpu_step $L/check_ext.log "check_gate_gl.py ext" env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      OPENBLAS_NUM_THREADS=4 $PY -u $X/check_gate_gl.py ext --runs $E --name G5 --out $E/check_ext.json
  fi
  if [ $MODE = check ] || [ ! -f $E/check_ext_myco.json ]; then
    cpu_step $L/check_ext_myco.log "check_gate_gl.py run G5_myco" env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -u $X/check_gate_gl.py run $E/G5_myco --expect rule --threshold 0.8 --dumps --min-each 0 \
      --out $E/check_ext_myco.json
  fi
  if [ $MODE = check ] || [ ! -f $E/noise_dry/ext_read_g6_dry.json ]; then
    cpu_step $L/noise_floor.log "ext_read_g6.py --dry on G5x (the noise-floor command of step 6)" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -I -B $D/ext_read_g6.py --dry --runs $E --name G5 --out $E/noise_dry
  fi
  if [ $MODE = check ] || [ ! -f $E/g5x_record.json ]; then
    cpu_step $L/record.log "g5x_noise.py record" env CUDA_VISIBLE_DEVICES= $PY -I -B $D/g5x_noise.py record --dir $E
  fi
  if [ $MODE = check ] || [ ! -f $E/g5x_noise.json ]; then
    cpu_step $L/noise.log "g5x_noise.py noise" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -I -B $D/g5x_noise.py noise --dir $E
  fi
  cpu_step $L/verify.log "g5x_noise.py verify --formal" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -I -B $D/g5x_noise.py verify --dir $E --formal
  [ $MODE = check ] && return 0
  local n t n5 vals
  vals=$($PY -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
k = [x for x in d if x.startswith("G5x against S_g5")][0]
print(d["n_prime"], d["threshold"], d[k]["a_answer_rank_differ"])' $E/g5x_noise.json)
  read -r n t n5 <<< "$vals"
  if [ "$n" -gt 36 ] || [ "$n5" -gt 36 ]; then   # TUNE R13 supplement 4 hard gate (review suggestion): a broken G5x must not relax the line
    say "G5X_END = HOLD n' $n, G5x vs S_g5's 4090 run $n5 (gate: both <= 36): the main session rules before anything is registered"
    echo "HOLD n' $n threshold $t vs_s5_4090 $n5 g5x_record.json $(sha $E/g5x_record.json) g5x_noise.json $(sha $E/g5x_noise.json) ($(date -u +%FT%TZ) | $(az) AZ)" > $END
    return 0
  fi
  say "G5X_END = DONE n' $n threshold $t vs_s5_4090 $n5 (g5x_record.json $(sha $E/g5x_record.json), g5x_noise.json $(sha $E/g5x_noise.json))"
  echo "DONE n' $n threshold $t vs_s5_4090 $n5 g5x_record.json $(sha $E/g5x_record.json) g5x_noise.json $(sha $E/g5x_noise.json) ($(date -u +%FT%TZ) | $(az) AZ)" > $END
}
on_exit() { local rc=$?; gpu_unlock; prio_drop; say "driver exit (rc $rc)"; }

main() {
  cd $R || exit 1
  [ "${1:-}" = --check ] && MODE=check
  [ "$(readlink -f $E)" != "$(readlink -f $P/ext)" ] || { echo "$E resolves to $P/ext: refused"; exit 3; }
  if [ $MODE = check ]; then
    mkdir -p $L
    {
      echo "g5x_run.sh --check ($(date -u +%FT%TZ) | $(az) AZ; this file $(sha $ME))"
      pins_ok && echo "  pins: ok (gl_pipe_run.py, check_gate_gl.py, guard.py, gl_arm.py, v3.py, ext_read_g6.py, g5x_noise.py, ref / S_g5 bundle json; src tree $SRC_TREE)" \
        || { echo "  !! pins FAIL"; CHECK_BAD=1; }
      [ -f $R/$REF/casmi_bundle.json ] && [ -d $R/$ALIAS ] || { echo "  !! bundle or alias missing"; CHECK_BAD=1; }
      echo "  output $R/$E (exists: $([ -e $E ] && echo yes || echo no)); end marker: $(cat $END 2> /dev/null || echo none)"
      echo "  now: $(mem_now); GPU free $(gpu_free) MiB; GPU lock: $(flock -n $LOCK true 2> /dev/null && echo free || echo held); priority file: $(head -c 150 $PRIO 2> /dev/null || echo none)"
      for b in $BATCHES; do batch $b; done
      finish
      echo; echo "check: $([ $CHECK_BAD = 0 ] && echo pass || echo FAIL)"
      [ $CHECK_BAD = 0 ]
    } 2>&1 | tee $L/check.txt
    exit ${PIPESTATUS[0]}
  fi
  mkdir -p $L
  exec 7> $E/driver.lock
  flock -n 7 || { echo "$E/driver.lock is held: another g5x_run.sh"; exit 3; }
  echo $$ > $E/driver.pid
  trap on_exit EXIT
  trap 'say "signal: exiting"; exit 143' TERM INT HUP
  [ -f $END ] && { say "previous G5X_END: $(cat $END) (moved aside)"; mv $END $END.$(date -u +%Y%m%dT%H%M%SZ); }
  say "driver PID $$ start (PGID $(ps -o pgid= -p $$ | tr -d ' ')); g5x_run.sh $(sha $ME); deploy5 $(git -C $W rev-parse --short HEAD); $(mem_now)"
  pins_ok || fail "pinned files changed"
  order_guard
  prio_acquire "G5x (TUNE R13 item 4): claimed at start, held through the five batches"
  say "priority file claimed ($(head -c 150 $PRIO))"
  for b in $BATCHES; do batch $b; done
  prio_drop
  finish
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
