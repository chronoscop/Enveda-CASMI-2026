#!/bin/bash
# S_g7 driver (registration runs/probes/tune1206/registration.md appendix R14 + supplements 1-2): S_g7's input tables, the four groups
# (H, HC, NM, NC; S_g5's recipes, seeds and thread counts on 91 features), rank tables, gates, the reader's formal dry runs.
# Re-runnable: every finished piece is skipped (hot91 views, input tables, tree fold models, network tables, built folds, gates, dry runs).
#   usage: s7_train.sh [--check]
#  0. checks: pins7.sha256 (this branch's scripts, S_g5's / S_g4's / S_g's pinned scripts, the training code, the ML48 source and the
#     records the pipeline reads), the registration's frozen prefix and sha256 file, the ML48 source (g7c.ml48_problems: S_g6's assembled
#     five-fold ML48 run, its path / residual gates, the passed fresh-fold gate reading stoploss_mlp.json of ML48). Nothing of S_g6 reruns.
#  1. hot91 views (CPU, seconds): s7_inputs.py --stage hot91 -> runs/probes/sg7/cv/s2/hot91 (S_g5's hot85 views + fwd48_*).
#  2. input tables (CPU, ~2 min per fold measured, peak 11.2 GB): s7_inputs.py --fold k -> /dev/shm/casmi_sg7/inputs/base_f<k> (E5 / H1 / H2
#     / X6 / H3; S_g5's table + six fwd48_* columns).
#  3. trees (CPU, 27 threads; S_g6's 4090 run: ~65 min per fold for six models, ~6.5 h): H7 / HC7 = scripts/train_c_rankers.py --config hot
#     --arm base|C --seed s --folds k --threads 27 --hot-runs <the hot91 views> --m1-run $M1 --base-dumps <S_g7's tables> [--c-dumps]
#     --out-root /dev/shm/casmi_sg7/models/rankers (S_g5's command with --hot-runs, --base-dumps, --out-root changed); fold-major.
#  4. networks (GPU, S_g6's 4090 run ~2.5 h incl. waits): scripts/train_nn_rankers.py --table M2 then C, seeds 0,1,2, folds 0-4,
#     --epochs 24, OMP 8 (S_g5's command with --hot-runs, --base-dumps, --out-root changed); strip_test_key.py on history.json after each
#     table. The priority file /tmp/casmi_gpu_priority is claimed when free (noclobber; a stale one, whose PID is dead, is taken over),
#     then /tmp/casmi_gpu.lock; both released at the segment's end and on every failure path. TRAIN7_END.
#  5. rank tables (S_g6 on the 5090: ~45-54 min per fold, two folds at a time when memory allows): waits for appendix R14 carrying
#     build_s7.py's, read_s7.py's and g7c.py's sha256; input tables re-checked (rebuilt when RAM was cleared); the priority file held to
#     RANKS_DONE / RANKS_FAIL (networks take the GPU lock per call inside the builds); G-c7 on every fold first (build_s7.py --stage c7),
#     build_s7.py --stage build per fold (12 threads) -> --stage gates -> the reader's two formal dry runs (S_g7 := the build's S_g
#     columns, kind sg; S_g7 := S_g5's tables, kind s5) -> RANKS_DONE (or RANKS_FAIL <reason>); then the models' small records to
#     s2/model_records and the RAM input tables deleted (deletions.log; the RAM fold models are kept for the main session).
# Resources (this machine: 96 GB guaranteed; the main session's rule cgroup total_rss + total_shmem <= ~90 GB): a process starts only when
# (total_rss + total_shmem) + its reserve <= MEM_LIMIT_GB = 90; reserves: hot91 1, inputs 14 (measured 11.2), trees 52 (S_g7 smoke 49.7 at 91 features, 16 threads; S_g6 smoke
# 46.6 at 85 features), networks 32, build 40 (S_g5 ~37; the second of a pair: 40 + the first's unpeaked part), build gates 10, dry run 8
# (S_g6 6.1); trees and builds also need total_rss < 80 GiB; free disk >= 11 GB. Deadline (R14: the S_g7 reading starts by 12-11 12:00
# AZ): no step starts after 2026-12-11 12:00 AZ (19:00Z). RAM-loss resume: TRAIN7_END done but RAM models missing -> the training side is
# walked again (finished steps skipped; a network table with missing files is retrained, the trainer resumes finished folds).
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-sg7/scripts/probes/sg7/s7_train.sh >> runs/probes/sg7/cv/s2/logs/train7.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-sg7/scripts/probes/sg7
PY=$R/.venv/bin/python
P7=$R/runs/probes/sg7/cv
S2=$P7/s2
L=$S2/logs
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
GIB=$((1024*1024*1024))
MEM_LIMIT_GB=90
DISK_MIN=11000000000
RSS_MAX=$((80*GIB))
SHM=/dev/shm/casmi_sg7
RK=$SHM/models/rankers
NT=$SHM/models/nets
HOT=runs/probes/sg7/cv/s2/hot91/m3_20261025T063530Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T092355Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
TREE_THREADS=27
DEADLINE=$(date -u -d '2026-12-11T19:00:00Z' +%s)          # 12-11 12:00 AZ: the S_g7 reading's start deadline (R14)
BUILD_PEAK_GB=40
MODE=run
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check; shift ;;
    *) echo "usage: s7_train.sh [--check]" >&2; exit 2 ;;
  esac
done
cd $R || exit 1
log() { mkdir -p $L; echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train7.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shmem() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
mem_gb() { echo $(( ($(rss) + $(shmem)) / 1000000000 )); }
free_disk() { df --output=avail -B1 / | tail -1; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc 0-9; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2>/dev/null; }
del_note() { printf '%s S_g7 (s7_train.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }
res_line() { echo "total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shmem) / GIB )) GiB, free disk $(( $(free_disk) / 1000000000 )) GB"; }
pins_ok() { (cd / && sha256sum --quiet -c $HERE/pins7.sha256) >> $L/train7.log 2>&1 && $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g7c as Q
sys.exit(0 if Q.registration_ok() else 1)
PYEOF
}
ml48_problems() { $PY -I - "$HERE" << 'PYEOF' 2>&1 | tr '\n' ' '
import sys
sys.path.insert(0, sys.argv[1])
import g7c as Q
b = Q.ml48_problems()
print("; ".join(b) if b else "", end="")
PYEOF
}
appendix_ok() {
  $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g7c as Q
sys.exit(0 if Q.appendix_pins(Q.HERE / "build_s7.py", Q.HERE / "read_s7.py", Q.HERE / "g7c.py") else 1)
PYEOF
}
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }
tree_rss_gb() {   # $1 PID: the summed RSS of the process and all its descendants, GB (1e9 bytes), rounded down
  ps -e -o pid=,ppid=,rss= | awk -v root="$1" '{ par[$1] = $2; rs[$1] = $3 }
    END { inset[root] = 1; grow = 1
          while (grow) { grow = 0; for (x in par) if (!(x in inset) && (par[x] in inset)) { inset[x] = 1; grow = 1 } }
          s = 0; for (x in inset) if (x in rs) s += rs[x]; printf "%d\n", s * 1024 / 1e9 }'
}
unpeaked_gb() {   # $1 PID of the pair's first build -> max(0, 40 - its tree RSS) while it is alive, 0 once it has ended
  alive "${1:-}" || { echo 0; return; }
  local u=$(( BUILD_PEAK_GB - $(tree_rss_gb $1) ))
  [ $u -gt 0 ] && echo $u || echo 0
}
input_ok() {   # fold $1's S_g7 table is in RAM and its sha256 = its passed record
  local t=$SHM/inputs/base_f$1/inputs.parquet r=$S2/gates/inputs7_f$1.json
  [ -f $t ] && ok_json $r && [ "$(sha256sum $t | cut -d' ' -f1)" = "$($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["table_sha256"])' $r 2> /dev/null)" ]
}
models_missing() {   # the 30 tree fold models and the 6 network runs the builds read from RAM; prints the missing ones
  local a s k f d T m=""
  for a in base C; do for s in 0 1 2; do
    d=$RK/hot_${a}_s$s
    for f in config.json fits.json weights.parquet; do [ -f $d/$f ] || m="$m hot_${a}_s$s/$f"; done
    for k in 0 1 2 3 4; do { [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; } || m="$m hot_${a}_s$s/fold$k"; done
  done; done
  for T in M2 C; do for s in 0 1 2; do
    d=$NT/${T}_s$s
    for f in config.json history.json; do [ -f $d/$f ] || m="$m ${T}_s$s/$f"; done
    for k in 0 1 2 3 4; do { [ -f $d/fold_$k.pt ] && [ -f $d/oof_f$k.npy ]; } || m="$m ${T}_s$s/fold$k"; done
  done; done
  echo "$m"
}

if [ $MODE = check ]; then
  echo "S_g7 driver check ($(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ); branch sg7 $(git -C $HERE rev-parse --short HEAD), dirty tracked files $(git -C $HERE status --porcelain --untracked-files=no | wc -l)"
  (cd / && sha256sum --quiet -c $HERE/pins7.sha256) && echo "pins7: all $(grep -c . $HERE/pins7.sha256) ok" || echo "pins7: MISMATCH"
  $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g7c as Q
print("registration ok:", Q.registration_ok(), "| appendix R14 pins (build_s7 / read_s7 / g7c):",
      Q.appendix_pins(Q.HERE / "build_s7.py", Q.HERE / "read_s7.py", Q.HERE / "g7c.py"))
b = Q.ml48_problems()
print("ML48 source (S_g6's assembled run, gates, fresh-fold reading):", "ok" if not b else f"PROBLEMS {b}")
print("hot91 views:", Q.hot91_runs(Q.P7 / "s2"), "ok" if Q.hot91_ok(Q.P7 / "s2") else "(not made yet)")
PYEOF
  echo "inputs: s7_inputs.py --tag s2 --fold k -> $SHM/inputs/base_f<k>/inputs.parquet"
  echo "trees: train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads $TREE_THREADS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE [--c-dumps $CD] --out-root $RK"
  echo "nets: scripts/train_nn_rankers.py --table M2|C --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT"
  echo "state: $(ls $S2 2>/dev/null | tr '\n' ' ')"
  for k in 0 1 2 3 4; do input_ok $k && echo "  input table fold $k: in RAM = record"; done
  m=$(models_missing); echo "RAM models: $([ -z "$m" ] && echo 'all 30 tree fold models and 6 network runs present' || echo "missing $(wc -w <<< "$m") of 90 pieces (6 tree runs x 8 files, 6 network runs x 7)")"
  echo "memory now: $(res_line); limit (rss + shmem) + reserve <= $MEM_LIMIT_GB GB; GPU in use $(gpu_used_mib) MiB; priority file: $(head -c 150 $PRIO 2> /dev/null || echo none)"
  echo "deadline: no step starts after 12-11 12:00 AZ"
  p=$(ml48_problems); [ -z "$p" ]; exit $?
fi

mkdir -p $L $S2/gates $RK $NT
if [ -f $L/train7.pid ]; then o=$(cat $L/train7.pid); if [ "$o" != $$ ] && kill -0 $o 2> /dev/null && grep -q s7_train.sh /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $L/train7.pid
END=$S2/TRAIN7_END
HELD=0
own_prio() { [ -f $PRIO ] && grep -q "^S_g7 driver PID $$ " $PRIO 2> /dev/null; }
prio_claim() { own_prio && return 0
  ( set -o noclobber; echo "S_g7 driver PID $$ ($(date -u +%FT%TZ)): $1" > $PRIO ) 2> /dev/null && { log "priority file claimed ($1)"; return 0; }; return 1; }
take_stale_prio() {   # a priority file whose PID (its first "PID <n>") is not alive is stale: removed and logged -> 0; else 1
  local c p
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(prio_pid "$c")
  [ -n "$p" ] || return 1
  alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO || return 1
  log "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"
  return 0
}
prio_drop() { if own_prio; then rm -f $PRIO; log "priority file removed"; fi; }
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
cleanup() { release_gpu; prio_drop; }
trap cleanup EXIT
trap 'log "driver got a signal; exiting (the EXIT trap releases the lock and removes our priority file)"; exit 143' TERM INT HUP
tfail() { log "S7_TRAIN_FAIL $*"; echo "S7_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; cleanup; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $S2/RANKS_FAIL; cleanup; exit 1; }
wait_room() {   # $1 what, $2 reserve GB, $3 1 = also total_rss < 80 GiB [, $4 PID of the pair's first build: + its unpeaked part]
  local n=0 r f res
  while true; do
    [ $(now) -ge $DEADLINE ] && return 99
    r=$(rss); f=$(free_disk); res=$(( $2 + $(unpeaked_gb "${4:-}") ))
    if [ $(( $(mem_gb) + res )) -le $MEM_LIMIT_GB ] && [ "$f" -ge $DISK_MIN ] && { [ "$3" = 0 ] || [ "$r" -lt $RSS_MAX ]; }; then return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (reserve $res GB$([ -n "${4:-}" ] && echo " = $2 + the unpeaked part of the first build (PID $4)"); $(res_line))"
    n=$((n + 1)); sleep 30
  done
}
need_room() { wait_room "$1" $2 ${3:-0} || tfail "time: $1 had not started by 12-11 12:00 AZ"; }
acquire_gpu() {   # $1 what: the priority file (claimed when free; a stale one taken over), then the lock (blocking, 10-minute slices)
  local n=0 u
  until prio_claim "$1"; do
    take_stale_prio && continue
    [ $(now) -ge $DEADLINE ] && tfail "time: the priority file was not free by 12-11 12:00 AZ ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
  exec 9> $LOCK
  n=0
  until flock -w 600 9; do
    [ $(now) -ge $DEADLINE ] && tfail "time: the GPU lock was not free by 12-11 12:00 AZ ($1)"
    [ $((n % 3)) -eq 0 ] && log "$1: GPU lock busy (GPU in use $(gpu_used_mib) MiB)"
    n=$((n + 1))
  done
  HELD=1
  for i in $(seq 1 30); do
    u=$(gpu_used_mib)
    [ -z "$u" ] || [ "$u" -lt 6144 ] && break
    [ $i -eq 1 ] && log "$1: lock held but the GPU shows $u MiB in use; waiting up to 30 min for it to drop below 6 GiB"
    sleep 60
  done
  log "$1: GPU lock held (GPU in use $(gpu_used_mib) MiB; $(res_line))"
}

log "driver start PID $$; branch sg7 $(git -C $HERE rev-parse --short HEAD) (dirty tracked files: $(git -C $HERE status --porcelain --untracked-files=no | wc -l)); s7_train.sh $(sha256sum $0 | cut -c1-16)"
pins_ok || tfail "pins7.sha256 / registration"
log "pins ok ($(grep -c . $HERE/pins7.sha256) files); registration ok"
p=$(ml48_problems)
if [ -n "$p" ]; then
  msg="ML48 source (S_g6's assembled run / gates / fresh-fold reading) not the pinned, passed one: $p"
  if [ -f $END ] && grep -q '^S7_TRAIN_DONE' $END; then rfail "$msg"; else tfail "$msg"; fi
fi
log "ML48 source ok (S_g6's assembled run $(sha256sum $R/runs/probes/sg6/s2/cv/mlp_ML48/scores.parquet | cut -c1-16), gates, fresh-fold reading)"

# ---- 1-4: training side
train_side() {
  local k rc run s d a cargs tries T
  # 1. hot91 views
  if ! ok_json $S2/gates/hot91.json; then
    need_room "hot91 views" 1
    $PY -I $HERE/s7_inputs.py --tag s2 --stage hot91 >> $L/inputs.log 2>&1 || tfail "hot91 views (logs/inputs.log)"
    log "hot91 views made ($(tail -1 $L/inputs.log | cut -c1-200))"
  fi
  # 2. input tables
  for k in 0 1 2 3 4; do
    input_ok $k || need_room "input table fold $k" 14     # a table in RAM with its recorded sha256 needs no room
    $PY -I $HERE/s7_inputs.py --tag s2 --fold $k >> $L/inputs.log 2>&1 || tfail "S_g7 input table of fold $k (logs/inputs.log)"
  done
  log "inputs: five S_g7 tables present and equal to their records ($(res_line))"
  # 3. trees
  for k in 0 1 2 3 4; do
    for run in base:0 base:1 base:2 C:0 C:1 C:2; do
      a=${run%:*}; s=${run#*:}; d=$RK/hot_${a}_s$s
      if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then continue; fi
      cargs=""; [ "$a" = "C" ] && cargs="--c-dumps $CD"
      tries=0
      while true; do
        need_room "trees hot_${a}_s$s fold $k" 52 1
        log "trees hot_${a}_s$s fold $k: start ($(res_line))"
        PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $a --seed $s --folds $k --threads $TREE_THREADS --hot-runs $HOT \
          --m1-run $M1 --base-dumps $BASE $cargs --out-root $RK >> $L/trees_${a}_s$s.log 2>&1 < /dev/null
        rc=$?
        log "trees hot_${a}_s$s fold $k: rc=$rc"
        [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
        tries=$((tries + 1)); [ $tries -ge 2 ] && tfail "trees hot_${a}_s$s fold $k (logs/trees_${a}_s$s.log)"
      done
    done
    log "trees fold $k: six models done"
  done
  log "TREES_DONE"
  # 4. networks
  if [ ! -f $NT/M2.done ] || [ ! -f $NT/C.done ]; then
    need_room "nets (memory first, then the GPU)" 32
    acquire_gpu "S_g7 networks (M2, C; ~1.5-2.5 h)"
    for T in M2 C; do
      [ -f $NT/$T.done ] && { log "nets $T already done"; continue; }
      tries=0
      while true; do
        need_room "nets $T" 32
        log "nets $T: command: scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT ($(res_line))"
        env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 \
          $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hot-runs $HOT --m1-run $M1 \
          --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT >> $L/nets_$T.log 2>&1 < /dev/null
        rc=$?
        log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
        $PY scripts/probes/nnrlong/strip_test_key.py $NT/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train7.log
        log "nets $T: test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
        [ $rc -eq 0 ] && { touch $NT/$T.done; break; }
        tries=$((tries + 1)); [ $tries -ge 3 ] && tfail "nets $T (logs/nets_$T.log)"
      done
    done
    release_gpu; prio_drop
    log "NETS_DONE"
  fi
}

miss=""
if [ -f $END ] && grep -q '^S7_TRAIN_DONE' $END; then
  miss=$(models_missing)
  [ -z "$miss" ] || log "TRAIN7_END says done but RAM model files are missing ($(wc -w <<< "$miss"):$(cut -c1-300 <<< "$miss")); RAM cleared? the training side is walked again (finished steps are skipped; fold builds recorded so far: $(ls $S2/build/build_f*.json 2> /dev/null | xargs -r -n1 basename | tr '\n' ' '))"
fi
if [ ! -f $END ] || ! grep -q '^S7_TRAIN_DONE' $END || [ -n "$miss" ]; then
  for T in M2 C; do
    if [ -f $NT/$T.done ] && grep -q " ${T}_s" <<< "$(models_missing)"; then rm -f $NT/$T.done; log "nets $T: files missing, $T.done removed"; fi
  done
  rm -f $END
  train_side
  pins_ok || tfail "pins7.sha256 changed during training"
  miss=$(models_missing)
  [ -z "$miss" ] || tfail "the training side ended with RAM model files missing:$(cut -c1-300 <<< "$miss")"
  echo "S7_TRAIN_DONE $(date -u +%FT%TZ)" > $END
  log "S7_TRAIN_DONE (30 tree fold models and 6 network runs in RAM)"
fi

# ---- 5. rank tables
n=0
until appendix_ok; do
  [ $(now) -ge $DEADLINE ] && rfail "time: appendix R14 with the build / reader / g7c sha256 not found by 12-11 12:00 AZ"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix R14 to carry build_s7.py / read_s7.py / g7c.py sha256 ($(sha256sum $HERE/build_s7.py | cut -c1-16) / $(sha256sum $HERE/read_s7.py | cut -c1-16) / $(sha256sum $HERE/g7c.py | cut -c1-16))"
  n=$((n + 1)); sleep 300
done
log "appendix R14 pins build_s7.py $(sha256sum $HERE/build_s7.py | cut -c1-16), read_s7.py $(sha256sum $HERE/read_s7.py | cut -c1-16), g7c.py $(sha256sum $HERE/g7c.py | cut -c1-16)"
pins_ok || rfail "pins7.sha256 / registration before the build"
for k in 0 1 2 3 4; do
  input_ok $k || wait_room "input table fold $k (build)" 14 0 || rfail "time: input table fold $k before the build"
  $PY -I $HERE/s7_inputs.py --tag s2 --fold $k >> $L/inputs.log 2>&1 || rfail "S_g7 input table of fold $k before the build"
done
$PY -I $HERE/build_s7.py --tag s2 --stage c7 > $S2/gates/c7_prebuild.json 2>> $L/train7.log || rfail "G-c7 report (gates/c7_prebuild.json)"
$PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" $S2/gates/c7_prebuild.json \
  || rfail "G-c7 on every fold failed before any build (gates/c7_prebuild.json): an S_g7 model's configuration differs from S_g5's beyond the six features"
log "G-c7 (all folds, before the build): pass"
n=0
until prio_claim "S_g7 build (five folds, two at a time when memory allows; networks take the GPU lock per call)"; do
  take_stale_prio && continue
  [ $(now) -ge $DEADLINE ] && rfail "time: the priority file was not free for the build by 12-11 12:00 AZ"
  [ $((n % 20)) -eq 0 ] && log "build: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
  n=$((n + 1)); sleep 30
done
build_one() {   # $1 fold [, $2 PID of the pair's first build when this is the second]
  local k=$1
  wait_room "fold $k build" $BUILD_PEAK_GB 1 "${2:-}" || { log "fold $k: not started before the deadline"; return 99; }
  log "fold $k: build start ($(res_line))"
  S7_BUILD_THREADS=12 $PY -I $HERE/build_s7.py --tag s2 --stage build --fold $k >> $L/build_f$k.log 2>&1 < /dev/null
  local rc=$?
  log "fold $k: build rc=$rc"
  return $rc
}
for pair in "0 1" "2 3" "4"; do
  pids=""; first=""
  for k in $pair; do
    if [ -f $S2/build/build_f$k.json ]; then log "fold $k built"; continue; fi
    build_one $k $first &
    [ -n "$first" ] || first=$!
    pids="$pids $!"
    sleep 60
  done
  bad=0
  for p in $pids; do wait $p || bad=1; done
  [ $bad -eq 0 ] || rfail "a build of folds ($pair) failed (see logs/build_f*.log)"
done
wait_room "build gates" 10 0 || rfail "time: build gates"
$PY -I $HERE/build_s7.py --tag s2 --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
for kind in sg s5; do
  src=build; [ $kind = s5 ] && src=s5
  rm -rf $S2/dry/$kind
  wait_room "formal dry run $kind" 8 0 || rfail "time: formal dry run $kind"
  $PY -I $HERE/read_s7.py --tag s2 --make-dry $S2/dry/$kind/ranks --from $src >> $L/dry_formal.log 2>&1 \
    && $PY -I $HERE/read_s7.py --tag s2 --dry --kind $kind --ranks $S2/dry/$kind/ranks --out $S2/dry/$kind/out >> $L/dry_formal.log 2>&1 \
    || rfail "formal dry run $kind of the reader (logs/dry_formal.log)"
  log "formal dry run $kind passed"
done
mkdir -p $S2/model_records
for d in $RK/hot_*_s* $NT/*_s*; do
  [ -d $d ] || continue
  t=$S2/model_records/$(basename $(dirname $d))/$(basename $d)
  mkdir -p $t
  for f in config.json fits.json history.json weights.parquet; do [ -f $d/$f ] && cp -p $d/$f $t/; done
done
log "model records copied to s2/model_records ($(find $S2/model_records -type f | wc -l) files)"
[ -f $S2/RANKS_FAIL ] && { log "an earlier RANKS_FAIL removed ($(head -c 200 $S2/RANKS_FAIL))"; rm -f $S2/RANKS_FAIL; }
echo "RANKS_DONE $(date -u +%FT%TZ)" > $S2/RANKS_DONE
log "RANKS_DONE"
prio_drop
for k in 0 1 2 3 4; do
  t=$SHM/inputs/base_f$k/inputs.parquet
  if [ -f $t ]; then
    rm -f $t && del_note $t "RAM: S_g7's ranker input table of fold $k, sha256 in runs/probes/sg7/cv/s2/gates/inputs7_f$k.json; training and rank tables done; regenerable with s7_inputs.py"
  fi
done
log "S_g7's RAM input tables deleted (the RAM fold models in $SHM/models are kept for the main session); driver end. Reading: read_s7.py once (main session)."
