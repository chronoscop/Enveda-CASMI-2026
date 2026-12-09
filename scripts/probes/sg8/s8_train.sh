#!/bin/bash
# S_g8 driver (TUNE registration appendix R16, draft runs/probes/sg8/prep/r16_draft.md; R15's second chain): S_g8 = W + the R3 network
# recipe (NM, NC: hidden 1024, dropout 0.3; everything else production), five folds, then the rank tables, gates and the reader's formal
# dry runs. One case per run directory; the main session starts the case that matches the R14 decision:
#   --case a   W = S_g7 (tag s3a): S_g7's tables rebuilt into /dev/shm/casmi_sg8/s3a/inputs by the pinned s7_inputs.py (= S_g7's records,
#              gate X-s2); S_g7's six tree runs COPIED byte for byte from /dev/shm/casmi_sg7/models/rankers (s8_trees.py --copy, manifest;
#              needs S_g7's TRAIN7_END = S7_TRAIN_DONE); networks R3 (GPU); build = build_s8a.py (S_g7's build_s7.py, G-c8).
#   --case b   W = S_g5 (tag s3b): S_g5's disk copies read in place (no RAM tables); trees = S_g5's command retrained (CPU 27 threads,
#              S_g5's 4090 fold models no longer exist; fits compared with S_g5's records: report); networks R3 (GPU) in parallel with
#              the trees when memory allows; build = build_s8b.py (S_g5's build_s5.py, G-c8).
# Steps (each re-runnable: finished pieces are skipped):
#  0. checks: pins8.sha256, the TUNE registration's frozen prefix; one S_g8 driver at a time (flock runs/probes/sg8/cv/driver.lock);
#     <run>/nets_recipe.json = {"recipe": "R3", "trainer": <sg6/train_nn_rankers_reg.py>, "args": "--epochs 24 --hidden 1024 --dropout 0.3"}
#     (written at the first start; deploy7's nets_recipe_args and finals_check_g6p.py --nets-recipe read this file).
#  1. inputs: s8_inputs.py --tag <tag> --fold k (case a: ~2 min, peak ~11 GB per fold, reserve 14; case b: sha256 only).
#  2. trees: case a s8_trees.py --copy (seconds); case b train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads 27
#     --hot-runs <S_g5's hot85 views> --m1-run M1 --base-dumps <S_g5's disk copies> [--c-dumps C] --out-root <run>/models/rankers
#     (S_g5's command with --base-dumps / --out-root changed; reserve 52 GB; fold-major), then s8_trees.py --repro (report).
#  3. networks: <sg6/train_nn_rankers_reg.py> --table M2 then C --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 --hidden 1024 --dropout 0.3
#     --hot-runs <case's views> --m1-run M1 --base-dumps <case's tables> --c-dumps C --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet
#     --out-root <run>/models/nets, OMP 8 (S_g7's / S_g5's command with the trainer and the recipe's three arguments changed); the GPU
#     priority file then /tmp/casmi_gpu.lock, as s7_train.sh; strip_test_key.py after each table. TRAIN8_END.
#  4. G-c8 on every fold (build_s8<a|b>.py --stage c8) -> gates/c8_prebuild.json, must pass.
#  5. waits for appendix R16 carrying build_s8<a|b>.py / read_s8.py / gate_c8.py / g8c.py sha256; the priority file held to RANKS_DONE;
#     builds per fold (12 threads; two at a time when memory allows; reserve 40 GB) -> --stage gates -> read_s8.py --make-views -> the two
#     formal dry runs (sg: candidate := the build's S_g columns; s5: candidate := W) -> RANKS_DONE (or RANKS_FAIL <reason>); model records
#     copied to <run>/model_records; case a's RAM tables deleted (deletions.log).
# Memory (96 GB guaranteed): a process starts only when (total_rss + total_shmem) + its reserve <= 90 GB (trees / builds also total_rss
# < 80 GiB); free disk >= 11 GB. No step starts after 2026-12-13 03:00 AZ (10:00Z; R16 draft: the reading by then leaves the external set and
# the notebook before the last new submission 12-13 17:00 AZ).
#   check: bash /root/wt-sg8/scripts/probes/sg8/s8_train.sh --case a --check
#   run:   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-sg8/scripts/probes/sg8/s8_train.sh --case a >> runs/probes/sg8/cv/s3a/logs/train8.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-sg8/scripts/probes/sg8
PY=$R/.venv/bin/python
P8=$R/runs/probes/sg8/cv
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
GIB=$((1024*1024*1024))
MEM_LIMIT_GB=90
DISK_MIN=11000000000
RSS_MAX=$((80*GIB))
M1=runs/m1_20261011T042236Z
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CHECKW=runs/probes/hot_c/hot_C_s0/weights.parquet
TRAINER=/root/wt-sg8/scripts/probes/sg6/train_nn_rankers_reg.py
RECIPE_ARGS="--epochs 24 --hidden 1024 --dropout 0.3"
TREE_THREADS=27
DEADLINE=$(date -u -d '2026-12-13T10:00:00Z' +%s)
BUILD_PEAK_GB=40
CASE=""; MODE=run
while [ $# -gt 0 ]; do
  case "$1" in
    --case) CASE=${2:-}; shift 2 ;;
    --check) MODE=check; shift ;;
    *) echo "usage: s8_train.sh --case a|b [--check]" >&2; exit 2 ;;
  esac
done
case "$CASE" in
  a) TAG=s3a; BUILDPY=$HERE/build_s8a.py; WNAME=S_g7
     SHM=/dev/shm/casmi_sg8/s3a
     BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
     HOT=runs/probes/sg7/cv/s2/hot91/m3_20261025T063530Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T092355Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T130019Z ;;
  b) TAG=s3b; BUILDPY=$HERE/build_s8b.py; WNAME=S_g5
     SHM=/dev/shm/casmi_sg8/s3b
     BASE=$(echo /root/shm_restore/casmi_deploy5/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
     HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z,runs/probes/ffadd/s2/hot85/m3_20261025T092355Z,runs/probes/ffadd/s2/hot85/m3_20261025T130019Z ;;
  *) echo "--case a (W = S_g7) or b (W = S_g5)" >&2; exit 2 ;;
esac
S3=$P8/$TAG
L=$S3/logs
RK=$S3/models/rankers
NT=$S3/models/nets
END=$S3/TRAIN8_END
NREC_TEXT="{\"recipe\": \"R3\", \"trainer\": \"$TRAINER\", \"args\": \"$RECIPE_ARGS\"}"
cd $R || exit 1
log() { mkdir -p $L; echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train8.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shmem() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
mem_gb() { echo $(( ($(rss) + $(shmem)) / 1000000000 )); }
free_disk() { df --output=avail -B1 / | tail -1; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc 0-9; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2>/dev/null; }
del_note() { printf '%s S_g8 (s8_train.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }
res_line() { echo "total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shmem) / GIB )) GiB, free disk $(( $(free_disk) / 1000000000 )) GB"; }
pins_ok() { (cd / && sha256sum --quiet -c $HERE/pins8.sha256) >> $L/train8.log 2>&1 && $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g8c as Q
sys.exit(0 if Q.registration_ok() else 1)
PYEOF
}
appendix_ok() { $PY -I - "$HERE" "$BUILDPY" << 'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import g8c as Q
sys.exit(0 if Q.appendix_r16_pins(Path(sys.argv[2]), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py") else 1)
PYEOF
}
s7_trained() { [ -f $R/runs/probes/sg7/cv/s2/TRAIN7_END ] && grep -q '^S7_TRAIN_DONE' $R/runs/probes/sg7/cv/s2/TRAIN7_END; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }
tree_rss_gb() {
  ps -e -o pid=,ppid=,rss= | awk -v root="$1" '{ par[$1] = $2; rs[$1] = $3 }
    END { inset[root] = 1; grow = 1
          while (grow) { grow = 0; for (x in par) if (!(x in inset) && (par[x] in inset)) { inset[x] = 1; grow = 1 } }
          s = 0; for (x in inset) if (x in rs) s += rs[x]; printf "%d\n", s * 1024 / 1e9 }'
}
unpeaked_gb() { alive "${1:-}" || { echo 0; return; }; local u=$(( BUILD_PEAK_GB - $(tree_rss_gb $1) )); [ $u -gt 0 ] && echo $u || echo 0; }
inputs_ok() {   # $1 fold
  if [ $CASE = a ]; then ok_json $S3/gates/inputs8_f$1.json && $PY -I $HERE/s8_inputs.py --tag $TAG --fold $1 --check > /dev/null 2>&1
  else ok_json $S3/gates/inputs5_f$1.json; fi
}
trees_missing() { local a s k d m=""
  for a in base C; do for s in 0 1 2; do d=$RK/hot_${a}_s$s
    for f in config.json fits.json weights.parquet; do [ -f $d/$f ] || m="$m hot_${a}_s$s/$f"; done
    for k in 0 1 2 3 4; do { [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; } || m="$m hot_${a}_s$s/fold$k"; done
  done; done; echo "$m"; }
nets_missing() { local T s k d m=""
  for T in M2 C; do for s in 0 1 2; do d=$NT/${T}_s$s
    for f in config.json history.json; do [ -f $d/$f ] || m="$m ${T}_s$s/$f"; done
    for k in 0 1 2 3 4; do { [ -f $d/fold_$k.pt ] && [ -f $d/oof_f$k.npy ]; } || m="$m ${T}_s$s/fold$k"; done
  done; done; echo "$m"; }
tree_cmd() {   # $1 arm, $2 seed, $3 fold
  local c=""; [ "$1" = C ] && c="--c-dumps $CD"
  echo "PYTHONPATH=$R/src $PY -u scripts/train_c_rankers.py --config hot --arm $1 --seed $2 --folds $3 --threads $TREE_THREADS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE $c --out-root $RK"
}
net_cmd() {    # $1 table
  echo "env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 $PY -u $TRAINER --table $1 --seeds 0,1,2 --folds 0,1,2,3,4 $RECIPE_ARGS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights $CHECKW --out-root $NT"
}

if [ $MODE = check ]; then
  echo "S_g8 driver check, case $CASE (W = $WNAME, tag $TAG) ($(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ); branch sg8 $(git -C $HERE rev-parse --short HEAD), dirty tracked files $(git -C $HERE status --porcelain --untracked-files=no | wc -l)"
  (cd / && sha256sum --quiet -c $HERE/pins8.sha256) && echo "pins8: all $(grep -c . $HERE/pins8.sha256) ok" || echo "pins8: MISMATCH"
  $PY -I - "$HERE" "$BUILDPY" "$TAG" << 'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import g8c as Q
c = Q.Ctx8(sys.argv[3])
print("registration ok:", Q.registration_ok(), "| appendix R16 pins (build / read_s8 / gate_c8 / g8c):",
      Q.appendix_r16_pins(Path(sys.argv[2]), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py"))
print("run dir", c.root, "| RAM", c.shm, "| models (disk)", c.models, "| hot views", c.hot91)
print("S_g7 TRAIN7_END:", Q.S7_TRAIN_END.read_text().strip() if Q.S7_TRAIN_END.is_file() else "absent",
      "| S_g7 RANKS_DONE:", (Q.S7_RUN / "RANKS_DONE").is_file(), "| S_g7 read.json:", Q.S7_READ.is_file())
print("nets_recipe.json:", (c.root / "nets_recipe.json").read_text().strip() if (c.root / "nets_recipe.json").is_file() else "(written at the first start)",
      "| want", Q.nets_recipe_record())
PYEOF
  for k in 0 1 2 3 4; do $PY -I $HERE/s8_inputs.py --tag $TAG --fold $k --check 2>&1 | tail -1; done
  echo "trees: $([ $CASE = a ] && echo "copy from /dev/shm/casmi_sg7/models/rankers (s8_trees.py --tag $TAG --copy; needs S7_TRAIN_DONE)" || echo "$(tree_cmd base 0 0) [... arms base, C; seeds 0-2; folds 0-4]")"
  m=$(trees_missing); echo "  tree models: $([ -z "$m" ] && echo 'all 6 runs x 5 folds present' || echo "missing $(wc -w <<< "$m") pieces")"
  echo "nets: $(net_cmd M2)   [then --table C]"
  m=$(nets_missing); echo "  network models: $([ -z "$m" ] && echo 'all 6 runs x 5 folds present' || echo "missing $(wc -w <<< "$m") pieces")"
  echo "build: S8_BUILD_THREADS=12 $PY -I $BUILDPY --tag $TAG --stage build --fold k; then --stage gates; read_s8.py --tag $TAG --make-views; formal dry runs sg / s5"
  $PY -I $BUILDPY --tag $TAG --stage check 2>&1 | head -40
  echo "memory now: $(res_line); GPU in use $(gpu_used_mib) MiB; priority file: $(head -c 150 $PRIO 2> /dev/null || echo none)"
  echo "deadline: no step starts after 12-13 03:00 AZ"
  exit 0
fi

mkdir -p $L $S3/gates $RK $NT
exec 8> $P8/driver.lock
flock -n 8 || { echo "another S_g8 driver holds $P8/driver.lock" >&2; exit 1; }
for other in s3a s3b; do
  [ $other = $TAG ] && continue
  [ -f $P8/$other/TRAIN8_END ] || [ -f $P8/$other/logs/train8.log ] && { echo "run $other exists: one S_g8 case per machine-day (remove it consciously first)" >&2; exit 1; }
done
echo $$ > $L/train8.pid
HELD=0
own_prio() { [ -f $PRIO ] && grep -q "^S_g8 driver PID $$ " $PRIO 2> /dev/null; }
prio_claim() { own_prio && return 0
  ( set -o noclobber; echo "S_g8 driver PID $$ ($(date -u +%FT%TZ)): $1" > $PRIO ) 2> /dev/null && { log "priority file claimed ($1)"; return 0; }; return 1; }
take_stale_prio() { local c p
  c=$(cat $PRIO 2> /dev/null) || return 1; p=$(prio_pid "$c"); [ -n "$p" ] || return 1; alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1; rm -f $PRIO || return 1
  log "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"; return 0; }
prio_drop() { if own_prio; then rm -f $PRIO; log "priority file removed"; fi; }
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
NETPID=""
cleanup() { release_gpu; prio_drop; }
trap cleanup EXIT
trap 'log "driver got a signal; exiting"; [ -n "$NETPID" ] && alive $NETPID && kill -TERM $NETPID; exit 143' TERM INT HUP
tfail() { log "S8_TRAIN_FAIL $*"; echo "S8_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; cleanup; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $S3/RANKS_FAIL; cleanup; exit 1; }
wait_room() {   # $1 what, $2 reserve GB, $3 1 = also total_rss < 80 GiB [, $4 PID of the pair's first build]
  local n=0 r f res
  while true; do
    [ $(now) -ge $DEADLINE ] && return 99
    r=$(rss); f=$(free_disk); res=$(( $2 + $(unpeaked_gb "${4:-}") ))
    if [ $(( $(mem_gb) + res )) -le $MEM_LIMIT_GB ] && [ "$f" -ge $DISK_MIN ] && { [ "$3" = 0 ] || [ "$r" -lt $RSS_MAX ]; }; then return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (reserve $res GB; $(res_line))"
    n=$((n + 1)); sleep 30
  done
}
need_room() { wait_room "$1" $2 ${3:-0} || tfail "time: $1 had not started by 12-13 03:00 AZ"; }
acquire_gpu() {
  local n=0 u
  until prio_claim "$1"; do
    take_stale_prio && continue
    [ $(now) -ge $DEADLINE ] && tfail "time: the priority file was not free ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
  exec 9> $LOCK
  n=0
  until flock -w 600 9; do
    [ $(now) -ge $DEADLINE ] && tfail "time: the GPU lock was not free ($1)"
    [ $((n % 3)) -eq 0 ] && log "$1: GPU lock busy (GPU in use $(gpu_used_mib) MiB)"
    n=$((n + 1))
  done
  HELD=1
  for i in $(seq 1 30); do u=$(gpu_used_mib); [ -z "$u" ] || [ "$u" -lt 6144 ] && break; sleep 60; done
  log "$1: GPU lock held (GPU in use $(gpu_used_mib) MiB; $(res_line))"
}

log "driver start PID $$; case $CASE (W = $WNAME, tag $TAG); branch sg8 $(git -C $HERE rev-parse --short HEAD) (dirty tracked files: $(git -C $HERE status --porcelain --untracked-files=no | wc -l)); s8_train.sh $(sha256sum $0 | cut -c1-16)"
pins_ok || tfail "pins8.sha256 / registration"
if [ -f $S3/nets_recipe.json ]; then
  [ "$(cat $S3/nets_recipe.json)" = "$NREC_TEXT" ] || tfail "$S3/nets_recipe.json holds $(cat $S3/nets_recipe.json), this driver gives $NREC_TEXT"
else echo "$NREC_TEXT" > $S3/nets_recipe.json; fi
log "pins ok; nets_recipe.json = R3 ($TRAINER $RECIPE_ARGS)"

nets_segment() {   # the two network tables (GPU); run in the foreground (case a) or a background subshell (case b)
  local T tries rc
  need_room "nets (memory first, then the GPU)" 32
  acquire_gpu "S_g8 networks R3 (M2, C; ~2 h)"
  for T in M2 C; do
    [ -f $NT/$T.done ] && { log "nets $T already done"; continue; }
    tries=0
    while true; do
      need_room "nets $T" 32
      log "nets $T: command: $(net_cmd $T) ($(res_line))"
      eval "$(net_cmd $T)" >> $L/nets_$T.log 2>&1 < /dev/null
      rc=$?
      log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
      $PY scripts/probes/nnrlong/strip_test_key.py $NT/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train8.log
      [ $rc -eq 0 ] && { touch $NT/$T.done; break; }
      tries=$((tries + 1)); [ $tries -ge 3 ] && tfail "nets $T (logs/nets_$T.log)"
    done
  done
  release_gpu; prio_drop
  log "NETS_DONE"
}

train_side() {
  local k a s d rc tries run
  for k in 0 1 2 3 4; do
    inputs_ok $k && continue
    [ $CASE = a ] && need_room "input table fold $k" 14
    $PY -I $HERE/s8_inputs.py --tag $TAG --fold $k >> $L/inputs.log 2>&1 || tfail "input table / record of fold $k (logs/inputs.log)"
  done
  log "inputs: five tables = their records ($(res_line))"
  if [ $CASE = a ]; then
    s7_trained || tfail "S_g7's TRAIN7_END is not S7_TRAIN_DONE: its trees are not final"
    $PY -I $HERE/s8_trees.py --tag $TAG --copy >> $L/trees.log 2>&1 || tfail "tree copy (logs/trees.log, gates/trees_copy.json)"
    log "trees: S_g7's six runs copied, manifest pass ($(tail -1 $L/trees.log | cut -c1-200))"
    nets_segment
  else
    if [ ! -f $NT/M2.done ] || [ ! -f $NT/C.done ]; then
      ( trap - EXIT; nets_segment ) &
      NETPID=$!
      log "nets segment started in the background (PID $NETPID) next to the trees"
      sleep 120
    fi
    for k in 0 1 2 3 4; do
      for run in base:0 base:1 base:2 C:0 C:1 C:2; do
        a=${run%:*}; s=${run#*:}; d=$RK/hot_${a}_s$s
        [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && continue
        tries=0
        while true; do
          need_room "trees hot_${a}_s$s fold $k" 52 1
          log "trees hot_${a}_s$s fold $k: start ($(res_line))"
          eval "$(tree_cmd $a $s $k)" >> $L/trees_${a}_s$s.log 2>&1 < /dev/null
          rc=$?
          log "trees hot_${a}_s$s fold $k: rc=$rc"
          [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
          tries=$((tries + 1)); [ $tries -ge 2 ] && tfail "trees hot_${a}_s$s fold $k (logs/trees_${a}_s$s.log)"
        done
      done
      log "trees fold $k: six models done"
    done
    $PY -I $HERE/s8_trees.py --tag $TAG --repro >> $L/trees.log 2>&1
    log "TREES_DONE; reproduction of S_g5's fits (report): $(tail -1 $L/trees.log)"
    if [ -n "$NETPID" ]; then wait $NETPID || tfail "the network segment failed (logs/train8.log)"; NETPID=""; fi
    [ -f $NT/M2.done ] && [ -f $NT/C.done ] || nets_segment
  fi
}

if [ ! -f $END ] || ! grep -q '^S8_TRAIN_DONE' $END || [ -n "$(trees_missing)$(nets_missing)" ]; then
  for T in M2 C; do
    if [ -f $NT/$T.done ] && grep -q " ${T}_s" <<< "$(nets_missing)"; then rm -f $NT/$T.done; log "nets $T: files missing, $T.done removed"; fi
  done
  rm -f $END
  train_side
  pins_ok || tfail "pins8.sha256 changed during training"
  m="$(trees_missing)$(nets_missing)"; [ -z "$m" ] || tfail "the training side ended with model files missing:$(cut -c1-300 <<< "$m")"
  echo "S8_TRAIN_DONE $(date -u +%FT%TZ)" > $END
  log "S8_TRAIN_DONE"
fi

# ---- rank tables
$PY -I $BUILDPY --tag $TAG --stage c8 > $S3/gates/c8_prebuild.json 2>> $L/train8.log || rfail "G-c8 on every fold failed before any build (gates/c8_prebuild.json)"
log "G-c8 (all folds, before the build): pass"
n=0
until appendix_ok; do
  [ $(now) -ge $DEADLINE ] && rfail "time: appendix R16 with the build / read_s8 / gate_c8 / g8c sha256 not found"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix R16 to carry $(basename $BUILDPY) $(sha256sum $BUILDPY | cut -c1-16), read_s8.py $(sha256sum $HERE/read_s8.py | cut -c1-16), gate_c8.py $(sha256sum $HERE/gate_c8.py | cut -c1-16), g8c.py $(sha256sum $HERE/g8c.py | cut -c1-16)"
  n=$((n + 1)); sleep 300
done
pins_ok || rfail "pins8.sha256 / registration before the build"
for k in 0 1 2 3 4; do
  inputs_ok $k && continue
  [ $CASE = a ] && { wait_room "input table fold $k (build)" 14 0 || rfail "time: input table fold $k before the build"; }
  $PY -I $HERE/s8_inputs.py --tag $TAG --fold $k >> $L/inputs.log 2>&1 || rfail "input table of fold $k before the build"
done
n=0
until prio_claim "S_g8 build (five folds; networks take the GPU lock per call)"; do
  take_stale_prio && continue
  [ $(now) -ge $DEADLINE ] && rfail "time: the priority file was not free for the build"
  [ $((n % 20)) -eq 0 ] && log "build: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
  n=$((n + 1)); sleep 30
done
build_one() {
  local k=$1
  wait_room "fold $k build" $BUILD_PEAK_GB 1 "${2:-}" || { log "fold $k: not started before the deadline"; return 99; }
  log "fold $k: build start ($(res_line))"
  S8_BUILD_THREADS=12 $PY -I $BUILDPY --tag $TAG --stage build --fold $k >> $L/build_f$k.log 2>&1 < /dev/null
  local rc=$?
  log "fold $k: build rc=$rc"
  return $rc
}
for pair in "0 1" "2 3" "4"; do
  pids=""; first=""
  for k in $pair; do
    if [ -f $S3/build/build_f$k.json ]; then log "fold $k built"; continue; fi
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
$PY -I $BUILDPY --tag $TAG --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
if [ $CASE = a ]; then
  [ -f $R/runs/probes/sg7/cv/s2/RANKS_DONE ] && [ -f $R/runs/probes/sg7/cv/s2/read/read.json ] || rfail "S_g7's RANKS_DONE / read.json absent: no W view"
fi
$PY -I $HERE/read_s8.py --tag $TAG --make-views >> $L/dry_formal.log 2>&1 || rfail "views (logs/dry_formal.log)"
for kind in sg s5; do
  src=build; [ $kind = s5 ] && src=s5
  rm -rf $S3/dry/$kind
  wait_room "formal dry run $kind" 8 0 || rfail "time: formal dry run $kind"
  $PY -I $HERE/read_s8.py --tag $TAG --make-dry $S3/dry/$kind/ranks --from $src >> $L/dry_formal.log 2>&1 \
    && $PY -I $HERE/read_s8.py --tag $TAG --dry --kind $kind --ranks $S3/dry/$kind/ranks --out $S3/dry/$kind/out >> $L/dry_formal.log 2>&1 \
    || rfail "formal dry run $kind of the reader (logs/dry_formal.log)"
  log "formal dry run $kind passed"
done
mkdir -p $S3/model_records
for d in $RK/hot_*_s* $NT/*_s*; do
  [ -d $d ] || continue
  t=$S3/model_records/$(basename $(dirname $d))/$(basename $d)
  mkdir -p $t
  for f in config.json fits.json history.json weights.parquet; do [ -f $d/$f ] && cp -p $d/$f $t/; done
done
[ -f $S3/RANKS_FAIL ] && { log "an earlier RANKS_FAIL removed ($(head -c 200 $S3/RANKS_FAIL))"; rm -f $S3/RANKS_FAIL; }
echo "RANKS_DONE $(date -u +%FT%TZ)" > $S3/RANKS_DONE
log "RANKS_DONE"
prio_drop
if [ $CASE = a ]; then
  for k in 0 1 2 3 4; do
    t=$SHM/inputs/base_f$k/inputs.parquet
    [ -f $t ] && rm -f $t && del_note $t "RAM: S_g8's (= S_g7's) ranker input table of fold $k, sha256 in runs/probes/sg8/cv/s3a/gates/inputs7_f$k.json = S_g7's record; regenerable with s8_inputs.py"
  done
  log "case a RAM input tables deleted (the deployment rebuilds them with s7_inputs.py when needed)"
fi
log "driver end. Reading: read_s8.py --tag $TAG once (main session)."
