#!/bin/bash
# S_g6' step 6 alone (TUNE-1206 registration appendix R18-g "第 6 步" and R18-l item 6; design runs/probes/bslot/design.md sections 4.3 and
# 6.2, critique.md suggestion 8): the notebook step of the S_g6' deployment driver, so that S_g6' can be prepared for the B slot. s6p_step3.sh
# is NOT re-run: it would re-judge step 5's A-slot external lines and exit EXT_FAIL again (runs/probes/deploy5/STEP6P_END stays as it is).
# step6() of /root/wt-deploy5/scripts/probes/deploy5/s6p_step3.sh (deploy5 69ebab6, sha256 e157f097..., lines 795-843) is copied with its
# helpers (say / status / fail, cutoff_check, admit, prio_acquire and the priority file, gpu_lock / gpu_unlock, run / flags_ok, check, the
# EXIT and signal traps, the --check mode) and the same pinned scripts. Differences (each marked "[R18]" or "[added]" below):
#   - memory admission (total_rss + total_shmem) + reserve <= 88 GB, counted in bytes (R18-l item 6; s6p_step3.sh: 115 GB, whole GB);
#   - the memory is judged again once the GPU lock is held, right before the smoke (review_driver.md must-fix 1: s6p_step3.sh judges
#     it only before the lock, and other jobs, e.g. S_g8's 52 GB trees, may be admitted while the driver waits for the lock);
#   - pins: the scripts step 6 runs (R18-g's list + check_gate_gl.py, nb_runner.py and guard.py that local_nb_smoke_g5.sh runs), absolute
#     paths + SHA256 (r12_g7.py's way), the bundle's casmi_bundle.json e198bcbe... and dataset-metadata.json, bundle_check6p.json, version
#     54's build, the smoke references; deploy5 HEAD = refs/remotes/origin/deploy5 = 69ebab6 (the commit the notebook embeds, R18-g), src
#     tree df4a7235, no tracked change, no untracked module under src/casmi; else stop;
#   - pre-checks: the records step 6 stands on (steps 2c-4 of the S_g6' chain passed: bundle_check6p.json, dgates6p smoke_check /
#     check_SK_g6p, finals_check) and the key structure kaggle_plan_g6p.py reads (s6p_step6_checks.py records); s6p_step3.sh not running;
#   - after check_gate_gl.py: s6p_step6_checks.py nb-slots (R18-g's smoke hard line on the local notebook smoke: four slots ffwdl / fwd /
#     gfwd / gfwd768, equal rows, position flags, finite share > .99, manifest bundle block = e198bcbe..., device RTX 5090);
#   - before bundle_upload_check_g5.py: s6p_step6_checks.py bundle61 (R18-g: all 61 files against bundle_check6p.json, the 36 hard links
#     of S_g5's bundle included);
#   - its own state, log and end marker under runs/probes/bslot/s6p_step6 (STEP6_END; runs/probes/deploy5/STEP6P_END and s6p/ untouched);
#     the products where s6p_step3.sh puts them (build_g6p, runs/probes/deploy5/kaggle6p/..., runs/probes/deploy5/kaggle_plan_g6p.md;
#     kaggle6p/reading_rule.md is never written); plan_note.md (the B-slot reading of kaggle_plan_g6p.md, R18-g);
#   - an incomplete earlier kaggle6p/local_nb_smoke is moved aside before a new smoke (pipe()'s rule in s6p_step3.sh); the notebook is
#     rebuilt unless both build files are there; --json-sha is the pinned e198bcbe... (= bundle_check6p.json's, checked).
# Steps: build_submission.py with version 54's arguments, only --bundle changed (build_g6p/); nb_diff_g5.py against version 54 (only
# gl_arm.py, v3.py and the bundle dataset line differ); local_nb_smoke_g5.sh on the 5090 (priority file, memory, GPU lock, memory again);
# smoke_compare.py; check_gate_gl.py --expect a_prime --threshold 0.8; nb-slots; bundle61; bundle_upload_check_g5.py;
# kaggle_plan_g6p.py -> runs/probes/deploy5/kaggle_plan_g6p.md; STEP6_END = READY_FOR_KAGGLE. No Kaggle call (no upload, no kernel push,
# no submission), no git push, no B-candidate comparison (R18-g: the speculative preparation produces no comparison quantity).
# GPU: /tmp/casmi_gpu.lock (fd 9) for the local notebook smoke only. The priority file /tmp/casmi_gpu_priority ("BSLOT S_g6p step6
# driver PID <this PID> ...") is claimed right before the smoke and removed right after it; a foreign one is waited for, a stale one (its
# first "PID <n>" not alive) is taken over and logged; the EXIT trap removes only ours.
# Memory: the smoke starts only when (total_rss + total_shmem) + 16 GB <= 88 GB, total_rss < 80 GiB and >= 15 GB free disk.
#   check:  bash /root/wt-bslot/scripts/probes/bslot/s6p_step6.sh --check   (pre-checks now, every command expanded; check.txt)
#   run:    cd /root/Enveda-CASMI-2026 && mkdir -p runs/probes/bslot/s6p_step6 && setsid nohup bash \
#               /root/wt-bslot/scripts/probes/bslot/s6p_step6.sh >> runs/probes/bslot/s6p_step6/driver.out 2>&1 < /dev/null &
#   stop:   kill -TERM -- -<PGID>   (setsid: PGID = the driver's PID, runs/probes/bslot/s6p_step6/driver.pid)
# State: runs/probes/bslot/s6p_step6/{STATUS,driver.pid,driver.lock,check.txt,logs/step6.log,STEP6_END,nb_slots.json,bundle61.json,
# plan_note.md}. Resumable: a re-run keeps a built notebook and a passed smoke of the same notebook, and redoes the checks.
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-deploy5
D=$W/scripts/probes/deploy5
X=$W/scripts/probes/gnnlong_step2
B=/root/wt-bslot/scripts/probes/bslot
ME=$B/s6p_step6.sh
HK=$B/s6p_step6_checks.py
PY=$R/.venv/bin/python
GUARD=$R/scripts/probes/ext_v2/guard.py
KAG=$R/runs/probes/gnnlong/step2/kaggle
P=runs/probes/deploy5                       # relative to $R (the driver runs from $R)
S6=runs/probes/bslot/s6p_step6              # [added] this driver's state (s6p_step3.sh: runs/probes/deploy5/s6p)
L=$S6/logs
LOG=$L/step6.log
END=$S6/STEP6_END                           # [added] s6p_step3.sh: runs/probes/deploy5/STEP6P_END (not touched)
S6P_PID=$P/s6p/driver.pid                   # s6p_step3.sh's PID file (read only: it must not be running)
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
NEW=outputs/bundles/casmi-v3-s3t17c-nn-g6p
OLD=outputs/bundles/casmi-v3-s3t17c-nn
G5B=outputs/bundles/casmi-v3-s3t17c-nn-g5
SLUG=casmi-v3-s3t17c-nn-g6p
DG=$P/dgates6p
KG=$P/kaggle6p
BUILD=build_g6p
V54=build_gnnlong_gl
ALIAS=outputs/datasets/casmi-popularity-alias
GL_ARM_SHA=a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d   # src/casmi/submission/gl_arm.py (FFADD appendix C)
V3_SHA=16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f       # src/casmi/submission/v3.py (idem)
SRC_TREE=df4a72357b565d8f6b8ad6ba49aa066f4c8cec79                            # git tree of deploy5's src (= S_g5's version 55)
DEPLOY5_HEAD=69ebab633b497026e49d77cd9e6e78c69d580fd8                        # [R18] = refs/remotes/origin/deploy5; the notebook embeds it
JSON_SHA=e198bcbed9a441d6e2acf9810eef36e93ae935ad4bfa6d83ea2a5a44466ce588    # S_g6' casmi_bundle.json (R18-a)
HK_SHA=aa6ac47847b23780e00a83a929c4588c322c129f3fdc18f0ab2f9e06f29bfa01    # s6p_step6_checks.py (this branch)
MAIN_HEAD=5b4597055dfe31773ea4cfddfdc993d6347b980d
MEM_LIMIT_GB=88                                                              # [R18] R18-l item 6 (s6p_step3.sh: 115)
# TUNE appendix R13 item 7: the old host's maintenance window does not apply on this host (MAINT_FROM = MAINT_TO = 0: cutoff_check never
# refuses a step); kept as in s6p_step3.sh
MAINT_FROM=0
MAINT_TO=0
MAINT_EDGE=$(date -u -d 2026-12-08T18:00:00Z +%s)
GIB=$((1024*1024*1024))
# pinned files (sha256sum -c format, absolute paths): R18-g's scripts, the ones local_nb_smoke_g5.sh runs, the two src files the
# notebook diff allows, this branch's helper, the bundle's two metadata files, the records step 6 compares with, version 54's build, the
# smoke references
PINS="67497a0e8a84f7619ce6bfc80586a66356f01597c3ecf5cce6eb9020565fe03b  $W/scripts/build_submission.py
4c93172d8a7e3c4100c9f88441bdcbd30b987430e379d47d7f371f7e2cb0902a  $D/nb_diff_g5.py
13ebd5e4fa03ad49e135c501f891687dbe65ecf9470ccdb5423cfca4cd89f26f  $D/local_nb_smoke_g5.sh
751a371b53a1fd9f80e60893bd7524d6d7690cca81c2f995527b63c4a03502f3  $KAG/smoke_compare.py
25c53b6cc63750dd7acde1dc427d46434992d92af042fd90fd2677bb3464ed81  $X/check_gate_gl.py
9686835834bcabea2bf0200a7fd56e961fd3f25563f959b614500b41544de773  $D/bundle_upload_check_g5.py
d8f6a77ef99a07e6134d64910fc4a572125ee162d227eb7c9442b49321402f5e  $D/kaggle_plan_g6p.py
ae72e03ccf3db048e812af2f67cf16292773d63fffa1087fb6a41517f10a992b  $KAG/nb_runner.py
85d91a282c3d9134e9c14a61013edbe18865995507200a267f8e63801f71303e  $GUARD
$GL_ARM_SHA  $W/src/casmi/submission/gl_arm.py
$V3_SHA  $W/src/casmi/submission/v3.py
$HK_SHA  $HK
$JSON_SHA  $R/$NEW/casmi_bundle.json
38844436c8f104db75ac5fa67513f1f8be63a17e8343a0e78d982d99d2bee072  $R/$NEW/dataset-metadata.json
2f7acdd69793eb5a8368bd60041b50ef3acc5ac1a07f0f73a9370b02c6c57006  $R/$P/bundle_check6p.json
89988fdad5c84147597b1bc5e67ad6c42504203fac5a522913730cb7eafa7466  $R/$OLD/casmi_bundle.json
18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363  $R/$G5B/casmi_bundle.json
46d9c519a043af75b7307eac3a9c0c8ba8d8cbbee5bd10250e00eb0ed3e619bc  $R/$V54/kaggle_submission.ipynb
64ba4f834c2fcb48c576cedb269e36e6a0a3a719838e1636d7d5c8d8f7fa5219  $R/$V54/kernel-metadata.json
9e3dd7ef66726060240f7bc38de0eabef9670841ce95df2c55ff4ac0364f987b  $R/$ALIAS/manifest.json
02a7dcb33d07b87100ecbe9ab008115780b94827acce6764105650ba0ae204d9  $R/$DG/SK_g6p/submission.csv
28e1236914f28a655d3a61699911f771e4c1c03a8321aba6d8b9ac02be6609bc  $R/$DG/SK_g6p/submission_manifest.json
2c47dd2e3a8f3b59e8070cbdcfe034ccdeba1a1d48f95760644b8e948ecc5be3  $R/runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv
a56cdd0ee045ea7f3f359295f908c95f73f42bc8f2ab92cf73787ef7e3a4c24a  $R/runs/probes/gnnlong/step2/dgates/SK_aprime/submission_manifest.json
2cf4f3806aaae427170748a24df16597e7c0edc55bc00abfbc4571d769d64538  $R/outputs/kaggle_v54/submission.csv"

MODE=run
CUR=start
HELD=0
SIG=0
CHECK_BAD=0

# ---------------------------------------------------------------- helpers (s6p_step3.sh's)
now() { date +%s; }
az() { TZ=America/Phoenix date '+%m-%d %H:%M:%S'; }
say() { if [ $MODE = check ]; then echo "$*"; else echo "[$(date -u +%FT%TZ) | $(az) AZ] $*" >> $LOG; fi; }
status() { [ $MODE = check ] || echo "$(date -u +%FT%TZ) | $(az) AZ | step $CUR | $*" > $S6/STATUS; }
fail() {
  if [ $MODE = check ]; then echo "  !! FAIL (check mode, not written): $*"; CHECK_BAD=1; return 0; fi
  say "STEP6_END = FAIL $* (step $CUR)"; echo "FAIL $* (step $CUR; $(date -u +%FT%TZ))" > $END; status "FAIL: $*"; exit 1
}
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shm() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc '0-9'; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
jget() { $PY -I -c "import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2:]: d = d.get(k) if isinstance(d, dict) else None
print(d)" "$@" 2> /dev/null; }   # jget <json> <key> [<key> ...]: the nested value (Python repr; None when absent)
hk() { $PY -I -B $HK "$@" 2>&1 | tail -1; }   # [added] s6p_step6_checks.py <subcommand ...>: its one verdict line
mem_line() { echo "total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB, disk $(free_gb) GB free"; }
cutoff_check() {   # cutoff_check <what> [<expected minutes, default 10>]: the maintenance rule (empty window on this host, R13 item 7)
  [ $MODE = check ] && return 0
  local t m=${2:-10}; t=$(now)
  [ $t -lt $MAINT_FROM ] || [ $t -ge $MAINT_TO ] || fail "maintenance window: $1 not started"
  [ $t -ge $MAINT_FROM ] || [ $((t + m * 60)) -le $MAINT_EDGE ] || fail "maintenance: $1 (~$m min) would run into the window; not started"
}
mem_ok() {   # [R18] mem_ok <reserve GB>: (total_rss + total_shmem) + reserve <= 88 GB, in bytes (GB = 10^9 as s6p_step3.sh's admit)
  [ $(( $(rss) + $(shm) + $1 * 1000000000 )) -le $(( MEM_LIMIT_GB * 1000000000 )) ]
}
admit() {   # admit <what> <reserve GB> [<disk GB, default 13>]
  [ $MODE = check ] && { echo "    [memory: (total_rss + total_shmem) + $2 GB <= $MEM_LIMIT_GB GB, total_rss < 80 GiB, disk >= ${3:-13} GB; now $(mem_line)]"; return 0; }
  local n=0 d=${3:-13}
  until mem_ok $2 && [ "$(rss)" -lt $((80*GIB)) ] && [ "$(free_gb)" -ge $d ]; do
    cutoff_check "$1 (waiting for memory / disk)"
    [ $((n % 20)) -eq 0 ] && say "$1: waiting ($(mem_line); reserve $2 GB under $MEM_LIMIT_GB GB, need $d GB disk)"
    n=$((n + 1)); sleep 30
  done
  say "$1: admitted ($(mem_line); reserve $2 GB under $MEM_LIMIT_GB GB)"   # [added] log line
}
flags_ok() {   # check mode: every --flag after the last *.py argument is declared ("--flag") in that script
  local py="" a f bad=""
  for a in "$@"; do
    case "$a" in *.py) py=$a; continue ;; esac
    [ -n "$py" ] || continue
    case "$a" in --*) f=${a%%=*}; grep -qF -- "\"$f\"" "$py" || bad="$bad $f" ;; esac
  done
  [ -z "$bad" ] || { echo "    !! flags not declared in $py:$bad"; CHECK_BAD=1; }
}
run() {   # run <log file | -> <command ...>: run mode executes (output to the log file); check mode prints it (and checks its flags)
  local lg=$1; shift
  if [ $MODE = check ]; then
    printf '    $'; printf ' %q' "$@"; [ "$lg" != - ] && printf ' > %s 2>&1' "$lg"; printf '\n'
    flags_ok "$@"; return 0
  fi
  if [ "$lg" = - ]; then "$@" < /dev/null; else "$@" > "$lg" 2>&1 < /dev/null; fi
}
# ---- the priority file and the GPU lock (s6p_step3.sh's, with this driver's name in the priority file's text)
prio_mine() { [ -f $PRIO ] && grep -q "^BSLOT S_g6p step6 driver PID $$ " $PRIO 2> /dev/null; }
prio_line() { echo "BSLOT S_g6p step6 driver PID $$ ($(date -u +%FT%TZ)): $1"; }
prio_claim() {   # $1 what: ours -> its text rewritten (atomic rename); free -> created (noclobber); another job's -> 1
  if prio_mine; then prio_line "$1" > $PRIO.s6p6.$$ && mv -f $PRIO.s6p6.$$ $PRIO; return 0; fi
  ( set -o noclobber; prio_line "$1" > $PRIO ) 2> /dev/null
}
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }
take_stale_prio() {   # a priority file whose first "PID <n>" is not alive: removed (only if unchanged) and logged
  local c p
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(prio_pid "$c"); [ -n "$p" ] || return 1
  alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO || return 1
  say "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"
  return 0
}
prio_drop() { if prio_mine; then rm -f $PRIO; say "priority file removed"; fi; }
prio_acquire() {   # $1 what: wait for another job's priority file (stale ones taken over), then claim it
  [ $MODE = check ] && { echo "    [priority file /tmp/casmi_gpu_priority: \"BSLOT S_g6p step6 driver PID <driver> ...: $1\"; now: $(head -c 100 $PRIO 2> /dev/null || echo none)]"; return 0; }
  local n=0
  until prio_claim "$1"; do
    take_stale_prio && continue
    cutoff_check "$1 (waiting for the priority file)"
    [ $((n % 20)) -eq 0 ] && say "$1: waiting for another job's priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
  say "$1: priority file claimed"   # [added] log line
}
gpu_lock() {   # $1 what, $2 MiB free wanted: the lock on fd 9 (children inherit it), then up to 30 min for the GPU memory
  [ $MODE = check ] && { echo "    [GPU lock $LOCK (fd 9), >= $2 MiB free]"; return 0; }
  [ $HELD = 1 ] && return 0
  local n=0 f i
  exec 9> $LOCK
  until flock -w 600 9; do
    cutoff_check "$1 (waiting for the GPU lock)"
    [ $((n % 3)) -eq 0 ] && say "$1: GPU lock busy ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB in use)"
    n=$((n + 1))
  done
  HELD=1
  for i in $(seq 1 30); do
    f=$(gpu_free); [ -n "$f" ] && [ "$f" -ge $2 ] && break
    [ $i = 1 ] && say "$1: lock held but $f MiB free (< $2); waiting up to 30 min"
    sleep 60
  done
  say "$1: GPU lock held ($(gpu_free) MiB free; total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB)"
}
gpu_unlock() { if [ $HELD = 1 ]; then flock -u 9; exec 9>&-; HELD=0; fi; }
pins_ok() {   # [R18] the pinned files, deploy5 HEAD = refs/remotes/origin/deploy5 = 69ebab6, its src tree, clean, no untracked module
  local out h o t u
  out=$(cd / && sha256sum --quiet -c 2>&1 <<< "$PINS") || { say "pins: $out"; return 1; }
  h=$(git -C $W rev-parse HEAD 2> /dev/null); o=$(git -C $W rev-parse refs/remotes/origin/deploy5 2> /dev/null)
  [ "$h" = $DEPLOY5_HEAD ] && [ "$o" = $DEPLOY5_HEAD ] || \
    { say "pins: deploy5 HEAD $h and refs/remotes/origin/deploy5 $o must both be $DEPLOY5_HEAD (the commit the notebook embeds; R18-g)"; return 1; }
  t=$(git -C $W rev-parse HEAD:src 2> /dev/null)
  [ "$t" = $SRC_TREE ] || { say "pins: deploy5's src tree is $t, not $SRC_TREE"; return 1; }
  [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { say "pins: deploy5 has tracked changes"; return 1; }
  u=$(comm -13 <(git -C $W ls-files -- src/casmi | grep '\.py$' | sort) <(cd $W && find src/casmi -name '*.py' -type f | sort))
  [ -z "$u" ] || { say "pins: modules under $W/src/casmi not in git (build_submission.py would embed them): $(head -c 300 <<< "$u")"; return 1; }
  return 0
}
step_start() {   # $1 the step: pins again, main HEAD logged
  CUR=$1
  [ $MODE = check ] && { echo; echo "== step $1"; return 0; }
  pins_ok || fail "pinned files changed before step $1"
  local h; h=$(git -C $R rev-parse HEAD)
  [ "$h" = $MAIN_HEAD ] || say "note: main HEAD is $h (not 5b45970)"
  status "started"
  say "---- step $1"
}
check() {   # check <dir> <name> <check_gate_gl.py arguments ...> -> <dir>/check_<name>.json
  local dir=$1 name=$2 rc; shift 2
  [ $MODE = run ] && mkdir -p $dir/logs
  run $dir/logs/check_$name.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 $PY -u $X/check_gate_gl.py "$@" --out $dir/check_$name.json
  rc=$?
  [ $MODE = check ] && return 0
  say "check $name: exit $rc ($dir/check_$name.json: $(tail -c 300 $dir/logs/check_$name.log | tr '\n' ' ' | cut -c1-200))"
  return $rc
}

# ---------------------------------------------------------------- pre-checks [added]
prechecks() {   # static: pins, the records step 6 stands on, the inputs, the s6p_step3.sh driver not running
  local bad=0 p f v
  say "pre-checks"
  for f in $ME $D/local_nb_smoke_g5.sh; do bash -n $f || { say "bash -n failed: $f"; bad=1; }; done
  for f in $HK $W/scripts/build_submission.py $D/nb_diff_g5.py $KAG/smoke_compare.py $X/check_gate_gl.py $D/bundle_upload_check_g5.py \
           $D/kaggle_plan_g6p.py; do
    $PY -I -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" $f || { say "python syntax: $f"; bad=1; }
  done
  pins_ok && say "  pins: $(grep -c . <<< "$PINS") files ok; deploy5 HEAD = refs/remotes/origin/deploy5 = ${DEPLOY5_HEAD:0:7}, src tree $SRC_TREE, no tracked change, no untracked module" || bad=1
  p=$(git -C $R rev-parse HEAD); say "  main HEAD $p ($([ "$p" = $MAIN_HEAD ] && echo '= 5b45970' || echo 'NOT 5b45970'); note only)"
  for p in $NEW/casmi_bundle.json $NEW/dataset-metadata.json data/raw/train.parquet data/raw/test.parquet data/raw/sample_submission.csv \
           $ALIAS/manifest.json $ALIAS/popularity_alias.parquet $V54/kaggle_submission.ipynb $V54/kernel-metadata.json \
           $DG/SK_g6p/submission.csv runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv outputs/kaggle_v54/submission.csv \
           runs/probes/deploy5/ext6/ext_read_g6.json runs/probes/deploy5/ext6/world_g6.json runs/probes/sg6/s2/read/read.json \
           runs/probes/tune1206/finals/ML48/w/final/provenance_final.json; do
    [ -e $p ] || { say "  missing: $p"; bad=1; }
  done
  for p in artifacts/pubchem_blocks/8b181373709bfcbe artifacts/pubchem_popularity/c1d1429c293bbf9a artifacts/pubchem_popularity_split/9e71507dfb34b1e4; do
    [ -d $p ] || { say "  missing: $p (local notebook smoke)"; bad=1; }
  done
  v=$(hk records)
  say "  records (s6p_step6_checks.py records): ${v:0:400}"
  [ "${v%% *}" = OK ] || bad=1
  p=$(cat $S6P_PID 2> /dev/null)
  if alive "$p" && grep -q s6p_step3.sh /proc/$p/cmdline 2> /dev/null; then say "  s6p_step3.sh is running (PID $p): step 6 must not run beside it"; bad=1
  else say "  s6p_step3.sh not running; its STEP6P_END: $(cut -d' ' -f1-3 $P/STEP6P_END 2> /dev/null || echo absent) (left as it is)"; fi
  # notes
  [ -f $BUILD/kaggle_submission.ipynb ] && say "  note: $BUILD present (notebook $(sha $BUILD/kaggle_submission.ipynb | cut -c1-16); kept unless kernel-metadata.json is missing)"
  [ -e $KG/local_nb_smoke ] && say "  note: $KG/local_nb_smoke present (exit_code $(cat $KG/local_nb_smoke/exit_code 2> /dev/null || echo none))"
  [ -e $P/kaggle_plan_g6p.md ] && say "  note: $P/kaggle_plan_g6p.md present (rewritten at the end)"
  [ -f $KG/reading_rule.md ] && say "  $KG/reading_rule.md: sha256 $(sha $KG/reading_rule.md | cut -c1-16) (never written by this driver)"
  for p in /kaggle /tmp/casmi_work; do [ -e $p ] && say "  note: $p exists now (another job's notebook smoke? local_nb_smoke_g5.sh refuses while it exists)"; done
  f=runs/probes/tune1206/registration.md
  say "  TUNE registration (R18 supplement 1, note only): this driver $(grep -qF "$(sha $ME)" $f && echo registered || echo 'not registered yet') ($(sha $ME | cut -c1-16)), s6p_step6_checks.py $(grep -qF "$HK_SHA" $f && echo registered || echo 'not registered yet') (${HK_SHA:0:16})"
  say "  now: $(mem_line); GPU free $(gpu_free) MiB; priority file: $(head -c 100 $PRIO 2> /dev/null || echo none)"
  return $bad
}

# ---------------------------------------------------------------- step 6 (s6p_step3.sh step6(), lines 795-843)
step6() {   # notebook
  step_start "6 notebook"
  local head=$DEPLOY5_HEAD nbsha rc ts      # s6p_step3.sh: head=$(git -C $W rev-parse HEAD) (= DEPLOY5_HEAD by pins_ok)
  if [ $MODE = check ] || [ ! -f $BUILD/kaggle_submission.ipynb ] || [ ! -f $BUILD/kernel-metadata.json ]; then
    run $L/build.log $PY $W/scripts/build_submission.py --bundle $NEW --pubchem-dataset chronoscop/casmi-pubchem-index \
      --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split \
      --popularity-alias-dataset chronoscop/casmi-popularity-alias --popularity-alias-dir $ALIAS --accelerator NvidiaTeslaT4 \
      --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
      --out $BUILD/kaggle_submission.ipynb || fail "build_submission.py ($L/build.log)"
    [ $MODE = run ] && say "notebook built: $(tail -2 $L/build.log | tr '\n' ' ' | cut -c1-300)"
  else say "notebook: $BUILD built earlier (kept; nb_diff_g5.py checks it)"; fi
  [ $MODE = run ] && mkdir -p $KG/logs
  run $L/nb_diff.log $PY -I -B $D/nb_diff_g5.py --old-dir $V54 --new-dir $BUILD --repo $R --commit $head \
    --expect-changed submission/gl_arm.py=$GL_ARM_SHA --expect-changed submission/v3.py=$V3_SHA \
    --old-slug chronoscop/casmi-v3-s3t17c-nn-gl --new-slug chronoscop/$SLUG --out $KG/notebook_diff.json \
    || fail "nb_diff_g5.py: the notebook differs from version 54 beyond the expected ($KG/notebook_diff.json)"
  [ $MODE = run ] && say "notebook: $BUILD/kaggle_submission.ipynb $(sha $BUILD/kaggle_submission.ipynb | cut -c1-16), kernel-metadata $(sha $BUILD/kernel-metadata.json | cut -c1-16); diff against version 54 passes"
  nbsha=$([ -f $BUILD/kaggle_submission.ipynb ] && sha $BUILD/kaggle_submission.ipynb)
  if [ $MODE = run ] && [ "$(cat $KG/local_nb_smoke/exit_code 2> /dev/null)" = 0 ] && [ "$(cat $KG/local_nb_smoke/notebook_sha256.txt 2> /dev/null)" = "$nbsha" ]; then
    say "local notebook smoke: done earlier for this notebook"
  else
    prio_acquire "S_g6' local notebook smoke"
    cutoff_check "local notebook smoke" 20
    admit "local notebook smoke" 16 15
    gpu_lock "local notebook smoke" 10000
    admit "local notebook smoke (memory again, GPU lock held)" 16 15   # [added] review_driver.md must-fix 1 (G5x review 1.1)
    if [ $MODE = run ] && [ -e $KG/local_nb_smoke ]; then   # [added] an earlier smoke not passed for this notebook (pipe()'s rule in s6p_step3.sh)
      ts=$(date -u +%Y%m%dT%H%M%SZ)
      mv $KG/local_nb_smoke $KG/local_nb_smoke.incomplete.$ts \
        && say "local notebook smoke: an earlier output (failed, incomplete or of another notebook) moved aside ($KG/local_nb_smoke.incomplete.$ts)" \
        || fail "could not move the earlier $KG/local_nb_smoke aside"
    fi
    status "local notebook smoke running"
    [ $MODE = run ] && say "local notebook smoke: start (local_nb_smoke_g5.sh; disk $(free_gb) GB free)"
    run $L/local_nb_smoke.out bash $D/local_nb_smoke_g5.sh $BUILD/kaggle_submission.ipynb $NEW $SLUG $KG/local_nb_smoke
    rc=$?
    gpu_unlock
    if [ $MODE = run ]; then
      say "local notebook smoke: exit $rc ($(tail -2 $KG/local_nb_smoke/smoke.log 2> /dev/null | tr '\n' ' ' | cut -c1-300))"
      [ $rc = 0 ] || fail "local_nb_smoke_g5.sh exit $rc ($KG/local_nb_smoke)"
      echo "$nbsha" > $KG/local_nb_smoke/notebook_sha256.txt
    fi
  fi
  prio_drop                                    # the GPU part ends here
  run $L/nb_smoke_compare.log env CUDA_VISIBLE_DEVICES= $PY $KAG/smoke_compare.py --run $KG/local_nb_smoke \
    --log $KG/local_nb_smoke/notebook.log --ref-gl $DG/SK_g6p --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime \
    --ref-kaggle outputs/kaggle_v54 --embedded-sha $KG/local_nb_smoke/embedded_pkg_sha256.txt --commit $head \
    --out $KG/local_nb_smoke_compare.json || fail "smoke_compare.py on the local notebook smoke ($KG/local_nb_smoke_compare.json)"
  [ $MODE = run ] && say "smoke_compare: pass ($KG/local_nb_smoke_compare.json)"
  check $KG local_nb_smoke run $KG/local_nb_smoke --expect a_prime --threshold 0.8 || fail "check_gate_gl.py on the local notebook smoke"
  # [added] R18-g's smoke hard line on the local reference: four slots, rows, positions, finite share, bundle block, the 5090
  run $L/nb_slots.log env CUDA_VISIBLE_DEVICES= $PY -I -B $HK nb-slots --run $KG/local_nb_smoke --out $S6/nb_slots.json \
    || fail "s6p_step6_checks.py nb-slots on the local notebook smoke ($S6/nb_slots.json)"
  [ $MODE = run ] && say "nb-slots: $(tail -1 $L/nb_slots.log | cut -c1-300)"
  # [added] R18-g: before the upload, all 61 files against bundle_check6p.json (36 hard links of S_g5's bundle)
  run $L/bundle61.log env CUDA_VISIBLE_DEVICES= $PY -I -B $HK bundle61 --out $S6/bundle61.json \
    || fail "s6p_step6_checks.py bundle61: the bundle folder is not bundle_check6p.json's 61 files ($S6/bundle61.json)"
  [ $MODE = run ] && say "bundle61: $(tail -1 $L/bundle61.log | cut -c1-300)"
  run $L/bundle_upload_check.log $PY -I -B $D/bundle_upload_check_g5.py --bundle $NEW --dataset-id chronoscop/$SLUG \
    --json-sha $JSON_SHA --out $KG/bundle_upload_check.json || fail "bundle_upload_check_g5.py ($KG/bundle_upload_check.json)"
  [ $MODE = run ] && say "bundle_upload_check: pass ($(jget $KG/bundle_upload_check.json upload_files) files, $(jget $KG/bundle_upload_check.json upload_gb) GB)"
  run $L/kaggle_plan.log $PY -I -B $D/kaggle_plan_g6p.py --commit $head --out $P/kaggle_plan_g6p.md || fail "kaggle_plan_g6p.py ($L/kaggle_plan.log)"
  [ $MODE = check ] && { echo "    [plan note $S6/plan_note.md: the B-slot reading of $P/kaggle_plan_g6p.md (R18-g)]"; return 0; }
  plan_note
  say "STEP6_END = READY_FOR_KAGGLE (notebook $nbsha, bundle json $JSON_SHA, deploy5 $head; plan $P/kaggle_plan_g6p.md, note $S6/plan_note.md)"
  echo "READY_FOR_KAGGLE $(date -u +%FT%TZ) notebook $nbsha bundle_json $JSON_SHA deploy5 $head plan $P/kaggle_plan_g6p.md note $S6/plan_note.md driver $(sha $ME) checks $HK_SHA" > $END
  status "READY_FOR_KAGGLE"
}

plan_note() {   # [added] kaggle_plan_g6p.py was written for S_g6' in the A slot; R18-g governs the B slot
  cat > $S6/plan_note.md << EOF
# $P/kaggle_plan_g6p.md 的 B 槽读法（s6p_step6.sh 写出，$(az) AZ）

- 计划由钉死的 kaggle_plan_g6p.py（d8f6a77e…）生成，原文写的是 S_g6′ 作 A 槽（附录 R7 / R12）。用作 B 槽时以 TUNE 登记附录 R18-g、R18-l 为准：
  - 第 0 节的"六条线全过、只上线一个""外部集线全过"是 A 槽前提，不适用；其中外部集的 "X1 … FAIL" 是 A 槽线，只是信息行。world_g6.json 的 cv / ext 是 (S_g6′, B′) 对 (S_g, B′) 的已登记旧数（R18-d 的 K3 复现它），不是新量。
  - 第 0 节的"用户 push"不需要：notebook 嵌入 deploy5 ${DEPLOY5_HEAD:0:7} = refs/remotes/origin/deploy5（R18-g）；kernel push 之前照记忆 verify-push-via-tracking-refs 再核一次。
  - 第 3–4 节：kernel push 之前确认没有别的版本在冒烟；本版冒烟输出取回、核对之前不推别的版本（CLI 只取最新版；设计 6.2 K2）。
  - 第 5 节的提交与读法（"只动 A 槽，B′ 不动"、公榜 ≤ .400）不适用：提交只在 R18 甲读数选中 S_g6′ 之后，用 -v <冒烟版本>，最晚 12-13 08:00 AZ；冒烟硬线、否决与换照 R18-g（.418 线、.424–.426 的 strict 判别、L5 经 --decide）。
  - 冻结读法时槽位用第 4 节的四槽 SLOTS（ffwdl、fwd、gfwd、gfwd768），不照抄 $KG/reading_rule.md 的"三槽"。
- 上传前再核一次：\`.venv/bin/python -I -B $HK bundle61\`（61 个文件对 bundle_check6p.json）与第 2 节的 bundle_upload_check_g5.py。
- 本驱动的记录：$S6/nb_slots.json（本地 notebook 冒烟的四槽，R18-g 硬线的本地参照）、$S6/bundle61.json、$LOG、$END。
EOF
  say "plan note: $S6/plan_note.md"
}

# ---------------------------------------------------------------- main
on_exit() {
  local rc=$?
  gpu_unlock
  prio_drop
  if [ $SIG = 1 ] && [ ! -f $END ]; then echo "FAIL signal (step $CUR; $(date -u +%FT%TZ))" > $END; status "stopped by a signal"; fi
  say "driver exit (rc $rc, step $CUR)"
}
main() {
  cd $R || exit 1
  local a pre
  for a in "$@"; do
    case "$a" in
      --check) MODE=check ;;
      *) echo "usage: s6p_step6.sh [--check]" >&2; exit 2 ;;
    esac
  done
  mkdir -p $L
  if [ $MODE = check ]; then
    {
      echo "s6p_step6.sh --check ($(date -u +%FT%TZ) | $(az) AZ; this file $(sha $ME); s6p_step6_checks.py $(sha $HK))"
      prechecks; pre=$?
      step6
      echo; echo "pre-checks: $([ $pre = 0 ] && echo pass || echo FAIL); command checks: $([ $CHECK_BAD = 0 ] && echo pass || echo FAIL)"
      [ $pre = 0 ] && [ $CHECK_BAD = 0 ]
    } 2>&1 | tee $S6/check.txt
    exit ${PIPESTATUS[0]}
  fi
  exec 7> $S6/driver.lock
  flock -n 7 || { echo "$S6/driver.lock is held: another s6p_step6.sh, or a child of an earlier one still running (fuser -v $S6/driver.lock)"; exit 3; }
  echo $$ > $S6/driver.pid
  trap on_exit EXIT
  trap 'say "signal: exiting"; SIG=1; exit 143' TERM INT HUP
  if [ -f $END ]; then
    a=$(date -u +%Y%m%dT%H%M%SZ)
    say "previous STEP6_END: $(cat $END) (moved to $S6/STEP6_END.$a)"
    mv $END $S6/STEP6_END.$a
  fi
  say "driver PID $$ start (PGID $(ps -o pgid= -p $$ | tr -d ' '), PPID $PPID); s6p_step6.sh $(sha $ME); s6p_step6_checks.py $(sha $HK); deploy5 $(git -C $W rev-parse --short HEAD); main $(git -C $R rev-parse --short HEAD)"
  CUR="0 pre-checks"
  status "pre-checks"
  prechecks || fail "pre-checks (see $LOG)"
  step6
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
