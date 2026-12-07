#!/bin/bash
# S_g5 deployment, step 3 driver (FFADD registration runs/probes/ffadd/registration.md appendix C and its supplements 1-2; design
# runs/probes/deploy5/design.md; checklist handback.md steps 3-9; handback_fix1.md, handback_fix2.md; review.md; recheck_fix1.md with the
# operational pre-checks G5-1 / G5-2; recheck_fix2.md). Unattended; it stops before Kaggle (no upload, no kernel push, no submission, no
# git push). Every step can be resumed (finished pieces are skipped); a failure stops the driver with runs/probes/deploy5/STEP3_END =
# "FAIL <reason>"; success "READY_FOR_KAGGLE"; an external-set line that does not pass "EXT_FAIL <lines>" (nothing after the reading).
#   1  wait for runs/probes/deploy5/ff_final/FINAL_END (the FF-L24 final, ff_final.sh, started by the main session's orchestrator
#      runs/probes/deploy5/ops/after_folds.sh after its pre-check G5-1): FINAL_DONE -> on (ff_final_check.json passed, not a smoke, its
#      best.pt still the checked file); FINAL_CHECK_FAIL / FINAL_FAIL / no FINAL_END by 12-08 02:00 AZ -> stop. Once ff_final.sh holds
#      the GPU lock, this driver claims /tmp/casmi_gpu_priority (S_g5 is first priority: nobody queues in front of step 2).
#   2  the four groups' networks: S_g5's input tables /dev/shm/casmi_deploy5/inputs/base_f<k> checked against S_g5's records
#      runs/probes/ffadd/s2/gates/inputs5_f<k>.json (regen_inputs5.py rebuilds a missing / different one), then finals5.sh
#      GL5_PARTS="nets" (M2 then C, seeds 0,1,2, 24 epochs, --final; the GPU lock per table, taken by finals5.sh). The trees were
#      trained 12-07 morning (finals5 PARTS_DONE: inputs trees).
#   3  finals_check_g5.py (structure, T1, T2 against S_g's finals) -> runs/probes/deploy5/finals5/finals_check.json
#   4  derive_g5_bundle.py (slots gfwd = GNN-long final, gfwd768 = L768 final, ffwdl = the FF-L24 final of FINAL_END) ->
#      outputs/bundles/casmi-v3-s3t17c-nn-g5; bundle_check_g5.py --expect-slot gfwd / gfwd768 = their SHA256, ffwdl=@ff_final_check.json
#   5  local gates, the stand-in smoke's set with the real bundle (runs/probes/deploy5/dgates): SK_g5 and SK_gl5 (S_g's bundle through
#      this code: backward compatibility and the runtime reference), placeholder --smoke 20 --threads 4; D1 (gate -inf) and D2 (gate
#      +inf) variants (variant_bundle_g5.py --gate) and D3_g5ref (the research variant with S_g's groups as "ref"), masked placeholder
#      --smoke 40 --gl-arms --threads 8; check_gate_gl.py on each; smoke_check_g5.py (runtime rules <= 6.0 h)
#   6  external set (runs/probes/deploy5/ext): the ref variant on the five batches (e180, otherlight, othernp, r2, myco; --gl-arms,
#      28 threads, GPU fraction .5); check_gate_gl.py ext (+ the Myco batch's run check); the S_g6 noise floor (ext_read_g6.py --dry
#      --runs runs/probes/deploy5/ext --name G5 --out runs/probes/deploy5/ext6_noise: the A' arm and S_g's archive only, never S_g5's S
#      arm) before the reading; ext_read_g5.py ONCE (--gates with ff_final_check.json); pre-check G5-2 (reader_sha256 575d954d...,
#      preconditions with ff_final_check and ffwdl_pin); world_g5.py ONCE; the lines X0 / X1 / X4 NP-like / X4 e180 / X6 / source
#      identity and world cv / ext (ext2 report only) -> EXT_FAIL <lines> or on
#   7  notebook: build_submission.py with version 54's arguments, only --bundle changed (build_g5/); nb_diff_g5.py against version 54;
#      local_nb_smoke_g5.sh (GPU) + smoke_compare.py + check_gate_gl.py; bundle_upload_check_g5.py; kaggle_plan_g5.py ->
#      runs/probes/deploy5/kaggle_plan.md (the main session's Kaggle commands); STEP3_END = READY_FOR_KAGGLE
# GPU: /tmp/casmi_gpu.lock per GPU run (finals5.sh takes it per table itself). The priority file /tmp/casmi_gpu_priority ("DEPLOY5 S_g5
# step3 driver PID <this PID> ...") is held from the moment the FF-L24 final holds the lock (or from step 2) to the end of step 7's
# notebook smoke; while finals5.sh runs its text also carries finals5.sh's PID so that finals5.sh does not wait for it. Another job's
# priority file is waited for; a stale one (its first "PID <n>" not alive) is taken over and logged; the EXIT trap removes only ours.
# While the FF final has not reached the lock, nothing is claimed (ff_final.sh waits for any foreign priority file).
# Memory: a process starts only when cgroup (total_rss + total_shmem) + its reserve <= 115 GB and total_rss < 80 GiB (reserves from
# measured peaks: external run 40 (S_g's 24-31 GB), local run 20 (12-19), notebook smoke 16 (13.2), input table 14 (12), world model 8
# (6.0), readers and checks 8) and >= 13 GB free disk (notebook smoke 15). No step starts between 12-08 10:00 and 13:30 AZ
# (vast.ai maintenance 11:15-13:15 AZ); the steps are re-runnable after it.
#   check:  bash /root/wt-deploy5/scripts/probes/deploy5/s5_step3.sh --check   (pre-checks; every command expanded; check.txt)
#   run:    cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy5/scripts/probes/deploy5/s5_step3.sh \
#               >> runs/probes/deploy5/step3/driver.out 2>&1 < /dev/null &
#   stop:   kill -TERM -- -<PGID>   (setsid: PGID = the driver's PID, runs/probes/deploy5/step3/driver.pid; children get it too)
# State: runs/probes/deploy5/step3/{STATUS,driver.pid,logs/step3.log}; STEP3_END at runs/probes/deploy5/STEP3_END.
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-deploy5
D=$W/scripts/probes/deploy5
X=$W/scripts/probes/gnnlong_step2
ME=$D/s5_step3.sh
PY=$R/.venv/bin/python
GUARD=$R/scripts/probes/ext_v2/guard.py
KAG=$R/runs/probes/gnnlong/step2/kaggle
P=runs/probes/deploy5                       # relative to $R (the driver runs from $R)
S3=$P/step3
L=$S3/logs
LOG=$L/step3.log
END=$P/STEP3_END
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
FFG=$P/ff_final
FIN=$P/finals5
OLD=outputs/bundles/casmi-v3-s3t17c-nn
GLB=outputs/bundles/casmi-v3-s3t17c-nn-gl
NEW=outputs/bundles/casmi-v3-s3t17c-nn-g5
SLUG=casmi-v3-s3t17c-nn-g5
REF=$P/bundles/casmi-v3-s3t17c-nn-g5-ref
DG=$P/dgates
E=$P/ext
NOISE=$P/ext6_noise
KG=$P/kaggle
BUILD=build_g5
V54=build_gnnlong_gl
INP=/dev/shm/casmi_deploy5/inputs
ALIAS=outputs/datasets/casmi-popularity-alias
HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json
GO=runs/probes/ffadd/STEP3_GO
REG=runs/probes/ffadd/registration.md
GNNLONG=runs/fwd_20261203T182200Z
GNNLONG_SHA=787589762785d1a9640ee8d839e307cff2c352abe7d3764b48466690d60bdccf
L768=runs/fwd_20261206T005228Z
L768_SHA=2ebe3d6c4daac0fd0104ad02f02d702fff369a4066162ead710fb600168dfa7b
READER_SHA=575d954d65d2c5c098ba24fece0d7eefab027356012cffaba9247a1a67aae6d1   # ext_read_g5.py (FFADD appendix C supplement 1)
WORLD_SHA=07757899de58ddec7e8112c7f0f501e2acc07adfebfa8799e7fb2acad1ca384d    # world_g5.py (idem)
GL_ARM_SHA=a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d   # src/casmi/submission/gl_arm.py (appendix C)
V3_SHA=16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f       # src/casmi/submission/v3.py (appendix C)
SRC_TREE=df4a72357b565d8f6b8ad6ba49aa066f4c8cec79   # git tree of deploy5's src (ebf3add = 066e29e); every step requires it
MAIN_HEAD=5b4597055dfe31773ea4cfddfdc993d6347b980d
TSHA=(ed7be6f901eca8d6ad962cdc9492569533953d5925e938a6531dd68226b7b3f9 c96e8948d19e343c5d4081bed38f340baaa565f536c30d469f0117ded4e9ac9a
      799771d495c72fd05fcbc6e045ccd0d63e052342294ae07c67062881bac46065 c04b1cae0b3ed580a8b629ec2e069d3d06ec34b3975e62774500cd699ee1001e
      cd6ad9d9c9d34febf7d931a558a21ecf9539420d8b0279ea8a0f88dd6aaab710)   # S_g5's input tables (inputs5_f<k>.json table_sha256)
DEADLINE_FF=$(date -u -d 2026-12-08T09:00:00Z +%s)   # 12-08 02:00 AZ: FINAL_END by then
MAINT_FROM=$(date -u -d 2026-12-08T17:00:00Z +%s)    # 12-08 10:00 AZ ... (vast.ai maintenance 11:15-13:15 AZ)
MAINT_TO=$(date -u -d 2026-12-08T20:30:00Z +%s)      # ... 12-08 13:30 AZ: no step starts in this window (re-run the driver after it)
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp
                 [r2]=runs/probes/casmi22_exam/data/all [myco]=runs/probes/myco_exam/data)
BATCHES="e180 otherlight othernp r2 myco"
GATES=$FIN/finals_check.json,$P/bundle_check.json,$DG/smoke_check.json,$E/check_ext.json,$FFG/ff_final_check.json
DIRS="CASMI_ARTIFACTS_DIR=$R/artifacts CASMI_DATA_DIR=$R/data/raw CASMI_RUNS_DIR=$R/runs"
NOTE="S_g5 deployment step 3 (FFADD registration appendix C): the four groups' finals (finals5: trees 12-07, nets by s5_step3.sh) and the FF-L24 final of ff_final.sh"
GIB=$((1024*1024*1024))
# pinned files (sha256sum -c format): the registered / reviewed scripts (FFADD appendix C, supplements 1-2; TUNE appendix R11), the
# deploy5 src files, the scripts of S_g's chain this driver calls, the bundles, the finals and version 54's build
PINS="575d954d65d2c5c098ba24fece0d7eefab027356012cffaba9247a1a67aae6d1  $D/ext_read_g5.py
07757899de58ddec7e8112c7f0f501e2acc07adfebfa8799e7fb2acad1ca384d  $D/world_g5.py
b5ff0e85c56b562a8742cb56e1548eede57bbbaccde60981962356bb48ebbb8b  $D/ff_final_check.py
acec4cd7e411f6dfcefce0c702160395b9b50c0fe94affcc4244c09013154135  $D/ff_final.sh
afe4af4410aeffdf896c1da7fc8ada96e426dfebebbcd882683ae853ed85f34b  $D/bundle_check_g5.py
964df225e8d73a027d2cba386a7f89d32bbb1bc36d5f278cd8f43bf670539a42  $D/finals_check_g5.py
730a72dbf11ca769f0207e704c3bc3dd629b3601d2bc2d0f9818cb526c18fbcd  $D/finals5.sh
f99e312ad32ca7d0178bef84b8ee3be4aab7a075ddccd164e7b68fad2f7b0cfd  $D/derive_g5_bundle.py
0fc3b14f4e48f6cccc0d2c8c9f09713454a0011ede6d6e166d19289aab9e8942  $D/variant_bundle_g5.py
761ae8c38db32a927895238738c73586eabe797b8b28e1c4c9a09a2894779f7a  $D/smoke_check_g5.py
9686835834bcabea2bf0200a7fd56e961fd3f25563f959b614500b41544de773  $D/bundle_upload_check_g5.py
13ebd5e4fa03ad49e135c501f891687dbe65ecf9470ccdb5423cfca4cd89f26f  $D/local_nb_smoke_g5.sh
a4c3b9b2023dd35569478c955e0db502522edb4240eb5afd8e31a31cdaa3cdab  $D/regen_inputs5.py
af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa  $D/ext_read_g6.py
4c93172d8a7e3c4100c9f88441bdcbd30b987430e379d47d7f371f7e2cb0902a  $D/nb_diff_g5.py
b18d7bf5a0140523eb593661479140256075f0179efe1e39902ea794e2db3b25  $D/kaggle_plan_g5.py
67497a0e8a84f7619ce6bfc80586a66356f01597c3ecf5cce6eb9020565fe03b  $W/scripts/build_submission.py
76edb558d8d683fb79efdbdc89f5a1f4ff42e0a65c5cfb3dd75d6aaf64037876  $X/gl_pipe_run.py
25c53b6cc63750dd7acde1dc427d46434992d92af042fd90fd2677bb3464ed81  $X/check_gate_gl.py
$GL_ARM_SHA  $W/src/casmi/submission/gl_arm.py
$V3_SHA  $W/src/casmi/submission/v3.py
85d91a282c3d9134e9c14a61013edbe18865995507200a267f8e63801f71303e  $GUARD
ae72e03ccf3db048e812af2f67cf16292773d63fffa1087fb6a41517f10a992b  $KAG/nb_runner.py
751a371b53a1fd9f80e60893bd7524d6d7690cca81c2f995527b63c4a03502f3  $KAG/smoke_compare.py
89988fdad5c84147597b1bc5e67ad6c42504203fac5a522913730cb7eafa7466  $R/$OLD/casmi_bundle.json
879729f07967824b5da309762e174de2f04e43d95f9c3e1f93c27dd425dd3626  $R/$GLB/casmi_bundle.json
$GNNLONG_SHA  $R/$GNNLONG/best.pt
$L768_SHA  $R/$L768/best.pt
46d9c519a043af75b7307eac3a9c0c8ba8d8cbbee5bd10250e00eb0ed3e619bc  $R/$V54/kaggle_submission.ipynb
64ba4f834c2fcb48c576cedb269e36e6a0a3a719838e1636d7d5c8d8f7fa5219  $R/$V54/kernel-metadata.json"

MODE=run
CUR=start
HELD=0
SIG=0
CHECK_BAD=0
FFRUN=""
FFREL="<the FF-L24 final run: FINAL_END>"

# ---------------------------------------------------------------- helpers
now() { date +%s; }
az() { TZ=America/Phoenix date '+%m-%d %H:%M:%S'; }
say() { if [ $MODE = check ]; then echo "$*"; else echo "[$(date -u +%FT%TZ) | $(az) AZ] $*" >> $LOG; fi; }
status() { [ $MODE = check ] || echo "$(date -u +%FT%TZ) | $(az) AZ | step $CUR | $*" > $S3/STATUS; }
fail() {
  if [ $MODE = check ]; then echo "  !! FAIL (check mode, not written): $*"; CHECK_BAD=1; return 0; fi
  say "STEP3_END = FAIL $* (step $CUR)"; echo "FAIL $* (step $CUR; $(date -u +%FT%TZ))" > $END; status "FAIL: $*"; exit 1
}
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shm() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc '0-9'; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2> /dev/null; }
jget() { $PY -I -c "import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2:]: d = d.get(k) if isinstance(d, dict) else None
print(d)" "$@" 2> /dev/null; }   # jget <json> <key> [<key> ...]: the nested value (Python repr; None when absent)
cutoff_check() {   # no step starts in the maintenance window (12-08 10:00-13:30 AZ); the driver is re-run after it
  [ $MODE = check ] && return 0
  local t; t=$(now)
  [ $t -lt $MAINT_FROM ] || [ $t -ge $MAINT_TO ] || fail "maintenance window 12-08 10:00-13:30 AZ: $1 not started (re-run the driver after it)"
}
admit() {   # admit <what> <reserve GB> [<disk GB, default 13>]
  [ $MODE = check ] && { echo "    [memory: (total_rss + total_shmem) + $2 GB <= 115 GB, total_rss < 80 GiB, disk >= ${3:-13} GB]"; return 0; }
  local n=0 d=${3:-13}
  while [ $(( ($(rss) + $(shm)) / 1000000000 + $2 )) -gt 115 ] || [ "$(rss)" -ge $((80*GIB)) ] || [ "$(free_gb)" -lt $d ]; do
    cutoff_check "$1 (waiting for memory / disk)"
    [ $((n % 20)) -eq 0 ] && say "$1: waiting (total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB, reserve $2 GB, disk $(free_gb) GB free, need $d GB)"
    n=$((n + 1)); sleep 30
  done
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
# ---- the priority file and the GPU lock
prio_mine() { [ -f $PRIO ] && grep -q "^DEPLOY5 S_g5 step3 driver PID $$ " $PRIO 2> /dev/null; }
prio_line() { echo "DEPLOY5 S_g5 step3 driver PID $$ ($(date -u +%FT%TZ)): $1"; }
prio_claim() {   # $1 what: ours -> its text rewritten (atomic rename); free -> created (noclobber); another job's -> 1
  if prio_mine; then prio_line "$1" > $PRIO.s5step3.$$ && mv -f $PRIO.s5step3.$$ $PRIO; return 0; fi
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
  [ $MODE = check ] && { echo "    [priority file /tmp/casmi_gpu_priority: \"DEPLOY5 S_g5 step3 driver PID <driver> ...: $1\"]"; return 0; }
  local n=0
  until prio_claim "$1"; do
    take_stale_prio && continue
    cutoff_check "$1 (waiting for the priority file)"
    [ $((n % 20)) -eq 0 ] && say "$1: waiting for another job's priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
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
pins_ok() {
  local out
  out=$(cd / && sha256sum --quiet -c 2>&1 <<< "$PINS") || { say "pins: $out"; return 1; }
  [ "$(git -C $W rev-parse HEAD:src)" = $SRC_TREE ] || { say "pins: deploy5's src tree is $(git -C $W rev-parse HEAD:src), not $SRC_TREE"; return 1; }
  [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { say "pins: deploy5 has tracked changes"; return 1; }
  return 0
}
step_start() {   # $1 the step: pins again, main HEAD logged
  CUR=$1
  [ $MODE = check ] && { echo; echo "== step $1"; return 0; }
  pins_ok || fail "pinned files changed before step $1"
  local h; h=$(git -C $R rev-parse HEAD)
  [ "$h" = $MAIN_HEAD ] || say "note: main HEAD is $h (not 5b45970; G5-1 concerned the FF-L24 final's start)"
  status "started"
  say "---- step $1"
}
reg_ok() {   # the FFADD registration: = the first field of its .sha256 file, carries the reader's and the world model's SHA256
  local s; s=$(sha $REG)
  [ "$s" = "$(cut -d' ' -f1 ${REG%.md}.sha256 | head -1)" ] || { say "registration: $REG sha256 $s is not its .sha256 file's first field"; return 1; }
  grep -q $READER_SHA $REG && grep -q $WORLD_SHA $REG || { say "registration: the reader's / world model's SHA256 not in $REG"; return 1; }
  return 0
}
drop_work() {   # drop_work <run folder> <exit code>: the run's work folder (regenerable), logged
  if [ -d ${1}_work ]; then
    local sz; sz=$(du -sh ${1}_work 2> /dev/null | cut -f1)
    rm -rf ${1}_work
    printf '%s\tDEPLOY5 s5_step3.sh: deleted %s_work (%s; the work folder of run %s, exit %s; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$1" "$sz" "$(basename $1)" "$2" >> $R/deletions.log
  fi
}
pipe() {   # pipe <out> <bundle> <data dir> <threads> <reserve GB> <taskset cores | -> <gl_pipe_run.py arguments ...>: one GPU run
  local out=$1 b=$2 data=$3 thr=$4 res=$5 cores=$6; shift 6
  local name dir rc ts=""
  name=$(basename $out); dir=$(dirname $out)
  [ "$cores" != - ] && ts="taskset -c $cores"
  if [ $MODE = run ]; then
    mkdir -p $dir/logs
    if [ -f $out/submission_manifest.json ] && [ -f $dir/run_$name.json ]; then say "$name: done earlier, skipped"; return 0; fi
    if [ -e $out ]; then
      mv $out $out.incomplete.$(date -u +%Y%m%dT%H%M%SZ) && say "$name: an incomplete earlier output moved aside ($out.incomplete.*)"
    fi
    drop_work $out "earlier"
    cutoff_check "$name"
  fi
  admit "$name" $res
  prio_acquire "S_g5 chain: $name"
  gpu_lock "$name" 13000
  status "$name running"
  say "$name: start ($b, $data, threads $thr, $*; disk $(free_gb) GB free)"
  run $dir/logs/$name.log $ts env $DIRS CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$W/src \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -u $GUARD $dir/logs/guard_$name.json 100 -- \
    $PY -u $X/gl_pipe_run.py --bundle $b --data-dir $data --out $out --threads $thr --mem-fraction 0.5 --alias $ALIAS "$@"
  rc=$?
  gpu_unlock
  [ $MODE = check ] && return 0
  say "$name: exit $rc ($(tail -1 $dir/logs/$name.log | cut -c1-200); guard $(cut -c1-200 $dir/logs/guard_$name.json 2> /dev/null | tr '\n' ' '))"
  drop_work $out $rc
  [ $rc = 0 ] && [ -f $out/submission_manifest.json ] && [ -f $dir/run_$name.json ]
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
variant() {   # variant <out> <variant_bundle_g5.py arguments ...>: hard links of the deployment bundle + its own casmi_bundle.json
  local out=$1; shift
  if [ $MODE = run ]; then
    [ -f $out/casmi_bundle.json ] && { say "variant $out: present"; return 0; }
    if [ -e $out ]; then
      rm -rf $out
      printf '%s\tDEPLOY5 s5_step3.sh: deleted %s (an incomplete variant: hard links of %s only; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$out" "$NEW" >> $R/deletions.log
    fi
    mkdir -p $(dirname $out)
  fi
  run $L/variant_$(basename $out).log env CUDA_VISIBLE_DEVICES= $PY -u $D/variant_bundle_g5.py --bundle $NEW --out $out "$@" \
    || fail "variant_bundle_g5.py $out ($L/variant_$(basename $out).log)"
  [ $MODE = run ] && say "variant $out: $(tail -1 $L/variant_$(basename $out).log | cut -c1-200)"
  return 0
}
ff_holder() {   # the live ff_final.sh (not a smoke) that has logged "GPU lock held" after its last start line: its PID (else nothing)
  local lg=$FFG/logs/driver.log p
  [ -f $lg ] || return 0
  p=$(grep -oE 'driver PID [0-9]+ start \(smoke 0\)' $lg | tail -1 | awk '{print $3}')
  [ -n "$p" ] && alive $p || return 0
  tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | grep -q 'ff_final\.sh' || return 0
  awk -v s="driver PID $p start" 'index($0, s) {on = 1; h = 0} on && /GPU lock held/ {h = 1} END {exit !h}' $lg && echo $p
}
g5_2() {   # g5_2 <ext_read_g5.json>: "OK ..." when the reading is real, by the registered reader, with the FF gate and the ffwdl pin
  $PY -I -c "import json, sys
r = json.load(open(sys.argv[1])); p = r.get('preconditions') or {}
ok = r.get('mode') == 'real' and r.get('reader_sha256') == sys.argv[2] and 'ff_final_check' in p and 'ffwdl_pin' in p
print('OK' if ok else 'BAD', r.get('mode'), str(r.get('reader_sha256'))[:16], sorted(p))" "$1" $READER_SHA 2>&1 | tail -1
}
ext_lines() {   # ext_lines <ext_read_g5.json> <world_g5.json>: "PASS" or "EXT_FAIL <the lines that do not pass>"
  $PY -I - "$1" "$2" << 'EOF' 2>&1 | tail -1
import json, sys
r, w = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
bad = []
for k, x in r["lines"].items():
    if isinstance(x, dict) and x.get("pass") is not True:
        bad.append(f"{k} (mean d {x['mean_d']:+.6f} < {x['line']:+.3f})" if "mean_d" in x else k)
for m in ("cv", "ext"):
    if w["lines"][m]["pass"] is not True:
        bad.append(f"world {m} (dE[max] {w['lines'][m]['d']:+.6f} < 0)")
print("PASS" if not bad and r["lines"].get("passes") is True and w["lines"].get("passes") is True else "EXT_FAIL " + "; ".join(bad or ["passes flag false"]))
EOF
}
tables_ok() { local k; for k in 0 1 2 3 4; do [ -f $INP/base_f$k/inputs.parquet ] && [ "$(sha $INP/base_f$k/inputs.parquet)" = "${TSHA[$k]}" ] || return 1; done; }
nets_done() { local t s; for t in M2 C; do for s in 0 1 2; do [ -f $FIN/nets/${t}_s$s/final.pt ] || return 1; done; done; }

# ---------------------------------------------------------------- pre-checks
prechecks() {
  local bad=0 p k t s h
  say "pre-checks"
  for f in $ME $D/finals5.sh $D/ff_final.sh $D/local_nb_smoke_g5.sh; do bash -n $f || { say "bash -n failed: $f"; bad=1; }; done
  for f in $D/nb_diff_g5.py $D/kaggle_plan_g5.py; do
    $PY -I -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" $f || { say "python syntax: $f"; bad=1; }
  done
  pins_ok && say "  pins: $(grep -c . <<< "$PINS") files ok; deploy5 src tree $SRC_TREE, no tracked change; deploy5 HEAD $(git -C $W rev-parse --short HEAD)" || bad=1
  h=$(git -C $R rev-parse HEAD); say "  main HEAD $h ($([ "$h" = $MAIN_HEAD ] && echo '= 5b45970' || echo 'NOT 5b45970'))"
  reg_ok && say "  registration $REG = its .sha256 first field; carries ext_read_g5 575d954d... and world_g5 07757899..." || bad=1
  [ -f $GO ] && say "  GO marker $GO present ($(head -c 60 $GO | tr '\n' ' '))" || { say "  GO marker $GO missing"; bad=1; }
  for p in $OLD/casmi_bundle.json $GLB/casmi_bundle.json $GNNLONG/config.json $GNNLONG/vocab.npz $L768/config.json $L768/vocab.npz $HOT \
           runs/probes/gnn768/5fold/registration.md runs/probes/gnnlong/registration_5fold.md data/raw/train.parquet data/raw/test.parquet \
           data/raw/sample_submission.csv $ALIAS/manifest.json runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv \
           outputs/kaggle_v54/submission.csv runs/probes/gnnlong/step2/ext/ext_rr_gl.parquet runs/probes/gnnlong/step2/ext/world_gl.json \
           runs/probes/final_pair/ext_rr.parquet runs/probes/ffadd/s2/read/read.json; do
    [ -e $p ] || { say "  missing: $p"; bad=1; }
  done
  for b in $BATCHES; do [ -d ${DATA[$b]} ] || { say "  missing data dir: ${DATA[$b]}"; bad=1; }; done
  for p in artifacts/pubchem_blocks/8b181373709bfcbe artifacts/pubchem_popularity/c1d1429c293bbf9a artifacts/pubchem_popularity_split/9e71507dfb34b1e4; do
    [ -d $p ] || { say "  missing: $p (local notebook smoke)"; bad=1; }
  done
  for k in 0 1 2 3 4; do
    [ "$(jget runs/probes/ffadd/s2/gates/inputs5_f$k.json table_sha256)" = "${TSHA[$k]}" ] || { say "  S_g5's record inputs5_f$k.json != the pinned table sha256"; bad=1; }
  done
  for t in base C; do for s in 0 1 2; do [ -f $FIN/trees/hot_${t}_s$s/final.txt ] || { say "  tree final missing: $FIN/trees/hot_${t}_s$s"; bad=1; }; done; done
  if nets_done; then say "  networks: six final.pt present"; else say "  networks: not trained yet (step 2)"; fi
  if tables_ok; then say "  input tables: five in $INP with S_g5's sha256"; else say "  input tables: not all in RAM with S_g5's sha256 (step 2 regenerates)"; fi
  [ -e $NEW ] && say "  $NEW exists ($( [ -f $NEW/casmi_bundle.json ] && echo "casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16)" || echo 'INCOMPLETE'))"
  [ -f $FFG/FINAL_END ] && say "  FINAL_END: $(cat $FFG/FINAL_END)" || say "  FINAL_END: not yet ($(tail -1 $FFG/logs/driver.log 2> /dev/null | cut -c1-120))"
  for f in $E/ext_read_g5.json $E/world_g5.json $E/world_g5.started $E/world_g5_stopped.json; do [ -e $f ] && say "  note: $f exists (one-shot reading already done or started)"; done
  say "  disk $(free_gb) GB free; total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB; GPU free $(gpu_free) MiB; priority file: $(head -c 100 $PRIO 2> /dev/null || echo none)"
  return $bad
}

# ---------------------------------------------------------------- steps
step1() {
  step_start "1 FF-L24 final"
  local n=0 fe holder rec
  if [ $MODE = check ]; then
    echo "    wait for $FFG/FINAL_END (until 12-08 02:00 AZ); claim the priority file once ff_final.sh (alive) logged 'GPU lock held'"
    [ -f $FFG/FINAL_END ] || return 0
  fi
  while [ ! -f $FFG/FINAL_END ]; do
    [ $(now) -ge $DEADLINE_FF ] && fail "FF-L24 final: no FINAL_END by 12-08 02:00 AZ"
    holder=$(ff_holder)
    if [ -n "$holder" ]; then
      if ! prio_mine; then
        if prio_claim "S_g5 chain next (the FF-L24 final, ff_final.sh PID $holder, holds the GPU lock)"; then
          say "priority file claimed: ff_final.sh PID $holder holds the GPU lock; the S_g5 chain is next"
        else take_stale_prio; fi
      fi
    elif prio_mine; then
      sleep 5
      if [ ! -f $FFG/FINAL_END ] && [ -z "$(ff_holder)" ]; then
        prio_drop; say "no live ff_final.sh holds the lock and no FINAL_END (restart?): priority file released so that it does not wait for us"
      fi
    fi
    if [ $((n % 30)) -eq 0 ]; then
      say "waiting for $FFG/FINAL_END ($(tail -1 $FFG/logs/driver.log 2> /dev/null | cut -c1-160))"; status "waiting for FINAL_END"
      grep -q 'STOP' $P/ops/after_folds.log 2> /dev/null && say "WARNING: the orchestrator logged a STOP: $(grep 'STOP' $P/ops/after_folds.log | tail -1 | cut -c1-200)"
    fi
    n=$((n + 1)); sleep 60
  done
  fe=$(head -1 $FFG/FINAL_END)
  say "FINAL_END: $fe"
  case "$fe" in FINAL_DONE\ *) ;; *) fail "FF-L24 final: $fe" ;; esac
  FFRUN=${fe#FINAL_DONE }
  [ "$(cat $FFG/final.rundir 2> /dev/null)" = "$FFRUN" ] || fail "final.rundir is not FINAL_END's run ($FFRUN)"
  rec=$($PY -I - $FFG/ff_final_check.json "$FFRUN" << 'EOF'
import hashlib, json, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))
run = Path(str(r.get("run", "")))
best = run / "best.pt"
sha = hashlib.sha256(best.read_bytes()).hexdigest() if best.is_file() else None
ok = (r.get("kind") == "ff_final_check" and r.get("pass") is True and r.get("stop") == [] and r.get("smoke") is False
      and bool(r.get("checks")) and all(v is True for v in r["checks"].values()) and run.resolve() == Path(sys.argv[2]).resolve()
      and sha == r.get("best_pt_sha256") and not (run / "last.pt").exists())
print(("OK" if ok else "BAD"), r.get("best_pt_sha256"), r.get("best_pt_epoch"), r.get("first_max_dev_epoch"))
EOF
)
  say "ff_final_check.json: $rec"
  [ "${rec%% *}" = OK ] || fail "ff_final_check.json does not pass for $FFRUN ($rec)"
  FFREL=$(realpath --relative-to=$R "$FFRUN")
  [ -f $FFREL/best.pt ] && [ -f $FFREL/config.json ] || fail "the FF-L24 final run $FFREL lacks best.pt / config.json"
  say "FF-L24 final: $FFREL (best.pt $(sha $FFREL/best.pt | cut -c1-16), epoch $(cut -d' ' -f3 <<< "$rec"))"
}

step2() {
  step_start "2 four groups' networks"
  local k rc
  if [ $MODE = run ] && nets_done; then say "networks: six final.pt present (done earlier)"; return 0; fi
  prio_acquire "S_g5 final networks (finals5.sh nets)"
  for k in 0 1 2 3 4; do
    if [ -f $INP/base_f$k/inputs.parquet ] && [ "$(sha $INP/base_f$k/inputs.parquet)" = "${TSHA[$k]}" ]; then
      [ $MODE = check ] && echo "    fold $k: $INP/base_f$k/inputs.parquet = S_g5's record ${TSHA[$k]:0:16}... (kept)"
      continue
    fi
    [ $MODE = check ] && echo "    fold $k: missing or not S_g5's record -> regenerated:"
    cutoff_check "input table fold $k"
    admit "input table fold $k" 14
    say "input table fold $k: not in RAM with S_g5's sha256: regen_inputs5.py"
    run $L/regen_inputs5_f$k.log env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -I -B $D/regen_inputs5.py --fold $k \
      --out-dir $INP --gates $FIN/gates || fail "regen_inputs5.py fold $k ($L/regen_inputs5_f$k.log)"
  done
  if [ $MODE = check ]; then
    echo "    (a missing table, fold k = 0..4:)"
    run $L/regen_inputs5_fK.log env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -I -B $D/regen_inputs5.py --fold K \
      --out-dir $INP --gates $FIN/gates
  fi
  if [ $MODE = run ]; then tables_ok || fail "the input tables are not S_g5's after regen_inputs5.py"; say "input tables: five = S_g5's records"; fi
  cutoff_check "finals5.sh nets"
  gpu_unlock                                   # finals5.sh takes the lock per table
  status "finals5.sh nets running"
  say "finals5.sh GL5_PARTS=nets: start (the priority file also carries its PID)"
  if [ $MODE = check ]; then
    echo "    [subshell: our priority file's text also carries the subshell's PID, which finals5.sh keeps after exec]"
    run $L/finals5_nets.out env GL5_PARTS=nets bash $D/finals5.sh
    return 0
  fi
  ( prio_claim "S_g5 final networks; finals5.sh PID $BASHPID (GL5_PARTS=nets)"
    exec env GL5_PARTS=nets bash $D/finals5.sh ) >> $L/finals5_nets.out 2>&1 < /dev/null
  rc=$?
  prio_claim "S_g5 chain (after the final networks)"
  say "finals5.sh nets: exit $rc ($(tail -1 $FIN/logs/finals.log | cut -c1-200))"
  [ $rc = 0 ] && [ ! -f $FIN/FINALS_FAILED ] && nets_done || fail "finals5.sh nets exit $rc ($FIN/logs/finals.log)"
}

step3() {
  step_start "3 finals_check"
  if [ $MODE = run ] && [ "$(jget $FIN/finals_check.json pass)" = True ]; then say "finals_check: passed earlier"; return 0; fi
  admit "finals_check_g5.py" 8
  run $L/finals_check.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -I -B $D/finals_check_g5.py --finals $FIN --t2-nets group-mean --out $FIN/finals_check.json || fail "finals_check_g5.py stopped ($FIN/finals_check.json)"
  [ $MODE = run ] && say "finals_check: pass ($(tail -1 $L/finals_check.log | cut -c1-300))"
  return 0
}

step4() {
  step_start "4 bundle"
  if [ $MODE = check ] || [ ! -f $NEW/casmi_bundle.json ]; then
    [ $MODE = run ] && [ -e $NEW ] && fail "$NEW exists without casmi_bundle.json (a partial derivation: inspect and remove it)"
    admit "derive_g5_bundle.py" 8
    run $L/derive.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -u $D/derive_g5_bundle.py --base $OLD --out $NEW --candidate S_g5 --finals $FIN \
      --slot gfwd:replace:forward2:$GNNLONG --slot gfwd768:add:forward2:$L768 --slot "ffwdl:add:forward3:$FFREL" --features-from $HOT \
      --registration runs/probes/ffadd/registration.md --registration runs/probes/gnn768/5fold/registration.md \
      --registration runs/probes/gnnlong/registration_5fold.md --note "$NOTE" || fail "derive_g5_bundle.py ($L/derive.log)"
    [ $MODE = run ] && say "bundle derived: $NEW ($(tail -1 $L/derive.log))"
  else say "bundle $NEW present (casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16))"; fi
  admit "bundle_check_g5.py" 10
  run $L/bundle_check.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -u $D/bundle_check_g5.py --base $OLD --new $NEW --finals $FIN --features-from $HOT --arch-differs gfwd768 \
    --expect-slot gfwd=$GNNLONG_SHA --expect-slot gfwd768=$L768_SHA --expect-slot ffwdl=@$FFG/ff_final_check.json \
    --out $P/bundle_check.json || fail "bundle_check_g5.py stopped ($P/bundle_check.json)"
  [ $MODE = run ] && say "bundle_check: pass (casmi_bundle.json $(jget $P/bundle_check.json casmi_bundle_json_sha256))"
  return 0
}

step5() {
  step_start "5 local gates"
  variant $DG/bundle_D1 --gate=-inf
  variant $DG/bundle_D2 --gate=inf
  variant $REF --ref-bundle $GLB
  pipe $DG/SK_g5 $NEW data/raw 4 20 100-107 --smoke 20 || fail "SK_g5 run"
  check $DG SK_g5 run $DG/SK_g5 --expect a_prime --threshold 0.8 || fail "check SK_g5"
  pipe $DG/SK_gl5 $GLB data/raw 4 20 100-107 --smoke 20 || fail "SK_gl5 run"
  check $DG SK_gl5 run $DG/SK_gl5 --expect a_prime --threshold 0.8 || fail "check SK_gl5"
  pipe $DG/D1 $DG/bundle_D1 data/raw 8 20 100-107 --smoke 40 --gl-arms --mask-structures || fail "D1 run"
  check $DG D1 run $DG/D1 --expect a_prime --threshold=-inf --dumps || fail "check D1"
  pipe $DG/D2 $DG/bundle_D2 data/raw 8 20 100-107 --smoke 40 --gl-arms --mask-structures || fail "D2 run"
  check $DG D2 run $DG/D2 --expect s --threshold inf --dumps || fail "check D2"
  pipe $DG/D3_g5ref $REF data/raw 8 20 100-107 --smoke 40 --gl-arms --mask-structures || fail "D3_g5ref run"
  check $DG D3_g5ref run $DG/D3_g5ref --expect rule --threshold 0.8 --dumps --min-each 5 || fail "check D3_g5ref"
  run $L/smoke_check.log env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 $PY -u $D/smoke_check_g5.py --g5 $DG/SK_g5 \
    --g5-bundle $NEW --gl $DG/SK_gl5 --d3 $DG/D3_g5ref --out $DG/smoke_check.json || fail "smoke_check_g5.py ($DG/smoke_check.json)"
  [ $MODE = run ] && say "smoke_check: pass (runtime a $(jget $DG/smoke_check.json runtime a_extrapolated_hours) h, b $(jget $DG/smoke_check.json runtime b_extrapolated_hours) h)"
  return 0
}

step6() {
  step_start "6 external set"
  local b rc v
  variant $REF --ref-bundle $GLB
  for b in $BATCHES; do pipe $E/G5_$b $REF ${DATA[$b]} 28 40 - --gl-arms || fail "external run G5_$b"; done
  check $E ext ext --runs $E --name G5 || fail "check_gate_gl.py ext ($E/check_ext.json)"
  check $E ext_myco run $E/G5_myco --expect rule --threshold 0.8 --dumps --min-each 0 || fail "check_gate_gl.py run G5_myco ($E/check_ext_myco.json)"
  # the S_g6 noise floor (TUNE appendix R8 supplement 1, R11): A' and S_g's archive only; before the reading; for the main session
  if [ $MODE = check ] || [ ! -f $NOISE/ext_read_g6_dry.json ]; then
    run $L/noise_floor.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D/ext_read_g6.py --dry --runs $E --name G5 --out $NOISE
    rc=$?
    [ $MODE = run ] && say "noise floor: ext_read_g6.py --dry --runs $E --name G5 --out $NOISE: exit $rc"
  fi
  if [ $MODE = run ]; then
    if [ -f $NOISE/ext_read_g6_dry.json ]; then
      say "NOISE_FLOOR record $R/$NOISE/ext_read_g6_dry.json sha256 $(sha $NOISE/ext_read_g6_dry.json): a_answer_rank_differ $(jget $NOISE/ext_read_g6_dry.json noise_floor a_answer_rank_differ), a_lists_differ $(jget $NOISE/ext_read_g6_dry.json noise_floor 'a_lists_differ (report)'), runs $(jget $NOISE/ext_read_g6_dry.json runs), name $(jget $NOISE/ext_read_g6_dry.json name), dry passes $(jget $NOISE/ext_read_g6_dry.json checks dry passes) (for the main session's registration; threshold max(25, 2n))"
      echo "$R/$NOISE/ext_read_g6_dry.json" > $S3/NOISE_FLOOR_RECORD
    else say "NOISE_FLOOR: no record written (see $L/noise_floor.log); the main session measures it again"; fi
  fi
  # the reading, once
  if [ $MODE = run ] && [ -f $E/ext_read_g5.json ]; then say "ext_read_g5: read earlier ($E/ext_read_g5.json)"
  else
    if [ $MODE = run ]; then
      [ -e $E/ext_rr_g5.parquet ] || [ -e $E/ext_rr_g5_myco.parquet ] && fail "reading outputs without ext_read_g5.json: the main session decides"
      reg_ok || fail "registration check before the reading"
      [ -f $GO ] || fail "$GO missing"
    fi
    cutoff_check "ext_read_g5.py"
    admit "ext_read_g5.py" 8
    status "ext_read_g5.py (once)"
    run $E/logs/read.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D/ext_read_g5.py --runs $E --name G5 --go $GO --gates $GATES
    rc=$?
    [ $MODE = run ] && { say "ext_read_g5.py (once): exit $rc"; [ $rc = 0 ] && [ -f $E/ext_read_g5.json ] || fail "ext_read_g5.py exit $rc ($E/logs/read.log)"; }
  fi
  # pre-check G5-2 (recheck_fix1.md): the reading was made by the registered reader and carries the FF gate and the ffwdl pin
  if [ $MODE = run ]; then
    v=$(g5_2 $E/ext_read_g5.json)
    say "pre-check G5-2: $v"
    [ "${v%% *}" = OK ] || fail "pre-check G5-2: $v"
  else echo "    [pre-check G5-2: $E/ext_read_g5.json mode real, reader_sha256 = ${READER_SHA:0:16}..., preconditions has ff_final_check and ffwdl_pin]"; fi
  # the world model, once
  if [ $MODE = run ] && [ -f $E/world_g5.json ]; then say "world_g5: read earlier ($E/world_g5.json)"
  else
    if [ $MODE = run ]; then
      for f in $E/world_g5_stopped.json $E/world_g5.started; do [ -e $f ] && fail "$f exists without world_g5.json: the main session decides"; done
    fi
    cutoff_check "world_g5.py"
    admit "world_g5.py" 8
    status "world_g5.py (once)"
    run $E/logs/world.log env CUDA_VISIBLE_DEVICES= $PY -I -B $D/world_g5.py
    rc=$?
    [ $MODE = run ] && { say "world_g5.py (once): exit $rc"; [ $rc = 0 ] && [ -f $E/world_g5.json ] || fail "world_g5.py exit $rc ($E/logs/world.log)"; }
  fi
  # the lines (registration section 2, step 3; appendix C)
  [ $MODE = check ] && { echo "    [lines: ext_read_g5.json X0 / X1 / X4 NP-like / X4 e180 / X6 / source identity; world_g5.json cv / ext >= 0]"; return 0; }
  v=$(ext_lines $E/ext_read_g5.json $E/world_g5.json)
  say "external-set lines: $v"
  case "$v" in
    PASS) ;;
    EXT_FAIL*) say "STEP3_END = $v"; echo "$v ($(date -u +%FT%TZ); $E/ext_read_g5.json, $E/world_g5.json)" > $END; status "$v"; exit 0 ;;
    *) fail "the lines could not be read: $v" ;;
  esac
}

step7() {
  step_start "7 notebook"
  local head nbsha rc
  head=$(git -C $W rev-parse HEAD)
  if [ $MODE = check ] || [ ! -f $BUILD/kaggle_submission.ipynb ]; then
    run $L/build.log $PY $W/scripts/build_submission.py --bundle $NEW --pubchem-dataset chronoscop/casmi-pubchem-index \
      --popularity-dataset chronoscop/casmi-pubchem-popularity --popularity-split-dataset chronoscop/casmi-pubchem-popularity-split \
      --popularity-alias-dataset chronoscop/casmi-popularity-alias --popularity-alias-dir $ALIAS --accelerator NvidiaTeslaT4 \
      --docker-image gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f \
      --out $BUILD/kaggle_submission.ipynb || fail "build_submission.py ($L/build.log)"
  fi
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
    prio_acquire "S_g5 local notebook smoke"
    cutoff_check "local notebook smoke"
    admit "local notebook smoke" 16 15
    gpu_lock "local notebook smoke" 10000
    status "local notebook smoke running"
    run $L/local_nb_smoke.out bash $D/local_nb_smoke_g5.sh $BUILD/kaggle_submission.ipynb $NEW $SLUG $KG/local_nb_smoke
    rc=$?
    gpu_unlock
    if [ $MODE = run ]; then
      say "local notebook smoke: exit $rc ($(tail -2 $KG/local_nb_smoke/smoke.log 2> /dev/null | tr '\n' ' ' | cut -c1-300))"
      [ $rc = 0 ] || fail "local_nb_smoke_g5.sh exit $rc ($KG/local_nb_smoke)"
      echo "$nbsha" > $KG/local_nb_smoke/notebook_sha256.txt
    fi
  fi
  prio_drop                                    # the S_g5 chain's GPU part ends here
  run $L/nb_smoke_compare.log env CUDA_VISIBLE_DEVICES= $PY $KAG/smoke_compare.py --run $KG/local_nb_smoke \
    --log $KG/local_nb_smoke/notebook.log --ref-gl $DG/SK_g5 --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime \
    --ref-kaggle outputs/kaggle_v54 --embedded-sha $KG/local_nb_smoke/embedded_pkg_sha256.txt --commit $head \
    --out $KG/local_nb_smoke_compare.json || fail "smoke_compare.py on the local notebook smoke ($KG/local_nb_smoke_compare.json)"
  check $KG local_nb_smoke run $KG/local_nb_smoke --expect a_prime --threshold 0.8 || fail "check_gate_gl.py on the local notebook smoke"
  run $L/bundle_upload_check.log $PY -I -B $D/bundle_upload_check_g5.py --bundle $NEW --dataset-id chronoscop/$SLUG \
    --json-sha "$( [ $MODE = run ] && jget $P/bundle_check.json casmi_bundle_json_sha256 || echo '<bundle_check.json casmi_bundle_json_sha256>')" \
    --out $KG/bundle_upload_check.json || fail "bundle_upload_check_g5.py ($KG/bundle_upload_check.json)"
  run $L/kaggle_plan.log $PY -I -B $D/kaggle_plan_g5.py --commit $head --out $P/kaggle_plan.md || fail "kaggle_plan_g5.py ($L/kaggle_plan.log)"
  [ $MODE = check ] && return 0
  say "STEP3_END = READY_FOR_KAGGLE (notebook $nbsha, bundle json $(jget $P/bundle_check.json casmi_bundle_json_sha256), deploy5 $head; plan $P/kaggle_plan.md)"
  echo "READY_FOR_KAGGLE $(date -u +%FT%TZ) notebook $nbsha bundle_json $(jget $P/bundle_check.json casmi_bundle_json_sha256) deploy5 $head plan $P/kaggle_plan.md" > $END
  status "READY_FOR_KAGGLE"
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
  [ "${1:-}" = --check ] && MODE=check
  mkdir -p $L
  if [ $MODE = check ]; then
    {
      echo "s5_step3.sh --check ($(date -u +%FT%TZ) | $(az) AZ; this file $(sha $ME))"
      prechecks; pre=$?
      step1; step2; step3; step4; step5; step6; step7
      echo; echo "pre-checks: $([ $pre = 0 ] && echo pass || echo FAIL); command checks: $([ $CHECK_BAD = 0 ] && echo pass || echo FAIL)"
      [ $pre = 0 ] && [ $CHECK_BAD = 0 ]
    } 2>&1 | tee $S3/check.txt
    exit ${PIPESTATUS[0]}
  fi
  exec 7> $S3/driver.lock
  flock -n 7 || { echo "$S3/driver.lock is held: another s5_step3.sh, or a child of an earlier one still running (fuser -v $S3/driver.lock)"; exit 3; }
  echo $$ > $S3/driver.pid
  trap on_exit EXIT
  trap 'say "signal: exiting"; SIG=1; exit 143' TERM INT HUP
  if [ -f $END ]; then
    say "previous STEP3_END: $(cat $END) (moved to $S3/STEP3_END.$(date -u +%Y%m%dT%H%M%SZ))"
    mv $END $S3/STEP3_END.$(date -u +%Y%m%dT%H%M%SZ)
  fi
  say "driver PID $$ start (PGID $(ps -o pgid= -p $$ | tr -d ' '), PPID $PPID); s5_step3.sh $(sha $ME); deploy5 $(git -C $W rev-parse --short HEAD); main $(git -C $R rev-parse --short HEAD)"
  status "pre-checks"
  prechecks || fail "pre-checks (see $LOG)"
  step1; step2; step3; step4; step5; step6; step7
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
