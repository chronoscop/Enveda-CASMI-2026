#!/bin/bash
# S_g6' deployment, step 3 driver. S_g6' = S_g5 with its fwd_* six columns from ML48 (MLP, 48 epochs) instead of the production MLP
# (TUNE-1206 registration runs/probes/tune1206/registration.md section 3, appendices R7, R8 + supplement 1, R9, R10, R11 + supplement;
# design runs/probes/deploy5/design.md section 8; handback_fix2.md section 4 (the S_g6 command list) and recheck_fix2.md (its operational
# rules); the S_g5 driver s5_step3.sh as the template (review_step3_driver.md, verify_t2_rule.md)). Unattended; it stops before Kaggle (no
# upload, no kernel push, no submission, no git push). Every step can be resumed (finished pieces are skipped). End marker
# runs/probes/deploy5/STEP6P_END: "NOT_SELECTED <why>" (step 0; nothing done), "FAIL <reason>", "EXT_FAIL <lines>" (nothing after the
# external reading), "READY_FOR_KAGGLE ...".
#   0  door: runs/probes/sg6/s2/read/read.json must be S_g6''s formal reading (read_s6.py 4cb8bd99..., complete, not dry, arms mlp ML48 /
#      gnn none, S_g5's source real) with its six section-3 lines passing and the only-one rule choosing S_g6 with appendix R7-1's three
#      point estimates >= 0 (s6p_checks.py door); otherwise STEP6P_END = NOT_SELECTED and exit. --wait-reading waits for the reading (until
#      12-08 18:30 AZ; a RANKS_FAIL of the pipeline -> NOT_SELECTED). Then the pre-checks and world_g6.py --dry on the real reading (~3 min,
#      the built-in line-6 check before anything external; handback_fix2.md risk 3).
#   1  ML48 final: a qualified final under runs/probes/tune1206/finals/ML48 (s6p_checks.py ml48: tune_final.sh's products and provenance,
#      the fresh-fold gate reading a pass of ML48) is reused; a live tune_final.sh is waited for (step 1b); else `tune_final.sh --mlp ML48`
#      is started in its own session (GPU ~1 h; its own priority file and lock; runs/probes/tune1206/finals/driver.log) and the driver goes on
#      with the CPU part of step 2 meanwhile.
#   2  the four groups' finals (finals5.sh, GL5_OUT runs/probes/deploy5/finals6p): (a) S_g6''s input tables in RAM /dev/shm/casmi_deploy5/inputs6
#      (a hard link of the S_g6 pipeline's /dev/shm/casmi_sg6/inputs table when it is there with the recorded SHA256, then regen_inputs6.py
#      --tag s2 --fold k, which keeps it or rebuilds it; SHA256 = runs/probes/sg6/s2/gates/inputs6_f<k>.json), trees (CPU, 27 threads, ~1.5 h:
#      GL5_PARTS=trees GL5_REGEN=0 GL5_INPUTS_DIR GL5_TABLE_SHA GL5_OUT); (1b) the ML48 final waited for and checked; (b) networks (GPU
#      ~0.5 h, GL5_PARTS=nets, the recipe of runs/probes/sg6/s2/nets_recipe.json: R0 = finals5.sh's own production command); (c)
#      finals_check_g6p.py = finals_check_g5.py 964df225... run unchanged with --t2-nets group-mean + the per-seed floor (every network
#      final's dev delta vs S_g's >= -.006; TUNE appendix R11 supplement; its SHA256 must be in the TUNE registration)
#   3  bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p by S_g5's derivation rule (derive_g5_bundle.py on the A' bundle) with the fwd replace
#      slot first: fwd:replace:forward:<ML48 final>, gfwd:replace:forward2:GNN-long final, gfwd768:add:forward2:L768 final,
#      ffwdl:add:forward3:FF-L24 final, and S_g6''s four groups; bundle_check_g5.py with --expect-slot fwd=<ML48 best.pt>, gfwd / gfwd768 =
#      their SHA256, ffwdl=@ff_final_check.json; s6p_checks.py bundle-vs-g5 against S_g5's bundle casmi-v3-s3t17c-nn-g5 when present (the
#      same A path and three shared slots, plus the fwd slot, its own groups)
#   4  local gates (runs/probes/deploy5/dgates6p): SK_g6p and SK_gl6p (S_g's bundle, the runtime reference; placeholder --smoke 20, 4
#      threads); D1 (gate -inf), D2 (gate +inf), D3_g6p (the deployment bundle, gate .8) on the masked placeholder (--smoke 40 --gl-arms
#      --mask-structures, 8 threads); check_gate_gl.py on each; smoke_check_g5.py (runtime rules <= 6.0 h)
#   5  external set (runs/probes/deploy5/ext6, name G6): the deployment bundle on the five batches (--gl-arms, 28 threads, GPU fraction .5;
#      no reference variant: appendix R8 compares with S_g's archived runs); check_gate_gl.py ext (+ the Myco batch's run check); the main
#      session's preconditions waited for (up to 4 h, the priority file released meanwhile): runs/probes/sg6/STEP3_GO, the TUNE registration
#      intact and carrying the SHA256 of ext_read_g6.py, world_g6.py, finals_check_g6p.py, read.json and the noise floor record (R8 supplement
#      2), the record runs/probes/deploy5/ext6_noise/ext_read_g6_dry.json a passing dry of runs/probes/deploy5/ext G5 by the registered
#      reader; ext_read_g6.py --dry with that record (exit 2 = the reading would stop -> FAIL, the main session rules); ext_read_g6.py ONCE
#      (exit 2 = stopped -> FAIL); pre-check G6-2; world_g6.py ONCE; the lines X0 / X1 / X4 NP-like / X4 e180 / X6 / source identity on d6
#      and world cv / ext -> EXT_FAIL <lines> (registration appendix R7-2: the main session falls back to S_g5) or on
#   6  notebook: build_submission.py with version 54's arguments, only --bundle changed (build_g6p/); nb_diff_g5.py against version 54;
#      local_nb_smoke_g5.sh (GPU) + smoke_compare.py + check_gate_gl.py; bundle_upload_check_g5.py; kaggle_plan_g6p.py ->
#      runs/probes/deploy5/kaggle_plan_g6p.md; STEP6P_END = READY_FOR_KAGGLE
# GPU: /tmp/casmi_gpu.lock per GPU run (finals5.sh takes it per table itself; tune_final.sh holds its own). The priority file
# /tmp/casmi_gpu_priority ("DEPLOY5 S_g6p step3 driver PID <this PID> ...") is claimed at step 2b (after the ML48 final, which needs the
# file free: never claimed while it waits) and held to the end of step 6's notebook smoke, except while step 5 waits for the main session;
# while finals5.sh runs its text also carries finals5.sh's PID (finals5.sh does not wait for it). A foreign priority file is waited for; a
# stale one (its first "PID <n>" not alive) is taken over and logged; the EXIT trap removes only ours.
# Memory: a process starts only when cgroup (total_rss + total_shmem) + its reserve <= 115 GB and total_rss < 80 GiB (reserves: external
# run 40, local run 20, notebook smoke 16, input table 14, world / readers / checks 8-10 GB; finals5.sh and tune_final.sh admit their own);
# >= 13 GB free disk (notebook smoke 15).
# vast.ai maintenance 12-08 11:15-13:15 AZ: no step starts between 12-08 10:00 and 13:30 AZ, nor before 10:00 when its expected duration
# would take it past 11:00 AZ; the driver then stops (FAIL maintenance ...) and is re-run after 13:30 AZ (it resumes; RAM tables are rebuilt).
#   check:  bash /root/wt-deploy5/scripts/probes/deploy5/s6p_step3.sh --check   (pre-checks, the door now, every command expanded; check.txt)
#   run:    cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy5/scripts/probes/deploy5/s6p_step3.sh [--wait-reading] \
#               >> runs/probes/deploy5/s6p/driver.out 2>&1 < /dev/null &
#   stop:   kill -TERM -- -<PGID>   (setsid: PGID = the driver's PID, runs/probes/deploy5/s6p/driver.pid). A tune_final.sh it started runs
#           in its own session (runs/probes/tune1206/finals/driver.pid; stop it separately, by its process group, if wanted).
# State: runs/probes/deploy5/s6p/{STATUS,driver.pid,DOOR,logs/s6p.log}; STEP6P_END at runs/probes/deploy5/STEP6P_END.
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-deploy5
D=$W/scripts/probes/deploy5
X=$W/scripts/probes/gnnlong_step2
ME=$D/s6p_step3.sh
CK=$D/s6p_checks.py
PY=$R/.venv/bin/python
GUARD=$R/scripts/probes/ext_v2/guard.py
KAG=$R/runs/probes/gnnlong/step2/kaggle
TF=/root/wt-tune3/scripts/probes/tune1206/tune_final.sh
TUNE=runs/probes/tune1206                   # relative to $R (the driver runs from $R)
TREG=$TUNE/registration.md
S6R=runs/probes/sg6/s2
READ6=$S6R/read/read.json
GO=runs/probes/sg6/STEP3_GO
MREC=$R/$S6R/model_records
NREC=$S6R/nets_recipe.json
P=runs/probes/deploy5
S6=$P/s6p
L=$S6/logs
LOG=$L/s6p.log
END=$P/STEP6P_END
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
FFG=$P/ff_final
FIN=$P/finals6p
OLD=outputs/bundles/casmi-v3-s3t17c-nn
GLB=outputs/bundles/casmi-v3-s3t17c-nn-gl
G5B=outputs/bundles/casmi-v3-s3t17c-nn-g5
NEW=outputs/bundles/casmi-v3-s3t17c-nn-g6p
SLUG=casmi-v3-s3t17c-nn-g6p
DG=$P/dgates6p
E=$P/ext6
NAME=G6
NOISE=$P/ext6_noise/ext_read_g6_dry.json
WDRY=$P/world6p_dry
KG=$P/kaggle6p
BUILD=build_g6p
V54=build_gnnlong_gl
INP6=/dev/shm/casmi_deploy5/inputs6
SG6INP=/dev/shm/casmi_sg6/inputs
ML48W=$TUNE/finals/ML48/w/final
ALIAS=outputs/datasets/casmi-popularity-alias
HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json
GNNLONG=runs/fwd_20261203T182200Z
GNNLONG_SHA=787589762785d1a9640ee8d839e307cff2c352abe7d3764b48466690d60bdccf
L768=runs/fwd_20261206T005228Z
L768_SHA=2ebe3d6c4daac0fd0104ad02f02d702fff369a4066162ead710fb600168dfa7b
GL_ARM_SHA=a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d   # src/casmi/submission/gl_arm.py (FFADD appendix C)
V3_SHA=16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f       # src/casmi/submission/v3.py (idem)
SRC_TREE=df4a72357b565d8f6b8ad6ba49aa066f4c8cec79   # git tree of deploy5's src (= S_g5's, 066e29e .. f6b2d2d); every step requires it
MAIN_HEAD=5b4597055dfe31773ea4cfddfdc993d6347b980d
CK_SHA=33074bfa74b4ef31c35d669a5a1388f989e5f91e751b480ee351d5e036f1d287           # s6p_checks.py (this commit)
FLOOR_SHA=d0e709c9f0cf4c0f9e5368a2fa3ff26697e468f96188025890b653c799df8c0f     # finals_check_g6p.py (this commit; the main session registers it: TUNE appendix R11 supplement)
PLAN_SHA=d8f6a77ef99a07e6134d64910fc4a572125ee162d227eb7c9442b49321402f5e       # kaggle_plan_g6p.py (this commit)
# TUNE appendix R13 item 7: the old host's maintenance window (12-08 10:00-13:30 AZ) does not apply on the new host (vast C.64705724,
# moved 12-07 22:4x AZ) -> empty window (MAINT_FROM = MAINT_TO = 0: cutoff_check never refuses a step)
MAINT_FROM=0
MAINT_TO=0
MAINT_EDGE=$(date -u -d 2026-12-08T18:00:00Z +%s)    # 12-08 11:00 AZ: a step started before 10:00 must be expected to end by then
WAIT_READ_UNTIL=$(date -u -d 2026-12-09T01:30:00Z +%s)   # 12-08 18:30 AZ (R9: the S_g6 reading starts by 18:00 AZ)
MAINPRE_WAIT=$((4*3600))                             # step 5: how long the main session's preconditions are waited for
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp
                 [r2]=runs/probes/casmi22_exam/data/all [myco]=runs/probes/myco_exam/data)
declare -A EXT_MIN=([e180]=65 [otherlight]=40 [othernp]=75 [r2]=65 [myco]=35)   # expected minutes (S_g 50 / 29 / 61 / 53 / 24, S_g5 56 / 32 / 66)
BATCHES="e180 otherlight othernp r2 myco"
GATES6=$FIN/finals_check.json,$P/bundle_check6p.json,$DG/smoke_check.json,$E/check_ext.json,$FFG/ff_final_check.json
DIRS="CASMI_ARTIFACTS_DIR=$R/artifacts CASMI_DATA_DIR=$R/data/raw CASMI_RUNS_DIR=$R/runs"
NOTE="S_g6' deployment step 3 (TUNE-1206 registration section 3, appendices R7-R11): fwd = the ML48 final (tune_final.sh), the four groups' finals (finals6p, s6p_step3.sh), S_g5's three other slots (GNN-long, L768, FF-L24 finals)"
GIB=$((1024*1024*1024))
# pinned files (sha256sum -c format): the registered / reviewed scripts (TUNE appendices C supplement 1, D supplement 2, R6, R11 + its
# supplement; FFADD appendix C), this commit's three helpers, the deploy5 src files, the S_g chain scripts this driver calls, the bundles,
# the forward finals of the three shared slots and version 54's build
PINS="af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa  $D/ext_read_g6.py
4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c  $D/world_g6.py
964df225e8d73a027d2cba386a7f89d32bbb1bc36d5f278cd8f43bf670539a42  $D/finals_check_g5.py
$FLOOR_SHA  $D/finals_check_g6p.py
$CK_SHA  $D/s6p_checks.py
$PLAN_SHA  $D/kaggle_plan_g6p.py
730a72dbf11ca769f0207e704c3bc3dd629b3601d2bc2d0f9818cb526c18fbcd  $D/finals5.sh
f12615fd03614e9ccb49427f020955cec14b3133756ab8edfe08f4e6b4479c1e  $D/regen_inputs6.py
f99e312ad32ca7d0178bef84b8ee3be4aab7a075ddccd164e7b68fad2f7b0cfd  $D/derive_g5_bundle.py
afe4af4410aeffdf896c1da7fc8ada96e426dfebebbcd882683ae853ed85f34b  $D/bundle_check_g5.py
0fc3b14f4e48f6cccc0d2c8c9f09713454a0011ede6d6e166d19289aab9e8942  $D/variant_bundle_g5.py
761ae8c38db32a927895238738c73586eabe797b8b28e1c4c9a09a2894779f7a  $D/smoke_check_g5.py
9686835834bcabea2bf0200a7fd56e961fd3f25563f959b614500b41544de773  $D/bundle_upload_check_g5.py
13ebd5e4fa03ad49e135c501f891687dbe65ecf9470ccdb5423cfca4cd89f26f  $D/local_nb_smoke_g5.sh
4c93172d8a7e3c4100c9f88441bdcbd30b987430e379d47d7f371f7e2cb0902a  $D/nb_diff_g5.py
02398a28326b2c3f574c02ab7ecf22e04182eaeca452b691cdaf11d1b1b0ced6  $TF
07c1aa246b403651c8785d86e267d8d083a03ac034f96a3b3588782080ecc90c  /root/wt-tune3/scripts/probes/tune1206/t3lib.sh
10b53898803b305ec25332a7138aacd1426564cffef1d3defad3305200f748bc  /root/wt-tune3/scripts/probes/tune1206/t3_check.py
305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f  /root/wt-tune3/scripts/probes/tune1206/stoploss_tune.py
afc320210cd7eb7aecc1594f057be7fd18f330fb23f9b79be33d7e8804579c9c  /root/wt-tune3/scripts/probes/tune1206/tune_ckpt.py
4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310  /root/wt-sg6/scripts/probes/sg6/read_s6.py
920742294f5c15b45d820b8966e3c0bb53bc0f045c9e062a6c3ff0790be95176  /root/wt-sg6/scripts/probes/sg6/s6_inputs.py
26e76f5f1ec4b01a2c590009b4439b9dba51063fafbd1026228d7f6bf887dcba  /root/wt-sg6/scripts/probes/sg6/g6c.py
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
WAITREAD=0
CUR=start
HELD=0
SIG=0
CHECK_BAD=0
FFREL="<the FF-L24 final run: ff_final/FINAL_END>"
ML48_SHA="<the ML48 final's best.pt SHA256>"
T6="<the five S_g6' table SHA256>"
T6A=()

# ---------------------------------------------------------------- helpers
now() { date +%s; }
az() { TZ=America/Phoenix date '+%m-%d %H:%M:%S'; }
say() { if [ $MODE = check ]; then echo "$*"; else echo "[$(date -u +%FT%TZ) | $(az) AZ] $*" >> $LOG; fi; }
status() { [ $MODE = check ] || echo "$(date -u +%FT%TZ) | $(az) AZ | step $CUR | $*" > $S6/STATUS; }
fail() {
  if [ $MODE = check ]; then echo "  !! FAIL (check mode, not written): $*"; CHECK_BAD=1; return 0; fi
  say "STEP6P_END = FAIL $* (step $CUR)"; echo "FAIL $* (step $CUR; $(date -u +%FT%TZ))" > $END; status "FAIL: $*"; exit 1
}
not_selected() {   # step 0: the door stays shut -> NOT_SELECTED, nothing done
  say "STEP6P_END = NOT_SELECTED $*"; echo "NOT_SELECTED $* ($(date -u +%FT%TZ))" > $END; status "NOT_SELECTED"; exit 0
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
ck() { $PY -I -B $CK "$@" 2>&1 | tail -1; }   # s6p_checks.py <subcommand ...>: its one verdict line
cutoff_check() {   # cutoff_check <what> [<expected minutes, default 10>]: the maintenance rule (see the header)
  [ $MODE = check ] && return 0
  local t m=${2:-10}; t=$(now)
  [ $t -lt $MAINT_FROM ] || [ $t -ge $MAINT_TO ] || fail "maintenance window 12-08 10:00-13:30 AZ: $1 not started (re-run the driver after 13:30 AZ)"
  [ $t -ge $MAINT_FROM ] || [ $((t + m * 60)) -le $MAINT_EDGE ] || \
    fail "maintenance 12-08 11:15 AZ: $1 (~$m min) would run past 11:00 AZ; not started (re-run the driver after 13:30 AZ)"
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
prio_mine() { [ -f $PRIO ] && grep -q "^DEPLOY5 S_g6p step3 driver PID $$ " $PRIO 2> /dev/null; }
prio_line() { echo "DEPLOY5 S_g6p step3 driver PID $$ ($(date -u +%FT%TZ)): $1"; }
prio_claim() {   # $1 what: ours -> its text rewritten (atomic rename); free -> created (noclobber); another job's -> 1
  if prio_mine; then prio_line "$1" > $PRIO.s6p.$$ && mv -f $PRIO.s6p.$$ $PRIO; return 0; fi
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
  [ $MODE = check ] && { echo "    [priority file /tmp/casmi_gpu_priority: \"DEPLOY5 S_g6p step3 driver PID <driver> ...: $1\"]"; return 0; }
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
  [ "$h" = $MAIN_HEAD ] || say "note: main HEAD is $h (not 5b45970)"
  status "started"
  say "---- step $1"
}
drop_work() {   # drop_work <run folder> <exit code>: the run's work folder (regenerable), logged
  if [ -d ${1}_work ]; then
    local sz; sz=$(du -sh ${1}_work 2> /dev/null | cut -f1)
    rm -rf ${1}_work
    printf '%s\tDEPLOY5 s6p_step3.sh: deleted %s_work (%s; the work folder of run %s, exit %s; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$1" "$sz" "$(basename $1)" "$2" >> $R/deletions.log
  fi
}
pipe() {   # pipe <out> <bundle> <data dir> <threads> <reserve GB> <taskset cores | -> <minutes> <gl_pipe_run.py arguments ...>: one GPU run
  local out=$1 b=$2 data=$3 thr=$4 res=$5 cores=$6 mins=$7; shift 7
  local name dir rc ts="" v
  name=$(basename $out); dir=$(dirname $out)
  [ "$cores" != - ] && ts="taskset -c $cores"
  if [ $MODE = run ]; then
    mkdir -p $dir/logs
    if [ -f $out/submission_manifest.json ] && [ -f $dir/run_$name.json ]; then
      v=$(ck stale --run $out --bundle $b)
      [ "${v%% *}" = OK ] || fail "$name: done earlier with another bundle ($v): remove the stale runs and re-run"
      say "$name: done earlier, skipped (its bundle = $b)"; return 0
    fi
    if [ -e $out ]; then
      mv $out $out.incomplete.$(date -u +%Y%m%dT%H%M%SZ) && say "$name: an incomplete earlier output moved aside ($out.incomplete.*)"
    fi
    drop_work $out "earlier"
    cutoff_check "$name" $mins
  fi
  admit "$name" $res
  prio_acquire "S_g6' chain: $name"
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
    if [ -f $out/casmi_bundle.json ]; then
      [ "$(jget $out/casmi_bundle.json variant_of casmi_bundle_json_sha256)" = "$(sha $NEW/casmi_bundle.json)" ] || \
        fail "variant $out was made from another $NEW (remove it and its runs, then re-run)"
      say "variant $out: present"; return 0
    fi
    if [ -e $out ]; then
      rm -rf $out
      printf '%s\tDEPLOY5 s6p_step3.sh: deleted %s (an incomplete variant: hard links of %s only; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$out" "$NEW" >> $R/deletions.log
    fi
    mkdir -p $(dirname $out)
  fi
  run $L/variant_$(basename $out).log env CUDA_VISIBLE_DEVICES= $PY -u $D/variant_bundle_g5.py --bundle $NEW --out $out "$@" \
    || fail "variant_bundle_g5.py $out ($L/variant_$(basename $out).log)"
  [ $MODE = run ] && say "variant $out: $(tail -1 $L/variant_$(basename $out).log | cut -c1-200)"
  return 0
}
ff_ok() {   # the FF-L24 final (S_g5's, ff_final.sh): FINAL_DONE, final.rundir = its run, ff_final_check.json passing for it -> FFREL
  local fe run rec
  fe=$(head -1 $FFG/FINAL_END 2> /dev/null)
  case "$fe" in FINAL_DONE\ *) ;; *) say "  FF-L24 final: FINAL_END is '$fe'"; return 1 ;; esac
  run=${fe#FINAL_DONE }
  [ "$(cat $FFG/final.rundir 2> /dev/null)" = "$run" ] || { say "  FF-L24 final: final.rundir is not FINAL_END's run"; return 1; }
  rec=$($PY -I - $FFG/ff_final_check.json "$run" << 'EOF'
import hashlib, json, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))
run = Path(str(r.get("run", "")))
best = run / "best.pt"
sha = hashlib.sha256(best.read_bytes()).hexdigest() if best.is_file() else None
ok = (r.get("kind") == "ff_final_check" and r.get("pass") is True and r.get("stop") == [] and r.get("smoke") is False
      and bool(r.get("checks")) and all(v is True for v in r["checks"].values()) and run.resolve() == Path(sys.argv[2]).resolve()
      and sha == r.get("best_pt_sha256") and not (run / "last.pt").exists())
print(("OK" if ok else "BAD"), r.get("best_pt_sha256"), r.get("best_pt_epoch"))
EOF
)
  [ "${rec%% *}" = OK ] || { say "  FF-L24 final: ff_final_check.json does not pass for $run ($rec)"; return 1; }
  FFREL=$(realpath --relative-to=$R "$run")
  [ -f $FFREL/best.pt ] && [ -f $FFREL/config.json ] || { say "  FF-L24 final: $FFREL lacks best.pt / config.json"; return 1; }
  say "  FF-L24 final: $FFREL (best.pt $(cut -d' ' -f2 <<< "$rec" | cut -c1-16), epoch $(cut -d' ' -f3 <<< "$rec"))"
}
table_shas() {   # the five S_g6 record SHA256 (regen_inputs6.py --print-sha) -> T6, T6A
  local s
  s=$($PY -I -B $D/regen_inputs6.py --tag s2 --print-sha 2> /dev/null | tail -1)
  IFS=, read -ra T6A <<< "$s"
  [ ${#T6A[@]} = 5 ] && [[ "$s" =~ ^([0-9a-f]{64},){4}[0-9a-f]{64}$ ]] || return 1
  T6=$s
}
tables_ok() { local k; for k in 0 1 2 3 4; do [ -f $INP6/base_f$k/inputs.parquet ] && [ "$(sha $INP6/base_f$k/inputs.parquet)" = "${T6A[$k]}" ] || return 1; done; }
ensure_tables() {   # the five S_g6' input tables in $INP6 with the S_g6 records' SHA256
  local k t
  for k in 0 1 2 3 4; do
    t=$INP6/base_f$k/inputs.parquet
    if [ $MODE = run ] && [ -f $t ] && [ "$(sha $t)" = "${T6A[$k]}" ] && [ "$(jget $FIN/gates/regen6_s2_f$k.json pass)" = True ]; then continue; fi
    if [ $MODE = run ] && [ ! -f $t ] && [ -f $SG6INP/base_f$k/inputs.parquet ] && [ "$(sha $SG6INP/base_f$k/inputs.parquet)" = "${T6A[$k]}" ]; then
      mkdir -p $INP6/base_f$k && ln $SG6INP/base_f$k/inputs.parquet $t && say "input table fold $k: a hard link of the S_g6 pipeline's RAM table (SHA256 = its record)"
    fi
    if [ $MODE = check ] || [ ! -f $t ] || [ "$(sha $t)" != "${T6A[$k]}" ]; then
      cutoff_check "input table fold $k" 8
      admit "input table fold $k" 14
    fi
    [ $MODE = run ] && say "input table fold $k: regen_inputs6.py (keeps a table equal to the record, else rebuilds it)"
    run $L/regen6_f$k.log env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -I -B $D/regen_inputs6.py --tag s2 --fold $k \
      --gates $FIN/gates || fail "regen_inputs6.py fold $k ($L/regen6_f$k.log)"
    [ $MODE = run ] && say "  $(tail -1 $L/regen6_f$k.log | cut -c1-220)"
  done
  if [ $MODE = run ]; then tables_ok || fail "the input tables are not S_g6''s records after regen_inputs6.py"; fi
  return 0
}
trees_done() { local a s; for a in base C; do for s in 0 1 2; do [ -f $FIN/trees/hot_${a}_s$s/final.txt ] || return 1; done; done; }
nets_done() { local t s; for t in M2 C; do for s in 0 1 2; do [ -f $FIN/nets/${t}_s$s/final.pt ] || return 1; done; done; }

# ---------------------------------------------------------------- pre-checks
prechecks() {   # static: pins, inputs that exist before the reading
  local bad=0 p k f v
  say "pre-checks"
  for f in $ME $D/finals5.sh $D/local_nb_smoke_g5.sh $TF; do bash -n $f || { say "bash -n failed: $f"; bad=1; }; done
  for f in $CK $D/finals_check_g6p.py $D/kaggle_plan_g6p.py; do
    $PY -I -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" $f || { say "python syntax: $f"; bad=1; }
  done
  pins_ok && say "  pins: $(grep -c . <<< "$PINS") files ok; deploy5 src tree $SRC_TREE, no tracked change; deploy5 HEAD $(git -C $W rev-parse --short HEAD)" || bad=1
  p=$(git -C $R rev-parse HEAD); say "  main HEAD $p ($([ "$p" = $MAIN_HEAD ] && echo '= 5b45970' || echo 'NOT 5b45970'))"
  for p in $OLD/casmi_bundle.json $GLB/casmi_bundle.json $GNNLONG/config.json $GNNLONG/vocab.npz $L768/config.json $L768/vocab.npz $HOT \
           $TREG runs/probes/ffadd/registration.md runs/probes/gnn768/5fold/registration.md runs/probes/gnnlong/registration_5fold.md \
           data/raw/train.parquet data/raw/test.parquet data/raw/sample_submission.csv $ALIAS/manifest.json \
           runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv outputs/kaggle_v54/submission.csv \
           runs/probes/gnnlong/step2/ext/ext_rr_gl.parquet runs/probes/gnnlong/step2/ext/world_gl.json runs/probes/final_pair/ext_rr.parquet \
           $S6R/arms.json $NREC $TUNE/stoploss_mlp.json; do
    [ -e $p ] || { say "  missing: $p"; bad=1; }
  done
  for k in $BATCHES; do [ -d ${DATA[$k]} ] || { say "  missing data dir: ${DATA[$k]}"; bad=1; }; done
  for p in artifacts/pubchem_blocks/8b181373709bfcbe artifacts/pubchem_popularity/c1d1429c293bbf9a artifacts/pubchem_popularity_split/9e71507dfb34b1e4; do
    [ -d $p ] || { say "  missing: $p (local notebook smoke)"; bad=1; }
  done
  [ "$($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1])) == {"mlp": "ML48", "gnn": None})' $S6R/arms.json 2> /dev/null)" = True ] \
    && say "  S_g6 run: arms.json = mlp ML48, gnn none" || { say "  $S6R/arms.json is not mlp ML48 / gnn none"; bad=1; }
  v=$(jget $NREC recipe); say "  network recipe: $v ($(cat $NREC 2> /dev/null))"
  [ "$v" = R0 ] || say "  NOTE: a ride-along recipe ($v): finals5.sh gets its trainer / arguments; finals_check_g5.py checks its keys"
  if table_shas; then say "  S_g6 input records: five passed records, SHA256 ${T6:0:16}..."
  else say "  regen_inputs6.py --print-sha: no five S_g6 record SHA256"; bad=1; fi
  ff_ok || bad=1
  v=$($PY -I -B -c '
import json, sys
sys.path.insert(0, sys.argv[2])
import s6p_checks as C
print(" ".join(C.gate_problems(sys.argv[1])) or "ok")' $TUNE/stoploss_mlp.json $D 2>&1 | tail -1)
  [ "$v" = ok ] && say "  fresh-fold gate reading stoploss_mlp.json: a pass of ML48 by stoploss_tune.py 30580250" || { say "  fresh-fold gate: $v"; bad=1; }
  v=$(ck ml48 --tune $TUNE); say "  ML48 final now: ${v:0:200}"
  case "${v%% *}" in OK|RUNNING|ABSENT) ;; *) [ $MODE = check ] && say "  NOTE: step 1 would stop on this ML48 final state" ;; esac
  if [ "${v%% *}" = ABSENT ]; then
    if (cd $R && bash $TF --mlp ML48 --check > $L/tune_final_check.txt 2>&1); then say "  tune_final.sh --mlp ML48 --check: pass (gate reading pass, pins all ok)"
    else say "  tune_final.sh --mlp ML48 --check failed: $(tail -3 $L/tune_final_check.txt | tr '\n' ' ' | cut -c1-300)"; bad=1; fi
  fi
  v=$(ck registered --registration $TREG --floor-script $D/finals_check_g6p.py --reading $READ6)
  say "  per-seed floor check in the TUNE registration (needed at step 2c): ${v:0:200}"
  v=$(ck noise --record $NOISE); say "  noise floor record (needed at step 5): ${v:0:200}"
  [ -f $GO ] && say "  $GO present" || say "  $GO not yet (needed at step 5; the main session writes it)"
  for f in $E/ext_read_g6.json $E/ext_read_g6_stopped.json $E/world_g6.json $E/world_g6.started $E/world_g6_stopped.json; do
    [ -e $f ] && say "  note: $f exists (one-shot reading already done or started)"
  done
  [ -e $NEW ] && say "  $NEW exists ($( [ -f $NEW/casmi_bundle.json ] && echo "casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16)" || echo 'INCOMPLETE'))"
  say "  disk $(free_gb) GB free; total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB; GPU free $(gpu_free) MiB; priority file: $(head -c 100 $PRIO 2> /dev/null || echo none)"
  return $bad
}
postdoor() {   # after the door: what the S_g6 pipeline leaves only at RANKS_DONE
  local m s bad=0
  for m in rankers/hot_base_s0 rankers/hot_base_s1 rankers/hot_base_s2 rankers/hot_C_s0 rankers/hot_C_s1 rankers/hot_C_s2 \
           nets/M2_s0 nets/M2_s1 nets/M2_s2 nets/C_s0 nets/C_s1 nets/C_s2; do
    [ -f $MREC/$m/config.json ] || { say "  missing: $MREC/$m/config.json"; bad=1; }
  done
  [ -f $S6R/RANKS_DONE ] || { say "  missing: $S6R/RANKS_DONE"; bad=1; }
  [ $bad = 0 ] && say "  S_g6 model records: 12 present; RANKS_DONE $(cut -c1-40 $S6R/RANKS_DONE)"
  return $bad
}

# ---------------------------------------------------------------- steps
step0() {   # the door
  CUR="0 door"
  local v n=0
  if [ $MODE = check ]; then
    echo; echo "== step 0 door"
    v=$(ck door --reading $READ6 --run-dir $R/$S6R)
    echo "    door now: ${v:0:300}"
    echo "    (OPEN -> on; ABSENT -> NOT_SELECTED, or waited for with --wait-reading until 12-08 18:30 AZ; WAIT -> waited for; NOT_SELECTED -> STEP6P_END)"
    return 0
  fi
  status "door"
  while true; do
    v=$(ck door --reading $READ6 --run-dir $R/$S6R)
    case "${v%% *}" in
      OPEN) break ;;
      WAIT|ABSENT)
        [ "${v%% *}" = ABSENT ] && [ $WAITREAD = 0 ] && not_selected "${v#* } (started without --wait-reading)"
        [ $(now) -lt $WAIT_READ_UNTIL ] || not_selected "no complete S_g6' reading by 12-08 18:30 AZ (${v#* })"
        cutoff_check "waiting for the S_g6' reading"
        [ $((n % 30)) -eq 0 ] && { say "door: waiting for the S_g6' reading (${v:0:200})"; status "waiting for the S_g6' reading"; }
        n=$((n + 1)); sleep 60 ;;
      NOT_SELECTED) not_selected "${v#NOT_SELECTED }" ;;
      *) fail "the door check gave no verdict (an error, not a decision): ${v:0:300}" ;;
    esac
  done
  say "door: $v"
  echo "$v" > $S6/DOOR
}

step0b() {   # world_g6.py --dry on the real reading
  step_start "0b world_g6 dry"
  if [ $MODE = run ] && [ "$(jget $WDRY/world_g6_dry.json pass)" = True ]; then say "world_g6.py --dry on the real reading: passed earlier"; return 0; fi
  cutoff_check "world_g6.py --dry" 10
  admit "world_g6.py --dry" 8
  run $L/world6_dry.log env CUDA_VISIBLE_DEVICES= $PY -I -B $D/world_g6.py --dry --out $WDRY \
    || fail "world_g6.py --dry on the real S_g6' reading ($L/world6_dry.log): the main session rules"
  [ $MODE = run ] && say "world_g6.py --dry: pass ($(tail -1 $L/world6_dry.log | cut -c1-300))"
  return 0
}

step1() {   # the ML48 final: reuse / wait / start
  step_start "1 ML48 final"
  local v p
  v=$(ck ml48 --tune $TUNE)
  if [ $MODE = check ]; then
    echo "    ML48 final now: ${v:0:300}"
    echo "    (OK -> reused; RUNNING -> waited for at step 1b; ABSENT -> started:)"
    run $TUNE/finals/driver.out setsid nohup bash $TF --mlp ML48
    return 0
  fi
  case "${v%% *}" in
    OK) say "ML48 final present and qualified: ${v:0:300}" ;;
    RUNNING) say "ML48 final: tune_final.sh PID ${v#RUNNING } is running (started earlier); waited for at step 1b" ;;
    ABSENT)
      cutoff_check "the ML48 final (tune_final.sh, ~1 h)" 75
      (cd $R && bash $TF --mlp ML48 --check > $L/tune_final_check.txt 2>&1) || fail "tune_final.sh --mlp ML48 --check ($L/tune_final_check.txt)"
      mkdir -p $TUNE/finals
      setsid nohup bash $TF --mlp ML48 >> $TUNE/finals/driver.out 2>&1 < /dev/null 7>&- 9>&- &   # not our driver.lock / GPU lock
      sleep 15
      p=$(cat $TUNE/finals/driver.pid 2> /dev/null)
      alive "$p" && grep -q tune_final.sh /proc/$p/cmdline 2> /dev/null || fail "tune_final.sh --mlp ML48 did not start ($TUNE/finals/driver.out)"
      echo "$p" > $S6/ml48_driver.pid
      say "ML48 final: tune_final.sh --mlp ML48 started (PID $p, its own session; $TUNE/finals/driver.log); the networks wait for it (step 1b)" ;;
    FAILED) fail "ML48 final: ${v:0:300} (the main session rules; move FINAL_END / finals/ML48/END aside to train again)" ;;
    *) fail "ML48 final present but not qualified: ${v:0:400}" ;;
  esac
}

step2a() {   # the four groups: input tables and trees (CPU)
  step_start "2a four groups: input tables + trees"
  local rc
  if [ $MODE = run ] && trees_done; then say "trees: six final.txt present (done earlier)"; return 0; fi
  ensure_tables
  cutoff_check "finals5.sh trees (~1.5 h)" 100
  status "finals5.sh trees running"
  [ $MODE = run ] && say "finals5.sh GL5_PARTS=trees: start (27 threads; the ML48 final may train on the GPU meanwhile)"
  run $L/finals6p_trees.out env GL5_PARTS=trees GL5_REGEN=0 GL5_INPUTS_DIR=$INP6 GL5_TABLE_SHA=$T6 GL5_OUT=$FIN bash $D/finals5.sh
  rc=$?
  [ $MODE = check ] && return 0
  say "finals5.sh trees: exit $rc ($(tail -1 $FIN/logs/finals.log | cut -c1-200))"
  [ $rc = 0 ] && [ ! -f $FIN/FINALS_FAILED ] && trees_done || fail "finals5.sh trees exit $rc ($FIN/logs/finals.log)"
}

step1b() {   # the ML48 final: wait and check
  step_start "1b ML48 final: wait and check"
  local v n=0
  if [ $MODE = check ]; then echo "    [wait while tune_final.sh runs; then s6p_checks.py ml48 must say OK (else stop)]"; return 0; fi
  while true; do
    v=$(ck ml48 --tune $TUNE)
    case "${v%% *}" in
      OK) break ;;
      RUNNING)
        cutoff_check "waiting for the ML48 final (it goes on in its own session)"
        [ $((n % 15)) -eq 0 ] && { say "waiting for the ML48 final (tune_final.sh PID ${v#RUNNING }: $(tail -1 $TUNE/finals/driver.log 2> /dev/null | cut -c1-160))"; status "waiting for the ML48 final"; }
        n=$((n + 1)); sleep 60 ;;
      ABSENT) fail "ML48 final: no live tune_final.sh and no final ($(tail -1 $TUNE/finals/driver.log 2> /dev/null | cut -c1-200))" ;;
      FAILED) fail "ML48 final: ${v:0:300}" ;;
      *) fail "ML48 final not qualified: ${v:0:400}" ;;
    esac
  done
  ML48_SHA=$(cut -d' ' -f2 <<< "$v")
  say "ML48 final: ${v:0:300}"
}

step2b() {   # the four groups: networks (GPU)
  step_start "2b four groups: networks"
  local rc nr nns nna
  if [ $MODE = run ] && nets_done; then say "networks: six final.pt present (done earlier)"; return 0; fi
  nr=$(jget $NREC recipe); nns=""; nna=""
  if [ "$nr" != R0 ]; then nns=$(jget $NREC trainer); nna=$(jget $NREC args); fi   # R0 = finals5.sh's own production command
  prio_acquire "S_g6' final networks (finals5.sh nets)"
  ensure_tables
  cutoff_check "finals5.sh nets (~0.5 h)" 40
  gpu_unlock                                   # finals5.sh takes the lock per table
  status "finals5.sh nets running"
  [ $MODE = run ] && say "finals5.sh GL5_PARTS=nets: start (recipe $nr; the priority file also carries its PID)"
  if [ $MODE = check ]; then
    echo "    [subshell: our priority file's text also carries the subshell's PID, which finals5.sh keeps after exec; recipe $nr]"
    run $L/finals6p_nets.out env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP6 GL5_TABLE_SHA=$T6 GL5_OUT=$FIN ${nns:+GL5_NN_SCRIPT=$nns} \
      ${nna:+GL5_NN_ARGS="$nna"} bash $D/finals5.sh
    return 0
  fi
  if [ -n "$nns" ]; then
    ( prio_claim "S_g6' final networks; finals5.sh PID $BASHPID (GL5_PARTS=nets, recipe $nr)"
      exec env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP6 GL5_TABLE_SHA=$T6 GL5_OUT=$FIN GL5_NN_SCRIPT=$nns GL5_NN_ARGS="$nna" bash $D/finals5.sh
    ) >> $L/finals6p_nets.out 2>&1 < /dev/null
  else
    ( prio_claim "S_g6' final networks; finals5.sh PID $BASHPID (GL5_PARTS=nets, recipe R0)"
      exec env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP6 GL5_TABLE_SHA=$T6 GL5_OUT=$FIN bash $D/finals5.sh
    ) >> $L/finals6p_nets.out 2>&1 < /dev/null
  fi
  rc=$?
  prio_claim "S_g6' chain (after the final networks)"
  say "finals5.sh nets: exit $rc ($(tail -1 $FIN/logs/finals.log | cut -c1-200))"
  [ $rc = 0 ] && [ ! -f $FIN/FINALS_FAILED ] && nets_done || fail "finals5.sh nets exit $rc ($FIN/logs/finals.log)"
}

step2c() {   # finals check: group-mean + the per-seed floor
  step_start "2c finals check (group-mean + per-seed floor)"
  local v ts
  if [ $MODE = run ] && [ "$(jget $FIN/finals_check.json pass)" = True ] && [ "$(jget $FIN/finals_check.json layer sha256)" = $FLOOR_SHA ]; then
    say "finals check: passed earlier ($(jget $FIN/finals_check.json T2_nets_seed_floor deltas))"; return 0
  fi
  v=$(ck registered --registration $TREG --floor-script $D/finals_check_g6p.py --reading $READ6)
  if [ $MODE = check ]; then echo "    [TUNE registration carries finals_check_g6p.py's SHA256 (appendix R11 supplement); now: ${v:0:200}]"
  else
    for ts in 1 2; do   # an append in progress (the .sha256 file not yet rewritten) is looked at again, 60 s apart (as g6c's retry)
      [ "${v%% *}" = OK ] && break
      say "per-seed floor registration: ${v:0:200}; looking again in 60 s"; sleep 60
      v=$(ck registered --registration $TREG --floor-script $D/finals_check_g6p.py --reading $READ6)
    done
    say "per-seed floor registration: $v"
    [ "${v%% *}" = OK ] || fail "the per-seed floor check is not registered (TUNE appendix R11 supplement: the main session registers finals_check_g6p.py's SHA256): $v"
  fi
  ensure_tables                                # finals_check reads the tables (the configs name them; SHA256 by content)
  if [ $MODE = run ] && [ -f $FIN/finals_check.json ]; then   # an earlier failing record is kept (verify_t2_rule.md item 1)
    ts=$(date -u +%Y%m%dT%H%M%SZ)
    mv $FIN/finals_check.json $FIN/finals_check.json.FAIL.$ts; [ -f $FIN/finals_check_g5.json ] && mv $FIN/finals_check_g5.json $FIN/finals_check_g5.json.FAIL.$ts
    say "an earlier finals_check record (not passed or another layer) kept as $FIN/finals_check.json.FAIL.$ts"
  fi
  admit "finals_check_g6p.py" 8
  run $L/finals_check.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -I -B $D/finals_check_g6p.py --finals $FIN --fold-records $MREC --table-sha $T6 --out $FIN/finals_check.json \
    || fail "finals_check_g6p.py stopped ($FIN/finals_check.json)"
  [ $MODE = run ] && say "finals check: pass ($(tail -2 $L/finals_check.log | head -1 | cut -c1-300))"
  return 0
}

step3() {   # bundle
  step_start "3 bundle"
  local v
  if [ $MODE = check ] || [ ! -f $NEW/casmi_bundle.json ]; then
    [ $MODE = run ] && [ -e $NEW ] && fail "$NEW exists without casmi_bundle.json (a partial derivation: inspect and remove it)"
    admit "derive_g5_bundle.py" 8
    run $L/derive.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -u $D/derive_g5_bundle.py --base $OLD --out $NEW --candidate S_g6-mlp --finals $FIN --slot "fwd:replace:forward:$ML48W" \
      --slot gfwd:replace:forward2:$GNNLONG --slot gfwd768:add:forward2:$L768 --slot "ffwdl:add:forward3:$FFREL" --features-from $HOT \
      --registration $TREG --registration runs/probes/ffadd/registration.md --registration runs/probes/gnn768/5fold/registration.md \
      --registration runs/probes/gnnlong/registration_5fold.md --note "$NOTE" || fail "derive_g5_bundle.py ($L/derive.log)"
    [ $MODE = run ] && say "bundle derived: $NEW ($(tail -1 $L/derive.log))"
  else say "bundle $NEW present (casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16))"; fi
  admit "bundle_check_g5.py" 10
  run $L/bundle_check.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -u $D/bundle_check_g5.py --base $OLD --new $NEW --finals $FIN --features-from $HOT --arch-differs gfwd768 \
    --expect-slot fwd=$ML48_SHA --expect-slot gfwd=$GNNLONG_SHA --expect-slot gfwd768=$L768_SHA --expect-slot ffwdl=@$FFG/ff_final_check.json \
    --out $P/bundle_check6p.json || fail "bundle_check_g5.py stopped ($P/bundle_check6p.json)"
  if [ $MODE = check ]; then echo "    [s6p_checks.py bundle-vs-g5 --new $NEW --g5 $G5B --ml48-sha <ML48>: OK or ABSENT, else stop]"; return 0; fi
  say "bundle_check: pass (casmi_bundle.json $(jget $P/bundle_check6p.json casmi_bundle_json_sha256))"
  v=$(ck bundle-vs-g5 --new $NEW --g5 $G5B --ml48-sha $ML48_SHA)
  say "against S_g5's bundle: $v"
  case "${v%% *}" in OK|ABSENT) ;; *) fail "the S_g6' bundle is not S_g5's + the fwd slot: ${v:0:300}" ;; esac
}

step4() {   # local gates
  step_start "4 local gates"
  variant $DG/bundle_D1 --gate=-inf
  variant $DG/bundle_D2 --gate=inf
  pipe $DG/SK_g6p $NEW data/raw 4 20 100-107 12 --smoke 20 || fail "SK_g6p run"
  check $DG SK_g6p run $DG/SK_g6p --expect a_prime --threshold 0.8 || fail "check SK_g6p"
  pipe $DG/SK_gl6p $GLB data/raw 4 20 100-107 12 --smoke 20 || fail "SK_gl6p run"
  check $DG SK_gl6p run $DG/SK_gl6p --expect a_prime --threshold 0.8 || fail "check SK_gl6p"
  pipe $DG/D1 $DG/bundle_D1 data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D1 run"
  check $DG D1 run $DG/D1 --expect a_prime --threshold=-inf --dumps || fail "check D1"
  pipe $DG/D2 $DG/bundle_D2 data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D2 run"
  check $DG D2 run $DG/D2 --expect s --threshold inf --dumps || fail "check D2"
  pipe $DG/D3_g6p $NEW data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D3_g6p run"
  check $DG D3_g6p run $DG/D3_g6p --expect rule --threshold 0.8 --dumps --min-each 5 || fail "check D3_g6p"
  run $L/smoke_check.log env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 $PY -u $D/smoke_check_g5.py --g5 $DG/SK_g6p \
    --g5-bundle $NEW --gl $DG/SK_gl6p --d3 $DG/D3_g6p --out $DG/smoke_check.json || fail "smoke_check_g5.py ($DG/smoke_check.json)"
  [ $MODE = run ] && say "smoke_check: pass (runtime a $(jget $DG/smoke_check.json runtime a_extrapolated_hours) h, b $(jget $DG/smoke_check.json runtime b_extrapolated_hours) h)"
  return 0
}

mainpre_wait() {   # the main session's preconditions of the external reading (STEP3_GO, registrations, the noise floor record)
  local v t0 n=0
  if [ $MODE = check ]; then
    v=$(ck mainpre --go $GO --registration $TREG --noise-record $NOISE --reading $READ6 --floor-script $D/finals_check_g6p.py)
    echo "    [main session's preconditions (waited for up to 4 h): now ${v:0:400}]"; return 0
  fi
  t0=$(now)
  while true; do
    v=$(ck mainpre --go $GO --registration $TREG --noise-record $NOISE --reading $READ6 --floor-script $D/finals_check_g6p.py)
    [ "${v%% *}" = OK ] && break
    [ $n = 0 ] && prio_drop                    # nothing on the GPU while we wait for the main session
    [ $(( $(now) - t0 )) -lt $MAINPRE_WAIT ] || fail "the main session's preconditions of the external reading are missing after 4 h: ${v#* }"
    cutoff_check "the external reading (waiting for the main session)"
    [ $((n % 10)) -eq 0 ] && { say "waiting for the main session: ${v:0:600}"; status "waiting for the main session (STEP3_GO / registration / noise floor)"; }
    n=$((n + 1)); sleep 60
  done
  say "main session's preconditions: $v"
}

step5() {   # external set
  step_start "5 external set"
  local b rc v
  for b in $BATCHES; do pipe $E/${NAME}_$b $NEW ${DATA[$b]} 28 40 - ${EXT_MIN[$b]} --gl-arms || fail "external run ${NAME}_$b"; done
  check $E ext ext --runs $E --name $NAME || fail "check_gate_gl.py ext ($E/check_ext.json)"
  check $E ext_myco run $E/${NAME}_myco --expect rule --threshold 0.8 --dumps --min-each 0 || fail "check_gate_gl.py run ${NAME}_myco ($E/check_ext_myco.json)"
  mainpre_wait
  # the dry with the registered noise floor (handback_fix2.md step 8; recheck_fix2.md operational rule 2: relative paths, the record route)
  if [ $MODE = check ] || [ "$(jget $E/dry/ext_read_g6_dry.json checks dry passes)" != True ]; then
    cutoff_check "ext_read_g6.py --dry" 10
    admit "ext_read_g6.py --dry" 8
    run $L/ext6_dry.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D/ext_read_g6.py --dry --runs $E --name $NAME --noise-floor-record $NOISE --out $E/dry
    rc=$?
    if [ $MODE = run ]; then
      say "ext_read_g6.py --dry with the registered noise floor: exit $rc ($(grep -m1 '^stop rule' $L/ext6_dry.log | cut -c1-300))"
      [ $rc = 2 ] && fail "the A' stop rule would stop the reading (ext_read_g6.py --dry exit 2; $E/dry/ext_read_g6_stopped_dry.json): the main session rules"
      [ $rc = 0 ] || fail "ext_read_g6.py --dry exit $rc ($L/ext6_dry.log)"
      [ "$(jget $E/dry/ext_read_g6_dry.json runs)" = $E ] && [ "$(jget $E/dry/ext_read_g6_dry.json name)" = $NAME ] \
        || fail "the dry did not read $E / $NAME (recheck_fix2.md item 3)"
    fi
  fi
  # the reading, once
  if [ $MODE = run ] && [ -f $E/ext_read_g6.json ]; then say "ext_read_g6: read earlier ($E/ext_read_g6.json)"
  else
    if [ $MODE = run ]; then
      for f in $E/ext_rr_g6.parquet $E/ext_rr_g6_myco.parquet $E/ext_read_g6_stopped.json; do
        [ -e $f ] && fail "$f exists without ext_read_g6.json: the main session decides"
      done
    fi
    cutoff_check "ext_read_g6.py (once)" 10
    admit "ext_read_g6.py" 8
    status "ext_read_g6.py (once)"
    run $E/logs/read.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D/ext_read_g6.py --runs $E --name $NAME --go $GO --noise-floor-record $NOISE --gates $GATES6
    rc=$?
    if [ $MODE = run ]; then
      say "ext_read_g6.py (once): exit $rc"
      [ $rc = 2 ] && fail "ext_read_g6.py stopped on the A' stop rule (exit 2; $E/ext_read_g6_stopped.json): the main session rules"
      [ $rc = 0 ] && [ -f $E/ext_read_g6.json ] || fail "ext_read_g6.py exit $rc ($E/logs/read.log)"
    fi
  fi
  # pre-check G6-2 (as S_g5's G5-2): the reading was made by the registered reader, with the FF gate, the ffwdl pin and the noise record
  if [ $MODE = run ]; then
    v=$(ck g62 --reading $E/ext_read_g6.json --noise-record $NOISE --runs $E --name $NAME)
    say "pre-check G6-2: $v"
    [ "${v%% *}" = OK ] || fail "pre-check G6-2: $v"
  else echo "    [pre-check G6-2: s6p_checks.py g62 --reading $E/ext_read_g6.json --noise-record $NOISE --runs $E --name $NAME = OK]"; fi
  # the world model, once
  if [ $MODE = run ] && [ -f $E/world_g6.json ]; then say "world_g6: read earlier ($E/world_g6.json)"
  else
    if [ $MODE = run ]; then
      for f in $E/world_g6_stopped.json $E/world_g6.started; do [ -e $f ] && fail "$f exists without world_g6.json: the main session decides"; done
    fi
    cutoff_check "world_g6.py (once)" 10
    admit "world_g6.py" 8
    status "world_g6.py (once)"
    run $E/logs/world.log env CUDA_VISIBLE_DEVICES= $PY -I -B $D/world_g6.py --runs $E
    rc=$?
    [ $MODE = run ] && { say "world_g6.py (once): exit $rc"; [ $rc = 0 ] && [ -f $E/world_g6.json ] || fail "world_g6.py exit $rc ($E/logs/world.log)"; }
  fi
  # the lines (registration section 3 = S_g5's step 3, on d6; appendix R8)
  [ $MODE = check ] && { echo "    [lines: ext_read_g6.json X0 / X1 / X4 NP-like / X4 e180 / X6 / source identity; world_g6.json cv / ext >= 0]"; return 0; }
  v=$(ck lines --reading $E/ext_read_g6.json --world $E/world_g6.json)
  say "external-set lines: $v"
  case "$v" in
    PASS*) ;;
    EXT_FAIL*) say "STEP6P_END = $v"; echo "$v ($(date -u +%FT%TZ); $E/ext_read_g6.json, $E/world_g6.json; appendix R7-2: the main session falls back to S_g5)" > $END
               status "${v:0:200}"; exit 0 ;;
    *) fail "the lines could not be read: $v" ;;
  esac
}

step6() {   # notebook
  step_start "6 notebook"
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
    prio_acquire "S_g6' local notebook smoke"
    cutoff_check "local notebook smoke" 20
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
  prio_drop                                    # the S_g6' chain's GPU part ends here
  run $L/nb_smoke_compare.log env CUDA_VISIBLE_DEVICES= $PY $KAG/smoke_compare.py --run $KG/local_nb_smoke \
    --log $KG/local_nb_smoke/notebook.log --ref-gl $DG/SK_g6p --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime \
    --ref-kaggle outputs/kaggle_v54 --embedded-sha $KG/local_nb_smoke/embedded_pkg_sha256.txt --commit $head \
    --out $KG/local_nb_smoke_compare.json || fail "smoke_compare.py on the local notebook smoke ($KG/local_nb_smoke_compare.json)"
  check $KG local_nb_smoke run $KG/local_nb_smoke --expect a_prime --threshold 0.8 || fail "check_gate_gl.py on the local notebook smoke"
  run $L/bundle_upload_check.log $PY -I -B $D/bundle_upload_check_g5.py --bundle $NEW --dataset-id chronoscop/$SLUG \
    --json-sha "$( [ $MODE = run ] && jget $P/bundle_check6p.json casmi_bundle_json_sha256 || echo '<bundle_check6p.json casmi_bundle_json_sha256>')" \
    --out $KG/bundle_upload_check.json || fail "bundle_upload_check_g5.py ($KG/bundle_upload_check.json)"
  run $L/kaggle_plan.log $PY -I -B $D/kaggle_plan_g6p.py --commit $head --out $P/kaggle_plan_g6p.md || fail "kaggle_plan_g6p.py ($L/kaggle_plan.log)"
  [ $MODE = check ] && return 0
  say "STEP6P_END = READY_FOR_KAGGLE (notebook $nbsha, bundle json $(jget $P/bundle_check6p.json casmi_bundle_json_sha256), deploy5 $head; plan $P/kaggle_plan_g6p.md)"
  echo "READY_FOR_KAGGLE $(date -u +%FT%TZ) notebook $nbsha bundle_json $(jget $P/bundle_check6p.json casmi_bundle_json_sha256) deploy5 $head plan $P/kaggle_plan_g6p.md" > $END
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
steps() {
  step1; step2a; step1b; step2b; step2c; step3; step4; step5; step6
}
main() {
  cd $R || exit 1
  local a pre
  for a in "$@"; do
    case "$a" in
      --check) MODE=check ;;
      --wait-reading) WAITREAD=1 ;;
      *) echo "usage: s6p_step3.sh [--check | --wait-reading]" >&2; exit 2 ;;
    esac
  done
  mkdir -p $L
  if [ $MODE = check ]; then
    {
      echo "s6p_step3.sh --check ($(date -u +%FT%TZ) | $(az) AZ; this file $(sha $ME))"
      prechecks; pre=$?
      step0; echo; echo "== after the door (S_g6 RANKS_DONE): model records"; postdoor > /dev/null 2>&1 && echo "    model records: present" \
        || echo "    model records: not yet (written by the S_g6 pipeline at RANKS_DONE; required after the door)"
      step0b; steps
      echo; echo "pre-checks: $([ $pre = 0 ] && echo pass || echo FAIL); command checks: $([ $CHECK_BAD = 0 ] && echo pass || echo FAIL)"
      [ $pre = 0 ] && [ $CHECK_BAD = 0 ]
    } 2>&1 | tee $S6/check.txt
    exit ${PIPESTATUS[0]}
  fi
  exec 7> $S6/driver.lock
  flock -n 7 || { echo "$S6/driver.lock is held: another s6p_step3.sh, or a child of an earlier one still running (fuser -v $S6/driver.lock)"; exit 3; }
  echo $$ > $S6/driver.pid
  trap on_exit EXIT
  trap 'say "signal: exiting"; SIG=1; exit 143' TERM INT HUP
  if [ -f $END ]; then
    say "previous STEP6P_END: $(cat $END) (moved to $S6/STEP6P_END.$(date -u +%Y%m%dT%H%M%SZ))"
    mv $END $S6/STEP6P_END.$(date -u +%Y%m%dT%H%M%SZ)
  fi
  say "driver PID $$ start (PGID $(ps -o pgid= -p $$ | tr -d ' '), PPID $PPID; wait-reading $WAITREAD); s6p_step3.sh $(sha $ME); deploy5 $(git -C $W rev-parse --short HEAD); main $(git -C $R rev-parse --short HEAD)"
  if [ $WAITREAD = 1 ]; then status "pre-checks (before waiting for the reading)"; prechecks || fail "pre-checks (see $LOG)"; fi
  step0
  status "pre-checks"
  prechecks || fail "pre-checks (see $LOG)"
  postdoor || fail "the S_g6 pipeline's model records / RANKS_DONE (see $LOG)"
  step0b
  steps
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
