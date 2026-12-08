#!/bin/bash
# S_g7 deployment, step 3 driver. S_g7 = S_g5's inputs + six fwd48_* columns from ML48 (MLP, 48 epochs) ADDED (fwd_* stays the production
# MLP), 91 features, the four groups H, HC, NM, NC retrained (TUNE-1206 registration runs/probes/tune1206/registration.md appendix R14 and
# its supplements 1-2). s6p_step3.sh (deploy5 482ea03 / 69ebab6, the S_g6' driver) is the template: same steps, same commands, same GPU and
# memory conventions; the differences are listed here. Unattended; it stops before Kaggle (no upload, no kernel push, no submission, no git
# push) and it does NOT compute the combined estimator (TUNE R14 supplement 1: the main session runs combined_g7.py once). End marker
# runs/probes/deploy7/STEP7_END: "NOT_SELECTED <why>", "FAIL <reason>", "EXT_FAIL <lines>", "READY_FOR_KAGGLE ... COMBINED_PENDING".
#   0  door: runs/probes/sg7/STEP3_DOOR.json, the main session's decision after the S_g7 CV reading (s7_checks.py door: GO, candidate
#      S_g7, section3_pass, the reading = its SHA256, not dry, pass_all, read.started, its SHA256 in the TUNE registration). NO_GO -> STEP7_END
#      NOT_SELECTED. Absent: NOT_SELECTED, or waited for with --wait-door until 12-11 12:00 AZ (R14: the S_g7 reading starts by then).
#   1  ML48 final: reused only (runs/probes/tune1206/finals/ML48/w/final, s6p_checks.ml48 = OK; never trained here)
#   2  the four groups' finals (finals5.sh unchanged, GL5_OUT runs/probes/deploy7/finals7, GL5_HOT = the S_g7 hot views (91 features)):
#      (a) the five S_g7 input tables in RAM /dev/shm/casmi_deploy7/inputs (a hard link of the S_g7 pipeline's RAM table when its SHA256 =
#      the S_g7 record; s7_train.sh deletes those tables after RANKS_DONE (sg7 s7_train.sh:373-380), so a missing one is first rebuilt by
#      the pinned S_g7 builder /root/wt-sg7/scripts/probes/sg7/s7_inputs.py --tag s2 --fold k (idempotent, must reproduce the record's
#      table_sha256; ~2 min and ~11 GB per fold from S_g5's disk copies, admitted at 14 GB, one fold at a time); any SHA256 mismatch
#      stops the driver), trees (CPU 27 threads, ~1.9 h; admitted at 52 GB as the S_g7 CV driver); (b) networks (GPU ~0.5 h,
#      the S_g7 recipe record when present, else R0); (c) finals_check_g6p.py (= finals_check_g5.py 964df225 with --t2-nets group-mean +
#      the per-seed floor -.006; registered in TUNE R8 supplement 2) with --hot the S_g7 view
#   3  bundle outputs/bundles/casmi-v3-s3t17c-nn-g7 by derive_g7_bundle.py (S_g5's derivation, derive_g5_bundle.py f99e312a imported
#      unchanged: S_g5's base and three slots + fwd48:add:forward:<ML48 final>); bundle_check_g5.py with --expect-slot fwd48 = ML48's best.pt,
#      gfwd / gfwd768 SHA256, ffwdl=@ff_final_check.json, --features-from the S_g7 view; s7_checks.py bundle-vs-g5 = OK
#   4  local gates (runs/probes/deploy7/dgates7): SK_g7, SK_gl7 (S_g's bundle), SK_g5_7 (S_g5's bundle through this code: the A' identity),
#      D1 (gate -inf), D2 (+inf), D3_g7 (masked, --gl-arms); check_gate_gl.py on each; smoke_check_g5.py; the A' arm of SK_g7 against
#      SK_g5_7's (gl_gate_arm_a_prime.csv, submission.csv): every first place equal (s7_checks.py a-identity; the A path itself is not
#      bit-deterministic run to run: 1-4 of 20 lists differ deep in the list between two runs of the same code and bundle)
#   5  external set (runs/probes/deploy7/ext7, name G7; five batches, the same commands as S_g5 / S_g6' / G5x); check_gate_gl.py ext + Myco;
#      the main session's preconditions (s7_checks.py mainpre: runs/probes/sg7/STEP3_GO; the TUNE registration intact with the SHA256 of
#      ext_read_g6.py, finals_check_g6p.py, r12_g7.py, combined_g7.py, the S_g7 read.json, g5x_noise.json); n' from g5x_noise.json (30 ->
#      the A' stop threshold max(25, 2 n') = max(36, 2 n') = 60, TUNE R13 supplement 4); ext_read_g6.py --dry --noise-floor n' (exit 2 ->
#      FAIL); ext_read_g6.py ONCE (reused unchanged: it reads the S_g7 run's dumps, gates, A' lists and the ffwdl pin); g72; r12_g7.py ONCE
#      (A' consistency with G5x, d12 + its bootstrap SE for the combined estimator, the worlds (S_g7, B') vs (S_g5, B') and vs (S_g, B'));
#      lines (X0 / X4 e180 / X4 NP-like / X6 / source identity of ext_read_g6.json, every r12_g7 line; X1 and d12 >= +.001 report only)
#      -> EXT_FAIL <lines>, else combined-input OK and combined_g7.py --check-inputs (no T computed)
#   6  notebook (build_g7/, version 54's arguments with --bundle changed), nb_diff_g5.py, local_nb_smoke_g5.sh (GPU), smoke_compare.py,
#      check_gate_gl.py, bundle_upload_check_g5.py, kaggle_plan_g7.py -> runs/probes/deploy7/kaggle_plan_g7.md; STEP7_END =
#      READY_FOR_KAGGLE ... COMBINED_PENDING (the main session: combined_g7.py once, then the public-LB veto .418 after the submission)
# Inputs of the S_g7 training pipeline (defaults = its real layout, sg7 g7c.py: P7 = runs/probes/sg7/cv, Ctx("s2").root = P7 / "s2"; each
# can be set by the environment variable in brackets; the resolved values are logged and written to runs/probes/deploy7/s7/config.txt):
#   S7_RUN [runs/probes/sg7/cv/s2]: read/read.json (the CV reading), build/ (rank tables), gates/build_gates.json, model_records/
#   (rankers/hot_{base,C}_s<k>, nets/{M2,C}_s<k>: config.json), nets_recipe.json (optional), RANKS_DONE
#   S7_INPUT_RECORD [<S7_RUN>/gates/inputs7_f%d.json]: each fold's record with "table_sha256"
#   S7_RAM_INPUTS [/dev/shm/casmi_sg7/inputs]: base_f<k>/inputs.parquet;  S7_HOT [<S7_RUN>/hot91/m3_20261025T063530Z,...T092355Z,...T130019Z]
#   S7_READER [/root/wt-sg7/scripts/probes/sg7/read_s7.py], S7_READER_SHA [e56d91ce..., read_s7.py as registered in TUNE R14 (sg7 ffd01bb);
#   r12_g7.py checks it against the file and the registration at step 5], S7_READER_CLASS [Reader7], S7_ARM [S_g7],
#   S7_LINE6 ["(S_g7, B') vs (S_g, B')"]
# GPU: /tmp/casmi_gpu.lock per GPU run (finals5.sh takes it per table itself). The priority file /tmp/casmi_gpu_priority ("DEPLOY7 S_g7
# step3 driver PID <this PID> ...") is claimed at step 2b and held to the end of step 6's notebook smoke, except while step 5 waits for the
# main session; a foreign one is waited for, a stale one (its first "PID <n>" not alive) taken over and logged; the EXIT trap removes ours.
# Memory (the 5090: 96 GB guaranteed): a process starts only when cgroup (total_rss + total_shmem) + its reserve <= 90 GB and total_rss
# < 80 GiB (reserves: external run 40, local run 20, notebook smoke 16, world / readers / checks 8-16 GB); finals5.sh admits its own (its
# pinned 115 GB rule: the main session keeps one big job at a time). >= 13 GB free disk (notebook smoke 15). No maintenance window.
#   check:  bash /root/wt-deploy7/scripts/probes/deploy7/s7_step3.sh --check   (pre-checks, the door now, every command expanded; check.txt)
#   run:    cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy7/scripts/probes/deploy7/s7_step3.sh [--wait-door] \
#               >> runs/probes/deploy7/s7/driver.out 2>&1 < /dev/null &
#   stop:   kill -TERM -- -<PGID>   (setsid: PGID = the driver's PID, runs/probes/deploy7/s7/driver.pid)
set -u
R=/root/Enveda-CASMI-2026
W=/root/wt-deploy7
D5=$W/scripts/probes/deploy5
D=$W/scripts/probes/deploy7
X=$W/scripts/probes/gnnlong_step2
ME=$D/s7_step3.sh
CK=$D/s7_checks.py
PY=$R/.venv/bin/python
GUARD=$R/scripts/probes/ext_v2/guard.py
KAG=$R/runs/probes/gnnlong/step2/kaggle
TUNE=runs/probes/tune1206                   # relative to $R (the driver runs from $R)
TREG=$TUNE/registration.md
S7R=${S7_RUN:-runs/probes/sg7/cv/s2}
READ7=$S7R/read/read.json
DOORF=runs/probes/sg7/STEP3_DOOR.json
GO=runs/probes/sg7/STEP3_GO
MREC=$R/$S7R/model_records
NREC=$S7R/nets_recipe.json
INREC=${S7_INPUT_RECORD:-$S7R/gates/inputs7_f%d.json}
S7INP=${S7_RAM_INPUTS:-/dev/shm/casmi_sg7/inputs}
HOT7=${S7_HOT:-$S7R/hot91/m3_20261025T063530Z,$S7R/hot91/m3_20261025T092355Z,$S7R/hot91/m3_20261025T130019Z}
HOT7A=${HOT7%%,*}
HOT7CFG=$HOT7A/config.json
READER=${S7_READER:-/root/wt-sg7/scripts/probes/sg7/read_s7.py}
READER_SHA=${S7_READER_SHA:-e56d91ce1f091636a024c98412ef14cd22979eb89aff17af089217bb050b9b25}
READER_CLASS=${S7_READER_CLASS:-Reader7}
ARM=${S7_ARM:-S_g7}
LINE6=${S7_LINE6:-"($ARM, B') vs (S_g, B')"}
P=runs/probes/deploy7
P5=runs/probes/deploy5
S7=$P/s7
L=$S7/logs
LOG=$L/s7.log
END=$P/STEP7_END
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
FFG=$P5/ff_final
FIN=$P/finals7
OLD=outputs/bundles/casmi-v3-s3t17c-nn
GLB=outputs/bundles/casmi-v3-s3t17c-nn-gl
G5B=outputs/bundles/casmi-v3-s3t17c-nn-g5
NEW=outputs/bundles/casmi-v3-s3t17c-nn-g7
SLUG=casmi-v3-s3t17c-nn-g7
DG=$P/dgates7
E=$P/ext7
NAME=G7
R12OUT=$P/r12/r12_g7.json
KG=$P/kaggle7
BUILD=build_g7
V54=build_gnnlong_gl
INP7=/dev/shm/casmi_deploy7/inputs
SG7=/root/wt-sg7/scripts/probes/sg7                       # the S_g7 pipeline (sg7 ffd01bb): its input builder rebuilds a deleted RAM table
S7IN_SHA=b41ccf6b0de76ba0218de6ed6cb16f87961ac4b864917d5820c385e1103ae109   # s7_inputs.py (sg7 390654c = ffd01bb)
G7C_SHA=aa19ab71cf2cb2114fd391e36b74bd43efab905ce9a0f77225519f53b39f6c81    # g7c.py (TUNE R14 registered; s7_inputs.py imports it)
S7SHM_INPUTS=/dev/shm/casmi_sg7/inputs                    # where s7_inputs.py --tag s2 writes (g7c Ctx("s2").input)
S7REC_S2=runs/probes/sg7/cv/s2/gates/inputs7_f%d.json     # the record s7_inputs.py --tag s2 reads and must reproduce (g7c Ctx("s2").gates)
TREE_RES=52   # GB: the S_g7 CV driver's tree reserve (sg7 ffd01bb: the 91-feature trainer smoke peaked at 49.7 GB)
REGEN_RES=14  # GB: one s7_inputs.py fold (measured peak ~11.2 GB from S_g5's disk copies)
ML48W=$TUNE/finals/ML48/w/final
ALIAS=outputs/datasets/casmi-popularity-alias
GNNLONG_SHA=787589762785d1a9640ee8d839e307cff2c352abe7d3764b48466690d60bdccf
L768_SHA=2ebe3d6c4daac0fd0104ad02f02d702fff369a4066162ead710fb600168dfa7b
GL_ARM_SHA=a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d   # src/casmi/submission/gl_arm.py (unchanged since S_g5)
V3_SHA=16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f       # src/casmi/submission/v3.py (idem)
SRC_TREE=df4a72357b565d8f6b8ad6ba49aa066f4c8cec79   # git tree of src (= S_g5's and S_g6''s deploy5 src); every step requires it
MAIN_HEAD=5b4597055dfe31773ea4cfddfdc993d6347b980d
G5B_JSON_SHA=18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363   # S_g5's deployment bundle (kernel v55)
WAIT_DOOR_UNTIL=$(date -u -d 2026-12-11T19:00:00Z +%s)   # 12-11 12:00 AZ (TUNE R14: the S_g7 reading starts by then)
MAINPRE_WAIT=$((4*3600))
MEMCAP=90
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp
                 [r2]=runs/probes/casmi22_exam/data/all [myco]=runs/probes/myco_exam/data)
declare -A EXT_MIN=([e180]=55 [otherlight]=35 [othernp]=65 [r2]=65 [myco]=30)   # minutes (S_g6' on the 5090: 45 / 26 / 56 / 54 / 24)
BATCHES="e180 otherlight othernp r2 myco"
GATES7=$FIN/finals_check.json,$P/bundle_check7.json,$DG/smoke_check.json,$E/check_ext.json,$FFG/ff_final_check.json
DIRS="CASMI_ARTIFACTS_DIR=$R/artifacts CASMI_DATA_DIR=$R/data/raw CASMI_RUNS_DIR=$R/runs"
NOTE="S_g7 deployment step 3 (TUNE-1206 registration appendix R14): S_g5's three slots (GNN-long, L768, FF-L24 finals) + fwd48 = the ML48 final (added; fwd_* stays the production MLP), the four groups' finals (finals7, s7_step3.sh)"
GIB=$((1024*1024*1024))
# pinned files (sha256sum -c format): deploy5's registered / reviewed scripts used unchanged, this branch's helpers, the S_g chain scripts
# this driver calls, the bundles, the forward finals of the shared slots and version 54's build
PINS="af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa  $D5/ext_read_g6.py
964df225e8d73a027d2cba386a7f89d32bbb1bc36d5f278cd8f43bf670539a42  $D5/finals_check_g5.py
d0e709c9f0cf4c0f9e5368a2fa3ff26697e468f96188025890b653c799df8c0f  $D5/finals_check_g6p.py
33074bfa74b4ef31c35d669a5a1388f989e5f91e751b480ee351d5e036f1d287  $D5/s6p_checks.py
f7eb687f1f9da51fba07e345a2de5e463b996f6fb2756ba7d09e446ada6fb06a  $D5/r12_check.py
4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c  $D5/world_g6.py
97b62f0389fac319f9f0ef7dabc4499c244fb29e7b8fdafe9b0d62f4652bd2e6  $D5/g5x_noise.py
730a72dbf11ca769f0207e704c3bc3dd629b3601d2bc2d0f9818cb526c18fbcd  $D5/finals5.sh
f99e312ad32ca7d0178bef84b8ee3be4aab7a075ddccd164e7b68fad2f7b0cfd  $D5/derive_g5_bundle.py
afe4af4410aeffdf896c1da7fc8ada96e426dfebebbcd882683ae853ed85f34b  $D5/bundle_check_g5.py
0fc3b14f4e48f6cccc0d2c8c9f09713454a0011ede6d6e166d19289aab9e8942  $D5/variant_bundle_g5.py
761ae8c38db32a927895238738c73586eabe797b8b28e1c4c9a09a2894779f7a  $D5/smoke_check_g5.py
9686835834bcabea2bf0200a7fd56e961fd3f25563f959b614500b41544de773  $D5/bundle_upload_check_g5.py
13ebd5e4fa03ad49e135c501f891687dbe65ecf9470ccdb5423cfca4cd89f26f  $D5/local_nb_smoke_g5.sh
4c93172d8a7e3c4100c9f88441bdcbd30b987430e379d47d7f371f7e2cb0902a  $D5/nb_diff_g5.py
7a430118d90e86f0bfd62287e814da98c8e5d930a82948977e53cac4759758c1  $D/s7_checks.py
b14199478dacc643379cffb09ce29abcdf7abb26314928fbbdfd2fb755b08ae9  $D/derive_g7_bundle.py
d9fadb47e405d3c06e180f5191ef30a000a681c4834479adb31ec2833c5a266c  $D/r12_g7.py
fa725b3231e9a98d0afff6bea359ae162b2fcf83508f0f14fe8a3259ce8abaac  $D/combined_g7.py
6048f809dd5c978881368dd7d6ff202cdda5b6af613976b5c0fe382c0eceda35  $D/kaggle_plan_g7.py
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
$G5B_JSON_SHA  $R/$G5B/casmi_bundle.json
$GNNLONG_SHA  $R/runs/fwd_20261203T182200Z/best.pt
$L768_SHA  $R/runs/fwd_20261206T005228Z/best.pt
46d9c519a043af75b7307eac3a9c0c8ba8d8cbbee5bd10250e00eb0ed3e619bc  $R/$V54/kaggle_submission.ipynb
64ba4f834c2fcb48c576cedb269e36e6a0a3a719838e1636d7d5c8d8f7fa5219  $R/$V54/kernel-metadata.json"

MODE=run
WAITDOOR=0
CUR=start
HELD=0
SIG=0
CHECK_BAD=0
ML48_SHA="<the ML48 final's best.pt SHA256>"
NPRIME="<n' of g5x_noise.json>"
T7="<the five S_g7 table SHA256>"
T7A=()

# ---------------------------------------------------------------- helpers (s6p_step3.sh's, with the 90 GB cap and DEPLOY7 names)
now() { date +%s; }
az() { TZ=America/Phoenix date '+%m-%d %H:%M:%S'; }
say() { if [ $MODE = check ]; then echo "$*"; else echo "[$(date -u +%FT%TZ) | $(az) AZ] $*" >> $LOG; fi; }
status() { [ $MODE = check ] || echo "$(date -u +%FT%TZ) | $(az) AZ | step $CUR | $*" > $S7/STATUS; }
fail() {
  if [ $MODE = check ]; then echo "  !! FAIL (check mode, not written): $*"; CHECK_BAD=1; return 0; fi
  say "STEP7_END = FAIL $* (step $CUR)"; echo "FAIL $* (step $CUR; $(date -u +%FT%TZ))" > $END; status "FAIL: $*"; exit 1
}
not_selected() { say "STEP7_END = NOT_SELECTED $*"; echo "NOT_SELECTED $* ($(date -u +%FT%TZ))" > $END; status "NOT_SELECTED"; exit 0; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shm() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc '0-9'; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
jget() { $PY -I -c "import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2:]: d = d.get(k) if isinstance(d, dict) else None
print(d)" "$@" 2> /dev/null; }
ck() { $PY -I -B $CK "$@" 2>&1 | tail -1; }
admit() {   # admit <what> <reserve GB> [<disk GB, default 13>]
  [ $MODE = check ] && { echo "    [memory: (total_rss + total_shmem) + $2 GB <= $MEMCAP GB, total_rss < 80 GiB, disk >= ${3:-13} GB]"; return 0; }
  local n=0 d=${3:-13}
  while [ $(( ($(rss) + $(shm)) / 1000000000 + $2 )) -gt $MEMCAP ] || [ "$(rss)" -ge $((80*GIB)) ] || [ "$(free_gb)" -lt $d ]; do
    [ $((n % 20)) -eq 0 ] && say "$1: waiting (total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB, reserve $2 GB, cap $MEMCAP GB, disk $(free_gb) GB free, need $d GB)"
    n=$((n + 1)); sleep 30
  done
}
flags_ok() {   # (a *.py value of a --flag, e.g. --reader <script>, is an argument, not the script)
  local py="" a f bad="" prev=""
  for a in "$@"; do
    case "$a" in *.py) if [[ "$prev" != --* ]] || [ -z "$py" ]; then py=$a; prev=$a; continue; fi ;; esac
    prev=$a
    [ -n "$py" ] || continue
    case "$a" in --*) f=${a%%=*}; grep -qF -- "\"$f\"" "$py" || bad="$bad $f" ;; esac
  done
  [ -z "$bad" ] || { echo "    !! flags not declared in $py:$bad"; CHECK_BAD=1; }
}
run() {
  local lg=$1; shift
  if [ $MODE = check ]; then
    printf '    $'; printf ' %q' "$@"; [ "$lg" != - ] && printf ' > %s 2>&1' "$lg"; printf '\n'
    flags_ok "$@"; return 0
  fi
  if [ "$lg" = - ]; then "$@" < /dev/null; else "$@" > "$lg" 2>&1 < /dev/null; fi
}
prio_mine() { [ -f $PRIO ] && grep -q "^DEPLOY7 S_g7 step3 driver PID $$ " $PRIO 2> /dev/null; }
prio_line() { echo "DEPLOY7 S_g7 step3 driver PID $$ ($(date -u +%FT%TZ)): $1"; }
prio_claim() {
  if prio_mine; then prio_line "$1" > $PRIO.s7.$$ && mv -f $PRIO.s7.$$ $PRIO; return 0; fi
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
  return 0
}
prio_drop() { if prio_mine; then rm -f $PRIO; say "priority file removed"; fi; }
prio_acquire() {
  [ $MODE = check ] && { echo "    [priority file /tmp/casmi_gpu_priority: \"DEPLOY7 S_g7 step3 driver PID <driver> ...: $1\"]"; return 0; }
  local n=0
  until prio_claim "$1"; do
    take_stale_prio && continue
    [ $((n % 20)) -eq 0 ] && say "$1: waiting for another job's priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
}
gpu_lock() {
  [ $MODE = check ] && { echo "    [GPU lock $LOCK (fd 9), >= $2 MiB free]"; return 0; }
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
  say "$1: GPU lock held ($(gpu_free) MiB free; total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB)"
}
gpu_unlock() { if [ $HELD = 1 ]; then flock -u 9; exec 9>&-; HELD=0; fi; }
pins_ok() {
  local out
  out=$(cd / && sha256sum --quiet -c 2>&1 <<< "$PINS") || { say "pins: $out"; return 1; }
  [ "$(git -C $W rev-parse HEAD:src)" = $SRC_TREE ] || { say "pins: deploy7's src tree is $(git -C $W rev-parse HEAD:src), not $SRC_TREE"; return 1; }
  [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { say "pins: deploy7 has tracked changes"; return 1; }
  return 0
}
step_start() {
  CUR=$1
  [ $MODE = check ] && { echo; echo "== step $1"; return 0; }
  pins_ok || fail "pinned files changed before step $1"
  local h; h=$(git -C $R rev-parse HEAD)
  [ "$h" = $MAIN_HEAD ] || say "note: main HEAD is $h (not 5b45970)"
  status "started"
  say "---- step $1"
}
drop_work() {
  if [ -d ${1}_work ]; then
    local sz; sz=$(du -sh ${1}_work 2> /dev/null | cut -f1)
    rm -rf ${1}_work
    printf '%s\tDEPLOY7 s7_step3.sh: deleted %s_work (%s; the work folder of run %s, exit %s; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$1" "$sz" "$(basename $1)" "$2" >> $R/deletions.log
  fi
}
pipe() {   # pipe <out> <bundle> <data dir> <threads> <reserve GB> <taskset cores | -> <minutes> <gl_pipe_run.py arguments ...>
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
  fi
  admit "$name" $res
  prio_acquire "S_g7 chain: $name"
  gpu_lock "$name" 13000
  status "$name running"
  say "$name: start ($b, $data, threads $thr, $*; ~$mins min; disk $(free_gb) GB free)"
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
check() {
  local dir=$1 name=$2 rc; shift 2
  [ $MODE = run ] && mkdir -p $dir/logs
  run $dir/logs/check_$name.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 $PY -u $X/check_gate_gl.py "$@" --out $dir/check_$name.json
  rc=$?
  [ $MODE = check ] && return 0
  say "check $name: exit $rc ($dir/check_$name.json: $(tail -c 300 $dir/logs/check_$name.log | tr '\n' ' ' | cut -c1-200))"
  return $rc
}
variant() {
  local out=$1; shift
  if [ $MODE = run ]; then
    if [ -f $out/casmi_bundle.json ]; then
      [ "$(jget $out/casmi_bundle.json variant_of casmi_bundle_json_sha256)" = "$(sha $NEW/casmi_bundle.json)" ] || \
        fail "variant $out was made from another $NEW (remove it and its runs, then re-run)"
      say "variant $out: present"; return 0
    fi
    if [ -e $out ]; then
      rm -rf $out
      printf '%s\tDEPLOY7 s7_step3.sh: deleted %s (an incomplete variant: hard links of %s only; regenerable)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$out" "$NEW" >> $R/deletions.log
    fi
    mkdir -p $(dirname $out)
  fi
  run $L/variant_$(basename $out).log env CUDA_VISIBLE_DEVICES= $PY -u $D5/variant_bundle_g5.py --bundle $NEW --out $out "$@" \
    || fail "variant_bundle_g5.py $out ($L/variant_$(basename $out).log)"
  [ $MODE = run ] && say "variant $out: $(tail -1 $L/variant_$(basename $out).log | cut -c1-200)"
  return 0
}
ff_ok() {   # the FF-L24 final (S_g5's): FINAL_DONE, final.rundir = its run, ff_final_check.json passing for it
  local fe run rec
  fe=$(head -1 $FFG/FINAL_END 2> /dev/null)
  case "$fe" in FINAL_DONE\ *) ;; *) say "  FF-L24 final: FINAL_END is '$fe'"; return 1 ;; esac
  run=${fe#FINAL_DONE }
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
  say "  FF-L24 final: $(realpath --relative-to=$R "$run") (best.pt $(cut -d' ' -f2 <<< "$rec" | cut -c1-16), epoch $(cut -d' ' -f3 <<< "$rec"))"
}
table_shas() {   # the five S_g7 input records' table_sha256 -> T7, T7A
  local s k f v
  s=""
  for k in 0 1 2 3 4; do
    f=$(printf "$INREC" $k)
    v=$(jget $f table_sha256)
    [[ "$v" =~ ^[0-9a-f]{64}$ ]] && [ "$(jget $f pass)" != False ] || return 1
    s="$s${s:+,}$v"
  done
  IFS=, read -ra T7A <<< "$s"
  [ ${#T7A[@]} = 5 ] || return 1
  T7=$s
}
tables_ok() { local k; for k in 0 1 2 3 4; do [ -f $INP7/base_f$k/inputs.parquet ] && [ "$(sha $INP7/base_f$k/inputs.parquet)" = "${T7A[$k]}" ] || return 1; done; }
regen_table() {   # regen_table <k>: rebuild the S_g7 pipeline's RAM table of fold k with its own pinned builder (s7_train.sh deletes it)
  local k=$1 rc rec
  rec=$(printf "$INREC" $k)
  [ "$S7INP" = $S7SHM_INPUTS ] || fail "input table fold $k: missing in $S7INP, and s7_inputs.py --tag s2 writes $S7SHM_INPUTS (S7_RAM_INPUTS is overridden: rebuild by hand, then re-run)"
  [ "$(realpath -m $rec)" = "$(realpath -m $(printf "$S7REC_S2" $k))" ] || fail "input table fold $k: the record $rec is not the one s7_inputs.py --tag s2 reproduces ($(printf "$S7REC_S2" $k))"
  [ "$(sha $SG7/s7_inputs.py)" = $S7IN_SHA ] || fail "input table fold $k: $SG7/s7_inputs.py is not the pinned ${S7IN_SHA:0:16}..."
  [ "$(sha $SG7/g7c.py)" = $G7C_SHA ] || fail "input table fold $k: $SG7/g7c.py is not the pinned ${G7C_SHA:0:16}..."
  admit "s7_inputs.py fold $k (regeneration)" $REGEN_RES
  status "regenerating the S_g7 input table of fold $k"
  say "input table fold $k: missing in $S7INP (deleted by s7_train.sh after RANKS_DONE): s7_inputs.py --tag s2 --fold $k (must reproduce ${T7A[$k]:0:16})"
  run $L/regen_inputs7_f$k.log env CUDA_VISIBLE_DEVICES= $PY -I $SG7/s7_inputs.py --tag s2 --fold $k
  rc=$?
  say "s7_inputs.py fold $k: exit $rc ($(tail -1 $L/regen_inputs7_f$k.log | cut -c1-200))"
  [ $rc = 0 ] || fail "s7_inputs.py fold $k exit $rc ($L/regen_inputs7_f$k.log)"
  [ "$(jget $rec table_sha256)" = "${T7A[$k]}" ] && [ "$(jget $rec pass)" = True ] || fail "input table fold $k: the record $rec changed or no longer passes after the rebuild"
  [ -f $S7INP/base_f$k/inputs.parquet ] && [ "$(sha $S7INP/base_f$k/inputs.parquet)" = "${T7A[$k]}" ] || \
    fail "input table fold $k: the rebuilt $S7INP/base_f$k/inputs.parquet does not have the record's SHA256 ${T7A[$k]:0:16}"
  say "input table fold $k: rebuilt, SHA256 = the record's"
}
ensure_tables() {   # the five S_g7 input tables in $INP7 with the records' SHA256 (hard links of the S_g7 pipeline's RAM tables, rebuilt
                    # first by the pinned s7_inputs.py when missing; one fold at a time; any SHA256 mismatch stops)
  local k t s
  if [ $MODE = check ]; then
    echo "    [five tables $INP7/base_f<k>/inputs.parquet = hard links of $S7INP/base_f<k>/inputs.parquet, SHA256 = $(printf "$INREC" 0) ... table_sha256;"
    echo "     a table missing in $S7INP (s7_train.sh deletes them after RANKS_DONE) is rebuilt first, one fold at a time (reserve $REGEN_RES GB):]"
    [ "$(sha $SG7/s7_inputs.py 2> /dev/null)" = $S7IN_SHA ] && [ "$(sha $SG7/g7c.py 2> /dev/null)" = $G7C_SHA ] \
      && echo "    [s7_inputs.py ${S7IN_SHA:0:16} and g7c.py ${G7C_SHA:0:16}: pinned SHA256 ok]" \
      || { echo "    !! s7_inputs.py / g7c.py in $SG7 are not the pinned SHA256"; CHECK_BAD=1; }
    [ "$S7INP" = $S7SHM_INPUTS ] || { echo "    !! S7_RAM_INPUTS $S7INP is not where s7_inputs.py --tag s2 writes ($S7SHM_INPUTS): a missing table would stop"; CHECK_BAD=1; }
    [ "$(realpath -m $(printf "$INREC" 0))" = "$(realpath -m $(printf "$S7REC_S2" 0))" ] || { echo "    !! S7_INPUT_RECORD $INREC is not the record s7_inputs.py --tag s2 reproduces"; CHECK_BAD=1; }
    run $L/regen_inputs7_f0.log env CUDA_VISIBLE_DEVICES= $PY -I $SG7/s7_inputs.py --tag s2 --fold 0
    echo "    [then: the record's table_sha256 unchanged and pass true, the rebuilt table's SHA256 = the record's; else stop]"
    return 0
  fi
  for k in 0 1 2 3 4; do
    t=$INP7/base_f$k/inputs.parquet
    [ -f $t ] && [ "$(sha $t)" = "${T7A[$k]}" ] && continue
    [ -e $t ] && fail "input table fold $k: $t exists with another SHA256 (inspect; never overwritten)"
    s=$S7INP/base_f$k/inputs.parquet
    if [ ! -e $s ]; then regen_table $k
    elif [ "$(sha $s)" != "${T7A[$k]}" ]; then fail "input table fold $k: $s exists with another SHA256 than the S_g7 record's (inspect; never overwritten)"
    fi
    [ -f $s ] && [ "$(sha $s)" = "${T7A[$k]}" ] || fail "input table fold $k: no table with the S_g7 record's SHA256 in $S7INP"
    mkdir -p $INP7/base_f$k && ln $s $t && say "input table fold $k: a hard link of the S_g7 pipeline's RAM table (SHA256 = its record)"
  done
  tables_ok || fail "the input tables are not the S_g7 records"
}
trees_done() { local a s; for a in base C; do for s in 0 1 2; do [ -f $FIN/trees/hot_${a}_s$s/final.txt ] || return 1; done; done; }
nets_done() { local t s; for t in M2 C; do for s in 0 1 2; do [ -f $FIN/nets/${t}_s$s/final.pt ] || return 1; done; done; }
nets_recipe_args() {   # finals5.sh's GL5_NN_SCRIPT / GL5_NN_ARGS from the S_g7 recipe record (absent or R0: the production command)
  NNS=""; NNA=""; NR=R0
  if [ -f $NREC ]; then NR=$(jget $NREC recipe); if [ "$NR" != R0 ]; then NNS=$(jget $NREC trainer); NNA=$(jget $NREC args); fi; fi
}

# ---------------------------------------------------------------- pre-checks
prechecks() {
  local bad=0 p k f v
  say "pre-checks"
  say "  config: S7_RUN $S7R; input records $INREC; RAM inputs $S7INP; hot views $HOT7; reader $READER (sha ${READER_SHA:-<unset>}, class $READER_CLASS, arm $ARM, line 6 \"$LINE6\")"
  for f in $ME $D5/finals5.sh $D5/local_nb_smoke_g5.sh; do bash -n $f || { say "bash -n failed: $f"; bad=1; }; done
  for f in $CK $D/derive_g7_bundle.py $D/r12_g7.py $D/combined_g7.py $D/kaggle_plan_g7.py; do
    $PY -I -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" $f || { say "python syntax: $f"; bad=1; }
  done
  pins_ok && say "  pins: $(grep -c . <<< "$PINS") files ok; deploy7 src tree $SRC_TREE, no tracked change; deploy7 HEAD $(git -C $W rev-parse --short HEAD)" || bad=1
  p=$(git -C $R rev-parse HEAD); say "  main HEAD $p ($([ "$p" = $MAIN_HEAD ] && echo '= 5b45970' || echo 'NOT 5b45970'))"
  for p in $OLD/casmi_bundle.json $GLB/casmi_bundle.json $G5B/casmi_bundle.json $TREG runs/probes/ffadd/registration.md \
           runs/probes/gnn768/5fold/registration.md runs/probes/gnnlong/registration_5fold.md data/raw/train.parquet data/raw/test.parquet \
           data/raw/sample_submission.csv $ALIAS/manifest.json runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv \
           outputs/kaggle_v54/submission.csv $P5/ext_g5x/g5x_noise.json $P5/ext/ext_rr_g5.parquet; do
    [ -e $p ] || { say "  missing: $p"; bad=1; }
  done
  for k in $BATCHES; do [ -d ${DATA[$k]} ] || { say "  missing data dir: ${DATA[$k]}"; bad=1; }; done
  for p in artifacts/pubchem_blocks/8b181373709bfcbe artifacts/pubchem_popularity/c1d1429c293bbf9a artifacts/pubchem_popularity_split/9e71507dfb34b1e4; do
    [ -d $p ] || { say "  missing: $p (local notebook smoke)"; bad=1; }
  done
  ff_ok || bad=1
  v=$(ck ml48 --tune $TUNE); say "  ML48 final: ${v:0:200}"
  [ "${v%% *}" = OK ] || { say "  the ML48 final is not qualified (step 1 would stop)"; bad=1; }
  v=$(ck g5x); say "  G5x noise record: ${v:0:200}"
  [ "${v%% *}" = OK ] || bad=1
  v=$(ck door); say "  door now: ${v:0:300}"
  if table_shas; then say "  S_g7 input records: five, SHA256 ${T7:0:16}..."
  else say "  S_g7 input records ($INREC): not yet five with table_sha256 (needed at step 2)"; [ $MODE = check ] || [ $WAITDOOR = 1 ] || bad=1; fi
  for p in ${HOT7//,/ }; do [ -f $p/config.json ] || say "  S_g7 hot view $p/config.json: not yet (needed at step 2)"; done
  v=0; for k in 0 1 2 3 4; do [ -f /root/shm_restore/casmi_deploy5/inputs/base_f$k/inputs.parquet ] && v=$((v + 1)); done
  say "  S_g5 disk copies for a table rebuild (s7_inputs.py E5; else its slower regeneration): $v / 5 in /root/shm_restore/casmi_deploy5/inputs"
  v=0; for k in 0 1 2 3 4; do [ -f $S7INP/base_f$k/inputs.parquet ] && v=$((v + 1)); done
  say "  S_g7 RAM tables now: $v / 5 in $S7INP (missing ones are rebuilt at step 2a by $SG7/s7_inputs.py)"
  [ -f $READER ] && say "  S_g7 reader $READER sha $(sha $READER | cut -c1-16) (S7_READER_SHA ${READER_SHA:-unset})" || say "  S_g7 reader $READER: not yet (needed at step 5)"
  v=$(ck registered --registration $TREG --floor-script $D5/finals_check_g6p.py --reading $READ7)
  say "  per-seed floor check in the TUNE registration (step 2c): ${v:0:200}"
  [ -f $GO ] && say "  $GO present" || say "  $GO not yet (needed at step 5; the main session writes it)"
  for f in $E/ext_read_g6.json $E/ext_read_g6_stopped.json $R12OUT $P/r12/r12_g7.started $P/combined/combined_g7.json; do
    [ -e $f ] && say "  note: $f exists (one-shot reading already done or started)"
  done
  [ -e $NEW ] && say "  $NEW exists ($( [ -f $NEW/casmi_bundle.json ] && echo "casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16)" || echo 'INCOMPLETE'))"
  say "  disk $(free_gb) GB free; total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shm) / GIB )) GiB; GPU free $(gpu_free) MiB; priority file: $(head -c 100 $PRIO 2> /dev/null || echo none)"
  return $bad
}
postdoor() {   # after the door: what the S_g7 pipeline leaves for the finals
  local m bad=0 p
  for m in rankers/hot_base_s0 rankers/hot_base_s1 rankers/hot_base_s2 rankers/hot_C_s0 rankers/hot_C_s1 rankers/hot_C_s2 \
           nets/M2_s0 nets/M2_s1 nets/M2_s2 nets/C_s0 nets/C_s1 nets/C_s2; do
    [ -f $MREC/$m/config.json ] || { say "  missing: $MREC/$m/config.json"; bad=1; }
  done
  for p in ${HOT7//,/ }; do [ -f $p/config.json ] || { say "  missing: $p/config.json (S_g7 hot view)"; bad=1; }; done
  [ "$($PY -I -c 'import json,sys
fs = [json.load(open(p + "/config.json"))["features"] for p in sys.argv[1].split(",")]
g5 = json.load(open(sys.argv[2]))["gnnlong"]["m3"]["features"]
print(len(fs) == 3 and all(f == fs[0] for f in fs) and fs[0] == g5 + ["fwd48_ll", "fwd48_cos", "fwd48_gap", "fwd48_rank", "fwd48_gap_src", "fwd48_rank_src"])' \
       $HOT7 $G5B/casmi_bundle.json 2> /dev/null)" = True ] \
    || { say "  the S_g7 hot views ($HOT7): features are not the same three lists = S_g5's 85 + fwd48_*"; bad=1; }
  table_shas || { say "  S_g7 input records ($INREC): not five with table_sha256"; bad=1; }
  [ $bad = 0 ] && say "  S_g7 model records: 12 present; hot views 3; features 91; input records 5 (${T7:0:16}...)"
  return $bad
}

# ---------------------------------------------------------------- steps
step0() {
  CUR="0 door"
  local v n=0
  if [ $MODE = check ]; then
    echo; echo "== step 0 door"
    v=$(ck door); echo "    door now: ${v:0:300}"
    echo "    (OPEN -> on; ABSENT -> NOT_SELECTED, or waited for with --wait-door until 12-11 12:00 AZ; NOT_SELECTED -> STEP7_END)"
    echo "    (after OPEN: the door's \"reading\" must be this driver's $READ7, else stop)"
    return 0
  fi
  status "door"
  while true; do
    v=$(ck door)
    case "${v%% *}" in
      OPEN) break ;;
      ABSENT)
        [ $WAITDOOR = 0 ] && not_selected "${v#* } (started without --wait-door)"
        [ $(now) -lt $WAIT_DOOR_UNTIL ] || not_selected "no door by 12-11 12:00 AZ (${v#* })"
        [ $((n % 30)) -eq 0 ] && { say "door: waiting for $DOORF (${v:0:200})"; status "waiting for the door"; }
        n=$((n + 1)); sleep 60 ;;
      NOT_SELECTED) not_selected "${v#NOT_SELECTED }" ;;
      *) fail "the door check gave no verdict (an error, not a decision): ${v:0:300}" ;;
    esac
  done
  say "door: $v"
  local dr; dr=$(jget $DOORF reading)
  [ "$(realpath -m "$dr")" = "$(realpath -m $READ7)" ] || fail "the door's reading $dr is not this driver's S_g7 reading $READ7 (S7_RUN $S7R)"
  echo "$v" > $S7/DOOR
}

step1() {
  step_start "1 ML48 final (reuse)"
  local v
  v=$(ck ml48 --tune $TUNE)
  if [ $MODE = check ]; then echo "    ML48 final now: ${v:0:300} (OK required; never trained here)"; return 0; fi
  [ "${v%% *}" = OK ] || fail "ML48 final not qualified: ${v:0:400}"
  ML48_SHA=$(cut -d' ' -f2 <<< "$v")
  [ "$(sha $ML48W/best.pt)" = "$ML48_SHA" ] || fail "$ML48W/best.pt is not the qualified final"
  say "ML48 final: ${v:0:300}"
}

step2a() {
  step_start "2a four groups: input tables + trees"
  local rc
  if [ $MODE = run ] && trees_done; then say "trees: six final.txt present (done earlier)"; return 0; fi
  ensure_tables
  admit "finals5.sh trees" $TREE_RES
  status "finals5.sh trees running"
  [ $MODE = run ] && say "finals5.sh GL5_PARTS=trees: start (27 threads, hot views $HOT7)"
  run $L/finals7_trees.out env GL5_PARTS=trees GL5_REGEN=0 GL5_INPUTS_DIR=$INP7 GL5_TABLE_SHA=$T7 GL5_OUT=$FIN GL5_HOT=$HOT7 bash $D5/finals5.sh
  rc=$?
  [ $MODE = check ] && return 0
  say "finals5.sh trees: exit $rc ($(tail -1 $FIN/logs/finals.log | cut -c1-200))"
  [ $rc = 0 ] && [ ! -f $FIN/FINALS_FAILED ] && trees_done || fail "finals5.sh trees exit $rc ($FIN/logs/finals.log)"
}

step2b() {
  step_start "2b four groups: networks"
  local rc
  if [ $MODE = run ] && nets_done; then say "networks: six final.pt present (done earlier)"; return 0; fi
  nets_recipe_args
  prio_acquire "S_g7 final networks (finals5.sh nets)"
  ensure_tables
  admit "finals5.sh nets" 30
  gpu_unlock
  status "finals5.sh nets running"
  [ $MODE = run ] && say "finals5.sh GL5_PARTS=nets: start (recipe $NR; the priority file also carries its PID)"
  if [ $MODE = check ]; then
    echo "    [subshell: the priority file's text also carries the subshell's PID, which finals5.sh keeps after exec; recipe $NR]"
    run $L/finals7_nets.out env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP7 GL5_TABLE_SHA=$T7 GL5_OUT=$FIN GL5_HOT=$HOT7 \
      ${NNS:+GL5_NN_SCRIPT=$NNS} ${NNA:+GL5_NN_ARGS="$NNA"} bash $D5/finals5.sh
    return 0
  fi
  if [ -n "$NNS" ]; then
    ( prio_claim "S_g7 final networks; finals5.sh PID $BASHPID (GL5_PARTS=nets, recipe $NR)"
      exec env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP7 GL5_TABLE_SHA=$T7 GL5_OUT=$FIN GL5_HOT=$HOT7 GL5_NN_SCRIPT=$NNS GL5_NN_ARGS="$NNA" bash $D5/finals5.sh
    ) >> $L/finals7_nets.out 2>&1 < /dev/null
  else
    ( prio_claim "S_g7 final networks; finals5.sh PID $BASHPID (GL5_PARTS=nets, recipe R0)"
      exec env GL5_PARTS=nets GL5_REGEN=0 GL5_INPUTS_DIR=$INP7 GL5_TABLE_SHA=$T7 GL5_OUT=$FIN GL5_HOT=$HOT7 bash $D5/finals5.sh
    ) >> $L/finals7_nets.out 2>&1 < /dev/null
  fi
  rc=$?
  prio_claim "S_g7 chain (after the final networks)"
  say "finals5.sh nets: exit $rc ($(tail -1 $FIN/logs/finals.log | cut -c1-200))"
  [ $rc = 0 ] && [ ! -f $FIN/FINALS_FAILED ] && nets_done || fail "finals5.sh nets exit $rc ($FIN/logs/finals.log)"
}

step2c() {
  step_start "2c finals check (group-mean + per-seed floor)"
  local v ts
  if [ $MODE = run ] && [ "$(jget $FIN/finals_check.json pass)" = True ] && [ "$(jget $FIN/finals_check.json layer sha256)" = d0e709c9f0cf4c0f9e5368a2fa3ff26697e468f96188025890b653c799df8c0f ]; then
    say "finals check: passed earlier ($(jget $FIN/finals_check.json T2_nets_seed_floor deltas))"; return 0
  fi
  v=$(ck registered --registration $TREG --floor-script $D5/finals_check_g6p.py --reading $READ7)
  if [ $MODE = check ]; then echo "    [TUNE registration carries finals_check_g6p.py's SHA256 (R8 supplement 2); now: ${v:0:200}]"
  else [ "${v%% *}" = OK ] || fail "finals_check_g6p.py is not registered: $v"; fi
  ensure_tables
  if [ $MODE = run ] && [ -f $FIN/finals_check.json ]; then
    ts=$(date -u +%Y%m%dT%H%M%SZ)
    mv $FIN/finals_check.json $FIN/finals_check.json.FAIL.$ts; [ -f $FIN/finals_check_g5.json ] && mv $FIN/finals_check_g5.json $FIN/finals_check_g5.json.FAIL.$ts
    say "an earlier finals_check record kept as $FIN/finals_check.json.FAIL.$ts"
  fi
  nets_recipe_args
  admit "finals_check_g6p.py" 8
  run $L/finals_check.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -I -B $D5/finals_check_g6p.py --finals $FIN --fold-records $MREC --table-sha $T7 --hot $HOT7A \
    $( [ -f $NREC ] && echo "--nets-recipe $NREC" ) --out $FIN/finals_check.json \
    || fail "finals_check_g6p.py stopped ($FIN/finals_check.json)"
  [ $MODE = run ] && say "finals check: pass ($(tail -2 $L/finals_check.log | head -1 | cut -c1-300))"
  return 0
}

step3() {
  step_start "3 bundle"
  local v
  if [ $MODE = check ] || [ ! -f $NEW/casmi_bundle.json ]; then
    [ $MODE = run ] && [ -e $NEW ] && fail "$NEW exists without casmi_bundle.json (a partial derivation: inspect and remove it)"
    admit "derive_g7_bundle.py" 8
    run $L/derive.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -u $D/derive_g7_bundle.py --g5 $G5B --g5-json-sha $G5B_JSON_SHA --out $NEW --finals $FIN --ml48 $ML48W --features-from $HOT7CFG \
      --registration $TREG --registration runs/probes/ffadd/registration.md --registration runs/probes/gnn768/5fold/registration.md \
      --registration runs/probes/gnnlong/registration_5fold.md --note "$NOTE" || fail "derive_g7_bundle.py ($L/derive.log)"
    [ $MODE = run ] && say "bundle derived: $NEW ($(tail -1 $L/derive.log))"
  else say "bundle $NEW present (casmi_bundle.json $(sha $NEW/casmi_bundle.json | cut -c1-16))"; fi
  admit "bundle_check_g5.py" 10
  run $L/bundle_check.log env CASMI_REPO=$R CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    $PY -u $D5/bundle_check_g5.py --base $OLD --new $NEW --finals $FIN --features-from $HOT7CFG --arch-differs gfwd768 \
    --expect-slot fwd48=$ML48_SHA --expect-slot gfwd=$GNNLONG_SHA --expect-slot gfwd768=$L768_SHA --expect-slot ffwdl=@$FFG/ff_final_check.json \
    --out $P/bundle_check7.json || fail "bundle_check_g5.py stopped ($P/bundle_check7.json)"
  if [ $MODE = check ]; then echo "    [s7_checks.py bundle-vs-g5 --new $NEW --g5 $G5B --ml48-sha <ML48>: OK, else stop]"; return 0; fi
  say "bundle_check: pass (casmi_bundle.json $(jget $P/bundle_check7.json casmi_bundle_json_sha256))"
  v=$(ck bundle-vs-g5 --new $NEW --g5 $G5B --ml48-sha $ML48_SHA)
  say "against S_g5's bundle: $v"
  [ "${v%% *}" = OK ] || fail "the S_g7 bundle is not S_g5's + the fwd48 slot: ${v:0:300}"
}

step4() {
  step_start "4 local gates"
  local f
  variant $DG/bundle_D1 --gate=-inf
  variant $DG/bundle_D2 --gate=inf
  pipe $DG/SK_g7 $NEW data/raw 4 20 100-107 12 --smoke 20 || fail "SK_g7 run"
  check $DG SK_g7 run $DG/SK_g7 --expect a_prime --threshold 0.8 || fail "check SK_g7"
  pipe $DG/SK_gl7 $GLB data/raw 4 20 100-107 12 --smoke 20 || fail "SK_gl7 run"
  check $DG SK_gl7 run $DG/SK_gl7 --expect a_prime --threshold 0.8 || fail "check SK_gl7"
  pipe $DG/SK_g5_7 $G5B data/raw 4 20 100-107 12 --smoke 20 || fail "SK_g5_7 run (S_g5's bundle through this code)"
  check $DG SK_g5_7 run $DG/SK_g5_7 --expect a_prime --threshold 0.8 || fail "check SK_g5_7"
  if [ $MODE = run ]; then   # the A' identity: the S_g7 bundle's A' arm = S_g5's on the same data (first places; the A path is not
    f=$(ck a-identity --a $DG/SK_g7 --b $DG/SK_g5_7)   # bit-deterministic run to run: lists differing are reported)
    say "A' identity SK_g7 vs SK_g5_7: $f"
    [ "${f%% *}" = OK ] || fail "A' identity: $f"
  else echo "    [s7_checks.py a-identity --a $DG/SK_g7 --b $DG/SK_g5_7: every first place equal (lists differing reported), else stop]"; fi
  pipe $DG/D1 $DG/bundle_D1 data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D1 run"
  check $DG D1 run $DG/D1 --expect a_prime --threshold=-inf --dumps || fail "check D1"
  pipe $DG/D2 $DG/bundle_D2 data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D2 run"
  check $DG D2 run $DG/D2 --expect s --threshold inf --dumps || fail "check D2"
  pipe $DG/D3_g7 $NEW data/raw 8 20 100-107 14 --smoke 40 --gl-arms --mask-structures || fail "D3_g7 run"
  check $DG D3_g7 run $DG/D3_g7 --expect rule --threshold 0.8 --dumps --min-each 5 || fail "check D3_g7"
  run $L/smoke_check.log env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W/src OMP_NUM_THREADS=4 $PY -u $D5/smoke_check_g5.py --g5 $DG/SK_g7 \
    --g5-bundle $NEW --gl $DG/SK_gl7 --d3 $DG/D3_g7 --out $DG/smoke_check.json || fail "smoke_check_g5.py ($DG/smoke_check.json)"
  [ $MODE = run ] && say "smoke_check: pass (runtime a $(jget $DG/smoke_check.json runtime a_extrapolated_hours) h, b $(jget $DG/smoke_check.json runtime b_extrapolated_hours) h)"
  return 0
}

mainpre_wait() {
  local v t0 n=0
  if [ $MODE = check ]; then
    v=$(ck mainpre --go $GO --registration $TREG --reading $READ7 --floor-script $D5/finals_check_g6p.py --r12-script $D/r12_g7.py --combined-script $D/combined_g7.py)
    echo "    [main session's preconditions (waited for up to 4 h): now ${v:0:500}]"; return 0
  fi
  t0=$(now)
  while true; do
    v=$(ck mainpre --go $GO --registration $TREG --reading $READ7 --floor-script $D5/finals_check_g6p.py --r12-script $D/r12_g7.py --combined-script $D/combined_g7.py)
    [ "${v%% *}" = OK ] && break
    [ $n = 0 ] && prio_drop
    [ $(( $(now) - t0 )) -lt $MAINPRE_WAIT ] || fail "the main session's preconditions of the external reading are missing after 4 h: ${v#* }"
    [ $((n % 10)) -eq 0 ] && { say "waiting for the main session: ${v:0:600}"; status "waiting for the main session (STEP3_GO / registration)"; }
    n=$((n + 1)); sleep 60
  done
  say "main session's preconditions: $v"
}

step5() {
  step_start "5 external set"
  local b rc v f
  for b in $BATCHES; do pipe $E/${NAME}_$b $NEW ${DATA[$b]} 28 40 - ${EXT_MIN[$b]} --gl-arms || fail "external run ${NAME}_$b"; done
  check $E ext ext --runs $E --name $NAME || fail "check_gate_gl.py ext ($E/check_ext.json)"
  check $E ext_myco run $E/${NAME}_myco --expect rule --threshold 0.8 --dumps --min-each 0 || fail "check_gate_gl.py run ${NAME}_myco ($E/check_ext_myco.json)"
  mainpre_wait
  v=$(ck g5x)
  if [ $MODE = run ]; then [ "${v%% *}" = OK ] || fail "the G5x noise record: $v"; NPRIME=$(cut -d' ' -f2 <<< "$v"); say "n' = $NPRIME (threshold $(cut -d' ' -f3 <<< "$v"))"; fi
  if [ $MODE = check ] || [ "$(jget $E/dry/ext_read_g6_dry.json checks dry passes)" != True ]; then
    admit "ext_read_g6.py --dry" 8
    run $L/ext7_dry.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D5/ext_read_g6.py --dry --runs $E --name $NAME --noise-floor $NPRIME --out $E/dry
    rc=$?
    if [ $MODE = run ]; then
      say "ext_read_g6.py --dry with n' $NPRIME: exit $rc ($(grep -m1 '^stop rule' $L/ext7_dry.log | cut -c1-300))"
      [ $rc = 2 ] && fail "the A' stop rule would stop the reading (ext_read_g6.py --dry exit 2; $E/dry/ext_read_g6_stopped_dry.json): the main session rules"
      [ $rc = 0 ] || fail "ext_read_g6.py --dry exit $rc ($L/ext7_dry.log)"
      [ "$(jget $E/dry/ext_read_g6_dry.json runs)" = $E ] && [ "$(jget $E/dry/ext_read_g6_dry.json name)" = $NAME ] || fail "the dry did not read $E / $NAME"
    fi
  fi
  if [ $MODE = run ] && [ -f $E/ext_read_g6.json ]; then say "ext_read_g6: read earlier ($E/ext_read_g6.json)"
  else
    if [ $MODE = run ]; then
      for f in $E/ext_rr_g6.parquet $E/ext_rr_g6_myco.parquet $E/ext_read_g6_stopped.json; do
        [ -e $f ] && fail "$f exists without ext_read_g6.json: the main session decides"
      done
    fi
    admit "ext_read_g6.py" 8
    status "ext_read_g6.py (once)"
    run $E/logs/read.log env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      $PY -I -B $D5/ext_read_g6.py --runs $E --name $NAME --go $GO --noise-floor $NPRIME --gates $GATES7
    rc=$?
    if [ $MODE = run ]; then
      say "ext_read_g6.py (once): exit $rc"
      [ $rc = 2 ] && fail "ext_read_g6.py stopped on the A' stop rule (exit 2; $E/ext_read_g6_stopped.json): the main session rules"
      [ $rc = 0 ] && [ -f $E/ext_read_g6.json ] || fail "ext_read_g6.py exit $rc ($E/logs/read.log)"
    fi
  fi
  if [ $MODE = run ]; then
    v=$(ck g72 --reading $E/ext_read_g6.json --runs $E --name $NAME)
    say "pre-check G7-2: $v"
    [ "${v%% *}" = OK ] || fail "pre-check G7-2: $v"
  else echo "    [pre-check G7-2: s7_checks.py g72 --reading $E/ext_read_g6.json --runs $E --name $NAME = OK]"; fi
  # r12_g7 (A' consistency with G5x, d12 + SE for the combined estimator, the worlds), once
  if [ $MODE = run ] && [ -f $R12OUT ]; then say "r12_g7: checked earlier ($R12OUT)"
  else
    if [ $MODE = run ]; then
      [ -n "$READER_SHA" ] || fail "S7_READER_SHA is not set (the S_g7 CV reader's SHA256, registered by the main session)"
      [ -e $P/r12/r12_g7.started ] && fail "$P/r12/r12_g7.started exists without r12_g7.json: the main session decides"
    fi
    admit "r12_g7.py" 16
    status "r12_g7.py (once)"
    mkdir -p $P/r12 2> /dev/null
    run $P/r12/r12_g7.log env CUDA_VISIBLE_DEVICES= $PY -I -B $D/r12_g7.py --reader $READER --reader-sha "${READER_SHA:-<S7_READER_SHA>}" \
      --reader-class $READER_CLASS --new-arm $ARM --ranks $S7R/build --cv-reading $READ7 --build-gates $S7R/gates/build_gates.json --line6-key "$LINE6"
    rc=$?
    if [ $MODE = run ]; then
      say "r12_g7.py (once): exit $rc ($(tail -2 $P/r12/r12_g7.log | tr '\n' ' ' | cut -c1-300))"
      [ $rc = 2 ] && fail "r12_g7.py stopped on the A' consistency line with G5x (exit 2; $R12OUT): the main session rules"
      [ $rc = 3 ] && fail "r12_g7.py refused (exit 3; $P/r12/r12_g7.log): nothing written; fix the precondition and re-run the driver"
      [ $rc = 4 ] && fail "r12_g7.py built-in check failed (exit 4; $P/r12/r12_g7.log): the main session rules"
      [ -f $R12OUT ] || fail "r12_g7.py exit $rc without $R12OUT"
    fi
  fi
  [ $MODE = check ] && { echo "    [lines: ext_read_g6.json X0 / X4 e180 / X4 NP-like / X6 / source identity (X1 report); r12_g7.json every line; then combined-input and combined_g7.py --check-inputs]"; return 0; }
  v=$(ck lines --reading $E/ext_read_g6.json --r12 $R12OUT)
  say "external-set lines: $v"
  case "$v" in
    PASS*) ;;
    EXT_FAIL*) say "STEP7_END = $v"; echo "$v ($(date -u +%FT%TZ); $E/ext_read_g6.json, $R12OUT; R7-2: S_g5 stays)" > $END; status "${v:0:200}"; exit 0 ;;
    *) fail "the lines could not be read: $v" ;;
  esac
  v=$(ck combined-input --r12 $R12OUT)
  say "combined estimator input (d_ext, se_ext): $v"
  [ "${v%% *}" = OK ] || fail "r12_g7.json's combined_input: $v"
  run $L/combined_check_inputs.log env CUDA_VISIBLE_DEVICES= $PY -I -B $D/combined_g7.py --reading $READ7 --r12 $R12OUT --check-inputs \
    || fail "combined_g7.py --check-inputs ($L/combined_check_inputs.log)"
  say "combined_g7.py --check-inputs: $(tail -1 $L/combined_check_inputs.log | cut -c1-300) (T is NOT computed here: the main session runs combined_g7.py once)"
}

step6() {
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
  run $L/nb_diff.log $PY -I -B $D5/nb_diff_g5.py --old-dir $V54 --new-dir $BUILD --repo $R --commit $head \
    --expect-changed submission/gl_arm.py=$GL_ARM_SHA --expect-changed submission/v3.py=$V3_SHA \
    --old-slug chronoscop/casmi-v3-s3t17c-nn-gl --new-slug chronoscop/$SLUG --out $KG/notebook_diff.json \
    || fail "nb_diff_g5.py: the notebook differs from version 54 beyond the expected ($KG/notebook_diff.json)"
  [ $MODE = run ] && say "notebook: $BUILD/kaggle_submission.ipynb $(sha $BUILD/kaggle_submission.ipynb | cut -c1-16); diff against version 54 passes"
  nbsha=$([ -f $BUILD/kaggle_submission.ipynb ] && sha $BUILD/kaggle_submission.ipynb)
  if [ $MODE = run ] && [ "$(cat $KG/local_nb_smoke/exit_code 2> /dev/null)" = 0 ] && [ "$(cat $KG/local_nb_smoke/notebook_sha256.txt 2> /dev/null)" = "$nbsha" ]; then
    say "local notebook smoke: done earlier for this notebook"
  else
    prio_acquire "S_g7 local notebook smoke"
    admit "local notebook smoke" 16 15
    gpu_lock "local notebook smoke" 10000
    status "local notebook smoke running"
    run $L/local_nb_smoke.out bash $D5/local_nb_smoke_g5.sh $BUILD/kaggle_submission.ipynb $NEW $SLUG $KG/local_nb_smoke
    rc=$?
    gpu_unlock
    if [ $MODE = run ]; then
      say "local notebook smoke: exit $rc ($(tail -2 $KG/local_nb_smoke/smoke.log 2> /dev/null | tr '\n' ' ' | cut -c1-300))"
      [ $rc = 0 ] || fail "local_nb_smoke_g5.sh exit $rc ($KG/local_nb_smoke)"
      echo "$nbsha" > $KG/local_nb_smoke/notebook_sha256.txt
    fi
  fi
  prio_drop
  run $L/nb_smoke_compare.log env CUDA_VISIBLE_DEVICES= $PY $KAG/smoke_compare.py --run $KG/local_nb_smoke \
    --log $KG/local_nb_smoke/notebook.log --ref-gl $DG/SK_g7 --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime \
    --ref-kaggle outputs/kaggle_v54 --embedded-sha $KG/local_nb_smoke/embedded_pkg_sha256.txt --commit $head \
    --out $KG/local_nb_smoke_compare.json || fail "smoke_compare.py on the local notebook smoke ($KG/local_nb_smoke_compare.json)"
  check $KG local_nb_smoke run $KG/local_nb_smoke --expect a_prime --threshold 0.8 || fail "check_gate_gl.py on the local notebook smoke"
  run $L/bundle_upload_check.log $PY -I -B $D5/bundle_upload_check_g5.py --bundle $NEW --dataset-id chronoscop/$SLUG \
    --json-sha "$( [ $MODE = run ] && jget $P/bundle_check7.json casmi_bundle_json_sha256 || echo '<bundle_check7.json casmi_bundle_json_sha256>')" \
    --out $KG/bundle_upload_check.json || fail "bundle_upload_check_g5.py ($KG/bundle_upload_check.json)"
  run $L/kaggle_plan.log $PY -I -B $D/kaggle_plan_g7.py --commit $head --out $P/kaggle_plan_g7.md || fail "kaggle_plan_g7.py ($L/kaggle_plan.log)"
  [ $MODE = check ] && return 0
  say "STEP7_END = READY_FOR_KAGGLE COMBINED_PENDING (notebook $nbsha, bundle json $(jget $P/bundle_check7.json casmi_bundle_json_sha256), deploy7 $head; plan $P/kaggle_plan_g7.md)"
  echo "READY_FOR_KAGGLE $(date -u +%FT%TZ) notebook $nbsha bundle_json $(jget $P/bundle_check7.json casmi_bundle_json_sha256) deploy7 $head plan $P/kaggle_plan_g7.md COMBINED_PENDING (the main session: combined_g7.py once)" > $END
  status "READY_FOR_KAGGLE (combined estimator pending)"
}

# ---------------------------------------------------------------- main
on_exit() {
  local rc=$?
  gpu_unlock
  prio_drop
  if [ $SIG = 1 ] && [ ! -f $END ]; then echo "FAIL signal (step $CUR; $(date -u +%FT%TZ))" > $END; status "stopped by a signal"; fi
  say "driver exit (rc $rc, step $CUR)"
}
steps() { step1; step2a; step2b; step2c; step3; step4; step5; step6; }
main() {
  cd $R || exit 1
  local a pre
  for a in "$@"; do
    case "$a" in
      --check) MODE=check ;;
      --wait-door) WAITDOOR=1 ;;
      *) echo "usage: s7_step3.sh [--check | --wait-door]" >&2; exit 2 ;;
    esac
  done
  mkdir -p $L
  if [ $MODE = check ]; then
    {
      echo "s7_step3.sh --check ($(date -u +%FT%TZ) | $(az) AZ; this file $(sha $ME))"
      prechecks; pre=$?
      step0; echo; echo "== after the door: the S_g7 pipeline's records"; postdoor > /dev/null 2>&1 && echo "    records: present" \
        || echo "    records: not yet (model records, hot views (91 features), input records: required after the door)"
      table_shas || true
      nets_recipe_args
      steps
      echo; echo "pre-checks: $([ $pre = 0 ] && echo pass || echo FAIL); command checks: $([ $CHECK_BAD = 0 ] && echo pass || echo FAIL)"
      [ $pre = 0 ] && [ $CHECK_BAD = 0 ]
    } 2>&1 | tee $S7/check.txt
    exit ${PIPESTATUS[0]}
  fi
  exec 7> $S7/driver.lock
  flock -n 7 || { echo "$S7/driver.lock is held: another s7_step3.sh, or a child of an earlier one still running (fuser -v $S7/driver.lock)"; exit 3; }
  echo $$ > $S7/driver.pid
  trap on_exit EXIT
  trap 'say "signal: exiting"; SIG=1; exit 143' TERM INT HUP
  if [ -f $END ]; then
    say "previous STEP7_END: $(cat $END) (moved to $S7/STEP7_END.$(date -u +%Y%m%dT%H%M%SZ))"
    mv $END $S7/STEP7_END.$(date -u +%Y%m%dT%H%M%SZ)
  fi
  say "driver PID $$ start (PGID $(ps -o pgid= -p $$ | tr -d ' '), PPID $PPID; wait-door $WAITDOOR); s7_step3.sh $(sha $ME); deploy7 $(git -C $W rev-parse --short HEAD); main $(git -C $R rev-parse --short HEAD)"
  printf 'S7_RUN=%s\nS7_INPUT_RECORD=%s\nS7_RAM_INPUTS=%s\nS7_HOT=%s\nS7_READER=%s\nS7_READER_SHA=%s\nS7_READER_CLASS=%s\nS7_ARM=%s\nS7_LINE6=%s\n' \
    "$S7R" "$INREC" "$S7INP" "$HOT7" "$READER" "$READER_SHA" "$READER_CLASS" "$ARM" "$LINE6" > $S7/config.txt
  if [ $WAITDOOR = 1 ]; then status "pre-checks (before waiting for the door)"; prechecks || fail "pre-checks (see $LOG)"; fi
  step0
  status "pre-checks"
  prechecks || fail "pre-checks (see $LOG)"
  postdoor || fail "the S_g7 pipeline's records (see $LOG)"
  steps
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
