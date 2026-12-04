#!/bin/bash
# GNN-long step 2 (registration runs/probes/gnnlong/registration_5fold.md sha256 622f7cae..., section 5; appendix D), part 1 of the
# chain: the final models of S's four ranker groups, trained on every fold's rows (dev = every fold's nested dev rows, never a CV
# fold metric). SPECULATIVE PREPARATION: written and started before the five-fold CV reading of S; nothing here reads a rank table,
# a fold model's out-of-fold score or any CV metric (appendix D, section D.0). If the arm closes, every product is deleted.
#   nets   NMS / NCS finals: scripts/train_nn_rankers.py (the main tree, sha 48850173...) with A'_NL's 24-epoch finals command
#          (runs/probes/nnrlong/step2/code/.../chain.sh step A: --final --folds "" --epochs 24) with only --base-dumps (the S inputs
#          $BASE_S = runs/probes/gnnlong/5fold/s2/inputs/base_f0-4, read-only) and --out-root changed; table M2 then C, seeds 0, 1, 2;
#          8 threads; under /tmp/casmi_gpu.lock (held per table)
#   trees  HS / HCS finals: scripts/train_c_rankers.py --config hot --arm base|C --seed s --final --folds "" --threads 27 (the
#          incumbent finals' command, docs/reproduce.md section 9, the command whose seed 0 reproduced HOT_0's final.txt bit for bit)
#          on $BASE_S; CPU only
#   control  the incumbent recipe's check and T2 reference: train_c_rankers.py --config hot --arm base --seed 1|2 --final --folds ""
#          on the production inputs (runs/repro_x17c/base_f0-4) -> its final.txt is compared with the bundle's m3_model_1.txt /
#          m3_model_2.txt (report) and its final dev_map25 is H's seed 1 / 2 T2 reference (the train_m3 runs did not record it)
# Every process under scripts/probes/ext_v2/guard.py (100 GB total_rss: kills only its own tree); a process starts only with
# total_rss < 55 GiB (trees) / 70 GiB (nets) and >= 11 GB free disk. Re-runnable: finished models are skipped (final.pt / final.txt).
# Writes runs/probes/gnnlong/step2/logs/finals.log and the marker runs/probes/gnnlong/step2/logs/FINALS_DONE (or FINALS_FAILED).
#     setsid nohup bash <snapshot>/scripts/probes/gnnlong_step2/finals.sh > runs/probes/gnnlong/step2/logs/finals.out 2>&1 < /dev/null &
# Clean-clone parameters (2026-12-04; defaults = the original run, which ran this script from a snapshot folder against the main
# checkout /root/Enveda-CASMI-2026 at 5b45970). The three sha256 pins below are main 5b45970's training scripts: run it from a
# checkout of branch gnnlong5f (main 5b45970 + the GNN-long probe scripts), where they hold, not from gnnlong-step2 (popkey's
# train_m3.py, whose changes are the opt-in --popularity-alias only, has another sha256).
#   CASMI_REPO  the checkout (default: the one holding this script); CASMI_PY the interpreter (default $CASMI_REPO/.venv/bin/python)
#   GL_STEP2_DIR  output folder (default runs/probes/gnnlong/step2: logs/, finals/{nets,trees,control})
#   GL_S_INPUTS   the S input folder (default runs/probes/gnnlong/5fold/s2/inputs: base_f<k>/inputs.parquet, s2_swap_inputs.py's output)
#   GL_CHECK_INPUT_SHA=0  skips the S inputs' sha256 pins (inputs rebuilt from retrained GNN-long fold models)
#   GL_CONTROL=0  skips the control trees (H seeds 1 / 2 on the production inputs: a check, not part of the bundle)
#   GL_GUARD      the memory guard (default scripts/probes/ext_v2/guard.py; cgroup v1); GL_GUARD=none runs without it (no number changes)
#   CASMI_GPU_LOCK  the GPU lock file (default /tmp/casmi_gpu.lock)
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}
cd $REPO || exit 1
S2=${GL_STEP2_DIR:-runs/probes/gnnlong/step2}
L=$S2/logs
F=$S2/finals
mkdir -p $L $F/nets $F/trees $F/control
PY=${CASMI_PY:-$REPO/.venv/bin/python}
GUARD=${GL_GUARD:-$REPO/scripts/probes/ext_v2/guard.py}
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
SIN=${GL_S_INPUTS:-runs/probes/gnnlong/5fold/s2/inputs}
guard() {   # guard <record.json>: the guard's command prefix (100 GB total_rss), empty with GL_GUARD=none
  [ "$GUARD" = none ] || echo "$PY -u $GUARD $1 100 --"
}
GIB=$((1024*1024*1024))
HOT=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE_S=$(echo $SIN/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
BASE_P=$(echo runs/repro_x17c/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
NN_SHA=48850173343619cf4ebfeea3738ff1faad90d4ae9169ba18a06883b2ca8af89f   # scripts/train_nn_rankers.py (main 5b45970; S's fold nets)
CR_SHA=7cb4b3f37eecc2d60d210a6d96d52bd4fa5e16fa0e5212b84176546b346fc8ab   # scripts/train_c_rankers.py (main 5b45970; S's fold trees)
M3_SHA=caeea0155c05733fd68d2e1cf2ddf5afeac852981edb48bb61eb36b7cc29859a   # scripts/train_m3.py (main 5b45970)
# the S inputs (appendix C section C.5, gate G-b) and the production inputs, read-only
declare -A IN_SHA=([0]=e5079c8ccd181a62caad5a8173634110fbe63401c4eb28910c5914aa3ecdb732 [1]=7c8c1685abb1faaa7fe63fbf7144a25879762e90681fbcdbeef543b78255b8e7
                   [2]=489ca1ce800548ab223df29c7f4049b5ef3127dbf8db54badba2e078957d880d [3]=949f7908c395f99b08e26858d95eef3274bf24efd79585dc43b30c8c0a9db362
                   [4]=682248ef923552c2581682139dcc7d65eb14b19cb350e7439ec4aba9a467b52a)

log() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L/finals.log; }
fail() { log "FINALS_FAILED: $*"; touch $L/FINALS_FAILED; exit 1; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
admit() {   # admit <name> <GiB>: wait until total_rss < <GiB> and >= 11 GB free disk
  local n=0
  while [ "$(rss)" -ge $(($2*GIB)) ] || [ "$(free_gb)" -lt 11 ]; do
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (total_rss $(( $(rss) / GIB )) GiB, disk $(free_gb) GB free)"
    n=$((n + 1)); sleep 30
  done
}

rm -f $L/FINALS_FAILED
echo $$ > $L/finals.pid
log "finals start: PID $$, session $(ps -o sid= -p $$ | tr -d ' '), HEAD $(git rev-parse --short HEAD), disk $(free_gb) GB free, total_rss $(( $(rss) / GIB )) GiB"
[ "$(sha256sum scripts/train_nn_rankers.py | cut -d' ' -f1)" = "$NN_SHA" ] || fail "scripts/train_nn_rankers.py is not main 5b45970's"
[ "$(sha256sum scripts/train_c_rankers.py | cut -d' ' -f1)" = "$CR_SHA" ] || fail "scripts/train_c_rankers.py is not main 5b45970's"
[ "$(sha256sum scripts/train_m3.py | cut -d' ' -f1)" = "$M3_SHA" ] || fail "scripts/train_m3.py is not main 5b45970's"
[ -z "$(git status --porcelain --untracked-files=no -- src scripts/train_nn_rankers.py scripts/train_c_rankers.py scripts/train_m3.py scripts/run_cv.py)" ] \
  || fail "the main tree's src / training scripts have tracked changes"
if [ ! -f $L/inputs_sha.ok ] && [ "${GL_CHECK_INPUT_SHA:-1}" != 0 ]; then
  for k in 0 1 2 3 4; do
    h=$(sha256sum $SIN/base_f$k/inputs.parquet | cut -d' ' -f1)
    [ "$h" = "${IN_SHA[$k]}" ] || fail "S input fold $k sha256 $h differs from appendix C.5"
  done
  touch $L/inputs_sha.ok
  log "S inputs: the five sha256 equal appendix C.5"
fi

# ---- nets (GPU lock per table)
for T in M2 C; do
  if [ -f $F/nets/${T}_s0/final.pt ] && [ -f $F/nets/${T}_s1/final.pt ] && [ -f $F/nets/${T}_s2/final.pt ]; then log "nets $T: done earlier"; continue; fi
  ok=0
  for try in 1 2 3; do
    admit nets_$T 70
    log "nets $T: start (try $try; total_rss $(( $(rss) / GIB )) GiB); waiting for the GPU lock"
    flock $LOCK env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$REPO/src \
      $(guard $L/guard_nets_$T.json) \
      $PY -u scripts/train_nn_rankers.py --table $T --seeds 0,1,2 --final --folds "" --epochs 24 --hot-runs $HOT --m1-run $M1 \
      --base-dumps $BASE_S --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $F/nets \
      >> $L/nets_$T.log 2>&1
    rc=$?
    log "nets $T: exit $rc"
    if [ $rc = 0 ] && [ -f $F/nets/${T}_s2/final.pt ]; then ok=1; break; fi
  done
  [ $ok = 1 ] || fail "nets $T failed three times"
done

# ---- trees: S (HS, HCS), then the control (H seeds 1, 2 on the production inputs)
tree() {   # tree <out-root> <arm> <seed> <base dumps>
  local root=$1 arm=$2 s=$3 base=$4 d=$1/hot_$2_s$3
  [ -f $d/final.txt ] && { log "tree $d: done earlier"; return 0; }
  local cargs=""
  [ "$arm" = "C" ] && cargs="--c-dumps $CD"
  local try
  for try in 1 2; do
    admit tree_${arm}_$s 55
    log "tree $d: start (try $try; total_rss $(( $(rss) / GIB )) GiB, disk $(free_gb) GB free)"
    PYTHONPATH=$REPO/src $(guard $L/guard_tree_$(basename $root)_${arm}_s$s.json) \
      $PY -u scripts/train_c_rankers.py --config hot --arm $arm --seed $s --final --folds "" --threads 27 --hot-runs $HOT \
      --m1-run $M1 --base-dumps $base $cargs --out-root $root >> $L/tree_$(basename $root)_${arm}_s$s.log 2>&1
    local rc=$?
    log "tree $d: exit $rc"
    [ $rc = 0 ] && [ -f $d/final.txt ] && return 0
  done
  return 1
}
for run in base:0 base:1 base:2 C:0 C:1 C:2; do
  tree $F/trees ${run%:*} ${run#*:} $BASE_S || fail "tree $F/trees hot_${run%:*}_s${run#*:} failed twice"
done
log "S finals: 6 nets + 6 trees done"
if [ "${GL_CONTROL:-1}" != 0 ]; then
  for s in 1 2; do
    tree $F/control base $s $BASE_P || fail "control tree hot_base_s$s failed twice"
  done
fi
log "FINALS_DONE"
touch $L/FINALS_DONE
