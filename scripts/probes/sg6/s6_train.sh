#!/bin/bash
# S_g6 driver (registration runs/probes/tune1206/registration.md section 3; appendix D): the replacing family's runs and gates, S_g6's
# input tables, four groups, rank tables, gates, the reader's formal dry runs. Re-runnable: every finished piece is skipped (assembled runs,
# path / residual gates, input tables, tree fold models, network tables, built folds, gates, dry runs).
#   usage: s6_train.sh --mlp <MLP-star arm | -> --gnn <GNN-star arm | -> [--nets-recipe R0..R5] [--check]
#   (the arms that passed the fresh-fold gate; "-" = that family is not replaced; one S_g6 per run directory runs/probes/sg6/s2)
#  0. checks: the registration's frozen prefix and sha256 file; pins6.sha256 (this branch's scripts, S_g5's / S_g4's / S_g's pinned scripts,
#     the training code, the archives and records the pipeline reads); arms = runs/probes/sg6/s2/arms.json (written at the first start).
#  1. assemble (CPU, ~1 min): s6_assemble.py per replaced family -> s2/cv/<fam>_<arm> (coverage + lineage gates).
#  2. GPU segment (~20-40 min; /tmp/casmi_gpu_priority claimed when free, then /tmp/casmi_gpu.lock; both released at its end and on every
#     failure path): per replaced family, forward_cv_dev.py (RA_DEVICE=cuda) path run (--sample-queries 40 --base <assembled>) ->
#     s6_gate_res.py --path (Q4 alone failing: the same command once more -> --r1) -> path runs deleted after the pass; residual run
#     (res_low, --generated-queries --base <assembled>) -> s6_gate_res.py --residual.
#  3. input tables (CPU, ~5 min per fold): s6_inputs.py --fold k -> /dev/shm/casmi_sg6/inputs/base_f<k> (E5 / H1 / H2 / H3).
#  4. trees (CPU, ~70-75 min per fold at 27 threads, S_g5's measurement; ~6 h): H6 / HC6 = scripts/train_c_rankers.py --config hot --arm
#     base|C --seed s --folds k --threads 27 --hot-runs <S_g5's hot85 views> --base-dumps <S_g6's tables> [--c-dumps] --out-root
#     /dev/shm/casmi_sg6/models/rankers (S_g5's command with only --base-dumps and --out-root changed); fold-major.
#  5. networks (GPU, ~1.5 h): scripts/train_nn_rankers.py --table M2 then C, seeds 0,1,2, folds 0-4, 24 epochs, OMP 8 (S_g5's command with
#     only --base-dumps and --out-root changed); strip_test_key.py on history.json after each table. TRAIN6_END.
#     --nets-recipe R1..R5 (registration section 3: a network recipe that passed NNRREG rides into S_g6): this branch's byte copy of
#     NNRREG's train_nn_rankers_reg.py (sha256 060c8b91...) with that arm's arguments (runs/probes/nnrreg nr_driver.sh): R1 --weight-decay
#     0.01; R2 --dropout 0.3; R3 --hidden 1024 --dropout 0.3; R4 --ema-decay 0.999; R5 --epochs 36 --hidden 1024 --dropout 0.3
#     --weight-decay 0.01 --ema-decay 0.999 (R0 = the production command); recorded in runs/probes/sg6/s2/nets_recipe.json at the first
#     start, later starts must give the same; build_s6.py's G-c6 lets exactly the recipe's keys differ and checks their values.
#  6. rank tables (~3 h): waits for appendix D with build_s6.py's, read_s6.py's and g6c.py's sha256; the input tables re-checked (rebuilt
#     when RAM was cleared); the priority file claimed when free and held to RANKS_DONE / RANKS_FAIL (the builds take the GPU lock per
#     network call, as S_g5's); build_s6.py --stage build per fold (12 threads, two folds at a time) -> --stage gates -> the reader's two
#     formal dry runs (S_g6 := the build's S_g columns, kind sg; S_g6 := S_g5's tables, kind s5; both need S_g5's RANKS_DONE and its
#     reading) -> RANKS_DONE (or RANKS_FAIL <reason>); then the models' small records to s2/model_records and the RAM input tables deleted.
# Resources: a process starts only when cgroup (total_rss + total_shmem) + its reserve <= 115 GB (reserves from measured peaks: assemble 5
# (4.0), path MLP 40 (34.8) / GNN 20, residual 15 (MLP 11.6, GNN 5.6 with 4 workers), gates 6 (1.5), inputs 12 (9.9), trees 50 (smoke 46.6),
# networks 30 (not measured here), build 40 (S_g5 ~37), build gates 10, dry run 8 (6.1) GB; CPU-run smokes), and, for trees and
# builds, total_rss < 80 GiB (S_g5's rule); free disk >= 10 GB (+1 GB for the score runs). The S_g5 build (TREES_DONE without RANKS_*) is
# waited for before any start. Deadlines: training starts 12-08 08:00 AZ (15:00Z); rank tables 12-08 16:00 AZ (23:00Z).
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-sg6/scripts/probes/sg6/s6_train.sh --mlp <arm|-> --gnn <arm|-> \
#       >> runs/probes/sg6/s2/logs/train6.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
HERE=/root/wt-sg6/scripts/probes/sg6
PY=$R/.venv/bin/python
P6=$R/runs/probes/sg6
S2=$P6/s2
L=$S2/logs
LOCK=/tmp/casmi_gpu.lock
PRIO=/tmp/casmi_gpu_priority
GIB=$((1024*1024*1024))
MEM_LIMIT_GB=115
DISK_MIN=11000000000
RSS_MAX=$((80*GIB))
SHM=/dev/shm/casmi_sg6
RK=$SHM/models/rankers
NT=$SHM/models/nets
HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z,runs/probes/ffadd/s2/hot85/m3_20261025T092355Z,runs/probes/ffadd/s2/hot85/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
PCX=runs/pcx_20261014T172314Z
GEN=runs/gen_20261020T084817Z
RES_LOW=runs/probes/c_strict/work/batch/res_low
BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
TREE_THREADS=27
TRAIN_DEADLINE=$(date -u -d '2026-12-08T15:00:00Z' +%s)
RANK_DEADLINE=$(date -u -d '2026-12-08T23:00:00Z' +%s)
S5LOG=$R/runs/probes/ffadd/s2/logs/train2.log
MLPA=""; GNNA=""; MODE=run; NR=R0
while [ $# -gt 0 ]; do
  case "$1" in
    --mlp) MLPA=${2:-}; shift 2 ;;
    --gnn) GNNA=${2:-}; shift 2 ;;
    --nets-recipe) NR=${2:-}; shift 2 ;;
    --check) MODE=check; shift ;;
    *) echo "usage: s6_train.sh --mlp <arm|-> --gnn <arm|-> [--nets-recipe R0..R5] [--check]" >&2; exit 2 ;;
  esac
done
case "$MLPA" in -|MS1|MB5|ML48|MD0|MC|MS2|MS3) ;; *) echo "--mlp: one of MS1 MB5 ML48 MD0 MC MS2 MS3 or -" >&2; exit 2 ;; esac
case "$GNNA" in -|GC1|GC3|GC2|GC4) ;; *) echo "--gnn: one of GC1 GC3 GC2 GC4 or -" >&2; exit 2 ;; esac
[ "$MLPA$GNNA" != "--" ] || { echo "no family replaced: S_g6 does not exist" >&2; exit 2; }
case "$NR" in
  R0) NTRAINER=scripts/train_nn_rankers.py; NARGS="--epochs 24" ;;
  R1) NTRAINER=$HERE/train_nn_rankers_reg.py; NARGS="--epochs 24 --weight-decay 0.01" ;;
  R2) NTRAINER=$HERE/train_nn_rankers_reg.py; NARGS="--epochs 24 --dropout 0.3" ;;
  R3) NTRAINER=$HERE/train_nn_rankers_reg.py; NARGS="--epochs 24 --hidden 1024 --dropout 0.3" ;;
  R4) NTRAINER=$HERE/train_nn_rankers_reg.py; NARGS="--epochs 24 --ema-decay 0.999" ;;
  R5) NTRAINER=$HERE/train_nn_rankers_reg.py; NARGS="--epochs 36 --hidden 1024 --dropout 0.3 --weight-decay 0.01 --ema-decay 0.999" ;;
  *) echo "--nets-recipe: R0..R5" >&2; exit 2 ;;
esac
ARGS="--tag s2 --mlp $MLPA --gnn $GNNA"
FAMS=""; [ "$MLPA" != - ] && FAMS="mlp"; [ "$GNNA" != - ] && FAMS="$FAMS gnn"
arm_of() { if [ "$1" = mlp ]; then echo $MLPA; else echo $GNNA; fi; }
cd $R || exit 1
log() { mkdir -p $L; echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/train6.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
shmem() { awk '/^total_shmem /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
mem_gb() { echo $(( ($(rss) + $(shmem)) / 1000000000 )); }
free_disk() { df --output=avail -B1 / | tail -1; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 | tr -dc 0-9; }
now() { date -u +%s; }
ok_json() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1" 2>/dev/null; }
del_note() { printf '%s S_g6 (s6_train.sh) deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $R/deletions.log; }
res_line() { echo "total_rss $(( $(rss) / GIB )) GiB, shmem $(( $(shmem) / GIB )) GiB, free disk $(( $(free_disk) / 1000000000 )) GB"; }
pins_ok() { (cd / && sha256sum --quiet -c $HERE/pins6.sha256) >> $L/train6.log 2>&1 && $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g6c as Q
sys.exit(0 if Q.registration_ok() else 1)
PYEOF
}
appendix_d_ok() {
  $PY -I - "$HERE" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g6c as Q
sys.exit(0 if Q.appendix_d_pins(Q.HERE / "build_s6.py", Q.HERE / "read_s6.py", Q.HERE / "g6c.py") else 1)
PYEOF
}
sg5_build_on() { [ -f $S5LOG ] && grep -q TREES_DONE $S5LOG && [ ! -f $R/runs/probes/ffadd/s2/RANKS_DONE ] && [ ! -f $R/runs/probes/ffadd/s2/RANKS_FAIL ]; }

if [ $MODE = check ]; then
  echo "arms: mlp=$MLPA gnn=$GNNA; families replaced:$FAMS; network recipe $NR ($NTRAINER $NARGS)"
  (cd / && sha256sum --quiet -c $HERE/pins6.sha256) && echo "pins6: all ok" || echo "pins6: MISMATCH"
  $PY -I - "$HERE" "$MLPA" "$GNNA" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import g6c as Q
print("registration ok:", Q.registration_ok(), "| appendix D pins:", Q.appendix_d_pins(Q.HERE / "build_s6.py", Q.HERE / "read_s6.py", Q.HERE / "g6c.py"))
for fam, arm in (("mlp", sys.argv[2]), ("gnn", sys.argv[3])):
    if arm == "-":
        continue
    src = Q.fold_sources(fam, arm)
    for k, s in src.items():
        d = s["dir"]
        st = "scored" if (d / "scores.parquet").is_file() and (d / "provenance.json").is_file() else "NOT SCORED"
        pr = Q.read_json(d / "probe.json").get("accept") if (d / "probe.json").is_file() else None
        print(f"  {fam} {arm} fold {k}: {st}; probe accept {pr}; model {s['model']}")
    if all((s["dir"] / "provenance.json").is_file() for s in src.values()):
        print(f"  {fam} --models {Q.models_arg(fam, arm)[0]}")
PYEOF
  echo "trees: train_c_rankers.py --config hot --arm base|C --seed s --folds k --threads $TREE_THREADS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE [--c-dumps $CD] --out-root $RK"
  echo "nets: $NTRAINER --table M2|C --seeds 0,1,2 --folds 0,1,2,3,4 $NARGS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT"
  echo "state: $(ls $S2 2>/dev/null | tr '\n' ' ')"
  exit 0
fi

mkdir -p $L $S2/gates $S2/runs $RK $NT
if [ -f $L/train6.pid ]; then o=$(cat $L/train6.pid); if [ "$o" != $$ ] && kill -0 $o 2> /dev/null && grep -q s6_train.sh /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $L/train6.pid
NRREC="{\"recipe\": \"$NR\", \"trainer\": \"$NTRAINER\", \"args\": \"$NARGS\"}"
if [ -f $S2/nets_recipe.json ]; then
  [ "$(cat $S2/nets_recipe.json)" = "$NRREC" ] || { echo "$S2/nets_recipe.json holds $(cat $S2/nets_recipe.json), this start gives $NRREC" >&2; exit 2; }
else echo "$NRREC" > $S2/nets_recipe.json; fi
END=$S2/TRAIN6_END
PRIO_MINE=0
HELD=0
own_prio() { [ -f $PRIO ] && grep -q "^S_g6 driver PID $$ " $PRIO 2> /dev/null; }
prio_claim() { ( set -o noclobber; echo "S_g6 driver PID $$ ($(date -u +%FT%TZ)): $1" > $PRIO ) 2> /dev/null && { PRIO_MINE=1; log "priority file claimed ($1)"; return 0; }; return 1; }
prio_drop() { if own_prio; then rm -f $PRIO; log "priority file removed"; fi; PRIO_MINE=0; }
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
cleanup() { release_gpu; prio_drop; }
trap cleanup EXIT
trap 'log "driver got a signal; exiting (the EXIT trap releases the lock and removes our priority file)"; exit 143' TERM INT HUP
tfail() { log "S6_TRAIN_FAIL $*"; echo "S6_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; cleanup; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $S2/RANKS_FAIL; cleanup; exit 1; }
wait_room() {   # $1 what, $2 reserve GB, $3 1 = also total_rss < 80 GiB, $4 deadline (epoch); waits for memory, disk and S_g5's build
  local n=0 r f
  while true; do
    [ $(now) -ge $4 ] && return 99
    r=$(rss); f=$(free_disk)
    if ! sg5_build_on && [ $(( $(mem_gb) + $2 )) -le $MEM_LIMIT_GB ] && [ "$f" -ge $DISK_MIN ] && { [ "$3" = 0 ] || [ "$r" -lt $RSS_MAX ]; }; then return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (reserve $2 GB; $(res_line); S_g5 build on: $(sg5_build_on && echo yes || echo no))"
    n=$((n + 1)); sleep 30
  done
}
need_room() { wait_room "$1" $2 ${3:-0} $TRAIN_DEADLINE || tfail "time: $1 had not started by 12-08 08:00 AZ"; }
acquire_gpu() {   # $1 what: no S_g5 build running (its builds take the lock per network call), the priority file (claimed when free),
  local n=0 u     # then the lock (blocking, 10-minute slices)
  while sg5_build_on; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: S_g5's build still on at 12-08 08:00 AZ ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for S_g5's build to end before taking the GPU"
    n=$((n + 1)); sleep 30
  done
  n=0
  until prio_claim "$1"; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: the priority file was not free by 12-08 08:00 AZ ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
  exec 9> $LOCK
  n=0
  until flock -w 600 9; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: the GPU lock was not free by 12-08 08:00 AZ ($1)"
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
run_dir_of() { grep "Run directory:" $1 | tail -1 | awk '{print $3}'; }
models_of() { $PY -I -c "import sys,json; print(','.join(f'{k}={v}' for k, v in json.load(open(sys.argv[1]))['models'].items()))" $S2/cv/$1_$(arm_of $1)/config.json; }
fcv() {   # $1 log name, then forward_cv_dev.py's arguments
  local lg=$1; shift
  env RA_DEVICE=cuda CASMI_RUNS_DIR=$S2/runs PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $HERE/treepeak.py --out $L/peak_$lg.json -- $PY -u $HERE/forward_cv_dev.py "$@" \
    > $L/$lg.log 2>&1 < /dev/null
}

log "driver start PID $$; branch sg6 $(git -C $HERE rev-parse --short HEAD) (dirty tracked files: $(git -C $HERE status --porcelain --untracked-files=no | wc -l)); s6_train.sh $(sha256sum $0 | cut -c1-16); arms mlp=$MLPA gnn=$GNNA; network recipe $NR"
pins_ok || tfail "pins6.sha256 / registration"
log "pins ok ($(grep -c . $HERE/pins6.sha256) files); registration ok"

# ---- 1-5: training side
train_side() {
  local fam arm k rc RA RB RR run s d cargs tries T need_gpu=0
  # 1. assemble
  for fam in $FAMS; do
    arm=$(arm_of $fam)
    if ok_json $S2/cv/${fam}_$arm/coverage.json; then continue; fi
    need_room "assemble $fam" 5
    $PY -I $HERE/s6_assemble.py $ARGS --family $fam >> $L/assemble.log 2>&1 || tfail "assembly of $fam $arm (logs/assemble.log)"
    log "assembled $fam $arm: $(tail -1 $L/assemble.log | cut -c1-200)"
  done
  # 2. GPU segment: path and residual runs
  for fam in $FAMS; do ok_json $S2/gates/res_$fam.json || need_gpu=1; done
  if [ $need_gpu = 1 ]; then
    need_room "GPU segment (memory first, then the GPU)" $([ "$MLPA" != - ] && echo 40 || echo 20)
    acquire_gpu "S_g6 path / residual runs ($FAMS)"
    for fam in $FAMS; do
      arm=$(arm_of $fam); CV=$S2/cv/${fam}_$arm; MODELS=$(models_of $fam)
      local pres=20; [ $fam = mlp ] && pres=40
      if ! ok_json $S2/gates/path_$fam.json; then
        need_room "path run A $fam" $pres
        log "path run A $fam: forward_cv_dev.py --models $MODELS --workers 8 --pubchem-run $PCX --generated-run $GEN --sample-queries 40 --base $CV"
        fcv path_${fam}_A --models $MODELS --workers 8 --pubchem-run $PCX --generated-run $GEN --sample-queries 40 --base $CV
        rc=$?; RA=$(run_dir_of $L/path_${fam}_A.log)
        { [ $rc -eq 0 ] && [ -n "$RA" ]; } || tfail "path run A $fam rc=$rc (logs/path_${fam}_A.log)"
        need_room "path gate $fam" 6
        if $PY -I $HERE/s6_gate_res.py $ARGS --path $fam $RA >> $L/path_gate_$fam.log 2>&1; then
          log "path gate $fam passed (run A $RA)"
        else
          $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('q4_only_failure') else 1)" $S2/gates/path_$fam.json \
            || tfail "path gate $fam failed beyond Q4 (run kept: $RA; gates/path_$fam.json)"
          log "path gate $fam failed through Q4 alone: run B of the same command, then the R1-form rule"
          need_room "path run B $fam" $pres
          fcv path_${fam}_B --models $MODELS --workers 8 --pubchem-run $PCX --generated-run $GEN --sample-queries 40 --base $CV
          rc=$?; RB=$(run_dir_of $L/path_${fam}_B.log)
          { [ $rc -eq 0 ] && [ -n "$RB" ]; } || tfail "path run B $fam rc=$rc (logs/path_${fam}_B.log)"
          $PY -I $HERE/s6_gate_res.py $ARGS --r1 $fam $RA $RB >> $L/path_gate_$fam.log 2>&1 || tfail "path gate $fam, R1 form, failed (runs kept: $RA $RB)"
          log "path gate $fam passed in the R1 form ($RA, $RB)"
          sz=$(du -sh $RB | cut -f1); rm -rf $RB && del_note $RB "$sz: S_g6 path run B ($fam), gate passed in the R1 form (gates/path_$fam.json); regenerable"
        fi
        sz=$(du -sh $RA | cut -f1); rm -rf $RA && del_note $RA "$sz: S_g6 path run ($fam, 40 queries per fold, --base mode), gate passed (gates/path_$fam.json); regenerable"
      fi
      if ! ok_json $S2/gates/res_$fam.json; then
        need_room "residual run $fam" 15
        log "residual run $fam: forward_cv_dev.py --models $MODELS --workers 8 --pubchem-run $PCX --generated-run $RES_LOW --generated-queries --base $CV"
        fcv residual_$fam --models $MODELS --workers 8 --pubchem-run $PCX --generated-run $RES_LOW --generated-queries --base $CV
        rc=$?; RR=$(run_dir_of $L/residual_$fam.log)
        { [ $rc -eq 0 ] && [ -n "$RR" ]; } || tfail "residual run $fam rc=$rc (logs/residual_$fam.log)"
        need_room "residual gate $fam" 6
        $PY -I $HERE/s6_gate_res.py $ARGS --residual $fam $RR >> $L/residual_gate_$fam.log 2>&1 || tfail "residual gate $fam ($RR; logs/residual_gate_$fam.log)"
        log "residual gate $fam passed ($RR)"
      fi
    done
    release_gpu; prio_drop
    log "GPU segment (path / residual) done"
  fi
  # 3. input tables
  for k in 0 1 2 3 4; do
    need_room "input table fold $k" 12
    $PY -I $HERE/s6_inputs.py $ARGS --fold $k >> $L/inputs.log 2>&1 || tfail "S_g6 input table of fold $k (logs/inputs.log)"
  done
  log "inputs: five S_g6 tables present and equal to their records ($(res_line))"
  # 4. trees
  for k in 0 1 2 3 4; do
    for run in base:0 base:1 base:2 C:0 C:1 C:2; do
      a=${run%:*}; s=${run#*:}; d=$RK/hot_${a}_s$s
      if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then continue; fi
      cargs=""; [ "$a" = "C" ] && cargs="--c-dumps $CD"
      tries=0
      while true; do
        need_room "trees hot_${a}_s$s fold $k" 50 1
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
  # 5. networks
  if [ ! -f $NT/M2.done ] || [ ! -f $NT/C.done ]; then
    need_room "nets (memory first, then the GPU)" 30
    acquire_gpu "S_g6 networks (M2, C; ~1.5 h)"
    for T in M2 C; do
      [ -f $NT/$T.done ] && { log "nets $T already done"; continue; }
      tries=0
      while true; do
        need_room "nets $T" 30
        log "nets $T: command: $NTRAINER --table $T --seeds 0,1,2 --folds 0,1,2,3,4 $NARGS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT ($(res_line))"
        env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 \
          $PY -u $NTRAINER --table $T --seeds 0,1,2 --folds 0,1,2,3,4 $NARGS --hot-runs $HOT --m1-run $M1 \
          --base-dumps $BASE --c-dumps $CD --check-weights runs/probes/hot_c/hot_C_s0/weights.parquet --out-root $NT >> $L/nets_$T.log 2>&1 < /dev/null
        rc=$?
        log "nets $T rc=$rc; $(grep -c 'best dev' $L/nets_$T.log) fold models logged"
        $PY scripts/probes/nnrlong/strip_test_key.py $NT/${T}_s*/history.json >> $L/history_strip.tsv 2>> $L/train6.log
        log "nets $T: test key stripped ($(tail -3 $L/history_strip.tsv | awk '{print $2}' | tr '\n' ' '))"
        [ $rc -eq 0 ] && { touch $NT/$T.done; break; }
        tries=$((tries + 1)); [ $tries -ge 3 ] && tfail "nets $T (logs/nets_$T.log)"
      done
    done
    release_gpu; prio_drop
    log "NETS_DONE"
  fi
}

if [ ! -f $END ] || ! grep -q '^S6_TRAIN_DONE' $END; then
  rm -f $END
  train_side
  pins_ok || tfail "pins6.sha256 changed during training"
  echo "S6_TRAIN_DONE $(date -u +%FT%TZ)" > $END
  log "S6_TRAIN_DONE"
fi

# ---- 6. rank tables
n=0
until appendix_d_ok; do
  [ $(now) -ge $RANK_DEADLINE ] && rfail "time: appendix D with the build / reader / g6c sha256 not found"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix D (build_s6.py / read_s6.py / g6c.py sha256)"
  n=$((n + 1)); sleep 300
done
log "appendix D pins build_s6.py $(sha256sum $HERE/build_s6.py | cut -c1-16), read_s6.py $(sha256sum $HERE/read_s6.py | cut -c1-16), g6c.py $(sha256sum $HERE/g6c.py | cut -c1-16)"
pins_ok || rfail "pins6.sha256 / registration before the build"
for k in 0 1 2 3 4; do
  wait_room "input table fold $k (build)" 12 0 $RANK_DEADLINE || rfail "time: input table fold $k before the build"
  $PY -I $HERE/s6_inputs.py $ARGS --fold $k >> $L/inputs.log 2>&1 || rfail "S_g6 input table of fold $k before the build"
done
n=0
until prio_claim "S_g6 build (five folds, two at a time; networks take the GPU lock per call; ~3 h)"; do
  [ $(now) -ge $RANK_DEADLINE ] && rfail "time: the priority file was not free for the build"
  [ $((n % 20)) -eq 0 ] && log "build: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
  n=$((n + 1)); sleep 30
done
build_one() {
  local k=$1
  wait_room "fold $k build" 40 1 $RANK_DEADLINE || { log "fold $k: rank deadline before the build"; return 99; }
  log "fold $k: build start ($(res_line))"
  S6_BUILD_THREADS=12 $PY -I $HERE/build_s6.py $ARGS --stage build --fold $k >> $L/build_f$k.log 2>&1 < /dev/null
  local rc=$?
  log "fold $k: build rc=$rc"
  return $rc
}
for pair in "0 1" "2 3" "4"; do
  pids=""
  for k in $pair; do
    if [ -f $S2/build/build_f$k.json ]; then log "fold $k built"; continue; fi
    build_one $k &
    pids="$pids $!"
    sleep 60
  done
  bad=0
  for p in $pids; do wait $p || bad=1; done
  [ $bad -eq 0 ] || rfail "a build of folds ($pair) failed (see logs/build_f*.log)"
done
wait_room "build gates" 10 0 $RANK_DEADLINE || rfail "time: build gates"
$PY -I $HERE/build_s6.py $ARGS --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
n=0
until [ -f $R/runs/probes/ffadd/s2/RANKS_DONE ] && [ -f $R/runs/probes/ffadd/s2/read/read.json ]; do
  [ $(now) -ge $RANK_DEADLINE ] && rfail "time: S_g5's RANKS_DONE / reading not present for the formal dry runs"
  [ $((n % 6)) -eq 0 ] && log "formal dry runs: waiting for S_g5's RANKS_DONE and its reading"
  n=$((n + 1)); sleep 300
done
for kind in sg s5; do
  src=build; [ $kind = s5 ] && src=s5
  rm -rf $S2/dry/$kind
  wait_room "formal dry run $kind" 8 0 $RANK_DEADLINE || rfail "time: formal dry run $kind"
  $PY -I $HERE/read_s6.py --tag s2 --make-dry $S2/dry/$kind/ranks --from $src >> $L/dry_formal.log 2>&1 \
    && $PY -I $HERE/read_s6.py --tag s2 --dry --kind $kind --ranks $S2/dry/$kind/ranks --out $S2/dry/$kind/out >> $L/dry_formal.log 2>&1 \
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
echo "RANKS_DONE $(date -u +%FT%TZ)" > $S2/RANKS_DONE
log "RANKS_DONE"
prio_drop
for k in 0 1 2 3 4; do
  t=$SHM/inputs/base_f$k/inputs.parquet
  if [ -f $t ]; then
    rm -f $t && del_note $t "RAM: S_g6's ranker input table of fold $k, sha256 in s2/gates/inputs6_f$k.json; training and rank tables done; regenerable with s6_inputs.py"
  fi
done
log "S_g6's RAM input tables deleted (the RAM fold models in $SHM/models are kept for the main session); driver end. Reading: read_s6.py once."
