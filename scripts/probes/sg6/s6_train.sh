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
# waited for before any start. Deadlines (appendix R7-3): every training-side step starts by 12-08 10:00 AZ (17:00Z); the build starts
# (its first fold build) by 12-08 14:00 AZ (21:00Z); once it has started (s2/BUILD_STARTED) its later steps start by 12-08 18:00 AZ
# (the reading deadline, 01:00Z).
# Appendix D supplement 2 (registration appendix R7-3 = review runs/probes/sg6/review_build.md items 1-8):
#  - every start first checks each replaced family's fresh-fold gate reading runs/probes/tune1206/stoploss_<family>.json (tune_final.sh's
#    gate_problems: mode real, family, arm, new_model under folds/<arm>/, registration.strict, the pinned stoploss_tune.py 30580250...,
#    line.pass and pass true); otherwise it refuses (TRAIN6_END "S6_TRAIN_FAIL gate: ...", or RANKS_FAIL once training is done)
#  - an input table already in RAM with its recorded sha256 needs no room and meets no deadline (it is only re-checked)
#  - the second build of a pair reserves 40 + max(0, 40 - the first build's process-tree RSS) GB, recomputed at every check
#  - a priority file whose PID is not alive is stale: taken over (removed, logged), as t3lib.sh's take_stale_prio
#  - before the build the 30 tree fold models and the 6 network runs must be in RAM (fold files, config / fits / weights / history);
#    when not (RAM cleared), the training side is walked again (finished steps are skipped)
#  - RANKS_DONE removes an earlier RANKS_FAIL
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
TRAIN_DEADLINE=$(date -u -d '2026-12-08T17:00:00Z' +%s)   # 12-08 10:00 AZ: every training-side step starts by then (appendix R7-3)
RANK_DEADLINE=$(date -u -d '2026-12-08T21:00:00Z' +%s)    # 12-08 14:00 AZ: the build starts (its first fold build) by then (R7-3)
RANKS_LIMIT=$(date -u -d '2026-12-09T01:00:00Z' +%s)      # 12-08 18:00 AZ (the reading deadline): the later steps of a started build
BUILD_PEAK_GB=40                                           # a fold build's reserve (S_g5 ~37 GB)
S5LOG=$R/runs/probes/ffadd/s2/logs/train2.log
TUNE=$R/runs/probes/tune1206                               # the fresh-fold gate readings stoploss_<family>.json
PIN_RD=305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f   # stoploss_tune.py (registration appendix C, R6; = tune_final.sh)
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
gate_problems() {   # review item 1 (appendix R7-3): each replaced family's fresh-fold gate reading = the formal reading of this very arm by
  # the pinned reader, with pass true (tune_final.sh's gate_problems; here a reading must answer "ok", so a silent failure is a problem)
  local p="" f a r
  for f in $FAMS; do
    a=$(arm_of $f)
    r=$($PY -I -c '
import json, sys
path, fam, arm, rd = sys.argv[1:5]
try:
    d = json.load(open(path, encoding="utf-8"))
    bad = [k for k, ok in (("mode", d.get("mode") == "real"), ("family", d.get("family") == fam), ("arm", d.get("arm") == arm),
                           ("new_model", str(d.get("new_model", "")).startswith(f"folds/{arm}/")),
                           ("strict", (d.get("registration") or {}).get("strict") is True), ("reader", d.get("reader_sha256") == rd),
                           ("line", (d.get("line") or {}).get("pass") is True), ("pass", d.get("pass") is True)) if not ok]
except (OSError, ValueError, AttributeError, TypeError) as e:
    print(f"{fam}:no-readable-reading({path}: {type(e).__name__})"); sys.exit()
print("%s:reading-%s-not-a-pass-of-%s(%s)" % (fam, path, arm, ",".join(bad)) if bad else "ok")
' $TUNE/stoploss_$f.json $f $a $PIN_RD 2>&1 | tr '\n' ' ')
    [ "$r" = "ok " ] || p="$p ${r:-$f:no-answer-from-the-check}"
  done
  echo "$p"
}
alive() { [ -n "${1:-}" ] && [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
prio_pid() { grep -oE 'PID [0-9]+' <<< "$1" | head -1 | awk '{print $2}'; }   # $1 the priority file's text -> its first "PID <n>"
tree_rss_gb() {   # $1 PID: the summed RSS of the process and all its descendants, GB (1e9 bytes), rounded down
  ps -e -o pid=,ppid=,rss= | awk -v root="$1" '{ par[$1] = $2; rs[$1] = $3 }
    END { inset[root] = 1; grow = 1
          while (grow) { grow = 0; for (x in par) if (!(x in inset) && (par[x] in inset)) { inset[x] = 1; grow = 1 } }
          s = 0; for (x in inset) if (x in rs) s += rs[x]; printf "%d\n", s * 1024 / 1e9 }'
}
unpeaked_gb() {   # review item 3: $1 PID of the pair's first build (its build_one subshell) -> max(0, 40 - its tree RSS) while it is
  alive "${1:-}" || { echo 0; return; }   # alive (the part of its peak it has not used yet), 0 once it has ended
  local u=$(( BUILD_PEAK_GB - $(tree_rss_gb $1) ))
  [ $u -gt 0 ] && echo $u || echo 0
}
BSTART=$S2/BUILD_STARTED
rank_deadline() { if [ -f $BSTART ]; then echo $RANKS_LIMIT; else echo $RANK_DEADLINE; fi; }   # R7-3: 14:00 AZ until the build starts
deadline_of() { if [ "$1" = train ]; then echo $TRAIN_DEADLINE; else rank_deadline; fi; }
deadline_note() { if [ -f $BSTART ]; then echo "12-08 18:00 AZ, the build having started $(cut -c1-20 $BSTART)"; else echo "the build start deadline 12-08 14:00 AZ"; fi; }
input_ok() {   # review item 2: fold $1's S_g6 table is in RAM and its sha256 = its passed record (s6_inputs.table_ok's test)
  local t=$SHM/inputs/base_f$1/inputs.parquet r=$S2/gates/inputs6_f$1.json
  [ -f $t ] && ok_json $r && [ "$(sha256sum $t | cut -d' ' -f1)" = "$($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["table_sha256"])' $r 2> /dev/null)" ]
}
models_missing() {   # review item 5: what the builds and G-c6 read from RAM -- the 30 tree fold models (hot_{base,C}_s{0,1,2} x folds 0-4:
  # fold_<k>.txt + oof_f<k>.npy; per run config.json, fits.json, weights.parquet) and the 6 network runs ({M2,C}_s{0,1,2}: fold_<k>.pt +
  # oof_f<k>.npy for folds 0-4, config.json, history.json); prints the missing ones (nothing = all there)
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
  g=$(gate_problems); echo "fresh-fold gate readings ($TUNE/stoploss_<family>.json, reader ${PIN_RD:0:16}):${g:- pass for$(for f in $FAMS; do printf ' %s %s' $f $(arm_of $f); done)}"
  m=$(models_missing); echo "RAM models: $([ -z "$m" ] && echo 'all 30 tree fold models and 6 network runs present' || echo "missing $(wc -w <<< "$m") of them")"
  echo "deadlines: training steps start by 12-08 10:00 AZ; the build starts by 12-08 14:00 AZ, its later steps by 12-08 18:00 AZ"
  [ -z "$g" ]; exit $?
fi

mkdir -p $L $S2/gates $S2/runs $RK $NT
if [ -f $L/train6.pid ]; then o=$(cat $L/train6.pid); if [ "$o" != $$ ] && kill -0 $o 2> /dev/null && grep -q s6_train.sh /proc/$o/cmdline 2> /dev/null; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $L/train6.pid
END=$S2/TRAIN6_END
PRIO_MINE=0
HELD=0
own_prio() { [ -f $PRIO ] && grep -q "^S_g6 driver PID $$ " $PRIO 2> /dev/null; }
prio_claim() { own_prio && { PRIO_MINE=1; return 0; }
  ( set -o noclobber; echo "S_g6 driver PID $$ ($(date -u +%FT%TZ)): $1" > $PRIO ) 2> /dev/null && { PRIO_MINE=1; log "priority file claimed ($1)"; return 0; }; return 1; }
take_stale_prio() {   # review item 4 (t3lib.sh's take_stale_prio): a priority file whose PID (its first "PID <n>") is not alive is stale:
  local c p           # removed and logged -> 0; a file without a PID, or with a live one, is not touched -> 1
  c=$(cat $PRIO 2> /dev/null) || return 1
  p=$(prio_pid "$c")
  [ -n "$p" ] || return 1
  alive $p && return 1
  [ "$(cat $PRIO 2> /dev/null)" = "$c" ] || return 1
  rm -f $PRIO || return 1
  log "stale priority file taken over (its PID $p is not alive; removed): $(head -c 200 <<< "$c")"
  return 0
}
prio_drop() { if own_prio; then rm -f $PRIO; log "priority file removed"; fi; PRIO_MINE=0; }
release_gpu() { if [ $HELD -eq 1 ]; then flock -u 9; exec 9>&-; HELD=0; log "GPU lock released"; fi; }
cleanup() { release_gpu; prio_drop; }
trap cleanup EXIT
trap 'log "driver got a signal; exiting (the EXIT trap releases the lock and removes our priority file)"; exit 143' TERM INT HUP
tfail() { log "S6_TRAIN_FAIL $*"; echo "S6_TRAIN_FAIL $* ($(date -u +%FT%TZ))" > $END; cleanup; exit 1; }
rfail() { log "RANKS_FAIL $*"; echo "RANKS_FAIL $* ($(date -u +%FT%TZ))" > $S2/RANKS_FAIL; cleanup; exit 1; }
wait_room() {   # $1 what, $2 reserve GB, $3 1 = also total_rss < 80 GiB, $4 deadline: train | rank (read at every check) [, $5 PID of
  local n=0 r f res   # the pair's first build: + its unpeaked part, recomputed at every check]; waits for memory, disk and S_g5's build
  while true; do
    [ $(now) -ge $(deadline_of $4) ] && return 99
    r=$(rss); f=$(free_disk); res=$(( $2 + $(unpeaked_gb "${5:-}") ))
    if ! sg5_build_on && [ $(( $(mem_gb) + res )) -le $MEM_LIMIT_GB ] && [ "$f" -ge $DISK_MIN ] && { [ "$3" = 0 ] || [ "$r" -lt $RSS_MAX ]; }; then return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (reserve $res GB$([ -n "${5:-}" ] && echo " = $2 + the unpeaked part of the first build (PID $5)"); $(res_line); S_g5 build on: $(sg5_build_on && echo yes || echo no))"
    n=$((n + 1)); sleep 30
  done
}
need_room() { wait_room "$1" $2 ${3:-0} train || tfail "time: $1 had not started by 12-08 10:00 AZ"; }
acquire_gpu() {   # $1 what: no S_g5 build running (its builds take the lock per network call), the priority file (claimed when free),
  local n=0 u     # then the lock (blocking, 10-minute slices)
  while sg5_build_on; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: S_g5's build still on at 12-08 10:00 AZ ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for S_g5's build to end before taking the GPU"
    n=$((n + 1)); sleep 30
  done
  n=0
  until prio_claim "$1"; do
    take_stale_prio && continue
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: the priority file was not free by 12-08 10:00 AZ ($1)"
    [ $((n % 20)) -eq 0 ] && log "$1: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 30
  done
  exec 9> $LOCK
  n=0
  until flock -w 600 9; do
    [ $(now) -ge $TRAIN_DEADLINE ] && tfail "time: the GPU lock was not free by 12-08 10:00 AZ ($1)"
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
g=$(gate_problems)
if [ -n "$g" ]; then   # review item 1: refuse (nothing assembled, trained or built)
  msg="gate (each replaced family's fresh-fold gate reading must be a pass of the given arm, appendix R7-3; nothing done):$g"
  if [ -f $END ] && grep -q '^S6_TRAIN_DONE' $END; then rfail "$msg"; else tfail "$msg"; fi
fi
log "fresh-fold gate readings pass:$(for f in $FAMS; do printf ' %s %s (%s)' $f $(arm_of $f) $(sha256sum $TUNE/stoploss_$f.json | cut -c1-16); done)"
NRREC="{\"recipe\": \"$NR\", \"trainer\": \"$NTRAINER\", \"args\": \"$NARGS\"}"
if [ -f $S2/nets_recipe.json ]; then
  [ "$(cat $S2/nets_recipe.json)" = "$NRREC" ] || { echo "$S2/nets_recipe.json holds $(cat $S2/nets_recipe.json), this start gives $NRREC" >&2; exit 2; }
else echo "$NRREC" > $S2/nets_recipe.json; fi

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
    input_ok $k || need_room "input table fold $k" 12     # review item 2: a table in RAM with its recorded sha256 needs no room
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

miss=""
if [ -f $END ] && grep -q '^S6_TRAIN_DONE' $END; then   # review item 5: the RAM models the builds read must all be there
  miss=$(models_missing)
  [ -z "$miss" ] || log "TRAIN6_END says done but RAM model files are missing ($(wc -w <<< "$miss"):$(cut -c1-300 <<< "$miss")); RAM cleared? the training side is walked again (finished steps are skipped; fold builds recorded so far: $(ls $S2/build/build_f*.json 2> /dev/null | xargs -r -n1 basename | tr '\n' ' '))"
fi
if [ ! -f $END ] || ! grep -q '^S6_TRAIN_DONE' $END || [ -n "$miss" ]; then
  for T in M2 C; do   # a network table whose runs are incomplete is trained again (the trainer resumes finished folds)
    if [ -f $NT/$T.done ] && grep -q " ${T}_s" <<< "$(models_missing)"; then rm -f $NT/$T.done; log "nets $T: files missing, $T.done removed"; fi
  done
  rm -f $END
  train_side
  pins_ok || tfail "pins6.sha256 changed during training"
  miss=$(models_missing)
  [ -z "$miss" ] || tfail "the training side ended with RAM model files missing:$(cut -c1-300 <<< "$miss")"
  echo "S6_TRAIN_DONE $(date -u +%FT%TZ)" > $END
  log "S6_TRAIN_DONE (30 tree fold models and 6 network runs in RAM)"
fi

# ---- 6. rank tables
n=0
until appendix_d_ok; do
  [ $(now) -ge $(rank_deadline) ] && rfail "time: appendix D with the build / reader / g6c sha256 not found ($(deadline_note))"
  [ $((n % 6)) -eq 0 ] && log "rank tables: waiting for appendix D (build_s6.py / read_s6.py / g6c.py sha256)"
  n=$((n + 1)); sleep 300
done
log "appendix D pins build_s6.py $(sha256sum $HERE/build_s6.py | cut -c1-16), read_s6.py $(sha256sum $HERE/read_s6.py | cut -c1-16), g6c.py $(sha256sum $HERE/g6c.py | cut -c1-16)"
pins_ok || rfail "pins6.sha256 / registration before the build"
for k in 0 1 2 3 4; do
  input_ok $k || wait_room "input table fold $k (build)" 12 0 rank || rfail "time: input table fold $k before the build ($(deadline_note))"
  $PY -I $HERE/s6_inputs.py $ARGS --fold $k >> $L/inputs.log 2>&1 || rfail "S_g6 input table of fold $k before the build"
done
n=0
until prio_claim "S_g6 build (five folds, two at a time; networks take the GPU lock per call; ~3 h)"; do
  take_stale_prio && continue
  [ $(now) -ge $(rank_deadline) ] && rfail "time: the priority file was not free for the build ($(deadline_note))"
  [ $((n % 20)) -eq 0 ] && log "build: waiting for the priority file ($(head -c 150 $PRIO 2> /dev/null))"
  n=$((n + 1)); sleep 30
done
build_one() {   # $1 fold [, $2 PID of the pair's first build when this is the second: its unpeaked part is reserved too (item 3)]
  local k=$1
  wait_room "fold $k build" $BUILD_PEAK_GB 1 rank "${2:-}" || { log "fold $k: not started before the deadline ($(deadline_note))"; return 99; }
  [ -f $BSTART ] || echo "$(date -u +%FT%TZ) fold $k" > $BSTART
  log "fold $k: build start ($(res_line))"
  S6_BUILD_THREADS=12 $PY -I $HERE/build_s6.py $ARGS --stage build --fold $k >> $L/build_f$k.log 2>&1 < /dev/null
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
wait_room "build gates" 10 0 rank || rfail "time: build gates ($(deadline_note))"
$PY -I $HERE/build_s6.py $ARGS --stage gates >> $L/build_gates.log 2>&1 || rfail "build gates (logs/build_gates.log, gates/build_gates.json)"
log "build gates passed"
n=0
until [ -f $R/runs/probes/ffadd/s2/RANKS_DONE ] && [ -f $R/runs/probes/ffadd/s2/read/read.json ]; do
  [ $(now) -ge $(rank_deadline) ] && rfail "time: S_g5's RANKS_DONE / reading not present for the formal dry runs ($(deadline_note))"
  [ $((n % 6)) -eq 0 ] && log "formal dry runs: waiting for S_g5's RANKS_DONE and its reading"
  n=$((n + 1)); sleep 300
done
for kind in sg s5; do
  src=build; [ $kind = s5 ] && src=s5
  rm -rf $S2/dry/$kind
  wait_room "formal dry run $kind" 8 0 rank || rfail "time: formal dry run $kind ($(deadline_note))"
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
[ -f $S2/RANKS_FAIL ] && { log "an earlier RANKS_FAIL removed ($(head -c 200 $S2/RANKS_FAIL))"; rm -f $S2/RANKS_FAIL; }   # review item 6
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
