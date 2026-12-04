#!/bin/bash
# GNN-long step 2 chain, part 2 (registration runs/probes/gnnlong/registration_5fold.md sha256 622f7cae..., section 5; appendix D).
# SPECULATIVE PREPARATION before the five-fold CV reading of S (appendix D section D.0): the local steps read no rank table, fold score
# or CV metric; the external runs wait for runs/probes/gnnlong/STEP2_GO, which only the main session writes after the CV reading passed
# (runs/probes/gnnlong/STEP2_CLOSED ends the chain without any external run). Detached, re-runnable: a finished step is skipped (its
# outputs exist; its check is judged again); a failed check writes a "STOP" line to the chain log and ends the chain (the readers refuse
# while the last invocation has a STOP line; the main session adjudicates).
#   $CODE  the code snapshot (runs/probes/gnnlong/step2/code: git archive of the gnnlong-step2 commit named in $CODE/COMMIT, src +
#          scripts/probes/gnnlong_step2); every pipeline run imports casmi from $CODE/src
# Order (one GPU job at a time, each under /tmp/casmi_gpu.lock, taken per run, never held while waiting for STEP2_GO):
#   W  wait for part 1 (finals.sh): runs/probes/gnnlong/step2/logs/FINALS_DONE (FINALS_FAILED: stop)
#   A  finals_check_gl.py (T1 / T2 and the recipe checks of the twelve finals) -> finals_check.json
#   B  derive_gl_bundle.py -> outputs/bundles/casmi-v3-s3t17c-nn-gl; bundle_check_gl.py -> bundle_check.json
#   C  variants (hard links + own casmi_bundle.json; variant_bundle_gl.py): D1 gate -inf, D2 gate +inf, D0 identity (S := A') with +inf
#   D  local runs + checks (check_gate_gl.py; $DG/checks.txt "<step> <exit> <AZ time> pid<chain>", the latest line counts):
#        S0  S_g, placeholder, --smoke 20 --threads 28 --gl-arms: run --expect a_prime --threshold 0.8 --dumps
#        SK  S_g, --smoke 20 --threads 4 (the Kaggle smoke's form): run --expect a_prime --threshold 0.8 (no dumps); SK_aprime: A',
#            the same arguments (runtime reference)
#        D1  variant -inf, masked placeholder, --smoke 40 --threads 28 --gl-arms: run --expect a_prime --threshold=-inf --dumps
#        D2  variant +inf, the same: run --expect s --threshold inf --dumps
#        D3  S_g (.8), the same: run --expect rule --threshold 0.8 --dumps --min-each 5
#        D0  identity variant, the same arguments (report only, smoke_check_gl.py)
#        D5  only when the latest S0 SK D1 D2 D3 are 0: S_g and A', all 400 placeholder molecules, the deployment form (--threads 4, no
#            dump, not strict): compare --run D5_gl --ref D5_aprime --expect-all-gated --strict-off --expect-molecules 400
#        smoke_check_gl.py (the smokes, the runtime rule <= 6.0 h from SK and from D5, D0 report) -> dgates/smoke_check.json
#      "LOCAL: gates pass" when every latest check is 0 and smoke_check passes, else STOP
#   E  wait for STEP2_GO (poll 120 s; STEP2_CLOSED -> "CHAIN_CLOSED", exit)
#   F  the external double arm (gl_pipe_run.py --gl-arms, alias on, dump, --threads 28, GPU fraction .5), one batch at a time:
#      e180, otherlight, othernp, r2, myco; ext_gates_gl.py -> "EXT: gates pass" or STOP. The readings (ext_read_gl.py, world_gl.py)
#      are the main session's, once.
# Guards: every process under scripts/probes/ext_v2/guard.py (100 GB total_rss: kills only its own tree); a run starts only with
# total_rss < 60 GiB and >= 13 GB free disk; a failed run's *_work folder is deleted and logged in deletions.log.
#     CODE=runs/probes/gnnlong/step2/code setsid nohup bash runs/probes/gnnlong/step2/code/scripts/probes/gnnlong_step2/chain.sh \
#         > runs/probes/gnnlong/step2/logs/chain.out 2>&1 < /dev/null &
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}   # was /root/Enveda-CASMI-2026 (2026-12-04)
cd $REPO || exit 1
: "${CODE:?CODE must name the code snapshot}"
CODE=$(realpath $CODE)
GL=runs/probes/gnnlong
S2=$GL/step2
L=$S2/logs
DG=$S2/dgates
E=$S2/ext
mkdir -p $L $DG/logs $E/logs
PY=${CASMI_PY:-$REPO/.venv/bin/python}
GUARD=$REPO/scripts/probes/ext_v2/guard.py
X=$CODE/scripts/probes/gnnlong_step2
LOCK=/tmp/casmi_gpu.lock
OLD=outputs/bundles/casmi-v3-s3t17c-nn
NEW=outputs/bundles/casmi-v3-s3t17c-nn-gl
OLD_JSON_SHA=89988fdad5c84147597b1bc5e67ad6c42504203fac5a522913730cb7eafa7466
FWD=runs/fwd_20261203T182200Z
FWD_SHA=787589762785d1a9640ee8d839e307cff2c352abe7d3764b48466690d60bdccf
ALIAS=outputs/datasets/casmi-popularity-alias
GIB=$((1024*1024*1024))
DIRS="CASMI_ARTIFACTS_DIR=$REPO/artifacts CASMI_DATA_DIR=$REPO/data/raw CASMI_RUNS_DIR=$REPO/runs"
PENV="env $DIRS CASMI_GPU_WORKERS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
CPUENV="env $DIRS CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE/src OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8"
declare -A DATA=([e180]=data/external_val/v2_e180 [otherlight]=data/external_val/v2_otherlight [othernp]=data/external_val/v2_othernp \
                 [r2]=runs/probes/casmi22_exam/data/all [myco]=runs/probes/myco_exam/data)

log() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" >> $L/chain.log; }
stop() { log "STOP: $*"; log "CHAIN_STOPPED"; exit 1; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
admit() {   # admit <name>: wait until total_rss < 60 GiB and >= 13 GB free disk
  local n=0
  while [ "$(rss)" -ge $((60*GIB)) ] || [ "$(free_gb)" -lt 13 ]; do
    [ $((n % 20)) -eq 0 ] && log "$1: waiting (total_rss $(( $(rss) / GIB )) GiB, disk $(free_gb) GB free)"
    n=$((n + 1)); sleep 30
  done
}
drop_work() {   # drop_work <run folder> <exit code>
  if [ -d ${1}_work ]; then
    local sz; sz=$(du -sh ${1}_work 2>/dev/null | cut -f1)
    rm -rf ${1}_work
    echo "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ | GNN-long step 2 chain | deleted ${1}_work ($sz; the work folder of run $(basename $1), exit $2; regenerable)" >> deletions.log
  fi
}
pipe() {   # pipe <out folder> <bundle> <data dir> <threads> <GPU fraction> <args...>
  local out=$1 b=$2 data=$3 thr=$4 frac=$5; shift 5
  local name; name=$(basename $out)
  if [ -f $out/submission_manifest.json ] && [ -f $(dirname $out)/run_$name.json ]; then log "$name: done earlier, skipped"; return 0; fi
  admit $name
  log "$name: start ($b, $data, threads $thr, GPU fraction $frac, $*; disk $(free_gb) GB free, total_rss $(( $(rss) / GIB )) GiB); GPU lock"
  flock $LOCK $PENV $PY -u $GUARD $(dirname $out)/logs/guard_$name.json 100 -- \
    $PY -u $X/gl_pipe_run.py --bundle $b --data-dir $data --out $out --threads $thr --mem-fraction $frac --alias $ALIAS "$@" \
    > $(dirname $out)/logs/$name.log 2>&1
  local rc=$?
  log "$name: exit $rc (disk $(free_gb) GB free)"
  drop_work $out $rc
  return $rc
}
check() {   # check <step> <check_gate_gl.py arguments...>
  local name=$1; shift
  $CPUENV $PY -u $X/check_gate_gl.py "$@" --out $DG/check_$name.json > $DG/logs/check_$name.log 2>&1
  local rc=$?
  log "check $name: exit $rc ($DG/check_$name.json)"
  echo "$name $rc $(TZ=America/Phoenix date '+%Y-%m-%dT%H:%M:%S') pid$$" >> $DG/checks.txt
  return 0
}
latest() { awk -v s="$1" '$1 == s { r = $2 } END { print r }' $DG/checks.txt 2>/dev/null; }

log "chain start: PID $$, session $(ps -o sid= -p $$ | tr -d ' '), code $CODE ($(cat $CODE/COMMIT)), disk $(free_gb) GB free, total_rss $(( $(rss) / GIB )) GiB"
echo $$ > $L/chain.pid
[ "$(sha256sum $OLD/casmi_bundle.json | cut -d' ' -f1)" = "$OLD_JSON_SHA" ] || stop "the incumbent casmi_bundle.json changed"
[ "$(sha256sum $FWD/best.pt | cut -d' ' -f1)" = "$FWD_SHA" ] || stop "the GNN-long final's best.pt changed"

# ---- W: part 1
n=0
while [ ! -f $L/FINALS_DONE ]; do
  [ -f $L/FINALS_FAILED ] && stop "part 1 (finals.sh) failed: $(tail -1 $L/finals.log)"
  [ $((n % 30)) -eq 0 ] && log "waiting for the finals (part 1): $(tail -1 $L/finals.log | cut -c1-160)"
  n=$((n + 1)); sleep 60
done
log "W: finals done"

# ---- A: finals check
$CPUENV $PY -u $X/finals_check_gl.py --finals $S2/finals --out $S2/finals_check.json > $L/finals_check.log 2>&1 \
  || stop "finals_check_gl.py failed ($S2/finals_check.json)"
log "A: finals pass ($(tail -1 $L/finals_check.log | cut -c1-200))"

# ---- B: the bundle
if [ ! -f $NEW/casmi_bundle.json ]; then
  [ -e $NEW ] && stop "$NEW exists without casmi_bundle.json"
  $CPUENV $PY -u $X/derive_gl_bundle.py --base $OLD --out $NEW --finals $S2/finals --forward-run $FWD --gate 0.8 \
    --note "GNN-long step 2 (registration_5fold.md section 5): S_g = A' for s* >= .8, else S (the GNN-long forward slot and the four S groups)" \
    >> $L/bundle.log 2>&1 || stop "derive_gl_bundle.py failed"
fi
$CPUENV $PY -u $X/bundle_check_gl.py --base $OLD --new $NEW --finals $S2/finals --forward-run $FWD --base-json-sha $OLD_JSON_SHA \
  --out $S2/bundle_check.json >> $L/bundle.log 2>&1 || stop "bundle_check_gl.py failed ($S2/bundle_check.json)"
log "B: bundle $NEW pass (casmi_bundle.json $(sha256sum $NEW/casmi_bundle.json | cut -c1-16))"

# ---- C: variants
variant() {   # variant <name> <args>
  local name=$1; shift
  if [ ! -f $DG/bundle_$name/casmi_bundle.json ]; then
    $CPUENV $PY -u $X/variant_bundle_gl.py --bundle $NEW --out $DG/bundle_$name "$@" >> $DG/logs/variants.log 2>&1 || stop "variant $name failed"
  fi
}
variant D1 --gate=-inf
variant D2 --gate=inf
variant D0 --gate=inf --identity
log "C: variants D1 D2 D0 ready"

# ---- D: local runs and checks
touch $DG/checks.txt
pipe $DG/S0 $NEW data/raw 28 0.5 --smoke 20 --gl-arms || stop "S0 failed"
check S0 run $DG/S0 --expect a_prime --threshold 0.8 --dumps
pipe $DG/SK_gl $NEW data/raw 4 0.5 --smoke 20 || stop "SK_gl failed"
check SK run $DG/SK_gl --expect a_prime --threshold 0.8
pipe $DG/SK_aprime $OLD data/raw 4 0.5 --smoke 20 || stop "SK_aprime failed"
pipe $DG/D1 $DG/bundle_D1 data/raw 28 0.5 --smoke 40 --gl-arms --mask-structures || stop "D1 failed"
check D1 run $DG/D1 --expect a_prime --threshold=-inf --dumps
pipe $DG/D2 $DG/bundle_D2 data/raw 28 0.5 --smoke 40 --gl-arms --mask-structures || stop "D2 failed"
check D2 run $DG/D2 --expect s --threshold inf --dumps
pipe $DG/D3 $NEW data/raw 28 0.5 --smoke 40 --gl-arms --mask-structures || stop "D3 failed"
check D3 run $DG/D3 --expect rule --threshold 0.8 --dumps --min-each 5
pipe $DG/D0 $DG/bundle_D0 data/raw 28 0.5 --smoke 40 --gl-arms --mask-structures || log "D0 (report only) failed"
bad=""
for s in S0 SK D1 D2 D3; do r=$(latest $s); [ "$r" = 0 ] || bad="$bad $s=${r:-none}"; done
[ -z "$bad" ] || stop "a local gate failed (latest checks:$bad)"
pipe $DG/D5_gl $NEW data/raw 4 0.5 || stop "D5_gl failed"
pipe $DG/D5_aprime $OLD data/raw 4 0.5 || stop "D5_aprime failed"
check D5 compare --run $DG/D5_gl --ref $DG/D5_aprime --expect-all-gated --strict-off --expect-molecules 400
[ "$(latest D5)" = 0 ] || stop "D5 failed ($DG/check_D5.json)"
$CPUENV $PY -u $X/smoke_check_gl.py --dg $DG --gl-bundle $NEW --out $DG/smoke_check.json > $DG/logs/smoke_check.log 2>&1 \
  || stop "smoke_check_gl.py failed ($DG/smoke_check.json)"
for v in D1 D2 D0; do
  if [ -d $DG/bundle_$v ]; then
    rm -rf $DG/bundle_$v
    echo "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ | GNN-long step 2 chain | deleted $DG/bundle_$v (hard links of $NEW + its own casmi_bundle.json; the $v variant; regenerable with variant_bundle_gl.py)" >> deletions.log
  fi
done
summary=""
for s in S0 SK D1 D2 D3 D5; do summary="$summary $s=$(latest $s)"; done
log "LOCAL: gates pass (latest checks:$summary; smoke_check $(tail -c 300 $DG/logs/smoke_check.log | tr '\n' ' ' | cut -c1-200))"

# ---- E: wait for the main session's go
n=0
while [ ! -f $GL/STEP2_GO ]; do
  if [ -f $GL/STEP2_CLOSED ]; then log "STEP2_CLOSED found: no external run; CHAIN_CLOSED"; exit 0; fi
  [ $((n % 30)) -eq 0 ] && log "waiting for $GL/STEP2_GO (the main session writes it after the five-fold CV reading passed)"
  n=$((n + 1)); sleep 120
done
log "E: STEP2_GO found ($(sha256sum $GL/STEP2_GO | cut -c1-16); $(head -c 200 $GL/STEP2_GO | tr '\n' ' '))"

# ---- F: the external double arm
for b in e180 otherlight othernp r2 myco; do
  pipe $E/GL_$b $NEW ${DATA[$b]} 28 0.5 --gl-arms || stop "ext run GL_$b failed"
done
$CPUENV $PY -u $X/ext_gates_gl.py --runs $E --snapshot $CODE --bundle-check $S2/bundle_check.json > $E/logs/gates.log 2>&1 \
  || stop "ext_gates_gl.py stopped ($E/ext_gates_gl.json)"
log "EXT: gates pass ($E/ext_gates_gl.json)"
log "CHAIN_DONE"
