#!/usr/bin/env bash
# XENC P1 driver (TUNE registration appendix R20; runs/probes/xenc/design.md section 7). Stages:
#   export  prep of the five folds (CPU) -> five fold scorers in parallel (xenc_export.py score: GPU per block under /tmp/casmi_gpu.lock,
#           never creating /tmp/casmi_gpu_priority; > 60 min blocked -> CPU) -> KAT-3 per fold -> export/EXPORT_DONE (with pass / fail)
#   pins    XENC-U's pin flags (R20 supplement 1): base/pins_f<k>.parquet + base/pins.json (KAT-U1..U8; X-free counts only)
#   train   waits for export/EXPORT_DONE (pass) and base/pins.json (pass) -> tables (the registered population without the mask and the
#           XENC-U population) -> S0r seeds 0, 1, 2, the standalone S0 (seed 0) and the shuffled-label self-check (seeds 0, 1, 2) in one
#           process (folds 1-4 only; XENC-U mask; GPU under the lock, CPU after 60 min blocked; XENC_THREADS threads) -> models/TRAIN_DONE;
#           then stops BEFORE any reading (read_p1.py is the main session's, after the R20 supplement carries the code sha256).
#           Fold 0 is neither scored nor read here.
#   all     export, pins, then train
#   t1r_timing  R20-c's budget rule for T1r (timing smokes on folds 1-4, no dev number) -> models/T1R_CONFIG (proposal for the supplement)
#   t1r     T1r seed 0 with XENC_T1R_D / XENC_T1R_L (the registered values); only when look 1 had 0 <= D1 and did not pass
#   shuffle L-e's evidence: fold 0 re-exported with PAIRLAB's placebo spectra (export_shuffle/f0; XENC_DONOR_RULE = pairlab (default,
#           critique N5: real query conditions, donor peaks only) or the legacy registered / forward_cv whole-spectrum swaps) -> the
#           placebo check against the real export; run only when the main session runs L-e (after a look passes L-a .. L-c and KAT-U)
# Memory admission before each parallel step: cgroup total_rss + total_shmem + the step's peak estimate <= 88 GB (else wait).
# Re-entrant: every step skips what its markers say is done. pids in <OUT>/pids.txt; log lines to stdout (redirect to logs/driver.out).
#
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-xenc/scripts/probes/xenc/xenc_p1.sh export \
#       >> runs/probes/xenc/p1/logs/driver.out 2>&1 < /dev/null &
set -u
STAGE=${1:-all}
REPO=/root/Enveda-CASMI-2026
HERE=/root/wt-xenc/scripts/probes/xenc
OUT=${XENC_OUT:-$REPO/runs/probes/xenc/p1}
PY="$REPO/.venv/bin/python -I -B"
LOGS=$OUT/logs
EXP=$OUT/export
MOD=$OUT/models
WORKERS=${XENC_WORKERS:-14}
BLOCK=${XENC_BLOCK:-64}
EXPORT_PEAK_GB=${XENC_EXPORT_PEAK_GB:-45}
TRAIN_PEAK_GB=${XENC_TRAIN_PEAK_GB:-40}
mkdir -p $LOGS $EXP $MOD
cd $REPO || exit 1

log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*"; }
fail() { log "FAIL: $*"; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() {  # $1 = step, $2 = its peak estimate in GB
  local n=0 m
  while true; do
    m=$(mem_gb)
    [ $((m + $2)) -le 88 ] && { log "$1: memory admitted (rss + shmem $m GB + peak $2 GB <= 88)"; return 0; }
    [ $((n % 10)) -eq 0 ] && log "$1: waiting for memory (rss + shmem $m GB + peak $2 GB > 88)"
    n=$((n + 1)); sleep 60
  done
}
echo "driver $STAGE $$ $(date -u +%FT%TZ)" >> $OUT/pids.txt

do_export() {
  if [ -f $EXP/EXPORT_DONE ]; then log "export: EXPORT_DONE exists ($(head -c 200 $EXP/EXPORT_DONE))"; return 0; fi
  log "export: prep of folds 0-4"
  $PY $HERE/xenc_export.py prep --fold 0,1,2,3,4 --out $EXP >> $LOGS/export_prep.log 2>&1 || fail "prep (see $LOGS/export_prep.log)"
  admit "export" $EXPORT_PEAK_GB
  local pids=() k
  for k in 0 1 2 3 4; do
    if [ -f $EXP/f$k/SCORED.json ]; then log "export: fold $k already scored"; continue; fi
    XENC_THREADS=2 $PY $HERE/xenc_export.py score --fold $k --out $EXP --device cuda --workers $WORKERS --block $BLOCK \
      >> $LOGS/export_f$k.log 2>&1 &
    pids+=($!)
    echo "export fold $k pid $! $(date -u +%FT%TZ)" >> $OUT/pids.txt
    log "export: fold $k scorer pid $!"
    sleep 20
  done
  local bad=0 p
  for p in "${pids[@]}"; do wait $p || bad=$((bad + 1)); done
  [ $bad -eq 0 ] || fail "export: $bad fold scorer(s) failed (see $LOGS/export_f*.log)"
  for k in 0 1 2 3 4; do [ -f $EXP/f$k/SCORED.json ] || fail "export: fold $k has no SCORED.json"; done
  local ok=1
  for k in 0 1 2 3 4; do
    $PY $HERE/xenc_export.py kat3 --fold $k --out $EXP >> $LOGS/export_kat3.log 2>&1 || fail "kat3 fold $k crashed"
    $PY -c "import json,sys; sys.exit(0 if json.load(open('$EXP/f$k/kat3.json'))['pass'] else 1)" || ok=0
  done
  if [ $ok -eq 1 ]; then
    echo "pass $(date -u +%FT%TZ) KAT-3 passed on folds 0-4 (see f*/kat3.json)" > $EXP/EXPORT_DONE
    log "export: EXPORT_DONE (KAT-3 pass on all folds)"
  else
    echo "FAIL $(date -u +%FT%TZ) KAT-3 failed on some fold (see f*/kat3.json); no training" > $EXP/EXPORT_DONE
    fail "export: KAT-3 failed (no training: R20-b 'stop and find the cause')"
  fi
}

do_pins() {
  if [ -f $OUT/base/pins.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$OUT/base/pins.json'))['pass'] else 1)"; then
    log "pins: base/pins.json exists and passes"; return 0
  fi
  $PY $HERE/xenc_pins.py >> $LOGS/pins.log 2>&1 || fail "pins: KAT-U failed or crashed (see $LOGS/pins.log)"
  log "pins: base/pins.json pass (KAT-U1..U8)"
}

do_train() {
  local n=0
  while [ ! -f $EXP/EXPORT_DONE ]; do
    [ $((n % 10)) -eq 0 ] && log "train: waiting for $EXP/EXPORT_DONE"
    n=$((n + 1)); sleep 60
  done
  grep -q '^pass ' $EXP/EXPORT_DONE || fail "train: EXPORT_DONE is not a pass ($(head -c 200 $EXP/EXPORT_DONE))"
  do_pins
  if [ -f $MOD/TRAIN_DONE ]; then log "train: TRAIN_DONE exists"; return 0; fi
  admit "train" $TRAIN_PEAK_GB
  XENC_THREADS=${XENC_THREADS:-32} $PY $HERE/xenc_train.py tables --export $EXP --out $MOD >> $LOGS/train_tables_u.log 2>&1 \
    || fail "train: tables (see $LOGS/train_tables_u.log)"
  log "train: tables pass (registered population without the mask; XENC-U population)"
  XENC_THREADS=${XENC_THREADS:-32} $PY $HERE/xenc_train.py fit --arch s0 \
    --runs residual:0,residual:1,residual:2,standalone:0,residual:0:shuffle,residual:1:shuffle,residual:2:shuffle --export $EXP --out $MOD \
    --device ${XENC_TRAIN_DEVICE:-cuda} >> $LOGS/train_s0_u.log 2>&1 &
  echo "train s0 XENC-U pid $! $(date -u +%FT%TZ)" >> $OUT/pids.txt
  wait $! || fail "train: S0r / S0 / shuffled-label runs (see $LOGS/train_s0_u.log)"
  local s ok=1
  for s in 0 1 2; do
    $PY -c "import json,sys; d=json.load(open('$MOD/s0r_seed${s}_shufflelabels/DONE.json')); sys.exit(0 if d['selfcheck_b_shuffled_labels']['pass'] else 1)" \
      || ok=0
  done
  [ $ok -eq 1 ] && log "train: self-check (b) passes on seeds 0-2 (improvement on epoch 0 < max(2 SE, 1e-3))" \
    || log "train: WARNING self-check (b) fails on some seed (see the shufflelabels DONE.json)"
  echo "done $(date -u +%FT%TZ): XENC-U s0r seeds 0-2, standalone S0 seed 0, shuffled-label self-check seeds 0-2 (folds 1-4 only; fold 0 neither scored nor read)" > $MOD/TRAIN_DONE
  log "train: TRAIN_DONE; stopped before the reading (read_p1.py --look 1 is the main session's, after the R20 supplement)"
}

do_shuffle_export() {
  # L-e's evidence (only when the main session runs L-e): fold 0 with the donor spectra, same lists, same models
  local SH=$OUT/export_shuffle
  if [ -f $SH/f0/SCORED.json ]; then log "shuffle export: done"; return 0; fi
  $PY $HERE/xenc_export.py prep --fold 0 --shuffle-spectra --donor-rule ${XENC_DONOR_RULE:-pairlab} --out $SH \
    >> $LOGS/export_shuffle.log 2>&1 || fail "shuffle prep"
  admit "shuffle export" 12
  XENC_THREADS=2 $PY $HERE/xenc_export.py score --fold 0 --out $SH --device cuda --workers 40 --block $BLOCK >> $LOGS/export_shuffle.log 2>&1 &
  echo "shuffle export pid $! $(date -u +%FT%TZ)" >> $OUT/pids.txt
  wait $! || fail "shuffle export (see $LOGS/export_shuffle.log)"
  if [ "${XENC_DONOR_RULE:-pairlab}" = pairlab ]; then
    $PY $HERE/xenc_export.py placebo_check --fold 0 --out $SH --real $EXP >> $LOGS/export_shuffle.log 2>&1 || fail "placebo check (see $LOGS/export_shuffle.log)"
  fi
  log "shuffle export: fold 0 scored with the placebo spectra (rule ${XENC_DONOR_RULE:-pairlab})"
}

do_t1r_timing() {
  # R20-c's budget rule: no dev number; one run extrapolated from a timing smoke on folds 1-4; > 40 min -> d 64; still -> 1 peak layer
  local d=96 l=2 est
  for cfg in "96 2" "64 2" "64 1"; do
    set -- $cfg; d=$1; l=$2
    XENC_THREADS=16 $PY $HERE/xenc_t1r.py timing --d $d --peak-layers $l --out $MOD >> $LOGS/t1r_timing.log 2>&1 || fail "t1r timing d $d L $l"
    est=$($PY -c "import json; print(json.load(open('$MOD/t1r_timing_d${d}_L${l}.json'))['estimated_minutes_one_run'])")
    log "t1r timing: d $d, peak layers $l -> $est min for one run"
    $PY -c "import json,sys; sys.exit(0 if json.load(open('$MOD/t1r_timing_d${d}_L${l}.json'))['within_budget'] else 1)" && break
  done
  echo "d $d peak_layers $l (estimate $est min; budget 40)" > $MOD/T1R_CONFIG
  log "t1r timing: proposed configuration d $d, peak layers $l (to be registered in the R20 supplement before look 2)"
}

do_t1r() {
  # trains T1r seed 0 with the registered configuration (XENC_T1R_D, XENC_T1R_L); only after look 1 asks for it
  [ -n "${XENC_T1R_D:-}" ] && [ -n "${XENC_T1R_L:-}" ] || fail "t1r: set XENC_T1R_D and XENC_T1R_L to the registered values"
  admit "t1r" 45
  XENC_THREADS=${XENC_THREADS:-32} $PY $HERE/xenc_t1r.py fit --seed 0 --d $XENC_T1R_D --peak-layers $XENC_T1R_L --export $EXP --out $MOD \
    >> $LOGS/train_t1r.log 2>&1 &
  echo "train t1r pid $! $(date -u +%FT%TZ)" >> $OUT/pids.txt
  wait $! || fail "t1r training (see $LOGS/train_t1r.log)"
  log "t1r: trained (stopped before look 2)"
}

case $STAGE in
  export) do_export ;;
  pins) do_pins ;;
  train) do_train ;;
  all) do_export && do_pins && do_train ;;
  shuffle) do_shuffle_export ;;
  t1r_timing) do_t1r_timing ;;
  t1r) do_t1r ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "driver $STAGE finished"
