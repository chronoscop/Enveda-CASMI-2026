#!/bin/bash
# XENC P3a successor's driver (TUNE registration appendix R21; main-session rulings 2026-12-09 17:12 / 17:25 AZ,
# runs/probes/xenc/p3/RULING_memory.md; P3a hand-over task 17:3x AZ). Priority P2 > P3b > P3a: every big step is admitted by
# p3a_admit.py (P2's heavy CV steps done or 12-09 19:30 AZ; P3b's tree driver running or its trees done; cgroup rss + shmem + the step's
# peak + P3b's unpeaked reserves (trees 52, networks 28) <= 110 GB; from 12-09 23:30 AZ the P3b condition is dropped). Re-entrant: every
# stage skips what is done; a failing stage writes runs/probes/xenc/p3/t1r/CHAIN_FAIL (its name) and stops the chain.
#   train    (background) p3a_train.sh --parallel 1 --round-steps 1000 (one GPU round = ~1000 steps, then 1 s free): the 15 T1r fold matchers (5 folds x seeds 0-2) resumed from the round checkpoints
#            (f0_s0..s2 after epoch 2) + the seed-0 shuffled-label self-checks on folds 0 and 1 (main-session ruling); peak estimate 40 GB
#            (the parent's five-fold inputs + one child); up to 3 launches (a launch resumes after the last finished epoch)
#   dry      (needs p2/export_sh/PLACEBO_DONE; waits for the inherited P3a jobs 311704 / 314541 / 317610) p3a_ranks.py --standin zero /
#            random --placebo p2/export_sh (KAT-e0 incl. rank_A_Xsh; KAT-U on the real and the placebo evidence), 16 GB each, GPU per
#            scoring call under the lock convention; then p3a_read.py --make-views --cand t1r/dry/standin_zero_sh and the two formal dry runs
#            (kind s5 / sg; kept when their read.json exists: the 12-09 17:25 rehearsal made them with P2's readx_dry7 recipe)
#   ext      (after TRAIN_DONE + train_record pass) p3a_ext_rerank.py --models <the 15 T1r model.pt> -> t1r/ext (X_a's external rows; no
#            answer read), then p3a_ext_lists.py --rows t1r/ext (the external reading's lists format; needs t1r/ext_lists_gate/gate.json)
#   summary  p3a_summary.py (t1r/p3a_summary.json, code_p3a.sha256, outputs_p3a.sha256); t1r/P3A_CHAIN_DONE
# Nothing here reads an answer or computes a statistic of X_a: the real X_a CV tables (p3a_ranks.py --real, refused until registration.md
# carries its sha256) and the reading are the main session's.
#   cd /root/Enveda-CASMI-2026 && cp /root/wt-xenc/scripts/probes/xenc/p3/p3a_chain.sh runs/probes/xenc/p3/t1r/logs/p3a_chain.<stamp>.sh && \
#   setsid nohup bash runs/probes/xenc/p3/t1r/logs/p3a_chain.<stamp>.sh >> runs/probes/xenc/p3/t1r/logs/chain.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
R=runs/probes/xenc/p3/t1r
S=/root/wt-xenc/scripts/probes/xenc/p3
P2=runs/probes/xenc/p2
PY=".venv/bin/python -I -B"
L=$R/logs
mkdir -p $L
rm -f $R/CHAIN_FAIL
log() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/chain.log; }
pid_note() { echo "$(date -u +%FT%TZ) $*" >> $R/pids.txt; }
fail() { echo "$1" > $R/CHAIN_FAIL; log "FAIL at $1"; pid_note "p3a_chain FAIL at $1"; exit 1; }
jpass() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pass') is True else 1)" "$1"; }
alive() { [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2> /dev/null; }
no_twin() {   # never two writers: wait while another instance of this P3a script runs (e.g. left by a stopped driver)
  local n=0
  while pgrep -f "/xenc/p3/$1" > /dev/null; do [ $((n % 20)) -eq 0 ] && log "waiting: another $1 is running ($(pgrep -f "/xenc/p3/$1" | tr '\n' ' '))"; n=$((n + 1)); sleep 60; done
}
admit() {   # $1 need GB, $2 what; extra args to p3a_admit.py
  local need=$1 what=$2 n=0 line; shift 2
  while true; do
    line=$($PY $S/p3a_admit.py --need $need "$@" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then log "$what: $line"; return 0; fi
    [ $((n % 20)) -eq 0 ] && log "$what: $line"
    n=$((n + 1)); sleep 60
  done
}
pid_note "p3a_chain pid $$ ($(sha256sum $0 | cut -c1-16))"
log "p3a_chain pid $$ start"
# ---- train (background) ----------------------------------------------------------------------------------------------------------------
TRAIN_PID=""
if [ ! -f $R/models/TRAIN_DONE ]; then
  admit 40 "train admission" --wait-p2
  (
    for attempt in 1 2 3; do
      no_twin p3a_train.py
      XENC_THREADS=4 bash $S/p3a_train.sh --parallel 1 --round-steps 1000 >> $L/train_driver.out 2>&1 < /dev/null
      [ -f $R/models/TRAIN_DONE ] && exit 0
      log "train launch $attempt ended without TRAIN_DONE ($(cat $R/models/TRAIN_EXIT 2> /dev/null)); tail: $(tail -2 $L/train.log | tr '\n' ' ' | cut -c1-300)"
      [ $attempt -lt 3 ] && { sleep 120; $PY $S/p3a_admit.py --need 40 --wait-p2 > /dev/null 2>&1 || admit 40 "train re-admission" --wait-p2; }
    done
    exit 1
  ) &
  TRAIN_PID=$!
  pid_note "p3a_chain train loop pid $TRAIN_PID"
  log "train loop pid $TRAIN_PID"
  sleep 600        # the parent builds its five-fold inputs and the first child prepares before the dry stage is admitted
fi
# ---- dry: the stand-in X_a tables with the placebo column, views, formal dry runs --------------------------------------------------------
inherited() { alive $1 && tr '\0' ' ' < /proc/$1/cmdline 2> /dev/null | grep -q "$2"; }      # the predecessor's jobs (pid + its command)
while inherited 311704 p3a_ext_rerank.py || inherited 314541 p3a_ranks.py || inherited 317610 readx_dry_rehearsal.sh; do sleep 30; done
until [ -f $P2/export_sh/PLACEBO_DONE ]; do sleep 60; done
log "dry: PLACEBO_DONE seen"
for mode in zero random; do
  if ! jpass $R/dry/standin_${mode}_sh/ranks.json; then
    admit 16 "dry ranks $mode" --wait-p2
    no_twin p3a_ranks.py
    XENC_THREADS=16 $PY $S/p3a_ranks.py --standin $mode --placebo $P2/export_sh --device cuda >> $L/ranks_${mode}_sh.log 2>&1 || fail "dry ranks $mode sh"
    log "dry: standin_${mode}_sh pass"
  fi
done
D=$R/read_x/dry
if ! grep -q "\"cand_from\": \"$R/dry/standin_zero_sh\"" $R/read_x/views.json 2> /dev/null; then
  admit 10 "read_x make-views"
  OMP_NUM_THREADS=8 $PY $S/p3a_read.py --make-views --cand $R/dry/standin_zero_sh >> $L/readx_dry.log 2>&1 || fail "read_x make-views"
fi
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  if [ -f $D/$kind/out/read.json ]; then log "dry $kind: read.json exists, kept"; continue; fi
  admit 10 "read_x dry $kind"
  [ -d $D/$kind/ranks ] || { OMP_NUM_THREADS=8 $PY $S/p3a_read.py --make-dry $D/$kind/ranks --from $src >> $L/readx_dry.log 2>&1 || fail "read_x make-dry $kind"; }
  OMP_NUM_THREADS=8 $PY $S/p3a_read.py --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $L/readx_dry.log 2>&1 || fail "read_x dry $kind"
  log "dry $kind pass"
done
log "dry stage done"
# ---- wait for the training ------------------------------------------------------------------------------------------------------------
if [ -n "$TRAIN_PID" ]; then wait $TRAIN_PID || fail "train (3 launches without TRAIN_DONE)"; fi
[ -f $R/models/TRAIN_DONE ] && jpass $R/models/train_record.json || fail "train (no TRAIN_DONE / train_record pass)"
log "TRAIN_DONE $(cat $R/models/TRAIN_DONE)"
# ---- ext: X_a's external rows and lists -----------------------------------------------------------------------------------------------
if [ ! -f $R/ext/research.json ]; then
  admit 6 "ext re-ordering" --no-p3b-rule
  no_twin p3a_ext_rerank.py
  MODELS=$(for k in 0 1 2 3 4; do for s in 0 1 2; do printf "%s," "$R/models/f${k}_s${s}/model.pt"; done; done | sed 's/,$//')
  XENC_THREADS=8 $PY $S/p3a_ext_rerank.py --models $MODELS --device cuda --out $R/ext >> $L/ext.log 2>&1 || fail "ext re-ordering"
fi
if [ ! -f $R/ext/lists.json ]; then
  jpass $R/ext_lists_gate/gate.json || { $PY $S/p3a_ext_lists.py --gate --out $R/ext_lists_gate >> $L/ext_lists.log 2>&1 || fail "ext lists gate"; }
  $PY $S/p3a_ext_lists.py --rows $R/ext --out $R/ext >> $L/ext_lists.log 2>&1 || fail "ext lists"
fi
# ---- summary --------------------------------------------------------------------------------------------------------------------------
$PY $S/p3a_summary.py >> $L/summary.log 2>&1 || fail summary
date -u +%FT%TZ > $R/P3A_CHAIN_DONE
log "P3A_CHAIN_DONE"
pid_note "p3a_chain done"
