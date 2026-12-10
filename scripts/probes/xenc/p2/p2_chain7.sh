#!/bin/bash
# XENC P2 CV chain under R20 supplement 7 (N2 pins; five-fold placebo export prepared, not read). Stages, each re-entrant (skips what is
# done; a failing stage writes runs/probes/xenc/p2/CHAIN7_FAIL with its name and stops the chain):
#   lists      x2_lists.py: W's lists (main, cs), KAT-2', increments plan                       (needs w/W_DONE + w/kat_w.json pass)
#   pins       x2_pins.py --part main / cs: supplement 7 N2 pins, KAT-U7 / KAT-U' (cs)
#   export     x2_export.py --part inc / inc_res: prep, then score (fold k by fold k's models; GPU per block under the lock convention)
#   merge      x2_merge.py --fold k (P1's export + increments -> p2/export/f<k>)
#   kat3       x2_kat3.py --fold k --strict (KAT-3')
#   shprep     x2_placebo.py plan; x2_export.py --part sh_inc / sh_res prep --shuffle-spectra --donor-rule pairlab (CPU)
#   train+sh   x2_train.py (15 OOF matchers + 5 shuffled-label self-checks; TRAIN_DONE only when they pass) in parallel with the
#              placebo scoring (x2_export.py --part sh_inc / sh_res score, one fold at a time)
#   shmerge    x2_merge.py --sources placebo --fold k; x2_placebo.py check --fold k; x2_placebo.py summary (PLACEBO_DONE)
#   ranks      x2_ranks.py --standin zero / random --placebo p2/export_sh (KAT-e0 incl. the placebo column; KAT-U under random e)
#   readx      read_x.py --make-views --cand p2/dry/standin_zero_sh; the two formal dry runs (s5: X := W, every X - W number 0; sg: X := S_g,
#              X - W = minus W's own reading's D numbers)
# Nothing here reads a real matcher's X: the real X tables (x2_ranks.py --real) and the reading are the main session's, after registration.
# Memory admission before each heavy step: cgroup total_rss + total_shmem + step peak <= 88 GB. Threads: export workers 6 per fold.
#   setsid nohup bash runs/probes/xenc/p2/logs/p2_chain7.<stamp>.sh [from-stage] >> runs/probes/xenc/p2/logs/chain7.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
P2=runs/probes/xenc/p2
S=/root/wt-xenc/scripts/probes/xenc/p2
LOG=$P2/logs
PY=".venv/bin/python -I -B"
WORKERS=${XENC_WORKERS:-6}
FROM=${1:-lists}
mkdir -p $LOG
rm -f $P2/CHAIN7_FAIL
echo "$(date -u +%FT%TZ) p2_chain7 pid $$ from $FROM (workers $WORKERS)" >> $P2/pids.txt
fail() { echo "$1" > $P2/CHAIN7_FAIL; echo "$(date -u +%FT%TZ) p2_chain7 FAIL at $1" >> $P2/pids.txt; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 88 ]; do sleep 30; done; }
jpass() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
stages=(lists pins export merge kat3 shprep train_sh shmerge ranks readx)
run=0
for st in "${stages[@]}"; do
  [ "$st" = "$FROM" ] && run=1
  [ "$run" = "0" ] && continue
  echo "$(date -u +%FT%TZ) chain7 stage $st start" >> $P2/pids.txt
  case $st in
    lists)
      jpass $P2/w/kat_w.json && [ -f $P2/w/W_DONE ] || fail "W (KAT-W not passed)"
      if ! jpass $P2/base/base.json; then admit 20; $PY $S/x2_lists.py >> $LOG/lists7.log 2>&1 || fail lists; fi ;;
    pins)
      jpass $P2/base/pins.json && grep -q '"rule": "supplement 7' $P2/base/pins.json || { admit 20; $PY $S/x2_pins.py --part main >> $LOG/pins7.log 2>&1 || fail pins_main; }
      jpass $P2/base_cs/pins.json && grep -q '"rule": "supplement 7' $P2/base_cs/pins.json || { admit 20; $PY $S/x2_pins.py --part cs >> $LOG/pins7.log 2>&1 || fail pins_cs; } ;;
    export)
      for part in inc inc_res; do
        $PY $S/x2_export.py --part $part prep --fold 0,1,2,3,4 >> $LOG/export7_${part}_prep.log 2>&1 || fail "export $part prep"
      done
      for part in inc inc_res; do
        pids=()
        for k in 0 1 2 3 4; do
          [ -f $P2/$part/export/f$k/SCORED.json ] && continue
          admit 12
          XENC_THREADS=2 setsid $PY $S/x2_export.py --part $part score --fold $k --device cuda --workers $WORKERS --block 64 \
            >> $LOG/export7_${part}_f$k.log 2>&1 < /dev/null &
          pids+=($!); echo "$(date -u +%FT%TZ) chain7 export $part fold $k pid $!" >> $P2/pids.txt
          sleep 20
        done
        for p in "${pids[@]}"; do wait $p || fail "export $part score (pid $p)"; done
      done ;;
    merge)
      for k in 0 1 2 3 4; do
        [ -f $P2/export/f$k/SCORED.json ] && continue
        admit 16; $PY $S/x2_merge.py --fold $k >> $LOG/merge7.log 2>&1 || fail "merge f$k"
      done ;;
    kat3)
      for k in 0 1 2 3 4; do
        jpass $P2/export/f$k/kat3.json && continue
        $PY $S/x2_kat3.py --fold $k --strict >> $LOG/kat3_7.log 2>&1 || fail "kat3 f$k"
      done ;;
    shprep)
      [ -f $P2/sh_plan.json ] || { $PY $S/x2_placebo.py plan >> $LOG/placebo7.log 2>&1 || fail "placebo plan"; }
      for part in sh_inc sh_res; do
        $PY $S/x2_export.py --part $part prep --fold 0,1,2,3,4 --shuffle-spectra --donor-rule pairlab >> $LOG/export7_${part}_prep.log 2>&1 \
          || fail "export $part prep"
      done ;;
    train_sh)
      tp=""
      if [ ! -f $P2/models/TRAIN_DONE ]; then
        admit 40
        XENC_THREADS=24 setsid $PY $S/x2_train.py >> $LOG/train7.log 2>&1 < /dev/null &
        tp=$!; echo "$(date -u +%FT%TZ) chain7 train pid $tp" >> $P2/pids.txt
        sleep 120
      fi
      for part in sh_inc sh_res; do
        for k in 0 1 2 3 4; do
          [ -f $P2/$part/export/f$k/SCORED.json ] && continue
          admit 14
          XENC_THREADS=2 setsid $PY $S/x2_export.py --part $part score --fold $k --device cuda --workers $WORKERS --block 64 \
            >> $LOG/export7_${part}_f$k.log 2>&1 < /dev/null &
          sp=$!; echo "$(date -u +%FT%TZ) chain7 placebo export $part fold $k pid $sp" >> $P2/pids.txt
          wait $sp || fail "placebo export $part score f$k (pid $sp)"
        done
      done
      if [ -n "$tp" ]; then wait $tp || fail "train (pid $tp)"; fi
      [ -f $P2/models/TRAIN_DONE ] || fail "train (no TRAIN_DONE)" ;;
    shmerge)
      for k in 0 1 2 3 4; do
        [ -f $P2/export_sh/f$k/SCORED.json ] || { admit 16; $PY $S/x2_merge.py --sources placebo --fold $k >> $LOG/merge7_sh.log 2>&1 || fail "placebo merge f$k"; }
        jpass $P2/export_sh/f$k/placebo_s5.json || { $PY $S/x2_placebo.py check --fold $k >> $LOG/placebo7.log 2>&1 || fail "placebo check f$k"; }
      done
      $PY $S/x2_placebo.py summary >> $LOG/placebo7.log 2>&1 || fail "placebo summary" ;;
    ranks)
      jpass $P2/dry/standin_zero_sh/ranks.json || { admit 30; XENC_THREADS=16 $PY $S/x2_ranks.py --standin zero --device cpu --placebo $P2/export_sh >> $LOG/ranks7_zero.log 2>&1 || fail "ranks zero (KAT-e0)"; }
      jpass $P2/dry/standin_random_sh/ranks.json || { admit 30; XENC_THREADS=16 $PY $S/x2_ranks.py --standin random --device cpu --placebo $P2/export_sh >> $LOG/ranks7_random.log 2>&1 || fail "ranks random (KAT-U)"; } ;;
    readx)
      RX=$S/read_x.py
      D=$P2/read_x/dry
      OMP_NUM_THREADS=8 $PY $RX --make-views --cand $P2/dry/standin_zero_sh >> $LOG/readx7.log 2>&1 || fail "read_x make-views"
      for kind in s5 sg; do
        src=$([ $kind = s5 ] && echo s5 || echo build)
        rm -rf $D/$kind
        OMP_NUM_THREADS=8 $PY $RX --make-dry $D/$kind/ranks --from $src >> $LOG/readx7.log 2>&1 || fail "read_x make-dry $kind"
        OMP_NUM_THREADS=8 $PY $RX --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $LOG/readx7.log 2>&1 || fail "read_x dry $kind"
        echo "$(date -u +%FT%TZ) chain7 read_x dry $kind pass" >> $P2/pids.txt
      done ;;
  esac
  echo "$(date -u +%FT%TZ) chain7 stage $st done" >> $P2/pids.txt
done
date -u +%FT%TZ > $P2/CHAIN7_DONE
echo "$(date -u +%FT%TZ) p2_chain7 done" >> $P2/pids.txt
