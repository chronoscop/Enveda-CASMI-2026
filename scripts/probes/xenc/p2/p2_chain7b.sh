#!/bin/bash
# XENC P2 CV chain 7b (R20 supplement 7): the rest of chain 7 after its matcher training, without its readx stage (the two formal dry runs
# were made by readx_dry7.sh with the final read_x.py; they need no placebo). Replaces chain 7's driver, which was stopped (its own
# process, pid 286837) while it waited on the placebo export of fold 0 (pid 291929, left running). Stages, each re-entrant (skips what is
# done; a failure writes runs/probes/xenc/p2/CHAIN7B_FAIL with its name and stops):
#   shscore   the placebo scoring of every part still unscored: x2_export.py --part sh_inc|sh_res score (GPU per block under the lock
#             convention, one fold at a time; the fold-0 sh_inc run already running is waited for, never doubled)
#   shmerge   x2_merge.py --sources placebo --fold k; x2_placebo.py check --fold k; x2_placebo.py summary (PLACEBO_DONE)
#   ranks     x2_ranks.py --standin zero / random --placebo p2/export_sh (KAT-e0 incl. the placebo column; KAT-U under random e)
#   summary   x2_summary.py (cv_side_summary.json, code_p2_cv.sha256, outputs_p2_cv.sha256)
# Memory admission before each heavy step: cgroup total_rss + total_shmem + step peak <= 88 GB.
#   setsid nohup bash runs/probes/xenc/p2/logs/p2_chain7b.<stamp>.sh [from-stage] >> runs/probes/xenc/p2/logs/chain7b.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
P2=runs/probes/xenc/p2
S=/root/wt-xenc/scripts/probes/xenc/p2
LOG=$P2/logs
PY=".venv/bin/python -I -B"
WORKERS=${XENC_WORKERS:-6}
FROM=${1:-shscore}
WAIT_PID=${XENC_WAIT_PID:-291929}
rm -f $P2/CHAIN7B_FAIL
echo "$(date -u +%FT%TZ) p2_chain7b pid $$ from $FROM (workers $WORKERS; waits for pid $WAIT_PID)" >> $P2/pids.txt
fail() { echo "$1" > $P2/CHAIN7B_FAIL; echo "$(date -u +%FT%TZ) p2_chain7b FAIL at $1" >> $P2/pids.txt; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 88 ]; do sleep 30; done; }
jpass() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
stages=(shscore shmerge ranks summary)
run=0
for st in "${stages[@]}"; do
  [ "$st" = "$FROM" ] && run=1
  [ "$run" = "0" ] && continue
  echo "$(date -u +%FT%TZ) chain7b stage $st start" >> $P2/pids.txt
  case $st in
    shscore)
      while kill -0 $WAIT_PID 2>/dev/null; do sleep 20; done
      for part in sh_inc sh_res; do
        for k in 0 1 2 3 4; do
          [ -f $P2/$part/export/f$k/SCORED.json ] && continue
          admit 14
          XENC_THREADS=2 setsid $PY $S/x2_export.py --part $part score --fold $k --device cuda --workers $WORKERS --block 64 \
            >> $LOG/export7_${part}_f$k.log 2>&1 < /dev/null &
          sp=$!; echo "$(date -u +%FT%TZ) chain7b placebo export $part fold $k pid $sp" >> $P2/pids.txt
          wait $sp || fail "placebo export $part score f$k (pid $sp)"
        done
      done ;;
    shmerge)
      for k in 0 1 2 3 4; do
        [ -f $P2/export_sh/f$k/SCORED.json ] || { admit 16; $PY $S/x2_merge.py --sources placebo --fold $k >> $LOG/merge7_sh.log 2>&1 || fail "placebo merge f$k"; }
        jpass $P2/export_sh/f$k/placebo_s5.json || { $PY $S/x2_placebo.py check --fold $k >> $LOG/placebo7.log 2>&1 || fail "placebo check f$k"; }
      done
      $PY $S/x2_placebo.py summary >> $LOG/placebo7.log 2>&1 || fail "placebo summary" ;;
    ranks)
      jpass $P2/dry/standin_zero_sh/ranks.json || { admit 30; XENC_THREADS=16 $PY $S/x2_ranks.py --standin zero --device cpu --placebo $P2/export_sh >> $LOG/ranks7_zero.log 2>&1 || fail "ranks zero (KAT-e0)"; }
      jpass $P2/dry/standin_random_sh/ranks.json || { admit 30; XENC_THREADS=16 $PY $S/x2_ranks.py --standin random --device cpu --placebo $P2/export_sh >> $LOG/ranks7_random.log 2>&1 || fail "ranks random (KAT-U)"; } ;;
    summary)
      $PY $S/x2_summary.py >> $LOG/summary7.log 2>&1 || fail summary ;;
  esac
  echo "$(date -u +%FT%TZ) chain7b stage $st done" >> $P2/pids.txt
done
date -u +%FT%TZ > $P2/CHAIN7B_DONE
echo "$(date -u +%FT%TZ) p2_chain7b done" >> $P2/pids.txt
