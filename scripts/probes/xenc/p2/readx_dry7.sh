#!/bin/bash
# XENC P2 formal dry runs of read_x.py (R20 supplement 7), ahead of chain 7's readx stage (which repeats them, deterministically, after the
# stand-in tables exist): views from the rehearsal tables p2/dry/x_eq_w_archive (candidate := S_g6''s archive = W; the dry tables do not
# read the candview's X columns), then kind s5 (X := W: every X - W number 0, sigma = the floor) and kind sg (X := S_g: X - W = minus W's
# own reading). CPU only; memory admission before each step: cgroup total_rss + total_shmem + 10 GB <= 88 GB. Writes p2/read_x/{views.json,
# candview, wview, wread.json, dry/<kind>/{ranks,out}} and p2/read_x/dry/READX_DRY7_DONE.
#   setsid nohup bash runs/probes/xenc/p2/logs/readx_dry7.<stamp>.sh >> runs/probes/xenc/p2/logs/readx_dry7.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
P2=runs/probes/xenc/p2
RX=/root/wt-xenc/scripts/probes/xenc/p2/read_x.py
D=$P2/read_x/dry
PY=".venv/bin/python -I"
LOG=$P2/logs/readx_dry7.log
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 88 ]; do sleep 30; done; }
echo "$(date -u +%FT%TZ) readx_dry7 pid $$ (read_x sha256 $(sha256sum $RX | cut -c1-16))" >> $P2/pids.txt
rm -f $D/READX_DRY7_DONE $D/READX_DRY7_FAIL
admit 10
OMP_NUM_THREADS=8 $PY $RX --make-views --cand $P2/dry/x_eq_w_archive >> $LOG 2>&1 || { echo make-views > $D/READX_DRY7_FAIL; exit 1; }
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  rm -rf $D/$kind
  admit 10
  OMP_NUM_THREADS=8 $PY $RX --make-dry $D/$kind/ranks --from $src >> $LOG 2>&1 || { echo "make-dry $kind" > $D/READX_DRY7_FAIL; exit 1; }
  admit 10
  OMP_NUM_THREADS=8 $PY $RX --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $LOG 2>&1 || { echo "dry $kind" > $D/READX_DRY7_FAIL; exit 1; }
  echo "$(date -u +%FT%TZ) readx_dry7 $kind pass" >> $P2/pids.txt
done
date -u +%FT%TZ > $D/READX_DRY7_DONE
echo "$(date -u +%FT%TZ) readx_dry7 done" >> $P2/pids.txt
