#!/bin/bash
# XENC P2' formal dry runs of p2n_read.py (TUNE R23: "两次正式空跑（s5、sg 型）先过"; P2's readx_dry7.sh with P2''s reader) and KAT-XP2:
#   views from the zero stand-in tables p2n/dry/standin_zero_sh (X' = W on every instance; placebo column present);
#   kind s5 (X := W, X_P2 := W): every X - W and X - X_P2 number exactly 0, both sigmas at their floors, (a) 0;
#   kind sg (X := S_g, X_P2 := W): X - W = minus W's own reading's D (read_x); every X - X_P2 number = the X - W number bit for bit;
#   KAT-XP2 (X' := W, X_P2 := P2's real X): every vs-X_P2 number = minus P2's formal reading (<= 1e-12).
# CPU only; memory admission before each step: cgroup total_rss + total_shmem + 16 GB <= 110 GB. Writes p2n/read_x/{views.json, candview,
# wview, wread.json, dry/<kind>/{ranks,out}, kat_xp2} and p2n/read_x/dry/READX_DRY_DONE (or READX_DRY_FAIL with the failing step).
#   setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p2n/p2n_readx_dry.sh >> runs/probes/xenc/p2n/logs/readx_dry.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
N=runs/probes/xenc/p2n
RX=/root/wt-xenc/scripts/probes/xenc/p2n/p2n_read.py
D=$N/read_x/dry
PY=".venv/bin/python -I"
LOG=$N/logs/readx_dry.log
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
mkdir -p $D $N/logs
echo "$(date -u +%FT%TZ) p2n_readx_dry pid $$ (p2n_read sha256 $(sha256sum $RX | cut -c1-16))" >> $N/pids.txt
rm -f $D/READX_DRY_DONE $D/READX_DRY_FAIL
fail() { echo "$1" > $D/READX_DRY_FAIL; echo "$(date -u +%FT%TZ) p2n_readx_dry FAIL at $1" >> $N/pids.txt; exit 1; }
[ -f $N/dry/standin_zero_sh/ranks.json ] || fail "no p2n/dry/standin_zero_sh"
admit 16
OMP_NUM_THREADS=8 $PY $RX --make-views --cand $N/dry/standin_zero_sh >> $LOG 2>&1 || fail make-views
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  rm -rf $D/$kind
  admit 16
  OMP_NUM_THREADS=8 $PY $RX --make-dry $D/$kind/ranks --from $src >> $LOG 2>&1 || fail "make-dry $kind"
  admit 16
  OMP_NUM_THREADS=8 $PY $RX --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $LOG 2>&1 || fail "dry $kind"
  echo "$(date -u +%FT%TZ) p2n_readx_dry $kind pass" >> $N/pids.txt
done
admit 16
OMP_NUM_THREADS=8 $PY $RX --kat-xp2 --cand $N/dry/standin_zero_sh >> $LOG 2>&1 || fail kat-xp2
date -u +%FT%TZ > $D/READX_DRY_DONE
echo "$(date -u +%FT%TZ) p2n_readx_dry done" >> $N/pids.txt
