#!/bin/bash
# XENC P2 step 1 driver (R20 supplement 5 item 1): W = S_g6' alias-on rebuild, folds 0-4, at most two folds at a time, then KAT-W.
# Memory admission before each fold: cgroup total_rss + total_shmem + 20 GB x (my folds started < 6 min ago, not yet at their peak)
# + 20 GB <= 88 GB; else wait. A failing fold stops the driver (W_FAIL); no later fold is started. Re-entrant: build_x.py skips a fold whose
# record exists and passed. Writes runs/probes/xenc/p2/{pids.txt, w/W_DONE | w/W_FAIL}, logs under runs/probes/xenc/p2/logs.
#   setsid nohup bash runs/probes/xenc/p2/logs/w_build.<stamp>.sh >> runs/probes/xenc/p2/logs/w_driver.out 2>&1 < /dev/null &
# (no set -u: empty associative arrays)
cd /root/Enveda-CASMI-2026 || exit 1
P2=runs/probes/xenc/p2
LOG=$P2/logs
BX=/root/wt-xenc/scripts/probes/xenc/p2/build_x.py
THREADS=${XENC_W_THREADS:-16}
MAXPAR=${XENC_W_PAR:-2}
mkdir -p $LOG $P2/w
rm -f $P2/w/W_FAIL
echo "$(date -u +%FT%TZ) w_build driver pid $$ (threads $THREADS, parallel $MAXPAR, build_x sha256 $(sha256sum $BX | cut -c1-16))" >> $P2/pids.txt

mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }

declare -A PID=() START=()
fail=0
queue=(0 1 2 3 4)
while :; do
  # reap finished folds
  for k in "${!PID[@]}"; do
    p=${PID[$k]}
    if ! kill -0 "$p" 2>/dev/null; then
      wait "$p"; rc=$?
      echo "$(date -u +%FT%TZ) fold $k pid $p exit $rc" >> $P2/pids.txt
      unset "PID[$k]" "START[$k]"
      if [ "$rc" != "0" ]; then fail=1; echo "fold $k exit $rc" > $P2/w/W_FAIL; fi
    fi
  done
  if [ "$fail" = "1" ]; then
    if [ "${#PID[@]}" = "0" ]; then echo "$(date -u +%FT%TZ) stopped after a failure" >> $P2/pids.txt; exit 1; fi
    sleep 10; continue
  fi
  if [ "${#queue[@]}" = "0" ] && [ "${#PID[@]}" = "0" ]; then break; fi
  if [ "${#queue[@]}" -gt 0 ] && [ "${#PID[@]}" -lt "$MAXPAR" ]; then
    now=$(date +%s); young=0
    for k in "${!START[@]}"; do [ $((now - ${START[$k]})) -lt 360 ] && young=$((young + 1)); done
    need=$(( $(mem_gb) + 20 * young + 20 ))
    if [ -f /tmp/casmi_gpu_priority ] && [ "${#PID[@]}" -gt 0 ]; then need=999; fi
    if [ "$need" -le 88 ]; then
      k=${queue[0]}; queue=("${queue[@]:1}")
      S6_BUILD_THREADS=$THREADS setsid .venv/bin/python -I -B $BX --stage build --fold $k >> $LOG/w_build_f$k.log 2>&1 < /dev/null &
      PID[$k]=$!; START[$k]=$(date +%s)
      echo "$(date -u +%FT%TZ) fold $k started pid ${PID[$k]} (admission need ${need} GB)" >> $P2/pids.txt
      sleep 5; continue
    fi
  fi
  sleep 20
done
.venv/bin/python -I -B $BX --stage summary >> $LOG/w_summary.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) summary exit $rc" >> $P2/pids.txt
if [ "$rc" = "0" ]; then date -u +%FT%TZ > $P2/w/W_DONE; else echo "summary exit $rc" > $P2/w/W_FAIL; exit 1; fi
