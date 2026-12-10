#!/bin/bash
# XENC P2' formal training (TUNE R23): one launch of p2n_train.py (re-entrant: runs with a DONE.json are skipped, so a relaunch
# continues), after the memory admission cgroup total_rss + total_shmem + 40 GB <= 110 GB (P2's trainer peak class; R23's line) and with
# >= 10 GB free on the disk. The code's sha256 at launch -> runs/probes/xenc/p2n/logs/code_at_train_launch.<stamp>.sha256; the pid and
# the exit code -> runs/probes/xenc/p2n/pids.txt; the log -> runs/probes/xenc/p2n/logs/train.log. GPU: /tmp/casmi_gpu.lock per run
# (p2n_c's strict gate: no CPU fallback; no priority file is created).
#   setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p2n/p2n_train.sh >> runs/probes/xenc/p2n/logs/train.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
N=runs/probes/xenc/p2n
S=/root/wt-xenc/scripts/probes/xenc/p2n
X=/root/wt-xenc/scripts/probes/xenc
PY=".venv/bin/python -I -B"
mkdir -p $N/logs
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
free_gb() { df -BG --output=avail /root/Enveda-CASMI-2026 | tail -1 | tr -dc 0-9; }
stamp=$(date -u +%Y%m%dT%H%M%SZ)
sha256sum $S/p2n_c.py $S/p2n_train.py $S/p2n_train.sh $X/p2/x2_train.py $X/p2/x2c.py $X/xc.py $X/xenc_feats.py $X/xenc_train.py \
  $X/xenc_pins.py $X/xenc_export.py > $N/logs/code_at_train_launch.$stamp.sha256
echo "$(date -u +%FT%TZ) p2n_train.sh pid $$ launch $stamp (args: $*)" >> $N/pids.txt
[ "$(free_gb)" -ge 10 ] || { echo "$(date -u +%FT%TZ) p2n_train.sh pid $$ refused: disk free $(free_gb) GB < 10" >> $N/pids.txt; exit 2; }
admit 40
echo "$(date -u +%FT%TZ) p2n_train.sh pid $$ admitted (rss+shmem $(mem_gb) GB)" >> $N/pids.txt
XENC_THREADS=${XENC_THREADS:-24} $PY $S/p2n_train.py "$@" >> $N/logs/train.log 2>&1 &
tp=$!
echo "$(date -u +%FT%TZ) p2n_train.sh pid $$ trainer pid $tp" >> $N/pids.txt
wait $tp
rc=$?
echo "$(date -u +%FT%TZ) p2n_train.sh pid $$ trainer pid $tp exit $rc" >> $N/pids.txt
exit $rc
