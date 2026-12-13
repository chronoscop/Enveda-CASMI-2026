# Rechecker's suggestion (optional; not on any reading path, reads only): source inside the P3b admission lock before a P2' heavy /
# one-shot step, then call  p2n_wait_room <reserve GB> [limit GB, default 110]. It waits until
#   cgroup (total_rss + total_shmem) + the unpeaked part of every LIVE P3b run (runs/probes/xenc/p3/b/logs/run_*: "PID RESERVE";
#   max(0, RESERVE - summed RSS of PID and its descendants); run files whose PID is dead are ignored) + <reserve> <= limit
# i.e. P3b's own admission arithmetic (p3b_admit.sh) applied to the P2' step, so P3b runs started before the lock cannot outgrow it.
# POSIX sh (flock -c runs sh). Run from /root/Enveda-CASMI-2026.
p2n_mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d\n", (r + s) / 1e9}' /sys/fs/cgroup/memory/memory.stat; }
p2n_tree_rss_gb() { ps -e -o pid=,ppid=,rss= | awk -v root="$1" '{ par[$1] = $2; rs[$1] = $3 }
  END { inset[root] = 1; g = 1; while (g) { g = 0; for (x in par) if (!(x in inset) && (par[x] in inset)) { inset[x] = 1; g = 1 } }
        s = 0; for (x in inset) if (x in rs) s += rs[x]; printf "%d\n", s * 1024 / 1e9 }'; }
p2n_p3b_unpeaked_gb() {
  t=0
  for f in runs/probes/xenc/p3/b/logs/run_*; do
    [ -f "$f" ] || continue
    read p r < "$f" || continue
    [ -n "$p" ] && [ -n "$r" ] || continue
    kill -0 "$p" 2> /dev/null || continue
    u=$(( r - $(p2n_tree_rss_gb "$p") )); [ "$u" -gt 0 ] && t=$(( t + u ))
  done
  echo "$t"
}
p2n_wait_room() {
  lim=${2:-110}
  while :; do
    m=$(p2n_mem_gb); u=$(p2n_p3b_unpeaked_gb)
    [ $(( m + u + $1 )) -le "$lim" ] && { echo "p2n_wait_room: rss+shmem $m + P3b unpeaked $u + reserve $1 <= $lim GB: go"; return 0; }
    echo "p2n_wait_room: rss+shmem $m + P3b unpeaked $u + reserve $1 > $lim GB: waiting 30 s ($(date -u +%H:%M:%SZ))"
    sleep 30
  done
}
