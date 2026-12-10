# XENC P3b: one memory admission for every heavy P3b start (successor, 12-09 18:1x AZ), sourced by p3b_train.sh, p3b_build.sh,
# p3b_finals.sh and the smoke script. A start is admitted only under the admission lock runs/probes/xenc/p3/b/logs/admit.lock when
# cgroup (total_rss + total_shmem) + its reserve + the unpeaked part of every other live P3b run (logs/run_<name>: "PID RESERVE";
# max(0, reserve - the summed RSS of the PID and its descendants)) <= the limit; the process is then started with fd 8 closed and its run
# file written before the lock is released, so two P3b starts can never both count on the same free memory. Needs $L, mem_gb, now, alive.
P3B_ADMIT_LOCK=${L:?}/admit.lock
p3b_tree_rss_gb() {   # $1 PID: summed RSS of the process and its descendants, GB
  ps -e -o pid=,ppid=,rss= | awk -v root="$1" '{ par[$1] = $2; rs[$1] = $3 }
    END { inset[root] = 1; grow = 1
          while (grow) { grow = 0; for (x in par) if (!(x in inset) && (par[x] in inset)) { inset[x] = 1; grow = 1 } }
          s = 0; for (x in inset) if (x in rs) s += rs[x]; printf "%d\n", s * 1024 / 1e9 }'
}
p3b_unpeaked_others() {   # $1 own run name: the other live P3b runs' unpeaked reserves, GB
  local f p r u tot=0
  for f in $L/run_*; do
    [ -f "$f" ] || continue
    [ "${f##*/run_}" = "$1" ] && continue
    read p r < "$f" 2> /dev/null || continue
    [ -n "$p" ] && [ -n "$r" ] || continue
    alive "$p" || continue
    u=$(( r - $(p3b_tree_rss_gb $p) )); [ $u -gt 0 ] && tot=$((tot + u))
  done
  echo $tot
}
p3b_admit() {   # $1 name, $2 reserve GB, $3 limit GB, $4 deadline (epoch s), [$5 log label]; 0 = admitted, the lock held on fd 8; 99 = deadline
  local n=0 u m
  exec 8>> $P3B_ADMIT_LOCK
  while true; do
    flock 8
    u=$(p3b_unpeaked_others $1); m=$(mem_gb)
    if [ $(( m + $2 + u )) -le $3 ]; then return 0; fi
    flock -u 8
    [ $(now) -ge $4 ] && { exec 8>&-; return 99; }
    if [ $((n % 20)) -eq 0 ] && declare -F log > /dev/null; then log "${5:-$1}: waiting for room (reserve $2 GB + other P3b runs' unpeaked $u GB; rss+shmem $m GB; line $3 GB)"; fi
    n=$((n + 1)); sleep 30
  done
}
p3b_admitted() {   # $1 name, $2 PID, $3 reserve: the run file written, then the admission lock released
  echo "$2 $3" > $L/run_$1
  flock -u 8; exec 8>&-
}
p3b_done() { rm -f $L/run_$1; }
