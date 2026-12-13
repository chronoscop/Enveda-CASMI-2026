#!/bin/bash
# XENC P2 CV chain after W (R20 supplement 5 items 2-3): lists + KAT-2' -> pins (KAT-U main, KAT-U' cs) -> increments export (P1's exporter:
# p2/inc, p2/inc_res; fold k by fold k's models) -> merged export per fold -> KAT-3' -> five-fold OOF matchers (TRAIN_DONE only when the
# self-checks pass) -> X rank tables with the zero / random stand-ins (KAT-e0, KAT-U; no real matcher) .
# Stages are re-entrant (each skips what is done). A failing stage stops the chain (CHAIN_FAIL with the stage name).
#   setsid nohup bash runs/probes/xenc/p2/logs/p2_chain.<stamp>.sh [from-stage] >> runs/probes/xenc/p2/logs/chain.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
P2=runs/probes/xenc/p2
S=/root/wt-xenc/scripts/probes/xenc/p2
LOG=$P2/logs
PY=".venv/bin/python -I -B"
WORKERS=${XENC_WORKERS:-8}
FROM=${1:-lists}
mkdir -p $LOG
rm -f $P2/CHAIN_FAIL
echo "$(date -u +%FT%TZ) p2_chain pid $$ from $FROM (workers $WORKERS)" >> $P2/pids.txt
fail() { echo "$1" > $P2/CHAIN_FAIL; echo "$(date -u +%FT%TZ) p2_chain FAIL at $1" >> $P2/pids.txt; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { # admit <peak GB>: wait until cgroup rss + shmem + peak <= 88 GB
  while [ $(( $(mem_gb) + $1 )) -gt 88 ]; do sleep 30; done
}
stages=(lists pins export merge kat3 train ranks)
run=0
for st in "${stages[@]}"; do
  [ "$st" = "$FROM" ] && run=1
  [ "$run" = "0" ] && continue
  echo "$(date -u +%FT%TZ) stage $st start" >> $P2/pids.txt
  case $st in
    lists)
      until [ -f $P2/w/W_DONE ]; do [ -f $P2/w/W_FAIL ] && fail "W (w/W_FAIL)"; sleep 30; done
      admit 20; $PY $S/x2_lists.py >> $LOG/lists.log 2>&1 || fail lists ;;
    pins)
      admit 20; $PY $S/x2_pins.py --part main >> $LOG/pins.log 2>&1 || fail pins_main
      $PY $S/x2_pins.py --part cs >> $LOG/pins.log 2>&1 || fail pins_cs ;;
    export)
      for part in inc inc_res; do
        $PY $S/x2_export.py --part $part prep --fold 0,1,2,3,4 >> $LOG/export_${part}_prep.log 2>&1 || fail "export $part prep"
      done
      for part in inc inc_res; do
        pids=()
        for k in 0 1 2 3 4; do
          admit 12
          XENC_THREADS=2 setsid $PY $S/x2_export.py --part $part score --fold $k --device cuda --workers $WORKERS --block 64 \
            >> $LOG/export_${part}_f$k.log 2>&1 < /dev/null &
          pids+=($!); echo "$(date -u +%FT%TZ) export $part fold $k pid $!" >> $P2/pids.txt
          sleep 20
        done
        for p in "${pids[@]}"; do wait $p || fail "export $part score (pid $p)"; done
      done ;;
    merge)
      for k in 0 1 2 3 4; do admit 16; $PY $S/x2_merge.py --fold $k >> $LOG/merge.log 2>&1 || fail "merge f$k"; done ;;
    kat3)
      for k in 0 1 2 3 4; do $PY $S/x2_kat3.py --fold $k --strict >> $LOG/kat3.log 2>&1 || fail "kat3 f$k"; done ;;
    train)
      admit 40; XENC_THREADS=24 $PY $S/x2_train.py >> $LOG/train.log 2>&1 || fail train ;;
    ranks)
      admit 25; XENC_THREADS=16 $PY $S/x2_ranks.py --standin zero --device cpu >> $LOG/ranks_zero.log 2>&1 || fail "ranks zero (KAT-e0)"
      admit 25; XENC_THREADS=16 $PY $S/x2_ranks.py --standin random --device cpu >> $LOG/ranks_random.log 2>&1 || fail "ranks random (KAT-U)" ;;
  esac
  echo "$(date -u +%FT%TZ) stage $st done" >> $P2/pids.txt
done
date -u +%FT%TZ > $P2/CHAIN_DONE
echo "$(date -u +%FT%TZ) p2_chain done" >> $P2/pids.txt
