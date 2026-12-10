#!/bin/bash
# XENC P3a dry chain (X-free; R21 task "KAT 与空跑"): after P2's placebo export exists (runs/probes/xenc/p2/export_sh/PLACEBO_DONE), the T1r
# stand-in X_a tables WITH the placebo column (p3a_ranks.py --standin zero / random --placebo p2/export_sh: KAT-e0 incl. rank_A_Xsh, KAT-U
# under random e on the real and the placebo evidence), then the reader's two formal dry runs under the P3a role mapping (p3a_read.py:
# views from the zero stand-in, make-dry s5 / sg, dry s5: every X - W number exactly 0; dry sg: X - W = minus W's own reading's D).
# Re-entrant (skips passed records; never deletes). Writes runs/probes/xenc/p3/t1r/DRY_CHAIN_DONE or DRY_CHAIN_FAIL (with the stage).
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p3/p3a_dry_chain.sh >> runs/probes/xenc/p3/t1r/logs/dry_chain.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
R=runs/probes/xenc/p3/t1r
S=/root/wt-xenc/scripts/probes/xenc/p3
P2=runs/probes/xenc/p2
PY=".venv/bin/python -I -B"
mkdir -p $R/logs
rm -f $R/DRY_CHAIN_FAIL
echo "$(date -u +%FT%TZ) p3a_dry_chain pid $$" >> $R/pids.txt
fail() { echo "$1" > $R/DRY_CHAIN_FAIL; echo "$(date -u +%FT%TZ) p3a_dry_chain FAIL at $1" >> $R/pids.txt; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
jpass() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
until [ -f $P2/export_sh/PLACEBO_DONE ]; do sleep 60; done
echo "$(date -u +%FT%TZ) p3a_dry_chain: PLACEBO_DONE seen" >> $R/pids.txt
for mode in zero random; do
  if ! jpass $R/dry/standin_${mode}_sh/ranks.json; then
    admit 16
    XENC_THREADS=16 $PY $S/p3a_ranks.py --standin $mode --placebo $P2/export_sh --device cuda >> $R/logs/ranks_${mode}_sh.log 2>&1 || fail "ranks $mode sh"
    echo "$(date -u +%FT%TZ) p3a_dry_chain: standin_${mode}_sh pass" >> $R/pids.txt
  fi
done
D=$R/read_x/dry
admit 20
OMP_NUM_THREADS=8 $PY $S/p3a_read.py --make-views --cand $R/dry/standin_zero_sh >> $R/logs/readx_dry.log 2>&1 || fail "read_x make-views"
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  if [ -f $D/$kind/out/read.json ]; then echo "$(date -u +%FT%TZ) p3a_dry_chain: dry $kind exists, kept" >> $R/pids.txt; continue; fi
  [ -d $D/$kind/ranks ] || { OMP_NUM_THREADS=8 $PY $S/p3a_read.py --make-dry $D/$kind/ranks --from $src >> $R/logs/readx_dry.log 2>&1 || fail "read_x make-dry $kind"; }
  OMP_NUM_THREADS=8 $PY $S/p3a_read.py --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $R/logs/readx_dry.log 2>&1 || fail "read_x dry $kind"
  echo "$(date -u +%FT%TZ) p3a_dry_chain: read_x dry $kind pass" >> $R/pids.txt
done
date -u +%FT%TZ > $R/DRY_CHAIN_DONE
echo "$(date -u +%FT%TZ) p3a_dry_chain done" >> $R/pids.txt
