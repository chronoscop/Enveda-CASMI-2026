#!/bin/bash
# Reviewer's re-run (XENC P2', TUNE R23) of the implementer's X-free gates, known answers and stand-in dry runs, every output under
# runs/probes/xenc/p2n/review_rerun (XENC_P2N_OUT points p2n_c's OUT there; the external wrappers are redirected by
# review_ext_harness.py). Nothing of the implementer's is written; no real P2' matcher is applied to any list; no formal mode.
# Memory admission before each step: cgroup total_rss + total_shmem + step peak <= 110 GB. One step at a time.
#   setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p2n/review/review_rerun.sh >> runs/probes/xenc/p2n/review_rerun/rerun.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
REV=/root/Enveda-CASMI-2026/runs/probes/xenc/p2n/review_rerun
S=/root/wt-xenc/scripts/probes/xenc/p2n
N=/root/Enveda-CASMI-2026/runs/probes/xenc/p2n
PY=".venv/bin/python -I -B"
export XENC_P2N_OUT=$REV
mkdir -p $REV/logs
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
step() { echo "$(date -u +%FT%TZ) review_rerun $1 exit $2" >> $REV/review_pids.txt; }
echo "$(date -u +%FT%TZ) review_rerun pid $$ start" >> $REV/review_pids.txt
sha256sum $S/*.py $S/*.sh $S/review/* > $REV/logs/code_at_rerun.sha256
# 1. p2n_read: views from the implementer's zero stand-in tables, the two formal dry runs, KAT-XP2
admit 16; OMP_NUM_THREADS=8 $PY $S/p2n_read.py --make-views --cand $N/dry/standin_zero_sh >> $REV/logs/readx.log 2>&1; step make-views $?
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build)
  admit 16; OMP_NUM_THREADS=8 $PY $S/p2n_read.py --make-dry $REV/read_x/dry/$kind/ranks --from $src >> $REV/logs/readx.log 2>&1; step "make-dry $kind" $?
  admit 16; OMP_NUM_THREADS=8 $PY $S/p2n_read.py --dry --kind $kind --ranks $REV/read_x/dry/$kind/ranks --out $REV/read_x/dry/$kind/out >> $REV/logs/readx.log 2>&1; step "dry $kind" $?
done
admit 16; OMP_NUM_THREADS=8 $PY $S/p2n_read.py --kat-xp2 --cand $N/dry/standin_zero_sh >> $REV/logs/readx.log 2>&1; step kat-xp2 $?
# 2. external gates E1-E3, list gates L1 / W / Z / R
admit 16; XENC_THREADS=8 $PY $S/p2n_ext_rerank.py --gate --out $REV/ext_gate >> $REV/logs/ext_gate.log 2>&1; step ext-gate $?
$PY $S/review/review_ext_harness.py lists-gate >> $REV/logs/ext_lists.log 2>&1; step ext-lists-gate $?
# 3. KAT-mask paths (the implementer's independent double builds)
admit 14; XENC_THREADS=8 $PY $S/p2n_kat_mask.py paths >> $REV/logs/kat_mask.log 2>&1; step kat-mask-paths $?
# 4. stand-in X' rank tables, one fold each (bit-compared with the implementer's five-fold tables afterwards)
XENC_THREADS=16 $PY $S/p2n_ranks.py --standin zero --placebo runs/probes/xenc/p2/export_sh --folds 0 --out $REV/ranks_zero_f0 >> $REV/logs/ranks.log 2>&1; step "ranks zero f0" $?
XENC_THREADS=16 $PY $S/p2n_ranks.py --standin random --placebo runs/probes/xenc/p2/export_sh --folds 3 --out $REV/ranks_random_f3 >> $REV/logs/ranks.log 2>&1; step "ranks random f3" $?
# 5. external reader (read_x_ext through p2n_ext_read) X-free modes, both arms; then the pairing's dry run
for arm in p2n p2r; do
  for mode in kat dry-w dry-zero; do
    admit 12; $PY $S/review/review_ext_harness.py read $arm $mode >> $REV/logs/ext_read_${arm}_${mode}.log 2>&1; step "ext-read $arm $mode" $?
  done
done
$PY $S/review/review_ext_harness.py pair >> $REV/logs/ext_pair.log 2>&1; step ext-pair-dry $?
date -u +%FT%TZ > $REV/RERUN_DONE
echo "$(date -u +%FT%TZ) review_rerun done" >> $REV/review_pids.txt
