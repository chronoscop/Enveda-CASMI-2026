#!/bin/bash
# XENC-M wrappers (implementer B): the X-free records the formal readings require (stand-ins only; no real XENC-M model, no statistic
# of X_M or X_P2). Two lanes, run together: `bash m_wrap_dry.sh gpu` and `bash m_wrap_dry.sh cpu` (the cpu lane waits for the gpu
# lane's markers). Status lines and markers in runs/probes/xenc/m/logs/wrap_dry.status / wrap_step<N>.pass|fail.
#   gpu lane (GPU blocks under /tmp/casmi_gpu.lock per scoring call, m_wrapc.GpuBlock; never the priority file):
#     1 m_ranks --standin zero   --path a --placebo   -> m/dry/standin_zero_a_sh      (KAT-W, KAT-M0 incl. placebo, KAT-U, KAT-seen)
#     2 m_ranks --standin random --path a --placebo   -> m/dry/standin_random_a_sh    (KAT-W, KAT-MU incl. placebo, KAT-seen)
#     3 m_ext_rerank --gate (A's stand-ins)            -> m/ext_gate                   (E1, E2, E3, KAT-Mshift research half, KAT-Mmask)
#     4 m_ext_lists --gate                             -> m/ext_lists_gate             (L1, W, Z, R)
#     5 m_ext_lists --p2-research                      -> m/ext_p2research             (X_P2's research-side lists for (ii); = src_l1 by L1)
#     6 m_gate --kat --path a                          -> m/gate/kat_a                 (the gates' known answers on A's stand-ins)
#   cpu lane:
#     7 (after 1) m_read vs-W formal dry runs (s5, sg) on step 1's tables              -> m/read_x/dry/{s5,sg}
#     8 (after 1) m_read --vs-p2 dry runs (reference := W, --ref w) on step 1's tables -> m/read_x_vs_p2/dry/{s5,sg}
#     9 (after 3, 7) m_read_ext dry runs: vs W (w, zero) -> m/ext_read/dry/{w,zero}; vs X_P2 (w, zero) -> m/ext_read_vs_p2/dry/{w,zero}
# Memory admission before each step: cgroup total_rss + total_shmem + 12 GB <= 110 GB.
cd /root/Enveda-CASMI-2026 || exit 1
M=/root/wt-xenc/scripts/probes/xenc/m
O=runs/probes/xenc/m
L=$O/logs
PY=".venv/bin/python -I -B"
PYR=".venv/bin/python -I"
lane=${1:-gpu}
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
ok() { touch $L/wrap_step$1.pass; echo "$(date -u +%FT%TZ) step $1 pass" >> $L/wrap_dry.status; }
fail() { touch $L/wrap_step$1.fail; echo "$(date -u +%FT%TZ) FAIL step $1" >> $L/wrap_dry.status; exit 1; }
waitfor() { while [ ! -f $L/wrap_step$1.pass ]; do [ -f $L/wrap_step$1.fail ] && { echo "$(date -u +%FT%TZ) cpu lane: step $1 failed" >> $L/wrap_dry.status; exit 1; }; sleep 20; done; }
mkdir -p $L
echo "$(date -u +%FT%TZ) m_wrap_dry lane $lane pid $$ (code $(sha256sum $M/m_wrapc.py $M/m_ranks.py $M/m_gate.py $M/m_read.py $M/m_read_ext.py $M/m_ext_rerank.py $M/m_ext_lists.py | cut -c1-12 | tr '\n' ' '))" >> $L/wrap_dry.status
if [ "$lane" = gpu ]; then
  rm -f $L/wrap_step[1-6].pass $L/wrap_step[1-6].fail
  admit 12; XENC_THREADS=16 $PY $M/m_ranks.py --standin zero --path a --placebo runs/probes/xenc/p2/export_sh --device cuda > $L/wrap_ranks_zero_a.log 2>&1 && ok 1 || fail 1
  admit 12; XENC_THREADS=16 $PY $M/m_ranks.py --standin random --path a --placebo runs/probes/xenc/p2/export_sh --device cuda > $L/wrap_ranks_random_a.log 2>&1 && ok 2 || fail 2
  admit 12; rm -rf $O/ext_gate; XENC_THREADS=16 $PY $M/m_ext_rerank.py --gate --path a --device cuda --out $O/ext_gate > $L/wrap_ext_gate.log 2>&1 && ok 3 || fail 3
  $PY $M/m_ext_lists.py --gate --gate-root $O/ext_gate --out $O/ext_lists_gate > $L/wrap_ext_lists_gate.log 2>&1 && ok 4 || fail 4
  $PY $M/m_ext_lists.py --p2-research --out $O/ext_p2research > $L/wrap_ext_p2research.log 2>&1 && ok 5 || fail 5
  admit 12; XENC_THREADS=16 $PY $M/m_gate.py --kat --path a --device cuda > $L/wrap_gate_kat_a.log 2>&1 && ok 6 || fail 6
  echo "$(date -u +%FT%TZ) gpu lane done" >> $L/wrap_dry.status
  exit 0
fi
rm -f $L/wrap_step[7-9].pass $L/wrap_step[7-9].fail
waitfor 1
D=$O/read_x/dry
admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --make-views --cand $O/dry/standin_zero_a_sh > $L/wrap_read_dry.log 2>&1 || fail 7
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build); rm -rf $D/$kind
  admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --make-dry $D/$kind/ranks --from $src >> $L/wrap_read_dry.log 2>&1 || fail 7
  admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $L/wrap_read_dry.log 2>&1 || fail 7
done
ok 7
D=$O/read_x_vs_p2/dry
admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --vs-p2 --make-views --cand $O/dry/standin_zero_a_sh --ref w > $L/wrap_read_vs_dry.log 2>&1 || fail 8
for kind in s5 sg; do
  src=$([ $kind = s5 ] && echo s5 || echo build); rm -rf $D/$kind
  admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --vs-p2 --make-dry $D/$kind/ranks --from $src >> $L/wrap_read_vs_dry.log 2>&1 || fail 8
  admit 12; OMP_NUM_THREADS=8 $PYR $M/m_read.py --vs-p2 --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out >> $L/wrap_read_vs_dry.log 2>&1 || fail 8
done
ok 8
waitfor 3
rm -rf $O/ext_read/dry $O/ext_read_vs_p2/dry
for kind in w zero; do
  admit 12; $PY $M/m_read_ext.py --dry $kind >> $L/wrap_read_ext_dry.log 2>&1 || fail 9
  admit 12; $PY $M/m_read_ext.py --vs-p2 --dry $kind >> $L/wrap_read_ext_dry.log 2>&1 || fail 9
done
ok 9
echo "$(date -u +%FT%TZ) cpu lane done" >> $L/wrap_dry.status
