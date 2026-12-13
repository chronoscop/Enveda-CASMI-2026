#!/bin/bash
# XENC P2' X-free chain after the stand-in X' build (TUNE R23; nothing here reads a real P2' matcher's X: the real X' tables, the CV reading,
# the real external re-ordering and the external readings are the main session's, after registration). Stages, each re-entrant (skips
# what passed; a failing stage writes runs/probes/xenc/p2n/CHAIN_FAIL with its name and stops):
#   zero       wait for a running "p2n_ranks.py --standin zero" (else run it): KAT-e0 incl. the placebo column, mask audits
#   random     p2n_ranks.py --standin random --placebo p2/export_sh: KAT-U, A / A_x / seen X' = W, mask audits
#   readx      p2n_readx_dry.sh: views from standin_zero_sh, the two formal dry runs (s5, sg) and KAT-XP2
#   extgate    p2n_ext_rerank.py --gate (E1-E3, mask audits of the external batches)
#   extlists   p2n_ext_lists.py --gate (L1, W, Z, R); X_P2's research-side lists p2n/ext_p2r (= P2's src_l1 by L1)
#   katpaths   p2n_kat_mask.py paths (independent double builds through every entry)
#   extread    p2n_ext_read.py --kat / --dry w / --dry zero for both arms (p2n: X_P2'; p2r: X_P2 research side)
#   extpair    p2n_ext_pair.py --dry (the two dry-w readings and p2n_read's s5 dry: every number 0)
#   katcollect (after p2n/models/TRAIN_DONE) p2n_kat_mask.py collect: KAT-mask over training, stand-ins, external gate
# Memory: admission before each heavy step (cgroup total_rss + total_shmem + the step's peak <= 110 GB); one heavy step at a time.
#   setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p2n/p2n_chain.sh [from-stage] >> runs/probes/xenc/p2n/logs/chain.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
N=runs/probes/xenc/p2n
S=/root/wt-xenc/scripts/probes/xenc/p2n
LOG=$N/logs
PY=".venv/bin/python -I -B"
FROM=${1:-zero}
mkdir -p $LOG
rm -f $N/CHAIN_FAIL
echo "$(date -u +%FT%TZ) p2n_chain pid $$ from $FROM" >> $N/pids.txt
sha256sum $S/*.py $S/*.sh > $LOG/code_at_chain_launch.$(date -u +%Y%m%dT%H%M%SZ).sha256
fail() { echo "$1" > $N/CHAIN_FAIL; echo "$(date -u +%FT%TZ) p2n_chain FAIL at $1" >> $N/pids.txt; exit 1; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END{printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }
admit() { while [ $(( $(mem_gb) + $1 )) -gt 110 ]; do sleep 30; done; }
jpass() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
jkey() { [ -f "$1" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('$2') is True else 1)"; }
stages=(zero random readx extgate extlists katpaths extread extpair katcollect)
run=0
for st in "${stages[@]}"; do
  [ "$st" = "$FROM" ] && run=1
  [ "$run" = "0" ] && continue
  echo "$(date -u +%FT%TZ) p2n_chain stage $st start" >> $N/pids.txt
  case $st in
    zero)
      while pgrep -f "p2n_ranks.py --standin zero" > /dev/null; do sleep 30; done
      jpass $N/dry/standin_zero_sh/ranks.json || { XENC_THREADS=16 $PY $S/p2n_ranks.py --standin zero --placebo runs/probes/xenc/p2/export_sh --device cpu \
        >> $LOG/ranks_zero.log 2>&1 || fail "ranks zero"; } ;;
    random)
      jpass $N/dry/standin_random_sh/ranks.json || { XENC_THREADS=16 $PY $S/p2n_ranks.py --standin random --placebo runs/probes/xenc/p2/export_sh --device cpu \
        >> $LOG/ranks_random.log 2>&1 || fail "ranks random"; } ;;
    readx)
      [ -f $N/read_x/dry/READX_DRY_DONE ] || bash $S/p2n_readx_dry.sh >> $LOG/readx_dry.out 2>&1 || fail "readx dry" ;;
    extgate)
      jpass $N/ext_gate/gate.json || { XENC_THREADS=8 $PY $S/p2n_ext_rerank.py --gate --out $N/ext_gate >> $LOG/ext_gate.log 2>&1 || fail "ext gate"; } ;;
    extlists)
      jpass $N/ext_lists_gate/gate.json || { $PY $S/p2n_ext_lists.py --gate --out $N/ext_lists_gate >> $LOG/ext_lists.log 2>&1 || fail "ext lists gate"; }
      [ -f $N/ext_p2r/lists.json ] || { $PY $S/p2n_ext_lists.py --rows runs/probes/xenc/p2/deploy/equiv_final/research --out $N/ext_p2r >> $LOG/ext_lists.log 2>&1 \
        || fail "ext lists p2r"; } ;;
    katpaths)
      jpass $N/kat/kat_mask_paths.json || { admit 14; XENC_THREADS=8 $PY $S/p2n_kat_mask.py paths >> $LOG/kat_mask.log 2>&1 || fail "kat-mask paths"; } ;;
    extread)
      for arm in p2n p2r; do
        d=$N/ext_read$([ $arm = p2r ] && echo _p2r)
        jkey $d/kat/kat.json checks_pass || { $PY $S/p2n_ext_read.py --kat --arm $arm >> $LOG/ext_read_${arm}_kat.log 2>&1 || fail "ext read kat $arm"; }
        for kind in w zero; do
          jkey $d/dry/$kind/ext_read.json checks_pass || { $PY $S/p2n_ext_read.py --dry $kind --arm $arm >> $LOG/ext_read_${arm}_dry_$kind.log 2>&1 || fail "ext read dry $kind $arm"; }
        done
      done ;;
    extpair)
      [ -f $N/ext_pair/dry/pair.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$N/ext_pair/dry/pair.json'))['dry_expectations']['pass'] else 1)" \
        || { $PY $S/p2n_ext_pair.py --dry >> $LOG/ext_pair_dry.log 2>&1 || fail "ext pair dry"; } ;;
    katcollect)
      while pgrep -f "p2n_train.py" > /dev/null; do sleep 60; done
      [ -f $N/models/TRAIN_DONE ] || fail "katcollect: the trainer exited without TRAIN_DONE"
      $PY $S/p2n_kat_mask.py collect >> $LOG/kat_mask.log 2>&1 || fail "kat-mask collect" ;;
  esac
  echo "$(date -u +%FT%TZ) p2n_chain stage $st done" >> $N/pids.txt
done
echo "$(date -u +%FT%TZ) p2n_chain done" >> $N/pids.txt
date -u +%FT%TZ > $N/CHAIN_DONE
