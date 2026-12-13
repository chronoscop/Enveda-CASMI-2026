#!/bin/bash
# TUNE-1206 fresh folds / finals: CPU check of the commands before any GPU run (appendix C). The wave-2 trainer's --check-setup (CPU:
# rows, sampler, model, optimizer, schedule -> check_setup.json / check_rows.npz / vocab.npz / config.json, then exit) on the exact
# arguments tune_folds.sh / tune_final.sh build (t3lib.sh fold_cmd / final_cmd), one process at a time, each only when cgroup
# total_rss + total_shmem + 12 GB <= 115 GB (measured data-preparation peak ~8 GB). Arms: MS1 (MLP, pinned shares) folds 1-4 and
# final; GC3 (GNN, --init + pinned shares) folds 1-4 and final. Output runs/probes/tune1206/t3_cpu/ (runs/, logs/); then
# t3_cpucheck.py summarises (vocabulary = production fold k's / the production final's, pinned shares = the training rows' own,
# GNN fold rows = MLP fold rows, final rows).
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-tune3/scripts/probes/tune1206/t3_cpucheck.sh > runs/probes/tune1206/t3_cpu/run.out 2>&1 < /dev/null &
set -u
DRV_NAME=t3_cpucheck.sh
. /root/wt-tune3/scripts/probes/tune1206/t3lib.sh
O=$T/t3_cpu; L=$O/run.log
mkdir -p $O/runs $O/logs
cd $R || exit 1
say "t3_cpucheck PID $$ start; trainer $(sha $TRAINER | cut -c1-16)"
for job in MS1:1 MS1:2 MS1:3 MS1:4 MS1:final GC3:1 GC3:2 GC3:3 GC3:4 GC3:final; do
  a=$(job_arm $job); k=$(job_k $job)
  if [ "$k" = final ]; then c=$(final_cmd $a); else c=$(fold_cmd $a $k); fi
  log=$O/logs/${a}_$k.log
  if grep -q '^CHECK_SETUP' $log 2> /dev/null; then say "$job: done earlier"; continue; fi
  n=0; until [ $(( $(mem_gb) + 12 )) -le $MEM_LIMIT_GB ]; do [ $((n % 20)) -eq 0 ] && say "$job: waiting for memory ($(mem_gb) GB + 12)"; n=$((n + 1)); sleep 15; done
  say "$job: --check-setup $c (rss + shmem $(mem_gb) GB)"
  env CUDA_VISIBLE_DEVICES= CASMI_RUNS_DIR=$O/runs PYTHONPATH=$R/src OMP_NUM_THREADS=4 $PY $TP --out $O/logs/peak_${a}_$k.json -- \
    $PY $TRAINER $c --check-setup > $log 2>&1
  say "$job: rc $? ($(grep -m1 'Run directory' $log | cut -c1-120))"
done
$PY -I $H/t3_cpucheck.py --dir $O > $O/summary.out 2>&1
say "summary rc $? ($(tail -1 $O/summary.out | cut -c1-200))"
