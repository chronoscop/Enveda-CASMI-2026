#!/bin/bash
# The extra-query low bundle's equivalence check (scripts/chains/xq_package.sh step), rerun after (1) the merged M2 got its fold-model links and
# (2) a CUDA OOM next to the FragForward seed-1 final training: waits for that training to end; 6 CPU processes (the AnalytiCon-feature arm
# trains on the CPU at the same time).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "ffwd final s1 done|failed" runs/logs/ffwd_final_s1_chain.log 2>/dev/null; do sleep 60; done
R0=$(cut -d, -f1 runs/logs/xq_final_runs.txt)
log "equivalence check of $R0"
CASMI_CPUS=6 python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/xqpkg_eq_m3_rerun2.log 2>&1
echo "exit $?" >> runs/logs/xqpkg_eq_m3_rerun2.log
log "xq equivalence: $(grep -E '^OK|differs|agree' runs/logs/xqpkg_eq_m3_rerun2.log | tail -1 | cut -c1-150); $(tail -1 runs/logs/xqpkg_eq_m3_rerun2.log)"
log "xq eq rerun done"
