#!/bin/bash
# v15 submission preparation (design_v15.md §5), as soon as the v15 rankers exist (the no-X3 mirror seeds may still run, at
# lower priority): export the bundle (three seeds' final rankers, final forward models, final parent ranker, k_p 50 with
# index_counts.npy, count_known), the M3 equivalence check (live path with learned parents and family features vs the CV
# ranks), the parent-list check on 200 B queries (submission code with fold rankers vs the CV lists), and the GPU dry run
# on the placeholder test (time, MRR; guard: not below v14avg's 0.785 by more than 0.01). Submission is decided by hand.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "v15 rankers done" runs/logs/v15_build.log 2>/dev/null; do grep -q "failed" runs/logs/v15_build.log 2>/dev/null && { log "v15 build failed"; exit 1; }; sleep 60; done
S0=$(grep -m1 "Run directory" runs/logs/v15_m3_s0.log | awk '{print $3}'); S1=$(grep -m1 "Run directory" runs/logs/v15_m3_s1.log | awk '{print $3}'); S2=$(grep -m1 "Run directory" runs/logs/v15_m3_s2.log | awk '{print $3}')
log "export outputs/bundles/casmi-v3-v15 ($S0 + $S1, $S2)"
python scripts/export_bundle.py outputs/bundles/casmi-v3-v15 --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $S0 --m3-extra $S1,$S2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --slug casmi-v3-m0 > runs/logs/v15_export.log 2>&1 || { log "export failed"; exit 1; }
log "M3 equivalence, parent lists on 200 B queries, dry run (in parallel)"
(OMP_NUM_THREADS=4 CASMI_CPUS=6 python -u scripts/check_m3_equivalence.py $S0 --per-stratum 30 > runs/logs/v15_eq_m3.log 2>&1; echo "exit $?" >> runs/logs/v15_eq_m3.log) &
(OMP_NUM_THREADS=1 python -u scripts/parent_cv.py --prank $(grep -m1 "Run directory" runs/logs/v15_lists.log | awk '{print $3}') --views B --max-queries 40 --workers 4 \
    > runs/logs/v15_eq_parents.log 2>&1; echo "exit $?" >> runs/logs/v15_eq_parents.log) &
(python scripts/predict.py --bundle outputs/bundles/casmi-v3-v15 --threads 4 --out outputs/dryrun_v15_gpu > runs/logs/v15_dryrun.log 2>&1; echo "exit $?" >> runs/logs/v15_dryrun.log) &
wait
log "v15 submission preparation done: equivalence $(tail -1 runs/logs/v15_eq_m3.log), parents $(tail -1 runs/logs/v15_eq_parents.log), dry run $(tail -1 runs/logs/v15_dryrun.log)"
