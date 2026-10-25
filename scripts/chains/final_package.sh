#!/bin/bash
# The two final submissions (docs/experiments.md 2026-10-25 17:33 UTC decision). Hot: s* >= 0.8 -> casmi-v3-v17v, else the tuned r17 xendcg
# rankers + veto (casmi-v3-s3t17). Second: s* >= 0.8 -> $X1_HIGH, else the query-z blend 0.5 tuned hot + 0.5 tuned cold + veto (casmi-v3-x17).
# Exports; the two equivalence checks in parallel (hot: the tuned hot seed-0 fold models; blend: with the tuned cold seed 0 against their
# pairwise blend pseudo run, as scripts/chains/blend_eq.sh); beside them, on the GPU one after another: the gated dry runs, each low bundle
# alone on the placeholder, their stress runs and the local twins of the Kaggle smoke.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
X1_HIGH=${X1_HIGH:?casmi-v3-v16sv or casmi-v3-v17v}
IFS=, read -r H0 H1 H2 < runs/logs/tunedhot_runs.txt
IFS=, read -r C0 C1 C2 < runs/logs/tunedcold_runs.txt
for r in $H0 $H1 $H2 $C0 $C1 $C2; do [ -f "$r/final.txt" ] || { log "$r has no final.txt"; log "final packaging failed"; exit 1; }; done
FINALS="--m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z --forward-final runs/fwd_20261010T040025Z \
--forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z --posthoc-veto 0.6"
log "export casmi-v3-s3t17 (tuned hot) and casmi-v3-x17 (tuned hot + tuned cold, 0.5); second final's high branch $X1_HIGH"
python scripts/export_bundle.py outputs/bundles/casmi-v3-s3t17 --m3-run $H0 --m3-extra $H1,$H2 $FINALS > runs/logs/final_export_hot.log 2>&1 \
  || { log "hot export failed"; log "final packaging failed"; exit 1; }
python scripts/export_bundle.py outputs/bundles/casmi-v3-x17 --m3-run $H0 --m3-extra $H1,$H2 --m3-blend $C0,$C1,$C2 --m3-blend-weight 0.5 $FINALS \
  > runs/logs/final_export_x1.log 2>&1 || { log "blend export failed"; log "final packaging failed"; exit 1; }
REF=$(python scripts/probes/blend_rankers.py $H0 $C0 --weight 0.5 | grep "pseudo runs" | cut -d' ' -f3)
log "equivalence checks in parallel (blend reference $REF)"
(CASMI_CPUS=12 python -u scripts/check_m3_equivalence.py $H0 --per-stratum 50 > runs/logs/final_eq_hot.log 2>&1; echo "exit $?" >> runs/logs/final_eq_hot.log) &
P1=$!
(CASMI_CPUS=12 python -u scripts/check_m3_equivalence.py $H0 --blend-run $C0 --blend-weight 0.5 --reference $REF --per-stratum 50 \
  > runs/logs/final_eq_x1.log 2>&1; echo "exit $?" >> runs/logs/final_eq_x1.log) &
P2=$!
run() {   # name, log, command...
  local name=$1 out=$2; shift 2
  "$@" > runs/logs/$out.log 2>&1; echo "exit $?" >> runs/logs/$out.log
  log "$name: $(grep -m1 'validated' runs/logs/$out.log | cut -c1-150) $(tail -1 runs/logs/$out.log)"
}
run "hot gated dry run" final_dry_hot python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3t17 --gate 0.8 --threads 4 --out outputs/dryrun_final_hot
run "second gated dry run" final_dry_x1 python -u scripts/predict_gated.py --high outputs/bundles/$X1_HIGH --low outputs/bundles/casmi-v3-x17 --gate 0.8 --threads 4 --out outputs/dryrun_final_x1
run "hot low dry run" final_lowdry_hot python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3t17 --threads 4 --out outputs/dryrun_s3t17
run "second low dry run" final_lowdry_x1 python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-x17 --threads 4 --out outputs/dryrun_x17
run "hot stress" final_stress_hot python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-s3t17 --data-dir runs/stress/data --threads 4 --out outputs/stress_s3t17
run "second stress" final_stress_x1 python -u scripts/predict.py --bundle outputs/bundles/casmi-v3-x17 --data-dir runs/stress/data --threads 4 --out outputs/stress_x17
run "hot local smoke" final_smoke_hot python -u scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-s3t17 --gate 0.8 --threads 4 --smoke 20 --out outputs/smoke_final_hot
run "second local smoke" final_smoke_x1 python -u scripts/predict_gated.py --high outputs/bundles/$X1_HIGH --low outputs/bundles/casmi-v3-x17 --gate 0.8 --threads 4 --smoke 20 --out outputs/smoke_final_x1
wait $P1 $P2
for f in final_eq_hot final_eq_x1; do log "$f: $(grep -E 'agree [0-9]+/' runs/logs/$f.log | tail -1); $(grep -E '^OK|differs' runs/logs/$f.log | tail -1 | cut -c1-120)"; done
log "final packaging done"
