#!/bin/bash
# Bundles of the FragForward two-seed candidates (docs/experiments.md 2026-10-24 15:01 UTC), one side at a time after its arm passed:
# SIDE=hot -> casmi-v3-s3tx2 (v25's low branch with the ffwd2hot rankers), SIDE=cold -> casmi-v3-cs3ts2 (v24's cold low branch with the ffwd2cold
# rankers); both carry the second FragForward final model (--forward3-extra). Then the equivalence check (two-seed live scores) and the stress run.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
SIDE=${SIDE:?hot or cold}
NAME=$([ "$SIDE" = hot ] && echo casmi-v3-s3tx2 || echo casmi-v3-cs3ts2)
IFS=, read -r R0 R1 R2 < runs/logs/ffwd2${SIDE}_runs.txt
for r in $R0 $R1 $R2; do [ -f "$r/final.txt" ] || { log "$r has no final.txt"; exit 1; }; done
log "export $NAME: $R0 + $R1, $R2"
python scripts/export_bundle.py outputs/bundles/$NAME --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z \
  --m3-run $R0 --m3-extra $R1,$R2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z \
  --forward3-final runs/ffwd_20261014T060138Z --forward3-extra runs/ffwd_20261024T050203Z --posthoc-veto 0.6 \
  > runs/logs/ffwd2${SIDE}_export.log 2>&1 || { log "export failed"; exit 1; }
log "equivalence check"
CASMI_CPUS=24 python -u scripts/check_m3_equivalence.py $R0 --per-stratum 50 > runs/logs/ffwd2${SIDE}_eq.log 2>&1
echo "exit $?" >> runs/logs/ffwd2${SIDE}_eq.log
log "equivalence: $(grep -E '^OK|differs|agree' runs/logs/ffwd2${SIDE}_eq.log | tail -1 | cut -c1-150)"
log "stress run"
python -u scripts/predict.py --bundle outputs/bundles/$NAME --data-dir runs/stress/data --threads 8 --out outputs/stress_${NAME#casmi-v3-} \
  > runs/logs/ffwd2${SIDE}_stress.log 2>&1
echo "exit $?" >> runs/logs/ffwd2${SIDE}_stress.log
log "stress: $(tail -1 runs/logs/ffwd2${SIDE}_stress.log)"
log "ffwd2 $SIDE packaging done"
