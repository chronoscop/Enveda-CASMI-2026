#!/bin/bash
# Second final submission's package (review section 23): ax-share 0.5 + FragForward, no X3, the three seeds' rankers averaged
# (export_bundle --m3-extra) -> equivalence check (seed 0's fold models) -> GPU dry run with 4 threads.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while screen -ls | grep -q "[.]nox3[[:space:]]"; do sleep 60; done
S1=$(grep -m1 "Run directory" runs/logs/noX3_final_s1.log | awk '{print $3}'); S2=$(grep -m1 "Run directory" runs/logs/noX3_final_s2.log | awk '{print $3}')
[ -f "$S1/final.txt" ] && [ -f "$S2/final.txt" ] || { log "missing final rankers"; exit 1; }
M3=runs/m3_20261014T053316Z
BUNDLE=outputs/bundles/casmi-v3-noX3avg
log "bundle $BUNDLE from $M3 + $S1 + $S2"
python scripts/export_bundle.py $BUNDLE --m1-run runs/m1_20261011T042236Z --m1-tag top300 --m2-run runs/m2_20261009T031250Z --m3-run $M3 \
  --m3-extra $S1,$S2 --forward-final runs/fwd_20261010T040025Z --forward2-final runs/fwd_20261011T034525Z --forward3-final runs/ffwd_20261014T060138Z \
  --slug casmi-v3-m0 2>&1 | tail -1
log "equivalence check"
python scripts/check_m3_equivalence.py $M3 --per-stratum 30 2>&1 | grep -v "UserWarning\|torch.as_tensor\|member = " | tee runs/logs/noX3_equivalence.log | tail -3
grep -q "^OK" runs/logs/noX3_equivalence.log || { log "equivalence check failed"; exit 1; }
log "GPU dry run"
python scripts/predict.py --bundle $BUNDLE --threads 4 --out outputs/dryrun_noX3avg_gpu 2>&1 | grep "validated\|Error\|Traceback" | cut -c1-400
log "second-submission prep done"
