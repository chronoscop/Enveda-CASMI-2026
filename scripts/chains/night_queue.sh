#!/bin/bash
# Tonight's queue, one job per resource at a time (user, 2026-10-10: no concurrent GPU jobs; quality over quantity).
#   GPU: forward_cv of the M5-base candidates once M5L final and the forward final model are done
#        (chain2's PubChem stage uses the CPU meanwhile).
#   CPU: after chain2 (M5L PubChem -> generation -> M3): M3 with forward features on the M5-base candidates,
#        then forward_cv + M3 with forward features on chain2's M5L candidates, then the density reports.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
models() {
  local m="" d
  for f in 0 1 2 3 4; do
    d=$(grep -m1 "Run directory" runs/logs/fwd_fold$f.log | awk '{print $3}')
    [ -f "$d/best.pt" ] || { log "missing forward model for fold $f: $d"; exit 1; }
    m="$m,$f=$d"
  done
  echo "${m#,}"
}
log "waiting for M5L (incl. final) and the forward final model"
until ! screen -ls | grep -q "[0-9]\.m5L[[:space:]]" && [ -f runs/m2_20261009T151827Z/final/done.json ] \
      && grep -q "Total .* min" runs/logs/fwd_fold-1.log 2>/dev/null; do sleep 120; done
M=$(models)
log "forward_cv (M5-base candidates) with $M"
python scripts/forward_cv.py --models "$M" --pubchem-run runs/pcx_20261009T151827Z --generated-run runs/gen_20261009T190222Z 2>&1 | tee runs/logs/fwdcv_m5base.log
FC=$(grep -m1 "Run directory" runs/logs/fwdcv_m5base.log | awk '{print $3}')
[ -f "$FC/scores.parquet" ] || { log "forward_cv (M5-base) failed"; exit 1; }
log "waiting for chain2 to finish (CPU)"
until grep -q "total [0-9.]* min" runs/logs/m3_m5L.log 2>/dev/null; do sleep 120; done
log "M3 + forward features on the M5-base candidates"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T031250Z --pubchem runs/pcx_20261009T151827Z \
  --generated runs/gen_20261009T190222Z --forward "$FC" --baseline-m3 runs/m3_20261009T191654Z --final 2>&1 | tee runs/logs/m3_fwd_m5base.log
FB=$(grep -m1 "Run directory" runs/logs/m3_fwd_m5base.log | awk '{print $3}')
python scripts/loss_by_density.py "$FB" --baseline runs/m3_20261009T191654Z > runs/logs/loss_fwd_m5base.log 2>&1
PCX=$(grep -m1 "Run directory" runs/logs/pcx_m5L.log | awk '{print $3}')
GEN=$(grep -m1 "Run directory" runs/logs/gen_m5L.log | awk '{print $3}')
M3=$(grep -m1 "Run directory" runs/logs/m3_m5L.log | awk '{print $3}')
[ -f "$PCX/candidates.parquet" ] && [ -f "$GEN/candidates.parquet" ] && [ -f "$M3/results.parquet" ] || { log "chain2 outputs missing"; exit 1; }
log "forward_cv (M5L candidates)"
python scripts/forward_cv.py --models "$M" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/fwdcv_m5L.log
FL=$(grep -m1 "Run directory" runs/logs/fwdcv_m5L.log | awk '{print $3}')
[ -f "$FL/scores.parquet" ] || { log "forward_cv (M5L) failed"; exit 1; }
log "M3 + forward features on the M5L candidates"
python scripts/train_m3.py --m1-run runs/m1_20261008T190411Z --m2-run runs/m2_20261009T151827Z --pubchem "$PCX" \
  --generated "$GEN" --forward "$FL" --baseline-m3 "$M3" --final 2>&1 | tee runs/logs/m3_fwd_m5L.log
FM=$(grep -m1 "Run directory" runs/logs/m3_fwd_m5L.log | awk '{print $3}')
python scripts/loss_by_density.py "$FM" --baseline "$M3" > runs/logs/loss_fwd_m5L.log 2>&1
log "night queue done"
