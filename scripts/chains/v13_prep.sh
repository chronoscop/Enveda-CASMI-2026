#!/bin/bash
# v13 = v12 + X3 (main configuration, ranker seed 0 with --final from scripts/chains/seed_protocol2.sh): once that run is
# written, bundle -> equivalence check -> GPU dry run on the placeholder test (scripts/chains/v12_prep.sh).
cd /root/Enveda-CASMI-2026 || exit 1
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
until grep -q "X3, seed 1\|failed" runs/logs/seed_protocol2.log; do sleep 30; done
M3=$(grep -m1 "Run directory" runs/logs/x3main_s0.log | awk '{print $3}')
[ -f "$M3/final.txt" ] || { log "no final ranker in $M3"; exit 1; }
log "v13 prep from $M3"
scripts/chains/v12_prep.sh $M3 outputs/bundles/casmi-v3-x3main outputs/dryrun_x3main_gpu
log "v13 prep finished"
