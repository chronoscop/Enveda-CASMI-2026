#!/bin/bash
# Vendor-flag prior on top of the AnalytiCon-collection prior (docs/experiments.md 2026-10-24 03:52 UTC): three-seed pseudo-runs of v25 with
# (1, 1, 0.6) plus --beta-vendor 0.25 / 0.5 / 1.0 for pool and PubChem candidates that TargetMol, Biorbyt or the University of Kansas HTS
# Laboratory deposited in PubChem; each against the (1, 1, 0.6) pseudo-runs: AnalytiCon lens (dm and dpm) and the scenario table.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
KEYS=runs/probes/ac_vendor_work/vendor3_keys.txt
while [ ! -s $KEYS ]; do sleep 30; done
V25=runs/m3_20261022T122216Z,runs/m3_20261022T122216Z_2,runs/m3_20261022T122216Z_3
BASE=$(cat runs/logs/acp11_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
log "vendor keys: $(wc -l < $KEYS)"
for B in 0.25 0.5 1.0; do
  T=acpv$(echo $B | tr -d .)
  NEW=$(python scripts/probes/ac_prior_runs.py $V25 --beta-pool 1 --beta-gen 1 --tau 0.6 --vendor-keys $KEYS --beta-vendor $B --suffix $T 2> runs/logs/${T}_runs.log) \
    || { log "$T pseudo-runs failed"; exit 1; }
  echo $NEW > runs/logs/${T}_runs.txt
  python scripts/probes/ac_lens.py $NEW $BASE --label "vendor beta $B over (1, 1, 0.6)" --out runs/probes/ac_lens_$T > runs/logs/${T}_lens.log 2>&1
  python scripts/probes/ac_lens.py $NEW $BASE --label "vendor beta $B over (1, 1, 0.6)" --weight w_B_all_pop --out runs/probes/ac_lens_${T}_dpm > runs/logs/${T}_lens_dpm.log 2>&1
  python scripts/scenario_table.py $NEW $BASE $SHARES > runs/logs/${T}_vs_acp11.log 2>&1
  log "beta_v $B: lens $(grep -E '^\| (null|p 0.6, class 3 = AC twins) ' runs/probes/ac_lens_$T.md | cut -d'|' -f2,5 | tr '\n' ' ')"
  log "beta_v $B: checks $(grep -E '^- (PASS|FAIL)' runs/logs/${T}_vs_acp11.log | cut -c1-60 | tr '\n' ' ')"
done
log "acpv done"
