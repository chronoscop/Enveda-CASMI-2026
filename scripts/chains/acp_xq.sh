#!/bin/bash
# The AnalytiCon prior (1, 1, 0.6) on the extra-query candidate (docs/experiments.md 2026-10-24 02:48 UTC rule): three-seed pseudo-runs of
# the extra-query CV rankers (runs/logs/xq_full_runs.txt), against those runs: AnalytiCon lens (dm, dpm) and the scenario table.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
XQ=$(cat runs/logs/xq_full_runs.txt)
SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
NEW=$(python scripts/probes/ac_prior_runs.py $XQ --beta-pool 1 --beta-gen 1 --tau 0.6 --suffix acp11 2> runs/logs/acpxq_runs.log) || { log "pseudo-runs failed"; exit 1; }
echo $NEW > runs/logs/acpxq_runs.txt
python scripts/probes/ac_lens.py $NEW $XQ --label "AC prior (1, 1, 0.6) on the extra-query rankers" --out runs/probes/ac_lens_acpxq > /dev/null 2>&1
python scripts/probes/ac_lens.py $NEW $XQ --label "AC prior (1, 1, 0.6) on the extra-query rankers" --weight w_B_all_pop --out runs/probes/ac_lens_acpxq_dpm > /dev/null 2>&1
python scripts/scenario_table.py $NEW $XQ $SHARES > runs/logs/acpxq_vs_xq.log 2>&1
log "lens dm: $(grep -E '^\| (null|p 0.6, class 3 = AC twins) ' runs/probes/ac_lens_acpxq.md | cut -d'|' -f2,5 | tr '\n' ' ')"
log "checks: $(grep -E '^- (PASS|FAIL)' runs/logs/acpxq_vs_xq.log | cut -c1-48 | tr '\n' ' ')"
log "acp xq done"
