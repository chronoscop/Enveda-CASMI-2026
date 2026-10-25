#!/bin/bash
# The second form of the tuned-hot decision (docs/experiments.md 2026-10-25 05:31 UTC, registered): ens3 tuned xendcg alone against the
# adopted low branch (ens3 xendcg + ens3 LambdaRank). Waits for scripts/chains/tune_hot_finish.sh; nothing to do without a winner.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
while ! grep -qE "hot finish done|hot finish failed" runs/logs/tune_hot_finish_chain.log 2>/dev/null; do sleep 120; done
[ -s runs/logs/tunedhot_runs.txt ] || { log "no tuned hot runs"; log "hot extra done"; exit 0; }
B=runs/probes/blend; SHARES="$(cat runs/logs/f3_shares.txt) --shares FIT=0.16,0.17,0.15,0.52"
python scripts/probes/group_blend.py "$(cat runs/logs/tunedhot_runs.txt)" --out $B/ens3_tunedhot > runs/logs/tunedhot_alone_blend.log 2>&1
python scripts/scenario_table.py $B/ens3_tunedhot $B/ens3_hot_obj $SHARES > runs/logs/tunedhot_alone_vs_base.log 2>&1
python scripts/probes/lens_rel.py $B/ens3_tunedhot $B/ens3_hot_obj --label "tuned hot alone vs adopted blend" > runs/logs/tunedhot_alone_lens.log 2>&1
log "tuned hot alone checks: $(grep -E '^- (PASS|FAIL)' runs/logs/tunedhot_alone_vs_base.log | cut -c1-48 | tr '\n' ' ')"
log "hot extra done"
