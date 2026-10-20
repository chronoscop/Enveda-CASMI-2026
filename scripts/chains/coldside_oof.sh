#!/bin/bash
# Cold side, before the final pair (handoff 10-19): the 'v16 + split' runs were trained without --save-oof, so the gated cold-side
# candidate (s* >= 0.8 -> 'v16 + split' + veto, else cold A1 + veto) had no full number with both vetoes. Their OOF ranks are rebuilt
# from the saved fold models (--reuse-m3: no refit, the ranks the original runs would have written), then the veto pseudo-runs,
# the gate, and the tables against 'v16 + split' and against v17 (the hot side's base).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
GEN=runs/gen_20261015T043315Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z \
--fragments runs/fragcv_20261015T080213Z --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 --save-oof"
V16S=runs/m3_20261017T085258Z,runs/m3_20261017T085258Z_3,runs/m3_20261017T085258Z_2
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
A1POPW=$(cat runs/logs/a1popw_runs.txt)
log "'v16 + split' OOF ranks from the fold models"
PIDS=()
for spec in "0:runs/m3_20261017T085258Z" "1:runs/m3_20261017T085258Z_3" "2:runs/m3_20261017T085258Z_2"; do
  s=${spec%%:*}; r=${spec#*:}
  (CASMI_CPUS=${THREADS:-8} OMP_NUM_THREADS=${THREADS:-8} python -u scripts/train_m3.py $CFG --seed $s --reuse-m3 $r > runs/logs/coldside_reuse_s$s.log 2>&1; \
   echo "exit $?" >> runs/logs/coldside_reuse_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1 2; do grep -q "^exit 0" runs/logs/coldside_reuse_s$s.log || { log "seed $s failed"; exit 1; }; done
NEW=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/coldside_reuse_s$s.log | awk '{print $3}'; done | paste -sd,)
echo "$NEW" > runs/logs/v16split_oof_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $NEW $V16S $SHARES > runs/logs/coldside_rebuilt_vs_v16s.log 2>&1   # should be a zero difference
log "rebuilt vs original: $(grep -m1 'main cell S1 × dm' runs/logs/coldside_rebuilt_vs_v16s.log | cut -c1-110)"
python scripts/probes/posthoc_veto.py $NEW --penalty runs/probes/ref_mismatch_t06 > runs/logs/coldside_veto.log 2>&1 || { log "veto failed"; exit 1; }
NEWV=$(echo "$NEW" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
A1V=$(echo "$A1POPW" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
GATED=$(python scripts/probes/gate_runs.py $A1V $NEWV | tail -1)
echo "$GATED" > runs/logs/coldside_gated_runs.txt
python scripts/scenario_table.py $GATED $NEW $SHARES > runs/logs/coldside_gated_vs_v16s.log 2>&1
python scripts/scenario_table.py $GATED $V17 $SHARES > runs/logs/coldside_gated_vs_v17.log 2>&1
for f in gated_vs_v16s gated_vs_v17; do
  log "cold side $f: $(grep -m1 'main cell S1 × dm' runs/logs/coldside_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/coldside_$f.log)"
done
log "coldside done"
