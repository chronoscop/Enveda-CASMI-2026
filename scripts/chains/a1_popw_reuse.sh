#!/bin/bash
# A1 + popularity weights, after the pod reboot of 2026-10-19 ~13:44 AZ: seeds 0 and 1 had all five fold models and oof.parquet,
# only the final model was cut; their OOF ranks are rebuilt from those fold models (--reuse-m3, no refit: the same ranks the
# original runs would have written), seed 2 finished before the reboot. Then the registered tables (docs/experiments.md
# 2026-10-19 15:55 UTC). Final models for seeds 0 and 1 only if the arm passes.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/a1full_inputs.txt)"   # WIDE GEN FR F1 F2 F3
V16S=runs/m3_20261017T085258Z,runs/m3_20261017T085258Z_3,runs/m3_20261017T085258Z_2
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $WIDE --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25"
R0=runs/m3_20261019T160120Z_3; R1=runs/m3_20261019T160120Z_2; R2=runs/m3_20261019T160120Z
log "OOF ranks of seeds 0 and 1 from their fold models"
PIDS=()
for spec in "0:$R0" "1:$R1"; do
  s=${spec%%:*}; r=${spec#*:}
  (CASMI_CPUS=4 OMP_NUM_THREADS=4 python -u scripts/train_m3.py $CFG --seed $s --reuse-m3 $r > runs/logs/a1popw_reuse_s$s.log 2>&1; echo "exit $?" >> runs/logs/a1popw_reuse_s$s.log) &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for s in 0 1; do grep -q "^exit 0" runs/logs/a1popw_reuse_s$s.log || { log "seed $s failed"; exit 1; }; done
N0=$(grep -m1 "Run directory" runs/logs/a1popw_reuse_s0.log | awk '{print $3}')
N1=$(grep -m1 "Run directory" runs/logs/a1popw_reuse_s1.log | awk '{print $3}')
RUNS="$N0,$N1,$R2"
echo "$RUNS" > runs/logs/a1popw_runs.txt
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
python scripts/scenario_table.py $RUNS $V16S $SHARES > runs/logs/a1popw_scenario.log 2>&1
log "A1 + weights vs 'v16 + split': $(grep -m1 'main cell S1 × dm' runs/logs/a1popw_scenario.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/a1popw_scenario.log)"
GATED=$(python scripts/probes/gate_runs.py $RUNS $V16S | tail -1)
python scripts/scenario_table.py $GATED $V16S $SHARES > runs/logs/a1popw_gate08_scenario.log 2>&1
log "gated vs 'v16 + split': $(grep -m1 'main cell S1 × dm' runs/logs/a1popw_gate08_scenario.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/a1popw_gate08_scenario.log)"
log "a1popw done"
