#!/bin/bash
# The two-stage set-3 rankers again with the structure prior from each row's own SMILES (train_m3.py --structure-prior smiles,
# 2026-10-20): the v23 equivalence check's mismatches came from the NP-likeness table, which holds the tautomeric form first seen for a
# key while the submission scores the form it submits (1.6% of the two-stage run's generated structures differ). Same inputs and
# configuration as scripts/chains/set3_two_stage.sh otherwise (three seeds, --final), then the tables: against the table-prior runs
# (expected ~0), gated against gated A1 (v22's base) and against v17. With COLD=1 the cold configuration (popularity weights) runs after
# it on the same inputs, with the veto, the gate and the registered cold-side tables (scripts/chains/cold_set3.sh).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
V17=runs/m3_20261016T213118Z_3,runs/m3_20261016T213118Z_2,runs/m3_20261016T213118Z
A1G=$(cat runs/logs/a1fix_runs.txt | tr ',' '\n' | sed 's/$/_gate08/' | paste -sd,)
TABLE=$(cat runs/logs/set3ts_runs.txt)
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
SHARES=$(cat runs/logs/f3_shares.txt 2>/dev/null)
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward $F1,$F2,$F3 --fragments $FR --save-oof --f3 0.25 --final"
arm() {   # name, extra flags
  local name=$1; shift
  log "$name: three seeds x 9 threads"
  local PIDS=()
  for s in 0 1 2; do
    (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $COMMON "$@" --seed $s > runs/logs/${name}_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/${name}_m3_s$s.log) &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/${name}_m3_s$s.log || { log "$name seed $s failed"; exit 1; }; done
  for s in 0 1 2; do grep -m1 "Run directory" runs/logs/${name}_m3_s$s.log | awk '{print $3}'; done | paste -sd, > runs/logs/${name}_runs.txt
}
arm set3tss
RUNS=$(cat runs/logs/set3tss_runs.txt)
python scripts/scenario_table.py $RUNS $TABLE $SHARES > runs/logs/set3tss_vs_table.log 2>&1
GATED=$(python scripts/probes/gate_runs.py $RUNS $V17 | tail -1)
python scripts/scenario_table.py $GATED $A1G $SHARES > runs/logs/set3tss_gated_vs_a1gated.log 2>&1
python scripts/scenario_table.py $GATED $V17 $SHARES > runs/logs/set3tss_gated_vs_v17.log 2>&1
for f in vs_table gated_vs_a1gated gated_vs_v17; do
  log "set3tss $f: $(grep -m1 'main cell S1 × dm' runs/logs/set3tss_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/set3tss_$f.log)"
done
log "set3tss done"
[ "${COLD:-0}" = 1 ] || exit 0
arm coldset3s --popularity-weights
RUNS=$(cat runs/logs/coldset3s_runs.txt)
V16SO=$(cat runs/logs/v16split_oof_runs.txt)
V16SV=$(echo "$V16SO" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
python scripts/probes/posthoc_veto.py $RUNS --penalty runs/probes/ref_mismatch_t06 > runs/logs/coldset3s_veto.log 2>&1 || { log "veto failed"; exit 1; }
RUNSV=$(echo "$RUNS" | tr ',' '\n' | sed 's/$/_veto/' | paste -sd,)
GATED=$(python scripts/probes/gate_runs.py $RUNSV $V16SV | tail -1)
echo "$GATED" > runs/logs/coldset3s_gated_runs.txt
python scripts/scenario_table.py $GATED $(cat runs/logs/coldside_gated_runs.txt) $SHARES > runs/logs/coldset3s_gated_vs_coldgated.log 2>&1
python scripts/scenario_table.py $GATED $V16SO $SHARES > runs/logs/coldset3s_gated_vs_v16s.log 2>&1
for f in gated_vs_coldgated gated_vs_v16s; do
  log "coldset3s $f: $(grep -m1 'main cell S1 × dm' runs/logs/coldset3s_$f.log | cut -c1-110); $(grep -m1 -E 'All checks pass|Not all checks' runs/logs/coldset3s_$f.log)"
done
log "coldset3s done"
