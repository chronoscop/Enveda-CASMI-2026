#!/bin/bash
# Night of 2026-10-16/17 (Arizona; registered in docs/experiments.md): ionization-mode prior (polarity; + ion forms) and k_p 200,
# each against v17's three CV seeds, then the combination of the passing ones and its final models. One CPU-heavy step at a
# time once the v17 packaging (screens v17eq, v17dry) is done; while it runs (mostly single-threaded) the first ion steps use
# about half the machine. Every arm: three seeds, scenario table vs runs/m3_20261016T195048Z{,_2,_3}.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
V17="runs/m3_20261016T195048Z,runs/m3_20261016T195048Z_2,runs/m3_20261016T195048Z_3"
GEN=runs/gen_20261015T043315Z
CFG="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --f3 0.25 --x3 \
--structure-prior artifacts/structure_prior/np_scores.parquet --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
PC50="--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --forward runs/fwdcv_20261015T082829Z,runs/fwdcv_20261015T083846Z,runs/fwdcv_20261015T091326Z --fragments runs/fragcv_20261015T080213Z"
packaging_running() { screen -ls | grep -qE "\.v17eq|\.v17dry"; }
arm() {   # arm <name> <threads per seed> <args...>: three seeds, then the scenario table against v17
  local name=$1 threads=$2; shift 2
  log "arm $name: three seeds x $threads threads"
  for s in 0 1 2; do (CASMI_CPUS=$threads OMP_NUM_THREADS=$threads python -u scripts/train_m3.py "$@" --seed $s > runs/logs/${name}_m3_s$s.log 2>&1;
                      echo "exit $?" >> runs/logs/${name}_m3_s$s.log) & done
  wait
  for s in 0 1 2; do grep -q "^exit 0" runs/logs/${name}_m3_s$s.log || { log "arm $name seed $s failed"; return 1; }; done
  local runs=$(for s in 0 1 2; do grep -m1 "Run directory" runs/logs/${name}_m3_s$s.log | awk '{print $3}'; done | paste -sd,)
  echo "$runs" > runs/logs/${name}_runs.txt
  python scripts/scenario_table.py $runs $V17 > runs/logs/${name}_scenario.log 2>&1
  log "arm $name: $(grep -m1 'main cell S1 × dm' runs/logs/${name}_scenario.log | cut -c1-110); $(tail -1 runs/logs/${name}_scenario.log)"
}
passes() { grep -q "All checks pass" runs/logs/$1_scenario.log 2>/dev/null; }

# 1. ion prior tables (structures of the pool, the PubChem run and the generation run), half the machine
log "ion prior: descriptors, per-fold propensity models"
python -u scripts/build_ion_prior.py --tables artifacts/pool/5af2c82e445b5e69/pool.parquet runs/pcx_20261014T172314Z/structures.parquet \
  $GEN/structures.parquet --workers 12 > runs/logs/ion_build.log 2>&1 || { log "ion build failed"; exit 1; }
ION=$(grep -m1 "Artifact:" runs/logs/ion_build.log | awk '{print $2}')
log "ion artifact $ION: $(tail -n +5 $ION/report.md | head -3 | tr '\n' ' ')"
# 2. arm ion_pol (polarity): half the machine while the packaging runs, all of it otherwise
T=9; packaging_running && T=5
arm ion_pol $T $CFG $PC50 --ion-prior $ION
# 3. masked stress dry run of v17 (GPU) once the dry runs are done (class-2 path under the stress copy)
( while screen -ls | grep -q "\.v17dry"; do sleep 60; done
  python scripts/predict.py --bundle outputs/bundles/casmi-v3-v17 --data-dir runs/stress/data --threads 4 --mask-test-structures \
    --out outputs/stress_v17_masked > runs/logs/v17_stress_masked.log 2>&1; echo "exit $?" >> runs/logs/v17_stress_masked.log ) &
# 4. after the packaging: k_p 200 append (whole machine), then its GPU branch in the background
while packaging_running; do sleep 60; done
log "k_p 200: append the popularity picks"
python -u scripts/pubchem_cv.py --append-to runs/pcx_20261011T154602Z --k-p 200 \
  --index-popularity artifacts/pubchem_index_popularity/8b181373709bfcbe/counts.npy --workers 25 > runs/logs/kp200_append.log 2>&1 \
  || { log "append failed"; exit 1; }
PCX=$(grep -m1 "Run directory" runs/logs/kp200_append.log | awk '{print $3}')
log "k_p 200 PubChem run $PCX; forward scoring in the background (one GPU job at a time)"
( wait   # the masked stress run, if still going
  for spec in "fwd1 0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z" \
              "fwd2 0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z" \
              "fwd3 0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"; do
    set -- $spec
    python -u scripts/forward_cv.py --models $2 --pubchem-run $PCX --generated-run $GEN --workers 4 > runs/logs/kp200_$1.log 2>&1
    echo "exit $?" >> runs/logs/kp200_$1.log
  done ) &
GPU_BRANCH=$!
# 5. arm ion_add (polarity + ion forms) on the CPU meanwhile
arm ion_add 7 $CFG $PC50 --ion-prior $ION --ion-adducts   # 21 threads: the GPU branch's featurisation keeps its cores
# 6. k_p 200: fragments after the forward scoring, then its arm
wait $GPU_BRANCH
for f in fwd1 fwd2 fwd3; do grep -q "^exit 0" runs/logs/kp200_$f.log || { log "k_p 200 $f failed"; exit 1; }; done
F1=$(grep -m1 "Run directory" runs/logs/kp200_fwd1.log | awk '{print $3}')
F2=$(grep -m1 "Run directory" runs/logs/kp200_fwd2.log | awk '{print $3}')
F3=$(grep -m1 "Run directory" runs/logs/kp200_fwd3.log | awk '{print $3}')
log "k_p 200: fragments"
python -u scripts/fragment_cv.py --pubchem-run $PCX --generated-run $GEN --workers 25 > runs/logs/kp200_frag.log 2>&1 || { log "fragments failed"; exit 1; }
FR=$(grep -m1 "Run directory" runs/logs/kp200_frag.log | awk '{print $3}')
PC200="--pubchem $PCX --pc-k-p 200 --forward $F1,$F2,$F3 --fragments $FR"
echo "$PC200" > runs/logs/kp200_inputs.txt
arm kp200 9 $CFG $PC200
# 7. the combination of what passed (the better ion variant: ion forms only if they beat polarity on the main cell), and its finals
ION_ARGS=""
if passes ion_add && passes ion_pol; then
  python scripts/scenario_table.py $(cat runs/logs/ion_add_runs.txt) $(cat runs/logs/ion_pol_runs.txt) > runs/logs/ion_add_vs_pol_scenario.log 2>&1
  if grep -q "PASS — main cell S1 × dm" runs/logs/ion_add_vs_pol_scenario.log; then ION_ARGS="--ion-prior $ION --ion-adducts"; else ION_ARGS="--ion-prior $ION"; fi
elif passes ion_add; then ION_ARGS="--ion-prior $ION --ion-adducts"
elif passes ion_pol; then ION_ARGS="--ion-prior $ION"; fi
PC_ARGS=$PC50; passes kp200 && PC_ARGS=$PC200
log "choice: ion '${ION_ARGS:-none}', PubChem '$(passes kp200 && echo k_p 200 || echo k_p 50)'"
if [ -n "$ION_ARGS" ] && passes kp200; then   # the k_p 200 structures need propensities too: same models, larger table
  python -u scripts/build_ion_prior.py --tables artifacts/pool/5af2c82e445b5e69/pool.parquet runs/pcx_20261014T172314Z/structures.parquet \
    $GEN/structures.parquet $PCX/structures.parquet --workers 25 > runs/logs/ion_build2.log 2>&1 || { log "ion build 2 failed"; exit 1; }
  ION2=$(grep -m1 "Artifact:" runs/logs/ion_build2.log | awk '{print $2}')
  ION_ARGS=${ION_ARGS/$ION/$ION2}
  arm combo 9 $CFG $PC_ARGS $ION_ARGS
  passes combo || { log "combination failed its checks: finals of the ion change alone"; PC_ARGS=$PC50; ION_ARGS=${ION_ARGS/$ION2/$ION}; }
fi
if [ -n "$ION_ARGS" ] || passes kp200; then
  log "final models of the chosen configuration"
  for s in 0 1 2; do (CASMI_CPUS=9 OMP_NUM_THREADS=9 python -u scripts/train_m3.py $CFG $PC_ARGS $ION_ARGS --final --save-oof --seed $s \
                      > runs/logs/v18f_m3_s$s.log 2>&1; echo "exit $?" >> runs/logs/v18f_m3_s$s.log) & done
  wait
  log "v18 candidate finals done: $(for s in 0 1 2; do grep -m1 'Run directory' runs/logs/v18f_m3_s$s.log | awk '{print $3}'; done | paste -sd,)"
else
  log "nothing passed: no new finals"
fi
log "night queue done"
