#!/bin/bash
# Batch propagation, CV simulation (docs/design_batch.md). Arms on the queries a density affects: none (no masks: the matched
# baseline), mask (the other members' masks), propagate (masks + batch parents). Per arm: generation of the affected queries
# in the v15c configuration (v16 learned parents, top 100), scores of the generated rows (pool / PubChem rows copied from the
# k_p 50 runs), the v15 rankers' fold models (predict only) in the v15 configuration. Tables: mask vs none (how much the CV
# overrates the queries whose in-batch relatives it keeps in the pool) and propagate vs mask, d18 first, then d09 and d01.
#   bash scripts/chains/batch_sim.sh runs/batch_<UTC> [densities, default: d18 d09 d01]
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
B=$1
shift
DENSITIES=${*:-d18 d09 d01}
[ -f "$B/masks_d18.parquet" ] || { log "no batch run: $B"; exit 1; }
while screen -ls | grep -q "[.]v16sub[[:space:]]"; do sleep 60; done   # one heavy chain at a time: after the v16 pairing
PCX=runs/pcx_20261011T154602Z
PCK=runs/pcx_20261014T172314Z
PL=runs/prank_20261015T183911Z
M3=runs/m3_20261015T104126Z
AX=runs/c1twin_20261012T224858Z
MLP="0=runs/fwd_20261011T091325Z,1=runs/fwd_20261011T092427Z,2=runs/fwd_20261011T093613Z,3=runs/fwd_20261011T094815Z,4=runs/fwd_20261011T100125Z"
GNN="0=runs/fwd_20261011T101809Z,1=runs/fwd_20261011T112414Z,2=runs/fwd_20261011T123012Z,3=runs/fwd_20261011T133530Z,4=runs/fwd_20261011T144037Z"
FFW="0=runs/ffwd_20261013T194211Z,1=runs/ffwd_20261013T222450Z,2=runs/ffwd_20261013T231528Z,3=runs/ffwd_20261014T000244Z,4=runs/ffwd_20261014T004957Z"
run_dir() { grep -m1 "Run directory" "runs/logs/$1.log" | awk '{print $3}'; }
arm() {   # $1 density, $2 arm
    local d=$1 a=$2 name=batch_$1_$2
    log "$name: generation of the affected queries"
    nice -n 5 python -u scripts/generation_cv.py --pubchem-run $PCX --chunk-size 20 --workers 25 --parents $PL --count-known --top-parents 100 \
        --batch-dir "$B" --density "$d" --arm "$a" > runs/logs/${name}_gen.log 2>&1 || { log "$name generation failed"; return 1; }
    local gen; gen=$(run_dir ${name}_gen)
    log "$name: scores of the generated candidates ($gen)"
    python -u scripts/fragment_cv.py --pubchem-run $PCK --generated-run "$gen" --base runs/fragcv_20261014T184827Z --workers 25 > runs/logs/${name}_frag.log 2>&1 || { log "$name fragments failed"; return 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $MLP --pubchem-run $PCK --generated-run "$gen" --base runs/fwdcv_20261014T185032Z > runs/logs/${name}_fwd.log 2>&1 || { log "$name MLP failed"; return 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $GNN --pubchem-run $PCK --generated-run "$gen" --base runs/fwdcv_20261014T185255Z --workers 24 > runs/logs/${name}_gfwd.log 2>&1 || { log "$name GNN failed"; return 1; }
    OMP_NUM_THREADS=4 python -u scripts/forward_cv.py --models $FFW --pubchem-run $PCK --generated-run "$gen" --generated-queries --base runs/fwdcv_20261014T185843Z --workers 24 > runs/logs/${name}_ffwd.log 2>&1 || { log "$name FragForward failed"; return 1; }
    local masks=""
    [ "$a" != "none" ] && masks="--batch-masks $B/masks_$d.parquet"
    log "$name: v15 rankers' fold models (predict only)"
    CASMI_CPUS=25 OMP_NUM_THREADS=25 python -u scripts/train_m3.py --m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCK --pc-k-p 50 \
        --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z \
        --drop-features q_tims --generated "$gen" --family "$gen" --forward "$(run_dir ${name}_fwd),$(run_dir ${name}_gfwd),$(run_dir ${name}_ffwd)" \
        --fragments "$(run_dir ${name}_frag)" --class1-twins $AX --ax-share 0.5 --f3 0.25 --x3 $masks --reuse-m3 $M3 > runs/logs/${name}_m3.log 2>&1 \
        || { log "$name rankers failed"; return 1; }
    log "$name done: $(run_dir ${name}_m3)"
}
for d in $DENSITIES; do
    for a in none mask propagate; do arm $d $a || exit 1; done
    python scripts/scenario_table.py "$(run_dir batch_${d}_mask_m3)" "$(run_dir batch_${d}_none_m3)" > runs/logs/batch_${d}_mask_vs_none.log 2>&1
    python scripts/scenario_table.py "$(run_dir batch_${d}_propagate_m3)" "$(run_dir batch_${d}_mask_m3)" > runs/logs/batch_${d}_propagate_vs_mask.log 2>&1
    log "batch $d tables: runs/logs/batch_${d}_mask_vs_none.log, runs/logs/batch_${d}_propagate_vs_mask.log"
done
log "batch simulation done"
