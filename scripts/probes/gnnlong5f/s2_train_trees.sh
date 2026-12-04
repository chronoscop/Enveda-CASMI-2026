#!/bin/bash
# GNN-long five-fold arm, stage 2 (registration runs/probes/gnnlong/registration_5fold.md sha256 622f7cae..., section 1; appendix C):
# the tree groups of S. HS = the hot configuration on the base table (train_c_rankers.py --config hot --arm base, the command that
# reproduced the stored r17 hot seed 0 bit for bit: runs/probes/hot_c/hot_base_s0), HCS = the hot configuration on the C table
# (--config hot --arm C, the command of runs/probes/hot_c/hot_C_s{0,1,2}); seeds 0 / 1 / 2; the five fold models; 27 threads; the
# reference commands with only --base-dumps (the swapped dumps of s2_swap_inputs.py, gate G-b) and --out-root changed.
# Fold-major (fold 0 of all six runs first, then fold 1, ...): train_c_rankers.py --folds k fits fold k only (a resumed hot run
# directory must hold the same settings; the record has no folds key), so the build of fold k can start once its six models exist.
# Refuses to start unless appendix C exists with its sha256 file matching and the five G-b records pass.
# One training process at a time; each starts only with cgroup total_rss < 55 GiB and >= 10 GiB free disk. 27 threads
# (LightGBM's sums depend on the count; the reference runs used 27).
#     setsid nohup bash scripts/probes/gnnlong5f/s2_train_trees.sh > runs/probes/gnnlong/5fold/s2/logs/trees_driver.out 2>&1 < /dev/null &
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}   # was /root/Enveda-CASMI-2026 (2026-12-04)
cd $REPO || exit 1
S2=runs/probes/gnnlong/5fold/s2
L=$S2/logs
mkdir -p $L $S2/rankers
PY=${CASMI_PY:-$REPO/.venv/bin/python}
GIB=$((1024*1024*1024))
HOT=runs/m3_20261025T063530Z,runs/m3_20261025T092355Z,runs/m3_20261025T130019Z
M1=runs/m1_20261011T042236Z
BASE=$(echo $S2/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
CD=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
APPX=runs/probes/gnnlong/registration_5fold_appendix_C.md
echo $$ > $L/trees_driver.pid
log() { echo "[$(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/trees_driver.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }

[ -f $APPX ] && [ "$(sha256sum $APPX | cut -d' ' -f1)" = "$(head -1 ${APPX%.md}.sha256 | cut -d' ' -f1)" ] || { log "appendix C missing or its sha256 differs: not started"; exit 1; }
for k in 0 1 2 3 4; do
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$S2/gates/b_f$k.json'))['pass'] else 1)" 2>/dev/null || { log "G-b fold $k not passed: not started"; exit 1; }
done
log "driver start PID $$; HEAD $(git rev-parse --short HEAD); train_c_rankers.py $(sha256sum scripts/train_c_rankers.py | cut -c1-16); train_m3.py $(sha256sum scripts/train_m3.py | cut -c1-16); appendix C $(sha256sum $APPX | cut -c1-16)"

for k in 0 1 2 3 4; do
  for run in base:0 base:1 base:2 C:0 C:1 C:2; do
    arm=${run%:*}; s=${run#*:}
    d=$S2/rankers/hot_${arm}_s$s
    if [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ]; then log "hot_${arm}_s$s fold $k exists"; continue; fi
    cargs=""
    [ "$arm" = "C" ] && cargs="--c-dumps $CD"
    tries=0
    while true; do
      n=0
      while true; do
        r=$(rss); f=$(free_disk)
        [ "$r" -lt $((55*GIB)) ] && [ "$f" -ge $((10*GIB)) ] && break
        [ $((n % 20)) -eq 0 ] && log "hot_${arm}_s$s fold $k: waiting (total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB)"
        n=$((n + 1)); sleep 30
      done
      log "hot_${arm}_s$s fold $k: start (total_rss $(( $(rss) / GIB )) GiB, free disk $(( $(free_disk) / GIB )) GiB)"
      PYTHONPATH=$REPO/src $PY -u scripts/train_c_rankers.py --config hot --arm $arm --seed $s --folds $k --threads 27 --hot-runs $HOT \
        --m1-run $M1 --base-dumps $BASE $cargs --out-root $S2/rankers >> $L/trees_${arm}_s$s.log 2>&1
      rc=$?
      log "hot_${arm}_s$s fold $k: rc=$rc"
      [ $rc -eq 0 ] && [ -f $d/fold_$k.txt ] && [ -f $d/oof_f$k.npy ] && break
      tries=$((tries + 1))
      [ $tries -ge 2 ] && { log "TREES_FAILED hot_${arm}_s$s fold $k"; touch $L/TREES_FAILED; exit 1; }
    done
  done
  touch $S2/rankers/fold_$k.done
  log "fold $k: six tree models done"
done
log "TREES_DONE"
touch $L/TREES_DONE
