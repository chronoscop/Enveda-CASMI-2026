#!/bin/bash
# GNN-long five-fold arm, stage 2 (appendix C.1.3, C.2): the rank tables, fold by fold as the S models of each fold appear, then the
# gates stage (G-a, G-c, G-d, G-L, G-r r3, G-s collected) and the formal dry run of the reader (G-e: S := A'_NL from the build tables'
# NL columns; every D-type number exactly 0, the known-answer test against NNR-LONG's read.json).
# Refuses to start unless appendix C's sha256 equals its .sha256 first line and appendix C carries the sha256 of s2_build.py and
# s2_read.py (the reader and the build are fixed before any S rank exists).
# Fold k starts when: its six tree models exist (s2/rankers/fold_k.done), the networks are done (s2/logs/NETS_DONE), the L24 residual
# run passed (s2/logs/RESIDUAL_DONE), cgroup total_rss < 60 GiB and free disk >= 10 GiB. One build process at a time, 12 threads
# (27 tree threads + 12 <= 40).
#     setsid nohup bash scripts/probes/gnnlong5f/s2_build.sh > runs/probes/gnnlong/5fold/s2/logs/build_driver.out 2>&1 < /dev/null &
set -u
REPO=${CASMI_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}   # was /root/Enveda-CASMI-2026 (2026-12-04)
cd $REPO || exit 1
S2=runs/probes/gnnlong/5fold/s2
L=$S2/logs
mkdir -p $L $S2/build
PY=${CASMI_PY:-$REPO/.venv/bin/python}
GIB=$((1024*1024*1024))
APPX=runs/probes/gnnlong/registration_5fold_appendix_C.md
echo $$ > $L/build_driver.pid
log() { echo "[$(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L/build_driver.log; }
rss() { awk '/^total_rss /{print $2}' /sys/fs/cgroup/memory/memory.stat; }
free_disk() { df --output=avail -B1 / | tail -1; }
check_appendix() {
  [ -f $APPX ] && [ "$(sha256sum $APPX | cut -d' ' -f1)" = "$(head -1 ${APPX%.md}.sha256 | cut -d' ' -f1)" ] \
    && grep -q "$(sha256sum scripts/probes/gnnlong5f/s2_build.py | cut -d' ' -f1)" $APPX \
    && grep -q "$(sha256sum scripts/probes/gnnlong5f/s2_read.py | cut -d' ' -f1)" $APPX
}
check_appendix || { log "appendix C does not match its sha256 file or lacks the build / reader sha256: not started"; exit 1; }
log "driver start PID $$; s2_build.py $(sha256sum scripts/probes/gnnlong5f/s2_build.py | cut -c1-16); s2_read.py $(sha256sum scripts/probes/gnnlong5f/s2_read.py | cut -c1-16); appendix C $(sha256sum $APPX | cut -c1-16)"
for k in 0 1 2 3 4; do
  if [ -f $S2/build/build_f$k.json ]; then log "fold $k built"; continue; fi
  n=0
  while true; do
    [ -f $L/TREES_FAILED ] || [ -f $L/NETS_FAILED ] && { log "training failed: stop"; exit 1; }
    r=$(rss); f=$(free_disk)
    if [ -f $S2/rankers/fold_$k.done ] && [ -f $L/NETS_DONE ] && [ -f $L/RESIDUAL_DONE ] && [ "$r" -lt $((60*GIB)) ] && [ "$f" -ge $((10*GIB)) ]; then break; fi
    [ $((n % 30)) -eq 0 ] && log "fold $k: waiting (trees $([ -f $S2/rankers/fold_$k.done ] && echo done || echo running), nets $([ -f $L/NETS_DONE ] && echo done || echo running), residual $([ -f $L/RESIDUAL_DONE ] && echo done || echo pending), total_rss $((r / GIB)) GiB, free disk $((f / GIB)) GiB)"
    n=$((n + 1)); sleep 60
  done
  check_appendix || { log "appendix C changed: stop"; exit 1; }
  log "fold $k: build start"
  S2_BUILD_THREADS=12 $PY -I scripts/probes/gnnlong5f/s2_build.py --stage build --fold $k >> $L/build_f$k.log 2>&1
  rc=$?
  log "fold $k: build rc=$rc"
  [ $rc -eq 0 ] || { log "BUILD_FAILED fold $k"; touch $L/BUILD_FAILED; exit 1; }
done
$PY -I scripts/probes/gnnlong5f/s2_build.py --stage gates >> $L/build_gates.log 2>&1
rc=$?
log "gates rc=$rc"
[ $rc -eq 0 ] || { log "GATES_FAILED"; touch $L/GATES_FAILED; exit 1; }
$PY -I scripts/probes/gnnlong5f/s2_read.py --make-dry $S2/dry/ranks --from build >> $L/dry_formal.log 2>&1 \
  && $PY -I scripts/probes/gnnlong5f/s2_read.py --dry --ranks $S2/dry/ranks --out $S2/dry/out >> $L/dry_formal.log 2>&1
rc=$?
log "formal dry run rc=$rc"
[ $rc -eq 0 ] || { log "DRY_FAILED"; touch $L/DRY_FAILED; exit 1; }
log "BUILD_ALL_DONE"
touch $L/BUILD_ALL_DONE
