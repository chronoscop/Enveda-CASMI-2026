#!/bin/bash
# S_g5 deployment (runs/probes/deploy5/design.md section 2): the FF-L24 final model = the FF-L24 fold models' recipe (FFADD appendix A:
# scripts/train_fragforward.py of the main tree 5b45970, sha 241ead8d..., FF-LEN's fold-0 command with only --fold changed) with
# --fold -1 and WITHOUT --all-structures: the nested dev rows are held out and best.pt is the dev-selected epoch (dev_mrr, the script's
# rule), as the fold models (pre-mortem item 7, main session 12-06 19:08: "with a nested dev and the dev-selected epoch").
# GPU: /tmp/casmi_gpu.lock for the whole training (about 2.3-2.6 h on the RTX 4090: folds 280 s / epoch on 1.68 M rows, the final
# about 2.1 M rows); waits while another job's /tmp/casmi_gpu_priority exists; FF_PRIORITY=1 creates one atomically (noclobber) while
# waiting and removes only its own. Up to 4 attempts (the first fresh, the others resuming from last.pt). After the training:
# final_record.json, then ff_final_check.py (the recipe / selection gate, deploy5 review item 1: config = FF-LEN fold 0's except
# fold, fold -1, all_structures false, 24 finite epochs, best.pt = the first maximum of dev_mrr, support v1) -> ff_final_check.json.
# Check passed: last.pt deleted (deletions.log), FINAL_END = "FINAL_DONE <run>". Check failed: last.pt kept, FINAL_END =
# "FINAL_CHECK_FAIL <run>", exit 1. The piece cache this run wrote under artifacts/fragment_sets is kept (regenerable; listed).
# Smoke (path check, not the final): FF_SMOKE=1 -> --max-steps 40 and ff_final_check.py --smoke, run under
# runs/probes/deploy5/ff_final_smoke, deleted after.
#     cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-deploy5/scripts/probes/deploy5/ff_final.sh \
#         > runs/probes/deploy5/ff_final.out 2>&1 < /dev/null &
set -u
R=${CASMI_REPO:-/root/Enveda-CASMI-2026}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$R/.venv/bin/python
SMOKE=${FF_SMOKE:-0}
if [ "$SMOKE" = 1 ]; then G=$R/runs/probes/deploy5/ff_final_smoke; else G=$R/runs/probes/deploy5/ff_final; fi
L=$G/logs/driver.log
LOCK=${CASMI_GPU_LOCK:-/tmp/casmi_gpu.lock}
PRIO=/tmp/casmi_gpu_priority
FF_SHA=241ead8d03d6dbf8ccce4bb438caff85fdcfec5538ba91a13778bc5e1f34dbb0   # scripts/train_fragforward.py (main 5b45970; the FF-L24 folds')
mkdir -p $G/logs $G/runs
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $L; }
PRIO_MINE=0
prio_drop() { if [ $PRIO_MINE = 1 ]; then grep -q "PID $$ " $PRIO 2> /dev/null && rm -f $PRIO; PRIO_MINE=0; fi; }
trap prio_drop EXIT
trap 'say "signal: exiting"; exit 143' TERM INT HUP
[ "$(sha256sum scripts/train_fragforward.py | cut -d' ' -f1)" = "$FF_SHA" ] || { say "STOP: scripts/train_fragforward.py is not main 5b45970's"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no -- src scripts/train_fragforward.py)" ] || { say "STOP: the main tree has tracked changes"; exit 1; }
say "driver PID $$ start (smoke $SMOKE); disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free"
if [ "${FF_LOCK_HELD:-0}" = 1 ]; then   # the caller holds /tmp/casmi_gpu.lock (a smoke chain that took it in a gap)
  exec 9> /dev/null
  say "GPU lock held by the caller (free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB)"
else
  n=0
  while [ -e $PRIO ] && ! grep -q "PID $$ " $PRIO 2> /dev/null; do
    [ $((n % 30)) -eq 0 ] && say "waiting for another job's priority file ($(head -c 120 $PRIO 2> /dev/null))"
    n=$((n + 1)); sleep 60
  done
  if [ "${FF_PRIORITY:-0}" = 1 ]; then
    until ( set -o noclobber; echo "DEPLOY5 FF-L24 final PID $$ ($(date -u +%FT%TZ))" > $PRIO ) 2> /dev/null; do sleep 30; done
    PRIO_MINE=1; say "priority file written"
  fi
  exec 9> $LOCK
  flock 9
  say "GPU lock held (free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB)"
  prio_drop
fi
export CASMI_RUNS_DIR=$G/runs PYTHONPATH=$R/src:$R/scripts OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
EPOCHS=24; EXTRA=""
[ "$SMOKE" = 1 ] && EXTRA="--max-steps 40"
epochs() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(sum(1 for e in json.load(open(sys.argv[1])) if e['epoch'] >= 0))" $1/history.json; }
ls artifacts/fragment_sets 2> /dev/null | sort > $G/logs/caches_before.txt
for a in 1 2 3 4; do
  rd=$(cat $G/final.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && { [ "$(epochs $rd)" -ge $EPOCHS ] || { [ "$SMOKE" = 1 ] && [ -f $rd/best.pt ]; }; }; then say "final: done ($rd)"; break; fi
  lg=$G/logs/train_a$a.log
  if [ -n "$rd" ] && [ -f $rd/last.pt ]; then
    say "attempt $a: resume $rd"
    $PY scripts/train_fragforward.py --resume $rd --workers 12 > $lg 2>&1 < /dev/null
    rc=$?
  else
    say "attempt $a: fresh"
    $PY scripts/train_fragforward.py --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold -1 \
      --dim 512 --gnn-layers 8 --frag-dim 128 --hidden 512 --dropout 0.1 --null-prior 0.45 --null-tau 0.05 --lr 0.001 \
      --batch-size 512 --epochs 24 --min-explained 0.5 --max-peaks 64 --dev-max 5000 --dev-decoys 49 --seed 1234 --workers 12 \
      $EXTRA > $lg 2>&1 < /dev/null
    rc=$?   # the training's exit status (before the run-directory bookkeeping below)
    rd=$(grep -m1 '^Run directory:' $lg | sed 's/^Run directory: //'); [ -n "$rd" ] && echo "$rd" > $G/final.rundir
  fi
  say "attempt $a rc $rc; epochs $( [ -n "$rd" ] && epochs $rd || echo 0)"
  [ "$SMOKE" = 1 ] && break
done
[ "${FF_LOCK_HELD:-0}" = 1 ] || flock -u 9
rd=$(cat $G/final.rundir 2> /dev/null)
ls artifacts/fragment_sets 2> /dev/null | sort > $G/logs/caches_after.txt
if [ -n "$rd" ] && [ -f $rd/best.pt ] && { [ "$(epochs $rd)" -ge $EPOCHS ] || [ "$SMOKE" = 1 ]; }; then
  $PY - "$rd" > $G/final_record.json << 'PYEOF'
import hashlib, json, sys
from pathlib import Path
rd = Path(sys.argv[1])
h = json.loads((rd / "history.json").read_text())
cfg = json.loads((rd / "config.json").read_text())
best = max((e for e in h if e["epoch"] >= 0), key=lambda e: e["dev_mrr"])
import torch
ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
sha = hashlib.sha256((rd / "best.pt").read_bytes()).hexdigest()
print(json.dumps({"run": str(rd), "best_pt_sha256": sha, "best_pt_epoch": ck.get("epoch"), "best_dev_epoch": best["epoch"],
                  "best_dev_mrr": best["dev_mrr"], "epochs": len([e for e in h if e["epoch"] >= 0]), "fold": cfg.get("fold"),
                  "all_structures": cfg.get("all_structures"), "seed": cfg.get("seed"), "epochs_config": cfg.get("epochs"),
                  "support": ck.get("support"), "git_commit": cfg.get("git_commit")}, indent=1))
PYEOF
  # the recipe / selection gate (deploy5 review item 1); its record pins the ffwdl slot (bundle_check_g5.py, ext_read_g5.py)
  CK_SMOKE=""; [ "$SMOKE" = 1 ] && CK_SMOKE="--smoke"
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -I -B $HERE/ff_final_check.py --run "$rd" \
    --out $G/ff_final_check.json $CK_SMOKE > $G/logs/ff_final_check.log 2>&1
  crc=$?
  say "ff_final_check.py exit $crc ($(tail -1 $G/logs/ff_final_check.log | head -c 400))"
  if [ $crc != 0 ]; then
    say "FINAL_CHECK_FAIL $rd: last.pt kept for inspection (ff_final_check.json)"; echo "FINAL_CHECK_FAIL $rd" > $G/FINAL_END
    if [ "$SMOKE" = 1 ]; then
      sz=$(du -sh $G/runs | cut -f1); rm -rf $G/runs; mkdir -p $G/runs
      printf '%s\tDEPLOY5 ff_final.sh smoke: deleted %s/runs (%s; a --max-steps 40 smoke run of the FF-L24 final command; path check only; its check failed)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$G" "$sz" >> $R/deletions.log
    fi
    exit 1
  fi
  [ -f $rd/last.pt ] && { sz=$(du -h $rd/last.pt | cut -f1); rm -f $rd/last.pt; printf '%s\tDEPLOY5 ff_final.sh: deleted %s/last.pt (%s; resume state of the finished FF-L24 final run; best.pt kept)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$rd" "$sz" >> $R/deletions.log; }
  say "FINAL_DONE $rd ($(head -c 400 $G/final_record.json | tr '\n' ' '))"; echo "FINAL_DONE $rd" > $G/FINAL_END
  if [ "$SMOKE" = 1 ]; then
    sz=$(du -sh $G/runs | cut -f1); rm -rf $G/runs; mkdir -p $G/runs
    printf '%s\tDEPLOY5 ff_final.sh smoke: deleted %s/runs (%s; a --max-steps 40 smoke run of the FF-L24 final command; path check only)\n' "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M') AZ" "$G" "$sz" >> $R/deletions.log
  fi
else say "FINAL_FAIL"; echo "FINAL_FAIL" > $G/FINAL_END; fi
