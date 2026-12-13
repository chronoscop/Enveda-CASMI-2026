#!/bin/bash
# GNN768-L24 chain (registration runs/probes/gnn768/registration.md, sha256 f99f5e2d8be4c887..., written 2026-12-04T21:35:37Z).
# Holds /tmp/casmi_gpu.lock for the whole GPU part (rescore + training + scoring). Re-runnable: finished steps are skipped, training
# resumes from the run's last.pt (train_forward.py --resume, one checkpoint per epoch).
#  1) L24 fold-0 model (runs/probes/upstream_f0/gnnlong/models/l24, best.pt sha 43fab079...) re-scored by the stop-loss path
#     (scripts/probes/gnnlong5f/fwd_score_fold.py --fold 0, pinned sha 86e49514...) -> scores/l24 (input of gate G and the comparator);
#  2) L768 training: the fold-0 L24 command (runs/probes/gnnlong/assets/l24/config.json) with --dim 768 --gnn-layers 10, 24 epochs,
#     seed 1234, through runs/probes/gnnlong/code/train_wrap.py (sha 7e63ebb9..., unchanged) with GNNLONG_CKPT=1 (as the L24 runs);
#     GPU memory cap GNNLONG_MEMFRAC (allocator limit only, changes no number) = $GNN768_MEMFRAC (default .65; .45 is too tight for
#     768 x 10: the 512 x 8 L24 under CKPT=1 peaked at 7.7 GB of the 10.6 GB cap); an OOM under the cap -> the next attempt resumes with .90;
#  3) L768 best.pt (the script's rule: dev NLL minimum) scored by the same path -> scores/l768;
#  4) report only: when the best epoch is not the last, the last epoch's weights (last.pt's model state + best.pt's metadata, a converted
#     copy) scored -> scores/l768_last; otherwise last = best;
#  5) last.pt (and the converted copy) deleted, logged in deletions.log.
#   setsid nohup bash scripts/probes/gnn768/chain.sh > runs/probes/gnn768/logs/chain.out 2>&1 < /dev/null &
set -u
R=/root/Enveda-CASMI-2026
PY=$R/.venv/bin/python
W=$R/runs/probes/gnnlong/code/train_wrap.py
SC=$R/scripts/probes/gnnlong5f/fwd_score_fold.py
O=$R/runs/probes/gnn768
L=$O/logs/chain.log
MEMFRAC=${GNN768_MEMFRAC:-0.65}
mkdir -p $O/logs $O/scores $O/models
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
fail() { say "CHAIN_FAIL $*"; echo "CHAIN_FAIL $*" > $O/CHAIN_END; exit 1; }
rm -f $O/CHAIN_END
# the frozen part of the registration (its first 2,346 bytes) must be unchanged
[ "$(head -c 2346 $O/registration.md | sha256sum | cut -d' ' -f1)" = f99f5e2d8be4c887fc261bc7938f1fbe100770b928d53cd9d945c7dac80ac704 ] \
  || fail "registration changed"
for pin in "$W 7e63ebb91e324c61e2960ede1764faad3fdbeaaf2c69e015d9311f60d65fc23f" \
           "$SC 86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870" \
           "$R/scripts/probes/gnnlong5f/gl5_common.py f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43" \
           "$R/scripts/train_forward.py e6fd9e68fbe167fb415e38fd9ffd0c20a93a7070f29f87216e02421aac2e2408" \
           "$R/src/casmi/models/forward.py faf0dc50bc8be94dfe142f8b5f026eabf23729da683cf0afaf68b220460a4ff8" \
           "$R/src/casmi/models/graph.py 40840a1799acbc56b015f9eee4df37cf379425c6a707214ea27126e931e1bbb3"; do
  set -- $pin
  [ "$(sha256sum $1 | cut -d' ' -f1)" = "$2" ] || fail "pinned file changed: $1"
done
say "chain pid $$ (commit of this script's branch $(git -C /root/wt-gnn768 rev-parse --short HEAD 2>/dev/null)); waiting for the GPU lock"
exec 9> /tmp/casmi_gpu.lock
flock 9
say "GPU lock held; disk $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB free"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GNNLONG_THREADS=4 GNNLONG_CKPT=1

score() {  # $1 model dir (best.pt, config.json, vocab.npz), $2 output name
  local d=$O/scores/$2
  if [ -f $d/scores.parquet ] && [ -f $d/config.json ]; then say "score $2 exists"; return 0; fi
  say "scoring $2 ($1)"
  $PY -I $SC --fold 0 --run $1 --out $d --memfrac 0.30 --workers 14 --threads 2 > $O/logs/score_$2.log 2>&1
  local rc=$?
  echo "rc $rc" >> $O/logs/score_$2.log
  [ $rc -eq 0 ] && [ -f $d/scores.parquet ] && [ -f $d/config.json ] || fail "scoring $2 rc $rc"
  say "scored $2: $(grep 'done:' $O/logs/score_$2.log | tail -1)"
}
epochs_done() { [ -f $1/history.json ] || { echo 0; return; }; $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1/history.json; }

# 1) L24 re-score (gate G input)
score $R/runs/probes/upstream_f0/gnnlong/models/l24 l24

# 2) L768 training
for a in 1 2 3 4 5; do
  rd=$(cat $O/l768.rundir 2> /dev/null || true)
  if [ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ]; then say "l768: 24 epochs done ($rd)"; break; fi
  [ -f $O/memfrac_up ] && MEMFRAC=0.90
  export GNNLONG_MEMFRAC=$MEMFRAC
  logf=$O/logs/train_l768_a$a.log
  [ -f $logf ] && logf=$O/logs/train_l768_a${a}_$(date -u +%H%M%S).log
  if [ -n "$rd" ]; then
    say "l768 attempt $a: resume $rd (CKPT 1, memfrac $MEMFRAC) -> $logf"
    $PY $W --resume $rd --seed 1234 > $logf 2>&1
  else
    say "l768 attempt $a: fresh (CKPT 1, memfrac $MEMFRAC) -> $logf"
    $PY $W --annot runs/annot_full_20261010T012540Z --m1-run runs/m1_20261011T042236Z --fold 0 --k 30000 --encoder gnn --dim 768 \
      --gnn-layers 10 --hidden 2048 --layers 3 --dropout 0.1 --lr 0.001 --batch-size 1024 --epochs 24 --min-explained 0.5 \
      --min-vocab-share 0.3 --dev-max 5000 --seed 1234 > $logf 2>&1
  fi
  rc=$?
  echo "rc $rc" >> $logf
  if [ -z "$rd" ]; then
    rd=$(grep -m1 '^Run directory:' $logf | sed 's/^Run directory: //')
    [ -n "$rd" ] && echo "$rd" > $O/l768.rundir
  fi
  say "l768 attempt $a rc $rc; epochs done $( [ -n "$rd" ] && epochs_done $rd || echo 0)"
  if grep -q "OutOfMemoryError\|CUDA out of memory" $logf; then
    say "l768: CUDA out of memory under the cap $MEMFRAC -> later attempts at .90 (cap only; same math)"
    touch $O/memfrac_up
  elif [ $rc -ne 0 ]; then
    say "l768: non-OOM failure (see $logf); retrying after 60 s"
    sleep 60
  fi
done
rd=$(cat $O/l768.rundir 2> /dev/null || true)
[ -n "$rd" ] && [ "$(epochs_done $rd)" -ge 24 ] || fail "l768 training did not finish"

# 3) L768 best.pt
score $rd l768

# 4) last epoch (report only)
if [ ! -f $O/last_epoch.json ]; then
  $PY - $rd $O <<'EOF' >> $L 2>&1
import json, sys
from pathlib import Path
import torch
rd, o = Path(sys.argv[1]), Path(sys.argv[2])
best = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
last = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
same = best["epoch"] == last["epoch"] and all(torch.equal(best["model"][k], last["model"][k]) for k in best["model"])
rec = {"best_epoch": int(best["epoch"]), "last_epoch": int(last["epoch"]), "last_equals_best": bool(same)}
if not same:
    d = o / "models" / "l768_last"
    d.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in best.items() if k not in ("model", "epoch")}
    torch.save({"model": last["model"], "epoch": last["epoch"], **meta}, d / "best.pt")
    for f in ("config.json", "vocab.npz"):
        if not (d / f).exists():
            (d / f).symlink_to(rd / f)
    rec["converted"] = str(d / "best.pt")
(o / "last_epoch.json").write_text(json.dumps(rec, indent=1))
print("last epoch record:", rec, flush=True)
EOF
  [ -f $O/last_epoch.json ] || fail "last-epoch record"
fi
say "last epoch: $(tr -d '\n ' < $O/last_epoch.json)"
if grep -q '"last_equals_best": false' $O/last_epoch.json; then
  score $O/models/l768_last l768_last
fi

# 5) delete last.pt and the converted copy
for f in $rd/last.pt $O/models/l768_last/best.pt; do
  if [ -f $f ]; then
    sz=$(du -h $f | cut -f1)
    rm -f $f
    echo "$(date -u +%FT%TZ) GNN768 deleted $f ($sz): $( [ $f = $rd/last.pt ] && echo 'optimizer + last-epoch state of the finished 768 x 10 L24 run' || echo 'converted last-epoch copy') (re-creatable by re-training; scores kept in runs/probes/gnn768/scores; best.pt kept)" >> $R/deletions.log
    say "deleted $f ($sz)"
  fi
done
flock -u 9
say "GPU lock released; CHAIN_DONE"
echo "CHAIN_DONE" > $O/CHAIN_END
