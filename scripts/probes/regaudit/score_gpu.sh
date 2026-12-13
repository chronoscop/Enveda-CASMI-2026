#!/bin/bash
# REGAUDIT appendix E (GPU variant): fold-0 scoring of the arms on the GPU, one at a time, with scripts/probes/regaudit/forward_cv_dev.py (= scripts/forward_cv.py, the
# production MLP CV scoring path, with only the device selectable; RA_DEVICE=cuda). The pinned fwd_score_fold.py featurizes graphs
# only and failed on the MLP gate arm G (ARMS_END = FAIL G scoring, 12-06 18:01 AZ; no score was read). Order: G, controls,
# candidates, EMA copies, P3, A1; at most 4 at once, each 12 threads, started only when cgroup total_rss < 85 GiB.
# Output per arm: runs/probes/regaudit/scores/<arm>/{scores.parquet, config.json (forward_cv's), provenance.json}; SCORES_END.
R=/root/Enveda-CASMI-2026; W=/root/wt-regaudit; PY=$R/.venv/bin/python; O=$R/runs/probes/regaudit; L=$O/logs/score_gpu.log
SC=$W/scripts/probes/regaudit/forward_cv_dev.py
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
rss_gib() { awk '/^total_rss /{printf "%d", $2/1073741824}' /sys/fs/cgroup/memory/memory.stat; }
mem_gb() { awk '/^total_rss /{r=$2} /^total_shmem /{s=$2} END {printf "%d", (r+s)/1e9}' /sys/fs/cgroup/memory/memory.stat; }   # rss + shmem, GB
mkdir -p $O/fwdcv
say "score_gpu PID $$ start; scorer $(sha256sum $SC | cut -c1-16)"
score_arm() {   # $1 arm
  local a=$1 rd d log r
  rd=$(cat $O/runs/$a.rundir); d=$O/scores_gpu/$a; log=$O/logs/score_gpu_$a.log
  if [ -f $d/scores.parquet ] && [ -f $d/provenance.json ]; then say "$a: scored earlier"; return 0; fi
  env RA_DEVICE=cuda CASMI_RUNS_DIR=$O/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
    $PY $SC --models 0=$rd --folds 0 --pubchem-run runs/pcx_20261014T172314Z --generated-run runs/gen_20261020T084817Z > $log 2>&1
  local rc=$?
  r=$(grep 'Run directory' $log | tail -1 | awk '{print $3}')
  if [ $rc -ne 0 ] || [ -z "$r" ] || [ ! -f $r/scores.parquet ]; then say "$a: scoring FAILED rc $rc ($(tail -1 $log | cut -c1-150))"; return 1; fi
  mkdir -p $d && cp $r/scores.parquet $r/config.json $d/ && rm -rf $r
  $PY - "$a" "$rd" "$d" "$SC" <<'PYEOF'
import hashlib, json, sys, torch, time
a, rd, d, sc = sys.argv[1:5]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
ck = torch.load(f"{rd}/best.pt", map_location="cpu", weights_only=False)
json.dump({"arm": a, "run": rd, "weights_sha256": sha(f"{rd}/best.pt"), "epoch": int(ck["epoch"]), "vocab_sha256": sha(f"{rd}/vocab.npz"),
           "scorer": sc, "scorer_sha256": sha(sc), "device": "cuda", "scores_sha256": sha(f"{d}/scores.parquet"),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{d}/provenance.json", "w"), indent=1)
PYEOF
  say "$a: scored ($(grep -E 'scores; non-finite' $log | tail -1 | cut -c1-80))"
}
FAILED=0
# wait for the GPU: no priority file, then the lock (blocking); hold it for the whole batch; one arm at a time (each ~31 GB RSS)
PRIO=/tmp/casmi_gpu_priority
others_prio() { [ -e $PRIO ] && ! grep -q "REGAUDIT score_gpu PID $$ " $PRIO; }
# the S_g5 GPU segment holds the priority file; when it is gone, claim it (KCPU's GPU driver, the FF-L24 final and NNRREG all give
# way to it), take the lock, and remove the claim at the end (also on failure)
while others_prio; do sleep 5; done
echo "REGAUDIT score_gpu PID $$ ($(date -u +%FT%TZ)): fold-0 scoring of the MLP arms (~1.5 h)" > $PRIO
trap 'grep -q "REGAUDIT score_gpu PID $$ " $PRIO 2> /dev/null && rm -f $PRIO' EXIT
say "priority file claimed"
exec 9> /tmp/casmi_gpu.lock
while true; do
  flock 9
  if others_prio; then flock -u 9; say "another priority file after taking the lock; giving way"; while others_prio; do sleep 30; done; continue; fi
  break
done
say "GPU lock held (free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB, total_rss $(rss_gib) GiB)"
HELD=1
for a in G C8a C8b L24 W D B R RL L24-EMA R-EMA P3 A1; do
  n=0
  until [ $(( $(mem_gb) + 48 )) -le 115 ]; do
    [ $((n % 20)) -eq 0 ] && say "$a: waiting for host memory (rss + shmem $(mem_gb) GB; need <= 67)"
    n=$((n + 1)); sleep 15
    if [ $HELD -eq 1 ] && [ $n -ge 60 ]; then flock -u 9; HELD=0; say "$a: 15 min waiting for memory with the lock: lock released (priority file kept)"; fi
  done
  if [ $HELD -eq 0 ]; then flock 9; HELD=1; say "$a: lock re-taken"; fi
  say "$a: start (rss + shmem $(mem_gb) GB)"
  if ! score_arm $a; then
    if [ "$a" = P3 ] || [ "$a" = A1 ]; then say "$a: report-only arm not scored (appendix D: absence is not a failure)"; else FAILED=1; fi
  fi
done
flock -u 9; say "GPU lock released"
for a in G C8a C8b L24 W D B R RL L24-EMA R-EMA; do [ -f $O/scores_gpu/$a/provenance.json ] || { FAILED=1; say "$a: missing"; }; done
[ $FAILED -eq 0 ] && { say "SCORE_DONE"; echo "SCORE_DONE gpu $(date -u +%FT%TZ)" > $O/SCORES_GPU_END; } || { say "SCORES FAIL"; echo "FAIL $(date -u +%FT%TZ)" > $O/SCORES_GPU_END; }
