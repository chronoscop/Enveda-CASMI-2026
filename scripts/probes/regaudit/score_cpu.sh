#!/bin/bash
# REGAUDIT appendix E: fold-0 scoring of every arm on CPU with scripts/probes/regaudit/forward_cv_dev.py (= scripts/forward_cv.py, the
# production MLP CV scoring path, with only the device selectable; RA_DEVICE=cpu). The pinned fwd_score_fold.py featurizes graphs
# only and failed on the MLP gate arm G (ARMS_END = FAIL G scoring, 12-06 18:01 AZ; no score was read). Order: G, controls,
# candidates, EMA copies, P3, A1; at most 4 at once, each 12 threads, started only when cgroup total_rss < 85 GiB.
# Output per arm: runs/probes/regaudit/scores/<arm>/{scores.parquet, config.json (forward_cv's), provenance.json}; SCORES_END.
R=/root/Enveda-CASMI-2026; W=/root/wt-regaudit; PY=$R/.venv/bin/python; O=$R/runs/probes/regaudit; L=$O/logs/score_cpu.log
SC=$W/scripts/probes/regaudit/forward_cv_dev.py
cd $R || exit 1
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M') AZ] $*" >> $L; }
rss_gib() { awk '/^total_rss /{printf "%d", $2/1073741824}' /sys/fs/cgroup/memory/memory.stat; }
mkdir -p $O/fwdcv
say "score_cpu PID $$ start; scorer $(sha256sum $SC | cut -c1-16)"
score_arm() {   # $1 arm
  local a=$1 rd d log r
  rd=$(cat $O/runs/$a.rundir); d=$O/scores/$a; log=$O/logs/score_cpu_$a.log
  if [ -f $d/scores.parquet ] && [ -f $d/provenance.json ]; then say "$a: scored earlier"; return 0; fi
  env RA_DEVICE=cpu CASMI_RUNS_DIR=$O/fwdcv PYTHONPATH=$R/scripts:$R/src OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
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
           "scorer": sc, "scorer_sha256": sha(sc), "device": "cpu", "scores_sha256": sha(f"{d}/scores.parquet"),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{d}/provenance.json", "w"), indent=1)
PYEOF
  say "$a: scored ($(grep -E 'scores; non-finite' $log | tail -1 | cut -c1-80))"
}
FAILED=0
for a in G C8a C8b L24 W D B R RL L24-EMA R-EMA P3 A1; do
  n=0
  until [ $(jobs -rp | wc -l) -lt 4 ] && [ "$(rss_gib)" -lt 85 ]; do
    [ $((n % 10)) -eq 0 ] && say "$a: waiting (running $(jobs -rp | wc -l), total_rss $(rss_gib) GiB)"; n=$((n + 1)); sleep 30
  done
  say "$a: start"
  score_arm $a &
  sleep 20
done
wait
for a in G C8a C8b L24 W D B R RL L24-EMA R-EMA P3 A1; do [ -f $O/scores/$a/provenance.json ] || { FAILED=1; say "$a: missing"; }; done
[ $FAILED -eq 0 ] && { say "SCORE_DONE"; echo "SCORE_DONE cpu $(date -u +%FT%TZ)" > $O/SCORES_END; } || { say "SCORES FAIL"; echo "FAIL $(date -u +%FT%TZ)" > $O/SCORES_END; }
