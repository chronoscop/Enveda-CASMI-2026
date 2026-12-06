"""Exercise read_ffadd.py's formal-reading pieces (check_fold_runs, statistics, md_text) on fake fold products in a scratch root:
FF-L24 folds 1-4 := the production FF archive's rows (structural stand-ins; no FF-L24 score exists)."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "/root/wt-ffadd/scripts/probes/ffadd")
import numpy as np, pandas as pd, pyarrow.parquet as pq
import read_ffadd as R
C = R.C
root = Path(sys.argv[1]); shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
ref_cfg = json.loads((R.FFLEN_RUN / "config.json").read_text())
hist = json.loads((R.FFLEN_RUN / "history.json").read_text())
q = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
for k in R.FOLDS:
    rd = root / "runs" / f"ffwd_fake_f{k}"; rd.mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps({**ref_cfg, "fold": k, "git_dirty": True, "git_diff_sha256": "x"}))
    (rd / "history.json").write_text(json.dumps(hist))
    (rd / "best.pt").write_bytes(b"fake" + bytes([k]))
    (root / f"f{k}.rundir").write_text(str(rd) + "\n")
    d = root / "scores" / f"ffl24_f{k}"; d.mkdir(parents=True)
    t = pq.read_table(R.FF, filters=[("qidx", "in", q.qidx[q.fold.eq(k)].tolist())]).to_pandas().sort_values(["qidx", "source", "id"])
    t.to_parquet(d / "scores.parquet", index=False)
    sha, bsha = C.file_sha256(d / "scores.parquet"), C.file_sha256(rd / "best.pt")
    (d / "config.json").write_text(json.dumps({"fold": k, "sample_bases": 0, "n_rows": len(t), "script_sha256": R.SCORER_SHA, "support": "v1",
        "run": str(rd), "weights_sha256": bsha, "scores_sha256": sha, "epoch": 18, "nonfinite_ll": int((~np.isfinite(t.fwd_ll)).sum()), "minutes": 1.0}))
    (d / "check.json").write_text(json.dumps({"ffl24_scores_sha256": sha, "best_pt_sha256": bsha, "pass": True, "check_sha256": R.CHECK_SHA}))
out, paths = R.check_fold_runs(root)
print({k: (v["best_pt_epoch"], v["dev"]["best_epoch_dev_mrr"], v["config_diff_vs_fflen"], v["best_pt_epoch_is_dev_mrr_rule"]) for k, v in out.items()})
# negative: a recipe change must stop
bad = root / "runs" / "ffwd_fake_f2" / "config.json"; c = json.loads(bad.read_text()); c["lr"] = 0.002; bad.write_text(json.dumps(c))
try:
    R.check_fold_runs(root); print("NEGATIVE TEST FAILED: no stop")
except SystemExit as e:
    print("negative test stops:", e)
c["lr"] = ref_cfg["lr"]; bad.write_text(json.dumps(c))
ex = R.Exam(); rows = ex.rows; fold = rows.fold.to_numpy()
raw = {"fwd": R.lookup(rows, R.MLP), "ffwd": R.lookup(rows, R.FF), "l24": R.lookup(rows, R.L24), "l768": R.per_fold_lookup(rows, R.L768)}
ffl = np.zeros(len(rows)); ffl[fold == 0] = R.lookup(rows, R.FFL_F0, fold == 0)
m14 = fold != 0; ffl[m14] = R.per_fold_lookup(rows[m14], paths); raw["ffl"] = ffl
print("ffl equals FF prod on folds 1-4:", bool(np.array_equal(ffl[m14], raw["ffwd"][m14])))
rr = R.fuse_rr(ex, raw)
a, b = R.self_check_a(ex, rr), R.self_check_b(ex, rr)
print("self-checks", a["pass"], b["pass"])
st = R.statistics(ex, rr)
res = {"mode": "read", "utc": "TEST", "registration": {"file_sha256": "TEST"}, "reader_sha256": "TEST", **st, "fold_runs": out,
       "reader_self_checks": {"a": a, "b": b}, "text": R.stat_text(st)}
(root / "read_TEST.md").write_text(R.md_text(res))
print((root / "read_TEST.md").read_text()[:600])
