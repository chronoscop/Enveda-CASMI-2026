#!/usr/bin/env python
"""TUNE-1206 wave 2, task step 1: the premises of registration appendix R recomputed independently (own code: pandas joins and
group-bys; neither read_ra.py nor gl5_common is used) from REGAUDIT's exam copy and its GPU score set.

NP population = exam instances with pop in {NPtims, NPother} whose list holds an answer row (expected n 9,040, 4,567 components).
A row's score = the arm's fwd_ll at the row's (qidx_base, source, id). RR per instance = 1 / (1 + decoys above + ties / 2), not
truncated; non-finite scores are set to (the list's lowest finite score - 1) (0 - 1 when the list has none), so non-finite rows tie.
Point estimates (instance means): L24 - (C8a + C8b) / 2, D - L24, W - L24 (and C8a - C8b, the noise line's input); each compared
with REGAUDIT's reading (runs/probes/regaudit/read.json full precision and read.log's printed 4 decimals): |difference| <= 1e-4.
Exit 0 when all agree, 2 otherwise. Writes the JSON record to --out.

    .venv/bin/python -I premise_w2.py --out runs/probes/tune1206/w2/premise.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "4"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("/root/Enveda-CASMI-2026")
RA = R / "runs" / "probes" / "regaudit"
EXAM = RA / "exam"
SG = RA / "scores_gpu"
# REGAUDIT's reading (read.log, 2026-12-07T04:40:53Z), as printed and as stored in read.json
PRINTED = {"L24-C8mean": 0.0113, "D-L24": -0.0177, "W-L24": -0.0039, "C8a-C8b": 0.0013}
TOL = 1e-4


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"])
    q = pd.read_parquet(EXAM / "queries.parquet", columns=["qidx", "pop", "component_id"])
    rows["is_answer"] = rows.is_answer.astype(bool)
    n_ans = rows.groupby("qidx").is_answer.sum()
    if (n_ans > 1).any():
        raise SystemExit("an instance with more than one answer row")
    has_answer = set(n_ans.index[n_ans == 1])
    np_mask = q["pop"].isin(["NPtims", "NPother"]) & q.qidx.isin(has_answer)
    np_q = q.loc[np_mask, "qidx"].to_numpy()
    rec = {"np_instances": int(len(np_q)), "np_components": int(q.loc[np_mask, "component_id"].nunique())}
    if (rec["np_instances"], rec["np_components"]) != (9040, 4567):
        raise SystemExit(f"NP population {rec}, expected (9040, 4567)")

    def scores(arm):
        p = SG / arm / "scores.parquet"
        s = pd.read_parquet(p, columns=["qidx", "source", "id", "fwd_ll"]).rename(columns={"qidx": "qidx_base"})
        if s.duplicated(["qidx_base", "source", "id"]).any():
            raise SystemExit(f"{arm}: duplicated keys")
        m = rows[["qidx_base", "source", "id"]].merge(s, on=["qidx_base", "source", "id"], how="left", validate="many_to_one")
        if len(m) != len(rows) or m.fwd_ll.isna().any():
            raise SystemExit(f"{arm}: exam rows without a score or NaN scores")
        return m.fwd_ll.to_numpy(np.float64), sha(p)

    def rr(x):
        d = pd.DataFrame({"q": rows.qidx.to_numpy(), "a": rows.is_answer.to_numpy(), "x": x})
        fin = np.isfinite(d.x.to_numpy())
        lo = d.x.where(fin).groupby(d.q).transform("min").fillna(0.0)
        d["x"] = np.where(fin, d.x.to_numpy(), lo.to_numpy() - 1.0)
        ax = d[d.a].set_index("q").x
        d["ax"] = d.q.map(ax)
        dec = ~d.a
        above = (dec & (d.x > d.ax)).groupby(d.q).sum()
        ties = (dec & (d.x == d.ax)).groupby(d.q).sum()
        out = 1.0 / (1.0 + above + 0.5 * ties)
        return out.reindex(np_q).to_numpy(np.float64)

    rrs, shas = {}, {}
    for arm in ("L24", "C8a", "C8b", "D", "W"):
        x, shas[arm] = scores(arm)
        rrs[arm] = rr(x)
        if not np.isfinite(rrs[arm]).all():
            raise SystemExit(f"{arm}: NP instance without an RR")
    npm = {a: float(v.mean()) for a, v in rrs.items()}
    mine = {"L24-C8mean": float(np.mean(rrs["L24"] - 0.5 * (rrs["C8a"] + rrs["C8b"]))),
            "D-L24": float(np.mean(rrs["D"] - rrs["L24"])), "W-L24": float(np.mean(rrs["W"] - rrs["L24"])),
            "C8a-C8b": float(np.mean(rrs["C8a"] - rrs["C8b"]))}
    ra = json.loads((RA / "read.json").read_text(encoding="utf-8"))
    att = ra["report_only"]["attribution"]
    stored = {"L24-C8mean": ra["F1"]["vs_control_mean"]["diff"][0], "D-L24": att["D-L24"]["NP"]["diff"][0],
              "W-L24": att["W-L24"]["NP"]["diff"][0], "C8a-C8b": att["C8a-C8b"]["NP"]["diff"][0]}
    cmp_ = {k: {"mine": mine[k], "read_json": stored[k], "read_log_printed": PRINTED[k], "abs_diff_json": abs(mine[k] - stored[k]),
                "abs_diff_printed": abs(mine[k] - PRINTED[k])} for k in mine}
    ok = all(c["abs_diff_json"] <= TOL and c["abs_diff_printed"] <= TOL for c in cmp_.values())
    # appendix R's mechanical conditions, recomputed from these numbers
    cond = {"noise_line_unchanged(|C8a-C8b|<=.004)": abs(mine["C8a-C8b"]) <= 0.004, "MC_ML48_open(L24-C8mean>=+.010)": mine["L24-C8mean"] >= 0.010,
            "MD0_open(D-L24<=-.005)": mine["D-L24"] <= -0.005, "GC5_open(W-L24>=+.005)": mine["W-L24"] >= 0.005,
            "GC6_open(D-L24>=+.005)": mine["D-L24"] >= 0.005}
    rec.update({"np_rr": npm, "differences": cmp_, "pass": ok, "conditions": cond, "scores_sha256": shas,
                "read_json_sha256": sha(RA / "read.json"), "exam_rows_sha256": sha(EXAM / "rows.parquet"),
                "exam_queries_sha256": sha(EXAM / "queries.parquet"), "script_sha256": sha(__file__),
                "seconds": round(time.time() - t0, 1), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for k, c in cmp_.items():
        print(f"{k}: mine {c['mine']:+.10f}; read.json {c['read_json']:+.10f} (|d| {c['abs_diff_json']:.2e}); read.log {c['read_log_printed']:+.4f} "
              f"(|d| {c['abs_diff_printed']:.2e})")
    print("NP RR:", {a: round(v, 6) for a, v in npm.items()}, "| conditions:", cond)
    print(f"PREMISE {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
