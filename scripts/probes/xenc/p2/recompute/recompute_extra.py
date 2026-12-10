#!/usr/bin/env python
"""XENC P2 recomputation - extra checks (report): (1) the rank tables read by recompute_cv.py are the files the CV reading's views were
made from (read_x/views.json "sources" sha256); (2) per molecule, the external recomputation (ext_molecules.parquet) against the
reading's own per-molecule tables ext_rr_x*.parquet (d, RR, ranks, d12, external world columns); (3) the failing guard cell
"B timsTOF NP raw" (249 instances): composition and the answer-rank-1 shares of W (the registration's supplement 13/14 rationale
quotes .951 for W's first-place share). Writes runs/probes/xenc/p2/recompute/extra.json."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p2/recompute"
DIRS = {"W": ROOT / "runs/probes/sg6/s2/build", "cand": ROOT / "runs/probes/xenc/p2/build", "P0": ROOT / "runs/probes/ffadd/s2/build"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = {}
    v = json.loads((ROOT / "runs/probes/xenc/p2/read_x/views.json").read_text())
    bad = [k for k, h in v["sources"].items() if sha256(DIRS[k.split("/")[0]] / k.split("/")[1]) != h]
    out["rank tables = the CV reading's view sources (sha256)"] = {"files": len(v["sources"]), "differing": bad, "pass": not bad}
    m = pd.read_parquet(OUT / "ext_molecules.parquet")
    per = {}
    for f, name in (("ext_rr_x.parquet", "1,192"), ("ext_rr_x_myco.parquet", "MycoMSBase 161")):
        t = pd.read_parquet(ROOT / "runs/probes/xenc/p2/ext_read" / f).set_index("molecule_id")
        t.index = t.index.astype(str)
        mm = m.reindex(t.index)
        rec = {"molecules": int(len(t)), "missing in the recomputation": int(mm.batch.isna().sum())}
        for mine, theirs in (("d", "d"), ("rr_X", "rr_X"), ("rr_W", "rr_W"), ("rank_X", "rank_X_list"), ("rank_W", "rank_W_list"),
                             ("rank_A6", "rank_AC"), ("d12", "d12"), ("ext_P0", "ext_P0"), ("ext_W", "ext_W"), ("ext_X", "ext_X")):
            if theirs in t.columns:
                x, y = mm[mine].to_numpy(np.float64), t[theirs].to_numpy(np.float64)
                rec[f"{mine} (molecules differing)"] = int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        rec["pass"] = bool(rec["missing in the recomputation"] == 0 and all(v_ == 0 for k, v_ in rec.items() if k.endswith("differing)")))
        per[name] = rec
    out["per molecule vs the reading's ext_rr_x*.parquet"] = per
    res = pd.read_parquet(ROOT / "runs/m3_20261025T063530Z/results.parquet",
                          columns=["qidx", "view", "pc_only", "is_np", "query_instrument", "query_lib", "s_star", "fold"])
    z = np.load(OUT / "cv_columns.npz")
    if not np.array_equal(z["qidx"], res.qidx.to_numpy()):
        raise SystemExit("rows differ")
    cell = ((res.view == "B") & ~res.pc_only & res.is_np & (res.query_instrument == "timstof")).to_numpy()
    hi = (res.s_star >= 0.8).to_numpy()
    lib = res.query_lib.to_numpy(object)
    W, X = z["RR_W"], z["RR_X"]
    an = {}
    for name, mm in (("all (249)", cell), ("gate-out (s* < .8)", cell & ~hi), ("gate-in (A'_P list for both)", cell & hi),
                     ("folds 1-4", cell & (res.fold.to_numpy() != 0))):
        d = (X - W)[mm]
        an[name] = {"n": int(mm.sum()), "query libraries": {str(k): int(c) for k, c in zip(*np.unique(lib[mm], return_counts=True))},
                    "W answer at rank 1": int((W[mm] == 1).sum()), "W rank-1 share": float((W[mm] == 1).mean()),
                    "X rank-1 share": float((X[mm] == 1).mean()), "mean RR W": float(W[mm].mean()), "mean RR X": float(X[mm].mean()),
                    "sum d": float(d.sum()), "mean d": float(d.mean()), "up": int((d > 0).sum()), "down": int((d < 0).sum()),
                    "moved d values": sorted(float(x) for x in d[d != 0])}
    out["B timsTOF NP raw: anatomy (report)"] = an
    out["script_sha256"] = sha256(__file__)
    (OUT / "extra.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v_ if k != "B timsTOF NP raw: anatomy (report)" else {n: {kk: vv for kk, vv in a.items() if kk != "moved d values"}
                                                                                for n, a in v_.items()}) for k, v_ in out.items()}, indent=1))


if __name__ == "__main__":
    main()
