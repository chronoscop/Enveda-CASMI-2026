"""FFADD appendix A: the full-precision fold-0 references of read_ffadd.py (EXPLORE_REF). Line-by-line copy of runs/probes/ffadd/explore/ffadd_f0.py (sha c3795987...) that keeps the full-precision paired() results."""
import sys, json
sys.path.insert(0, "/root/wt-gnn768add/scripts/probes/gnn768add")
import numpy as np
import read_add as R
C = R.C
ex = R.Exam()
rows = ex.rows
m0 = rows.fold.to_numpy() == 0
def col(path):
    x = np.zeros(len(rows))
    x[m0] = R.lookup(rows, path, m0)
    return x
raw = {"fwd": col(R.MLP), "ffwd": col(R.FF), "l24": col(R.L24_FOLD[0]), "l768": col(R.L768_F0),
       "ffl": col(C.ROOT / "runs/probes/train_audit2/fragforward/scores/l24_best/scores.parquet")}
L = ex.L
x = {k: C.finite(L, v) for k, v in raw.items()}
z = {k: R.zscore(L, v) for k, v in x.items()}
f3 = z["fwd"] + z["l24"] + z["ffwd"]
rr = {"fuse3": L.rr(f3), "fuse4L": L.rr(f3 + z["l768"]), "fuse4F": L.rr(f3 + z["ffl"]), "fuse5": L.rr(f3 + z["l768"] + z["ffl"]),
      "fuse3rF": L.rr(z["fwd"] + z["l24"] + z["ffl"]), "ffprod": L.rr(x["ffwd"]), "ffl": L.rr(x["ffl"])}
out = {}
for name, pop in (("NP fold 0", None), ("NPtims fold 0", "NPtims")):
    s = ex.sel([0], pop)
    out[name] = {}
    for a, b in (("fuse3", "fuse4L"), ("fuse3", "fuse4F"), ("fuse4L", "fuse5"), ("fuse3", "fuse3rF"), ("ffprod", "ffl")):
        p = R.paired(ex.comp[s], rr[a][s], rr[b][s])
        out[name][f"{b} - {a}"] = p
        print(f"{name}: {b} - {a}: {p['rr_a'][0]:.4f} -> {p['rr_b'][0]:.4f}  diff {p['diff'][0]:+.4f} ({p['diff'][1]:+.4f}..{p['diff'][2]:+.4f})")
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
