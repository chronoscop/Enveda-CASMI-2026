#!/usr/bin/env python
"""Reviewer's independent recomputation of R23 (a)'s machinery (XENC P2', TUNE R23) on X-free configurations only - written without
read_s7 / read_x / p2n_read / p2n_stats: RR@25 from the rank tables, the s* >= .8 gate to A'_P (NMSTACK's archived rank_A_P), the
'B timsTOF NP' cell as view B & query_instrument timstof & is_np (results.parquet), the base-query cluster bootstrap (2,000 draws,
numpy default_rng(0).integers(0, G, (2000, G)), clusters in results order), SE_a = max(SD, (q97.5 - q2.5) / 3.92).
  sg dry   (X := S_g, X_P2 := W):   tables runs/probes/xenc/p2n/<dir>/read_x/dry/sg/ranks  vs  its read.json "p2n" (a) block
  KAT-XP2  (X' := W, X_P2 := P2's real X; P2's already-read cell): p2n/read_x/kat_xp2/candview  vs  kat_xp2.json's (a) block
-> runs/probes/xenc/p2n/review_rerun/review_r23a.json
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
N = ROOT / "runs/probes/xenc/p2n"
REV = N / "review_rerun"
NM = ROOT / "runs/probes/nmstack/read"
RES = ROOT / "runs/m3_20261025T063530Z/results.parquet"
K_A = "R23 (a): B timsTOF NP raw, X_P2' - X_P2 (five folds, n 249; base-query cluster bootstrap 2,000, seed 0)"


def rr25(r):
    r = np.asarray(r, np.float64)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def table(d, col):
    return pd.concat([pd.read_parquet(Path(d) / f"ranks_main_f{k}.parquet", columns=["qidx", col]) for k in range(5)]).set_index("qidx")[col]


def recompute(cand_dir, x_col, ref_col):
    res = pd.read_parquet(RES, columns=["qidx", "view", "query_instrument", "is_np", "s_star", "qidx_base"])
    m = ((res.view == "B") & (res.query_instrument == "timstof") & res.is_np.astype(bool)).to_numpy()
    q = res.qidx.to_numpy()
    hi = res.s_star.to_numpy(np.float64) >= 0.8
    ap = table(NM, "rank_A_P").reindex(q).to_numpy()
    rx = np.where(hi, rr25(ap), rr25(table(cand_dir, x_col).reindex(q).to_numpy()))
    rw = np.where(hi, rr25(ap), rr25(table(cand_dir, ref_col).reindex(q).to_numpy()))
    d = (rx - rw)[m]
    g = pd.factorize(res.qidx_base.to_numpy()[m])[0]
    G = int(g.max() + 1)
    S, C = np.bincount(g, weights=d, minlength=G), np.bincount(g, minlength=G).astype(np.float64)
    draws = np.random.default_rng(0).integers(0, G, (2000, G))
    boot = S[draws].sum(axis=1) / C[draws].sum(axis=1)
    sd = float(np.std(boot, ddof=1))
    lo, hi_ = np.quantile(boot, [0.025, 0.975])
    return {"n": int(m.sum()), "clusters": G, "gated (s* >= .8) in the cell": int((hi & m).sum()), "point": float(d.mean()), "SD": sd,
            "boot95": [float(lo), float(hi_)], "SE_a": max(sd, float((hi_ - lo) / 3.92)), "nonzero d": int((d != 0).sum())}


def compare(mine, a):
    theirs = {"n": a["n"], "clusters": a["bases (clusters)"], "point": a["point"], "SD": a["boot"]["SD (ddof 1)"], "boot95": a["boot"]["boot95"],
              "SE_a": a["SE_a = max(SD, (q97.5 - q2.5) / 3.92)"]}
    diffs = {"point": abs(mine["point"] - theirs["point"]), "SD": abs(mine["SD"] - theirs["SD"]), "SE_a": abs(mine["SE_a"] - theirs["SE_a"]),
             "boot95": max(abs(x - y) for x, y in zip(mine["boot95"], theirs["boot95"]))}
    return {"mine": mine, "theirs": theirs, "abs diff": diffs,
            "pass (n, clusters equal; numbers within 1e-12)": bool(mine["n"] == theirs["n"] and mine["clusters"] == theirs["clusters"]
                                                                  and max(diffs.values()) <= 1e-12)}


def main():
    out = {}
    for tag, base in (("implementer", N), ("reviewer re-run", REV)):
        rd = base / "read_x/dry/sg"
        if not (rd / "out/read.json").is_file():
            out[f"sg dry ({tag})"] = {"missing": str(rd)}
            continue
        r = json.loads((rd / "out/read.json").read_text())
        out[f"sg dry ({tag})"] = compare(recompute(rd / "ranks", "rank_A_S7", "rank_A_XP2"), r["p2n"]["blocks"][K_A])
    for tag, base in (("implementer", N), ("reviewer re-run", REV)):
        kd = base / "read_x/kat_xp2"
        if not (kd / "kat_xp2.json").is_file():
            out[f"KAT-XP2 ({tag})"] = {"missing": str(kd)}
            continue
        k = json.loads((kd / "kat_xp2.json").read_text())
        out[f"KAT-XP2 ({tag}): W - X_P2 (P2's already-read cell)"] = compare(recompute(kd / "candview", "rank_A_S7", "rank_A_XP2"),
                                                                             k["(a) block (P2's W - X_P2, for the record)"])
    ok = [v.get("pass (n, clusters equal; numbers within 1e-12)") for v in out.values() if "missing" not in v]
    out["pass"] = bool(ok and all(ok))
    (REV / "review_r23a.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
