#!/usr/bin/env python
"""POPKEY step 1 reading (CPU): the alias-corrected popularity against the stored one, final A and final B, FINAL-REVIEW's yardstick.

Judged per runs/probes/popkey/decisions.md (sha256 in decisions.sha256; written before any difference was computed):
  C1 taut layer (C3YARD strata: official key not in the table, a stored form's standard key is), view B, raw: delta >= +.05, lower > 0
  C2 B and B_pc pooled (no twins), mean of the dm and dpm weightings: delta >= +.002
  C3 found layer, the same pooled view and weightings: delta >= -.002
  C4 A_np raw >= -.005 and A_x raw >= -.005
Reported: FINAL-REVIEW's cells (fr_common.cv_cells: registered and honest main cell, dm / dpm halves, single views; C_strict by
the kappa approximation, flagged), the honest main cell with the seed-noise interval (sigma .0011 sqrt(2/3)), C3YARD layers on B, B_pc,
C_gen, C_strict (raw / dm / dpm), per-seed deltas, B with V unchanged (B_lowonly). The old side is the stored construction when
build.py's E4 reproduces it on every instance, else the rebuilt old construction.

    python -I scripts/probes/popkey/read.py
Writes runs/probes/popkey/step1.json.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
sys.path.insert(0, str(ROOT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
from scenario_table import reciprocal  # noqa: E402

SIGMA = 0.0011 * math.sqrt(2 / 3)
LAYERS = ("found", "taut", "dark")


def tri(p, b):
    lo, hi = np.quantile(b, [0.025, 0.975])
    return [round(float(p), 4), round(float(lo), 4), round(float(hi), 4)]


def widen(cell, sigma):
    p, lo, hi = cell
    se = (hi - lo) / (2 * 1.96)
    half = 1.96 * math.sqrt(se ** 2 + sigma ** 2)
    return [round(p, 4), round(p - half, 4), round(p + half, 4)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default=str(C.OUT / "ranks.parquet"))
    ap.add_argument("--build", default=str(C.OUT / "build.json"))
    ap.add_argument("--out", default=str(C.OUT / "step1.json"))
    args = ap.parse_args()
    t0 = time.time()
    dec = (C.OUT / "decisions.md").read_bytes()
    sha = hashlib.sha256(dec).hexdigest()
    if sha not in (C.OUT / "decisions.sha256").read_text():
        raise SystemExit("decisions.md differs from its recorded sha256")
    rk = pd.read_parquet(args.ranks)
    build = json.loads(Path(args.build).read_text())
    data = F.Data(reps=2000, guards=True)
    if not np.array_equal(rk.qidx.to_numpy(), data.qidx):
        raise SystemExit("ranks rows differ from the CV rows")
    st = data.stick
    res = data.res
    layer = pd.read_parquet(ROOT / "runs/probes/c3yard/strata.parquet", columns=["qidx_base", "layer"]).drop_duplicates("qidx_base") \
        .set_index("qidx_base").layer.reindex(res.qidx_base).to_numpy(object)
    pooled = st.masks["B"] | st.masks["B_pc"]
    st.masks["B+B_pc"] = pooled
    for L in LAYERS:
        st.masks[f"B+B_pc {L}"] = pooled & (layer == L)
        for v in ("B", "B_pc", "C_gen", "C_strict"):
            st.masks[f"{v} {L}"] = st.masks[v] & (layer == L)
    out = {"decisions_sha256": sha, "build": build, "strict": "kappa approximation against the final's own stored construction (flagged)",
           "seen": "A_np^seen not re-scored (M-1 seen ruler); the guard reads the stored-row A_np", "finals": {}}
    for fin, ref in (("A", "A"), ("B", "B")):
        stored_ok = build[f"E4_{fin}_old_equals_stored"][0] == build[f"E4_{fin}_old_equals_stored"][1]
        data.add(f"{fin}_new", cv_rank=rk[f"rank_{fin}_new"].to_numpy(np.int64), ref=ref)
        base = ref
        if not stored_ok:
            data.add(f"{fin}_old", cv_rank=rk[f"rank_{fin}_old"].to_numpy(np.int64), ref=ref)
            base = f"{fin}_old"
        rec = {"base": base, "base_is_stored": stored_ok}
        x, b = data.rr[f"{fin}_new"], data.rr[base]
        sx, sb = data.strict[f"{fin}_new"], data.strict[base]

        def d(view, w, vx=x, vb=b):
            (px, bx), (pb, bb) = st.mean(vx, view, w), st.mean(vb, view, w)
            return px - pb, bx - bb

        def dm_dpm(view):
            (p1, b1), (p2, b2) = d(view, "dm"), d(view, "dpm")
            return tri((p1 + p2) / 2, (b1 + b2) / 2)
        crit = {}
        c1 = tri(*d("B taut", "raw"))
        crit["C1_taut_B_raw"] = {"cell": c1, "pass": bool(c1[0] >= 0.05 and c1[1] > 0)}
        c2 = dm_dpm("B+B_pc")
        crit["C2_B+B_pc_main"] = {"cell": c2, "pass": bool(c2[0] >= 0.002)}
        c3 = dm_dpm("B+B_pc found")
        crit["C3_found_main"] = {"cell": c3, "pass": bool(c3[0] >= -0.002)}
        anp, ax = tri(*d("A_np", "raw")), tri(*d("A_x", "raw"))
        crit["C4_A_np_raw"] = {"cell": anp, "pass": bool(anp[0] >= -0.005)}
        crit["C4_A_x_raw"] = {"cell": ax, "pass": bool(ax[0] >= -0.005)}
        crit["all_pass"] = all(v["pass"] for k, v in crit.items() if k.startswith("C"))
        rec["criteria"] = crit
        cells = F.cv_cells(data, f"{fin}_new", base)
        rec["cells"] = {k: [round(v, 4) for v in c] for k, c in cells.items()}
        rec["honest_main_seed"] = widen(cells["honest_main"], SIGMA)
        views = {}
        for v in (F.E180, "A_np", "A_x", "B", "B_pc", "E_pc", "C_gen", "E_gen", "C_strict"):
            vx, vb = (sx, sb) if v == "C_strict" else (x, b)
            views[v] = {"n": int(st.masks[v].sum()), "base_raw": round(float(st.mean(vb, v, "raw")[0]), 4)}
            for w in ("raw", "dm", "dpm"):
                if st.has_weight(v, w):
                    views[v][w] = tri(*d(v, w, vx, vb))
        rec["views"] = views
        lay = {}
        for v in ("B", "B_pc", "C_gen", "C_strict", "B+B_pc"):
            for L in LAYERS:
                view = f"{v} {L}"
                if not st.masks[view].any():
                    continue
                vx, vb = (sx, sb) if v == "C_strict" else (x, b)
                lay[view] = {"n": int(st.masks[view].sum()), "base_raw": round(float(st.mean(vb, view, "raw")[0]), 4)}
                for w in ("raw", "dm", "dpm"):
                    if st.has_weight(view, w):
                        lay[view][w] = tri(*d(view, w, vx, vb))
        rec["layers"] = lay
        seeds = {}
        for s in range(3):
            xs = reciprocal(rk[f"rank_{fin}_s{s}_new"].to_numpy())
            bs = reciprocal(rk[f"rank_{fin}_s{s}_old"].to_numpy())
            seeds[f"s{s}"] = {"taut_B_raw": tri(*d("B taut", "raw", xs, bs)),
                              "B+B_pc_main": tri(*[(u + w) / 2 for u, w in zip(d("B+B_pc", "dm", xs, bs), d("B+B_pc", "dpm", xs, bs))]),
                              "found_main": tri(*[(u + w) / 2 for u, w in zip(d("B+B_pc found", "dm", xs, bs), d("B+B_pc found", "dpm", xs, bs))]),
                              "A_np_raw": tri(*d("A_np", "raw", xs, bs)), "A_x_raw": tri(*d("A_x", "raw", xs, bs))}
        rec["per_seed"] = seeds
        if fin == "B":
            xl = reciprocal(rk["rank_Blowonly_new"].to_numpy())
            rec["B_lowonly"] = {"taut_B_raw": tri(*d("B taut", "raw", xl, b)),
                                "B+B_pc_main": tri(*[(u + w) / 2 for u, w in zip(d("B+B_pc", "dm", xl, b), d("B+B_pc", "dpm", xl, b))]),
                                "A_np_raw": tri(*d("A_np", "raw", xl, b)), "A_x_raw": tri(*d("A_x", "raw", xl, b))}
        g = F.guard_verdict(data, f"{fin}_new", base)
        rec["guards_fr"] = {k: (g[k] if k in ("ok", "against") else {kk: vv for kk, vv in g[k].items() if kk != "spec"} if isinstance(g[k], dict) else g[k])
                            for k in g if k != "spec"}
        out["finals"][fin] = rec
        print(f"== final {fin} (base {base}):", json.dumps(crit), flush=True)
        print("   honest main", rec["honest_main_seed"], "main", rec["cells"]["main"], flush=True)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
