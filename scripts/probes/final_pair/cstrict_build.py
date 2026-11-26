#!/usr/bin/env python
"""FINAL-PAIR step 3: class 3 on the honest ruler (C_strict, runs/probes/c_strict.md) for the candidate second finals.

The C_strict work dirs keep, per masked instance, every candidate row's fused A score (s_A = .25 z(H, HC, NM, NC)), fused B low score
(s_B_low = .5 z(H) + .5 z(CC)), the veto, and the high branch's v16sv score on the masked inputs (rows_hi) with the masked gate s*'.
Exact here: A, B, B_u, A_g, Mix_g (= .5 s_A + .5 s_B_low) and every *_ng (no generated candidate: class-3 answers are generated -> RR 0).
Not reconstructible from fused scores (no per-group rows were kept): Five, A_cc, CC_g, H and the stored constructions -> [approximation]
strict_X = strict_ref + kappa * (stored_X - stored_ref) per instance (ref = A for the ungated, B for the gated ones; kappa = the ref's
strict / stored ratio on the qualifying instances, raw), flagged 'approx' in the output.
Writes runs/probes/final_pair/cstrict_rr.parquet (per view instance; columns <construction>_<mask>; NaN outside the qualifying set).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "final_pair"))
from cv_build import Lists  # noqa: E402

OUT = ROOT / "runs" / "probes" / "final_pair"
WORK = ROOT / "runs/probes/c_strict/work"
MASKS = ROOT / "runs/probes/c_strict/masks"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
C_OFFSET = 20_000_000


def rr(r):
    r = np.asarray(r, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def main():
    res = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx", "view", "pc_only"])
    cv = pd.read_parquet(OUT / "cv_ranks.parquet")
    if not np.array_equal(cv.qidx.to_numpy(), res.qidx.to_numpy()):
        raise SystemExit("cv_ranks rows differ from the results rows")
    pos = pd.Series(np.arange(len(res)), index=res.qidx.to_numpy())
    cgen = (res.view.to_numpy() == "C_gen") & ~res.pc_only.to_numpy(bool)
    out = pd.DataFrame({"qidx": res.qidx.to_numpy()})
    checks = {}
    exact = ["A", "B", "B_u", "A_g", "Mix_g"]
    approx = {"Five": "A", "A_cc": "A", "H": "A", "CC_g": "B", "four_g17": "A_g", "two_g17": "A_g", "x17_base_g16": "B"}
    for name in ("batch", "time"):
        w = WORK / name
        qual = pd.read_parquet(MASKS / f"affected_{name}.parquet")
        flags = qual[["analog", "parent", "candidate", "extra"]].any(axis=1).to_numpy()
        at = pos.reindex(qual.qidx.to_numpy() + C_OFFSET).to_numpy()
        keep = cgen[at]
        at, aff = at[keep], flags[keep]
        ranks = pd.read_parquet(w / "ranks.parquet").sort_values("qidx").reset_index(drop=True)
        rows = pd.concat([pd.read_parquet(w / f"rows_f{k}.parquet") for k in range(5)], ignore_index=True)
        rows = rows.sort_values("qidx", kind="stable").reset_index(drop=True)
        inst = ranks.qidx.to_numpy()
        L = Lists(rows.qidx.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy(), rows.is_answer.to_numpy(bool), inst)
        veto = rows.veto.to_numpy(bool)
        gen = rows.source.to_numpy() == 2
        sA, sB = rows.s_A.to_numpy(), rows.s_B_low.to_numpy()
        low = {"A": sA, "Blow": sB, "Mix": 0.5 * sA + 0.5 * sB}
        lr = {}
        for k, s in low.items():
            sv = np.where(veto, s - 1e6, s)
            lr[k] = L.rank_top(sv)[0]
            lr[k + "_ng"] = L.rank_top(sv, drop=gen)[0]
        checks[f"{name}_A_equal"] = int((lr["A"] == ranks.rank_A.to_numpy()).sum())
        checks[f"{name}_Blow_equal"] = int((lr["Blow"] == ranks.rank_B_low.to_numpy()).sum())
        hi = ranks.s_star_new.to_numpy() >= 0.8
        h = pd.read_parquet(w / "rows_hi.parquet")
        h = h[h.qidx.isin(inst[hi])].sort_values("qidx", kind="stable").reset_index(drop=True)
        LH = Lists(h.qidx.to_numpy(), h.source.to_numpy(), h.id.to_numpy(), h.is_answer.to_numpy(bool), inst[hi]) if hi.any() else None
        hv = np.where(h.veto.to_numpy(bool), h.s_hi.to_numpy() - 1e6, h.s_hi.to_numpy())
        rh = np.zeros(len(inst), np.int64)
        rh_ng = np.zeros(len(inst), np.int64)
        rh[hi] = LH.rank_top(hv)[0]
        rh_ng[hi] = LH.rank_top(hv, drop=h.source.to_numpy() == 2)[0]
        checks[f"{name}_Bhigh_equal"] = int((rh[hi] == ranks.rank_B_high.to_numpy()[hi]).sum())
        checks[f"{name}_high"] = int(hi.sum())
        strict_ranks = {"A": lr["A"], "B": np.where(hi, rh, lr["Blow"]), "B_u": lr["Blow"], "A_g": np.where(hi, rh, lr["A"]),
                        "Mix_g": np.where(hi, rh, lr["Mix"]),
                        "A_ng": lr["A_ng"], "B_ng": np.where(hi, rh_ng, lr["Blow_ng"]), "B_u_ng": lr["Blow_ng"],
                        "A_g_ng": np.where(hi, rh_ng, lr["A_ng"]), "Mix_g_ng": np.where(hi, rh_ng, lr["Mix_ng"])}
        checks[f"{name}_B_equal"] = int((strict_ranks["B"] == ranks.rank_B.to_numpy()).sum())
        aff_q = res.qidx.to_numpy()[at[aff]]
        P = np.zeros(len(res), bool)
        P[at] = True
        for c in exact + [e + "_ng" for e in exact]:
            base = cv[f"rank_{c}"].to_numpy().copy()
            sr = pd.Series(strict_ranks[c], index=inst).reindex(aff_q).fillna(0).to_numpy(np.int64)
            base[at[aff]] = sr
            col = np.full(len(res), np.nan)
            col[P] = rr(base)[P]
            out[f"{c}_{name}"] = col
        for c, ref in approx.items():
            st_ref = rr(cv[f"rank_{ref}"].to_numpy())
            st_x = rr(cv[f"rank_{c}"].to_numpy())
            kappa = float(np.nanmean(out[f"{ref}_{name}"].to_numpy()[P]) / max(st_ref[P].mean(), 1e-12))
            col = np.full(len(res), np.nan)
            col[P] = out[f"{ref}_{name}"].to_numpy()[P] + kappa * (st_x[P] - st_ref[P])
            out[f"{c}_{name}"] = col
            checks[f"{name}_kappa_{ref}"] = kappa
        for c in list(approx) + ["H", "CC_g", "Five", "A_cc"]:
            if f"rank_{c}_ng" in cv.columns:
                col = np.full(len(res), np.nan)
                col[P] = 0.0   # no generated candidate: a C_gen answer is never listed
                out[f"{c}_ng_{name}"] = col
        checks[f"{name}_qualifying"] = int(P.sum())
        checks[f"{name}_affected"] = int(aff.sum())
        print(name, json.dumps({k: v for k, v in checks.items() if k.startswith(name)}), flush=True)
    out.to_parquet(OUT / "cstrict_rr.parquet", index=False)
    (OUT / "cstrict_build.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
