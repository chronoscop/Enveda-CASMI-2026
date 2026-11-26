#!/usr/bin/env python
"""FINAL-PAIR step 2: per-molecule RR and top-1 keys of the candidate second finals on the stored external-set candidate dumps
(no new pipeline run): external set v2 (800 molecules) and R2 (CASMI 2022 exam, 392).

Dumps: final A (casmi-v3-s3t17c-nn, groups g0 H, g1 HC, g2 NM, g3 NC; 'final' = with G1, 'unshifted' = without); final B low branch
(casmi-v3-x17c, g0 H, g1 CC; every molecule of ext v2, the 347 s* < 0.8 molecules of R2); final B high branch (casmi-v3-v16sv).
Constructions as cv_build.py (z within the molecule of each group's seed mean; veto -1e6; gate s* >= 0.8 -> v16sv). Mixed constructions
(Mix_g, Five, A_cc) use the rows present in both the A and the B dump (official key per molecule); A and the B-only constructions use their
own dump's rows. G1 only in A (and in A_g's low branch); every other construction has none. *_ng: generated rows (source 2) removed.
Answer = the candidate whose official key equals the label's; RR@25. Ties: dump order (stable), checked against the dumps' 'rank'.
Writes runs/probes/final_pair/ext_rr.parquet, ext_build.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs" / "probes" / "final_pair"
SETS = {
    "ext": {"A": [ROOT / f"runs/z1_deploy_checks/r4/{s}" for s in ("e180", "otherlight", "othernp")],
            "Blow": [ROOT / f"runs/probes/src_shift_ext/runs/B_{s}/branch_low" for s in ("e180", "otherlight", "othernp")]
            + [ROOT / "runs/probes/src_shift_ext/f3/B/branch_low"],
            "Bhigh": [ROOT / "runs/probes/src_shift_ext/f3/B/branch_high"]},
    "r2": {"A": [ROOT / "runs/probes/casmi22_exam/runs/A"], "Blow": [ROOT / "runs/probes/casmi22_exam/runs/B/branch_low"],
           "Bhigh": [ROOT / "runs/probes/casmi22_exam/runs/B/branch_high"]},
}


def load(dirs):
    c = pd.concat([pd.read_parquet(d / "candidate_dump" / "candidates.parquet") for d in dirs], ignore_index=True)
    q = pd.concat([pd.read_parquet(d / "candidate_dump" / "queries.parquet") for d in dirs], ignore_index=True)
    if c.duplicated(["molecule_id", "official_key"]).any() or q.molecule_id.duplicated().any():
        raise SystemExit(f"duplicate rows in {dirs}")
    return c, q


def zq(mol, s):
    df = pd.DataFrame({"q": mol, "s": s})
    g = df.groupby("q", sort=False).s
    sd = g.transform("std").to_numpy()
    return np.where(sd > 0, (s - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1.0), 0.0)


def gz(c, g):
    return zq(c.molecule_id.to_numpy(), c[[f"raw_g{g}_s{s}" for s in range(3)]].mean(axis=1).to_numpy())


def rank_top(c, score, label, drop=None):
    """Per molecule: rank of the label's key (0 = absent), top-1 key."""
    d = pd.DataFrame({"m": c.molecule_id.to_numpy(), "k": c.official_key.to_numpy(), "s": score, "o": np.arange(len(c))})
    if drop is not None:
        d = d[~drop]
    d = d.sort_values(["m", "s", "o"], ascending=[True, False, True], kind="stable")
    d["pos"] = d.groupby("m", sort=False).cumcount() + 1
    top = d.groupby("m", sort=False).k.first()
    hit = d[d.k.to_numpy() == label.reindex(d.m).to_numpy()]
    rank = hit.groupby("m").pos.min()
    return rank, top


def rr(rank):
    r = rank.to_numpy(np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def build(name, cfg, labels):
    A, qa = load(cfg["A"])
    BL, qb = load(cfg["Blow"])
    BH, qh = load(cfg["Bhigh"])
    mols = qa.molecule_id.to_numpy()
    s_star = qa.set_index("molecule_id").s_star.reindex(mols).to_numpy()
    hi = pd.Series(s_star >= 0.8, index=mols)
    lab = labels.reindex(mols)
    if lab.isna().any():
        raise SystemExit(f"{name}: molecules without a label")
    chk = {"molecules": len(mols), "high": int(hi.sum()), "B_low_molecules": int(qb.molecule_id.nunique()), "B_high_molecules": int(len(qh))}
    # z scores
    zA = {g: gz(A, i) for i, g in enumerate(("H", "HC", "NM", "NC"))}
    zB = {"H": gz(BL, 0), "CC": gz(BL, 1)}
    vA, vB = A.veto.to_numpy(bool), BL.veto.to_numpy(bool)
    sA = 0.25 * (zA["H"] + zA["HC"] + zA["NM"] + zA["NC"])
    chk["A_fused_max_diff"] = float(np.abs(sA - A.fused.to_numpy()).max())
    sBl = 0.5 * zB["H"] + 0.5 * zB["CC"]
    chk["B_fused_max_diff"] = float(np.abs(sBl - BL.fused.to_numpy()).max())
    # joined rows for the mixed constructions
    J = A[["molecule_id", "official_key", "source", "veto"]].copy()
    for g, v in zA.items():
        J["z_" + g] = v
    jb = pd.DataFrame({"molecule_id": BL.molecule_id, "official_key": BL.official_key, "zB_H": zB["H"], "zB_CC": zB["CC"], "vetoB": vB})
    J = J.merge(jb, on=["molecule_id", "official_key"], how="inner")
    chk["joined_rows"], chk["A_rows"], chk["B_rows"] = len(J), len(A), len(BL)
    # mixed constructions need z within the joined list: re-standardise each group's raw seed means on the joined rows
    rawA = {g: A[[f"raw_g{i}_s{s}" for s in range(3)]].mean(axis=1).to_numpy() for i, g in enumerate(("H", "HC", "NM", "NC"))}
    rawB = BL[[f"raw_g1_s{s}" for s in range(3)]].mean(axis=1).to_numpy()
    JR = A[["molecule_id", "official_key"]].copy()
    for g, v in rawA.items():
        JR[g] = v
    JR = JR.merge(pd.DataFrame({"molecule_id": BL.molecule_id, "official_key": BL.official_key, "CC": rawB}), on=["molecule_id", "official_key"])
    jm = JR.molecule_id.to_numpy()
    zJ = {g: zq(jm, JR[g].to_numpy()) for g in ("H", "HC", "NM", "NC", "CC")}
    J = J.set_index(["molecule_id", "official_key"]).reindex(pd.MultiIndex.from_frame(JR[["molecule_id", "official_key"]])).reset_index()
    vJ = J.veto.to_numpy(bool)
    out = pd.DataFrame({"molecule_id": mols, "high": hi.to_numpy(), "s_star": s_star})
    tops = {}

    def put(cname, rank, top):
        out["rank_" + cname] = rank.reindex(mols).astype(float).to_numpy()
        tops[cname] = top.reindex(mols)

    def low_and_gate(cname, frame, score, veto, gated, gen_drop):
        for ng in (False, True):
            drop = (frame.source.to_numpy() == 2) if ng else None
            r, tp = rank_top(frame, np.where(veto, score - 1e6, score), lab, drop)
            r, tp = r.reindex(mols).fillna(0), tp.reindex(mols)
            if gated:
                hd = (BH.source.to_numpy() == 2) if ng else None
                rh, th = rank_top(BH, BH.final.to_numpy(), lab, hd)
                rh, th = rh.reindex(mols).fillna(0), th.reindex(mols)
                r = r.where(~hi, rh)
                tp = tp.where(~hi, th)
            else:   # ungated: molecules without rows in this dump (R2's high molecules in the B low dump) -> unknown
                r = r.where(pd.Series(mols, index=mols).isin(frame.molecule_id.unique()))
            put(cname + ("_ng" if ng else ""), r, tp)

    # A (v34): its own final (G1 in); A_noG1: unshifted
    for ng in (False, True):
        drop = (A.source.to_numpy() == 2) if ng else None
        r, tp = rank_top(A, A.final.to_numpy(), lab, drop)
        put("A" + ("_ng" if ng else ""), r.reindex(mols).fillna(0), tp)
    r, tp = rank_top(A, A.unshifted.to_numpy(), lab)
    put("A_noG1", r.reindex(mols).fillna(0), tp)
    # dump rank check for A
    arow = A[A.official_key.to_numpy() == lab.reindex(A.molecule_id).to_numpy()].set_index("molecule_id")["rank"]
    chk["A_rank_equal_dump"] = int((out.set_index("molecule_id").rank_A.reindex(arow.index) == arow).sum())
    chk["A_answer_rows"] = int(len(arow))
    # A_g: high -> v16sv, low -> A final
    low_and_gate("A_g", A, A.final.to_numpy(), np.zeros(len(A), bool), True, None)
    low_and_gate("B", BL, sBl, vB, True, None)
    low_and_gate("B_u", BL, sBl, vB, False, None)
    low_and_gate("CC_g", BL, zB["CC"], vB, True, None)
    low_and_gate("H", A, zA["H"], vA, False, None)
    mixA = 0.25 * (zJ["H"] + zJ["HC"] + zJ["NM"] + zJ["NC"])
    mixB = 0.5 * zJ["H"] + 0.5 * zJ["CC"]
    low_and_gate("Mix_g", JR.assign(source=J.source.to_numpy()), 0.5 * mixA + 0.5 * mixB, vJ, True, None)
    low_and_gate("Five", JR.assign(source=J.source.to_numpy()), 0.2 * (zJ["H"] + zJ["HC"] + zJ["NM"] + zJ["NC"] + zJ["CC"]), vJ, False, None)
    low_and_gate("A_cc", JR.assign(source=J.source.to_numpy()), 0.25 * (zJ["H"] + zJ["CC"] + zJ["NM"] + zJ["NC"]), vJ, False, None)
    low_and_gate("A_j", JR.assign(source=J.source.to_numpy()), mixA, vJ, False, None)   # A without G1 on the joined rows (join noise check)
    for k, v in tops.items():
        out["top_" + k] = v.to_numpy()
    for c in [c for c in out.columns if c.startswith("rank_")]:
        out["rr_" + c[5:]] = np.where(out[c].isna(), np.nan, rr(out[c].fillna(0)))
    return out, chk


def main():
    ext_lab = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id")
    r2 = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id")
    meta = {"ext": ext_lab, "r2": r2}
    frames, checks = [], {}
    for name, cfg in SETS.items():
        out, chk = build(name, cfg, meta[name].official_key)
        out.insert(0, "set", name)
        m = meta[name]
        if name == "ext":
            out["subset"] = np.where(m.e180.reindex(out.molecule_id).to_numpy(bool), "e180",
                                     np.where(m.np_like.reindex(out.molecule_id).to_numpy(bool), "np_like", "other"))
            stored = pd.read_parquet(ROOT / "runs/probes/openlib/p2/ext/rr.parquet").set_index("molecule_id")
            chk["A_equal_rr_A_a"] = int(np.isclose(out.rr_A.to_numpy(), stored.rr_A_a.reindex(out.molecule_id).to_numpy()).sum())
            chk["B_equal_rr_B_base"] = int(np.isclose(out.rr_B.to_numpy(), stored.rr_B_base.reindex(out.molecule_id).to_numpy()).sum())
            r4 = pd.read_parquet(ROOT / "runs/z1_deploy_checks/r4_rr.parquet").set_index("molecule_id")
            chk["A_equal_R4_rr_new"] = int(np.isclose(out.rr_A.to_numpy(), r4.rr_new.reindex(out.molecule_id).to_numpy()).sum())
            out["in_pool"] = m.in_pool.reindex(out.molecule_id).to_numpy(bool)
        else:
            out["subset"] = m.collection.reindex(out.molecule_id).to_numpy()
            chk["A_equal_stored"] = int(np.isclose(out.rr_A.to_numpy(), m.rr_A.reindex(out.molecule_id).to_numpy()).sum())
            chk["B_equal_stored"] = int(np.isclose(out.rr_B.to_numpy(), m.rr_B.reindex(out.molecule_id).to_numpy()).sum())
            out["in_pool"] = m.in_pool.reindex(out.molecule_id).to_numpy(bool)
        checks[name] = chk
        print(name, json.dumps(chk), flush=True)
        frames.append(out)
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "ext_rr.parquet", index=False)
    (OUT / "ext_build.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
