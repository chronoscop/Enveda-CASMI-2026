#!/usr/bin/env python
"""C_STRICT: today's DOC-P arms (runs/probes/docp/cv: low branch, s' = s + lam * sd_q(s) * pop, pop = ln(1 + n_sid) + ln(1 + n_pmid),
generated candidates 0; lam .05 .1 .2 .3; final A: the prior on the rows of instances with s* < 0.8; final B: its low branch, high
instances keep the high branch) re-read with C_strict in place of C_gen. Report only (decisions section 7).

For each mask's qualifying C_gen instances: the arm's change on the stored C_gen (DOC-P's own per-instance RR, cv/rr_cv.parquet) and
on C_strict (affected instances: the masked rows' fused scores, rows_f<k>.parquet, with DOC-P's pop and rule; the others: DOC-P's RR,
their inputs being the stored ones); then DOC-P's NP23 composite (B, B_pc, C_gen at dm and dpm; S1 shares) with the C_strict change
in place of the C_gen one (B and B_pc from DOC-P's RR). Component bootstrap 2,000.

    python docp_read.py [--names batch,time]   -> runs/probes/c_strict/docp_read.{json,md}
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "docp"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "dreams_ft"))
sys.path.insert(0, str(ROOT / "scripts"))
from late_tail import Yardstick  # noqa: E402
from scenario_table import SHARES  # noqa: E402
import cv_read as D  # noqa: E402   (DOC-P's pop and helpers)

M1 = ROOT / "runs/m1_20261011T042236Z"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
RR_DOCP = ROOT / "runs/probes/docp/cv/rr_cv.parquet"
MASKS = ROOT / "runs/probes/c_strict/masks"
WORK = ROOT / "runs/probes/c_strict/work"
OUT = ROOT / "runs/probes/c_strict"
LAMS = (0.05, 0.1, 0.2, 0.3)
C_OFFSET = 20_000_000


def rr(r):
    r = np.asarray(r)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def ranks(frame, score):
    """Answer rank per instance (ties by source, id), 0 without an answer row; indexed by qidx."""
    q = frame.qidx.to_numpy(np.int64)
    inst, qpos = np.unique(q, return_inverse=True)
    ans = frame.is_answer.to_numpy(bool)
    arow = np.full(len(inst), -1, np.int64)
    arow[qpos[ans]] = np.flatnonzero(ans)
    ok = arow[qpos] >= 0
    row_a = np.where(ok, arow[qpos], 0)
    tie = (frame.source.to_numpy().astype(np.int64) << 40) | frame.id.to_numpy(np.int64)
    sa, ta = score[row_a], tie[row_a]
    before = ok & ((score > sa) | ((score == sa) & (tie < ta)))
    r = np.bincount(qpos, weights=before, minlength=len(inst)).astype(np.int64) + 1
    return pd.Series(np.where(arow >= 0, r, 0), index=inst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="batch,time")
    args = ap.parse_args()
    res = pd.read_parquet(HOT0 / "results.parquet")
    stick = Yardstick(res, M1, 2000)
    view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
    cgen = (view == "C_gen") & ~twin
    docp = pd.read_parquet(RR_DOCP).set_index("qidx").reindex(res.qidx)
    per = D.structure_pops()
    pos = pd.Series(np.arange(len(res)), index=res.qidx.to_numpy())
    f1, f2p, f2c, f3 = SHARES["S1"]
    s23 = f2p + f2c + f3
    out, lines = {}, ["# DOC-P 臂用 C_strict 重读（只报告）", "",
                      "Δ = 臂 − 现行（MRR@25），95% 组件自助区间。NP23' = DOC-P 的 NP23（B、B_pc、C_gen；dm 与 dpm）把 C_gen 一项换成 C_strict 的 Δ（合格实例）。", ""]
    for name in args.names.split(","):
        w = WORK / name
        qual = pd.read_parquet(MASKS / f"affected_{name}.parquet")
        flags = qual[["analog", "parent", "candidate", "extra"]].any(axis=1).to_numpy()
        at = pos.reindex(qual.qidx.to_numpy() + C_OFFSET).to_numpy()
        keep = cgen[at]
        at, aff = at[keep], flags[keep]
        P = np.zeros(len(res), bool)
        P[at] = True
        stick.masks[f"P_{name}"] = P
        aff_q = res.qidx.to_numpy()[at[aff]]
        s_new = pd.read_parquet(w / "s_star.parquet").set_index("qidx").s_star_new
        high = (s_new.reindex(aff_q - C_OFFSET).to_numpy() >= 0.8)
        strict_ranks = pd.read_parquet(w / "ranks.parquet").set_index("qidx")
        # per-arm strict ranks of the affected instances
        arm_rank = {(f, lam): {} for f in ("A", "B") for lam in (0.0,) + LAMS}
        hi_q = set(aff_q[high].tolist())
        for fpath in sorted(w.glob("rows_f*.parquet")):
            rows = pd.read_parquet(fpath)
            rows = rows[rows.qidx.isin(aff_q)].reset_index(drop=True)
            pop = D.row_values(rows.source.to_numpy(), rows.id.to_numpy(), per, "pop")
            low_row = ~rows.qidx.isin(hi_q).to_numpy()
            veto = rows.veto.to_numpy(bool)
            for f, col in (("A", "s_A"), ("B", "s_B_low")):
                s = rows[col].to_numpy(np.float64)
                sd = D.query_sd(rows.qidx.to_numpy(), s)
                for lam in (0.0,) + LAMS:
                    add = lam * sd * pop
                    if f == "A":
                        add = np.where(low_row, add, 0.0)
                    x = s + add
                    arm_rank[(f, lam)].update(ranks(rows, np.where(veto, x - 1e6, x)).to_dict())
        # checks: lam 0 reproduces the strict ranks (A all; B low-branch instances)
        chk = {}
        for f, col in (("A", "rank_A"), ("B", "rank_B_low")):
            r0 = pd.Series(arm_rank[(f, 0.0)], dtype=float).reindex(aff_q).fillna(0).to_numpy()
            chk[f] = int((r0 == strict_ranks[col].reindex(aff_q).fillna(0).to_numpy()).sum())
        if chk["A"] != len(aff_q) or chk["B"] != len(aff_q):
            raise SystemExit(f"{name}: lam 0 does not reproduce the strict ranks {chk} of {len(aff_q)}")
        rec = {"instances": int(P.sum()), "affected": int(aff.sum()), "lam0_check": chk, "arms": {}}
        lines += [f"## {name}（合格 C_gen {int(P.sum()):,}，重算 {int(aff.sum()):,}）", "",
                  "| 臂 | C_gen 全体 dm（DOC-P） | 合格人群 C_gen dm | C_strict dm | C_strict dpm | NP23' dm | NP23' dpm | NP23 dm（DOC-P 原值） |",
                  "|---|---|---|---|---|---|---|---|"]
        for f in ("A", "B"):
            base_doc = docp[f"{f}_cur"].to_numpy()
            cur_strict = base_doc.copy()
            r_aff = strict_ranks["rank_A" if f == "A" else "rank_B"].reindex(aff_q).fillna(0).to_numpy()
            cur_strict[at[aff]] = rr(r_aff)
            for lam in LAMS:
                arm_doc = docp[f"{f}_{lam}"].to_numpy()
                arm_strict = arm_doc.copy()
                ra = pd.Series(arm_rank[(f, lam)], dtype=float).reindex(aff_q).fillna(0).to_numpy()
                if f == "B":   # high-branch instances keep the (strict) high-branch rank
                    ra = np.where(high, strict_ranks.rank_B_high.reindex(aff_q).fillna(0).to_numpy(), ra)
                arm_strict[at[aff]] = rr(ra)
                d_doc, d_strict = arm_doc - base_doc, arm_strict - cur_strict
                cells, r = [], {}
                for label, d, v, wt in (("C_gen all dm", d_doc, "C_gen", "dm"), ("C_gen qual dm", d_doc, f"P_{name}", "dm"),
                                        ("C_strict dm", d_strict, f"P_{name}", "dm"), ("C_strict dpm", d_strict, f"P_{name}", "dpm")):
                    p, b = stick.mean(d, v, wt)
                    lo, hi = np.quantile(b, [0.025, 0.975])
                    r[label] = (float(p), float(lo), float(hi))
                    cells.append(f"{p:+.4f}（{lo:+.4f}..{hi:+.4f}）")
                for wt in ("dm", "dpm"):
                    pt, bt, pt0, bt0 = 0.0, 0.0, 0.0, 0.0
                    for c, v, dd in ((f2p, "B", d_doc), (f2c, "B_pc", d_doc), (f3, "C_gen", d_doc)):
                        p, b = stick.mean(dd, v, wt)
                        pt0, bt0 = pt0 + c / s23 * p, bt0 + c / s23 * b
                    for c, v, dd in ((f2p, "B", d_doc), (f2c, "B_pc", d_doc), (f3, f"P_{name}", d_strict)):
                        p, b = stick.mean(dd, v, wt)
                        pt, bt = pt + c / s23 * p, bt + c / s23 * b
                    lo, hi = np.quantile(bt, [0.025, 0.975])
                    lo0, hi0 = np.quantile(bt0, [0.025, 0.975])
                    r[f"NP23' {wt}"] = (float(pt), float(lo), float(hi))
                    r[f"NP23 {wt} (DOC-P)"] = (float(pt0), float(lo0), float(hi0))
                cells += [f"{r[k][0]:+.4f}（{r[k][1]:+.4f}..{r[k][2]:+.4f}）" for k in ("NP23' dm", "NP23' dpm", "NP23 dm (DOC-P)")]
                rec["arms"][f"{f} low pop {lam}"] = r
                lines.append(f"| {f} λ {lam} | " + " | ".join(cells) + " |")
        lines.append("")
        out[name] = rec
    (OUT / "docp_read.json").write_text(json.dumps(out, indent=1))
    (OUT / "docp_read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
