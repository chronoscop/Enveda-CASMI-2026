#!/usr/bin/env python
"""C_STRICT readouts (decisions runs/probes/c_strict/decisions_pre_results.md section 7): the two finals on the stored C_gen against
C_strict_batch and C_strict_time, paired on each mask's qualifying C_gen instances; component bootstrap (late_tail.Yardstick's draws,
2,000); raw / dm / dpm.

    python read.py [--names batch,time]      -> runs/probes/c_strict/read.json, read.md, rr.parquet
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
from late_tail import Yardstick  # noqa: E402

M1 = ROOT / "runs/m1_20261011T042236Z"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
STORED = {"A": ROOT / "runs/probes/nn_retest/blend/four/results.parquet", "B": ROOT / "runs/probes/c_cold_prod/blend/x17_C_g16/results.parquet"}
GEN3 = ROOT / "runs/gen_20261020T084817Z"
MASKS = ROOT / "runs/probes/c_strict/masks"
WORK = ROOT / "runs/probes/c_strict/work"
OUT = ROOT / "runs/probes/c_strict"
NP = ROOT / "artifacts/structure_prior/np_scores.parquet"
C_OFFSET = 20_000_000
W3 = ("raw", "dm", "dpm")


def rr(r):
    r = np.asarray(r)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def answer_parents(gen_run, base_q, keys):
    """n_parents of the answer key in a two-stage run's family.parquet (0 when the generator never made it)."""
    fam = pd.read_parquet(Path(gen_run) / "family.parquet")
    fam = fam[fam.qidx.isin(base_q)]
    s = pd.Series(fam.n_parents.to_numpy(), index=pd.MultiIndex.from_arrays([fam.qidx.to_numpy(), fam.official_key.to_numpy()]))
    s = s[~s.index.duplicated()]
    return s.reindex(pd.MultiIndex.from_arrays([base_q, keys])).fillna(0).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="batch,time")
    args = ap.parse_args()
    res = pd.read_parquet(HOT0 / "results.parquet")
    stick = Yardstick(res, M1, 2000)
    view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
    cgen = (view == "C_gen") & ~twin
    stored = {f: pd.read_parquet(p, columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(res.qidx).to_numpy() for f, p in STORED.items()}
    pos = pd.Series(np.arange(len(res)), index=res.qidx.to_numpy())
    npl = pd.read_parquet(NP).drop_duplicates("official_key").set_index("official_key").np_score
    dens = pd.read_parquet(M1 / "answer_density.parquet").set_index("qidx")
    gen3_q = pd.read_parquet(GEN3 / "queries.parquet", columns=["qidx", "answer_list_rank"]).set_index("qidx").answer_list_rank
    out, lines, rr_cols = {}, [], {"qidx": res.qidx.to_numpy(), "A_stored": rr(stored["A"]), "B_stored": rr(stored["B"])}
    lines += ["# C_STRICT 读数", "", "MRR@25；配对（同一批合格实例）；95% 组件自助区间（2,000 次）。κ = strict / 存储。", ""]
    all_cgen = {}
    for f in ("A", "B"):
        for w in W3:
            p, b = stick.mean(rr(stored[f]), "C_gen", w)
            all_cgen[f"{f} {w}"] = (float(p), *map(float, np.quantile(b, [0.025, 0.975])))
    out["all_C_gen_stored"] = all_cgen
    for name in args.names.split(","):
        w_dir = WORK / name
        qual = pd.read_parquet(MASKS / f"affected_{name}.parquet")
        flags = qual[["analog", "parent", "candidate", "extra"]].any(axis=1).to_numpy()
        inst = qual.qidx.to_numpy() + C_OFFSET
        at = pos.reindex(inst).to_numpy()
        keep = cgen[at]
        at, aff = at[keep], flags[keep]
        P = np.zeros(len(res), bool)
        P[at] = True
        stick.masks[f"P_{name}"] = P
        ranks = pd.read_parquet(w_dir / "ranks.parquet").set_index("qidx")
        aff_q = res.qidx.to_numpy()[at[aff]]
        missing = ~np.isin(aff_q, ranks.index)   # no candidate row at all after the masks (nothing listed): rank 0
        strict = {f: stored[f].copy() for f in ("A", "B")}
        strict["A"][at[aff]] = ranks.rank_A.reindex(aff_q).fillna(0).to_numpy(np.int64)
        strict["B"][at[aff]] = ranks.rank_B.reindex(aff_q).fillna(0).to_numpy(np.int64)
        rec = {"qualifying_C_gen": int(P.sum()), "affected": int(aff.sum()), "affected_without_rows": int(missing.sum()),
               "components": int(len(np.unique(stick.component[P]))),
               "per_fold": {int(k): int(v) for k, v in pd.Series(res.fold.to_numpy()[P]).value_counts().sort_index().items()}}
        lines += [f"## {name}", "", f"合格 C_gen 实例 {rec['qualifying_C_gen']:,}（组件 {rec['components']:,}），其中遮罩非空、重算的 {rec['affected']:,}；"
                  f"每折 {rec['per_fold']}。", "", "| 最终 | 加权 | 存储 C_gen | C_strict | 差（95% CI） | κ（95% CI） |", "|---|---|---:|---:|---|---|"]
        rec["mrr"] = {}
        for f in ("A", "B"):
            rr_cols[f"{f}_{name}"] = rr(strict[f])
            for wt in W3:
                (p0, b0), (p1, b1) = stick.mean(rr(stored[f]), f"P_{name}", wt), stick.mean(rr(strict[f]), f"P_{name}", wt)
                d = np.quantile(b1 - b0, [0.025, 0.975])
                k = np.quantile(b1 / np.maximum(b0, 1e-12), [0.025, 0.975])
                rec["mrr"][f"{f} {wt}"] = {"stored": float(p0), "strict": float(p1), "diff": float(p1 - p0), "diff_ci": list(map(float, d)),
                                           "kappa": float(p1 / max(p0, 1e-12)), "kappa_ci": list(map(float, k))}
                lines.append(f"| {f} | {wt} | {p0:.4f} | {p1:.4f} | {p1 - p0:+.4f}（{d[0]:+.4f}..{d[1]:+.4f}） | {p1 / max(p0, 1e-12):.3f}（{k[0]:.3f}–{k[1]:.3f}） |")
        # selection effect
        sel = {f"{f} {wt}": float(stick.mean(rr(stored[f]), f"P_{name}", wt)[0]) for f in ("A", "B") for wt in W3}
        rec["selection"] = {"qualifying_stored": sel, "all_C_gen_stored": {k: v[0] for k, v in all_cgen.items()}}
        lines += ["", "选择效应（存储 C_gen MRR）：合格人群 对 全体 C_gen：" + "；".join(
            f"{k} {sel[k]:.4f} 对 {all_cgen[k][0]:.4f}" for k in ("A raw", "A dm", "B raw", "B dm")), ""]
        # coverage, top 25, parents (low-branch generator lists)
        base_q = res.qidx_base.to_numpy()[at]
        keys = res.official_key.to_numpy(dtype=object)[at]
        gen_run = Path((w_dir / "gen_low.txt").read_text().strip())
        sq = pd.read_parquet(gen_run / "queries.parquet", columns=["qidx", "answer_list_rank"]).set_index("qidx").answer_list_rank
        listed0 = gen3_q.reindex(base_q).to_numpy() > 0
        listed1 = listed0.copy()
        listed1[aff] = sq.reindex(base_q[aff]).to_numpy() > 0
        par0 = answer_parents(GEN3, base_q, keys)
        par1 = par0.copy()
        par1[aff] = answer_parents(gen_run, base_q[aff], keys[aff])
        rec["s_star_high"] = {}
        s_new = pd.read_parquet(w_dir / "s_star.parquet").set_index("qidx")
        s0 = res.s_star.to_numpy()[at]
        s1 = s0.copy()
        s1[aff] = s_new.s_star_new.reindex(base_q[aff]).to_numpy()
        rec["s_star_high"] = {"before": int((s0 >= 0.8).sum()), "after": int((s1 >= 0.8).sum())}

        def share(x):
            v = np.zeros(len(res))
            v[at] = x.astype(np.float64)
            return {wt: float(stick.mean(v, f"P_{name}", wt)[0]) for wt in W3}
        bands = lambda p: np.where(p <= 0, "0", np.where(p == 1, "1", ">=2"))  # noqa: E731
        rec["generated"] = {"stored": share(listed0), "strict": share(listed1)}
        rec["top25"] = {f: {"stored": share((stored[f][at] > 0) & (stored[f][at] <= 25)), "strict": share((strict[f][at] > 0) & (strict[f][at] <= 25))}
                        for f in ("A", "B")}
        rec["parents"] = {}
        for lab in ("0", "1", ">=2"):
            m0, m1 = bands(par0) == lab, bands(par1) == lab
            rec["parents"][lab] = {"share_stored": share(m0), "share_strict": share(m1)}
            for f in ("A", "B"):
                for tag, m, rk in (("stored", m0, stored[f]), ("strict", m1, strict[f])):
                    rec["parents"][lab][f"mrr_{f}_{tag}"] = float(rr(rk[at][m]).mean()) if m.any() else None
                    rec["parents"][lab][f"n_{tag}"] = int(m.sum())
        lines += ["| 量（raw / dm） | 存储 | C_strict |", "|---|---:|---:|",
                  f"| 答案进生成列表 | {rec['generated']['stored']['raw']:.3f} / {rec['generated']['stored']['dm']:.3f} | "
                  f"{rec['generated']['strict']['raw']:.3f} / {rec['generated']['strict']['dm']:.3f} |"]
        for f in ("A", "B"):
            t = rec["top25"][f]
            lines.append(f"| {f} 答案进前 25 | {t['stored']['raw']:.3f} / {t['stored']['dm']:.3f} | {t['strict']['raw']:.3f} / {t['strict']['dm']:.3f} |")
        for lab in ("0", "1", ">=2"):
            pr = rec["parents"][lab]
            lines.append(f"| 母体 {lab} 个的份额 | {pr['share_stored']['raw']:.3f} / {pr['share_stored']['dm']:.3f} | "
                         f"{pr['share_strict']['raw']:.3f} / {pr['share_strict']['dm']:.3f} |")
        lines += ["", "| 母体个数 | n 存储 / strict | A MRR 存储 / strict | B MRR 存储 / strict |", "|---|---|---|---|"]
        for lab in ("0", "1", ">=2"):
            pr = rec["parents"][lab]
            fmt = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
            lines.append(f"| {lab} | {pr['n_stored']:,} / {pr['n_strict']:,} | {fmt(pr['mrr_A_stored'])} / {fmt(pr['mrr_A_strict'])} | "
                         f"{fmt(pr['mrr_B_stored'])} / {fmt(pr['mrr_B_strict'])} |")
        # bands: NP-likeness tertiles (of the qualifying answers) and density (maxT bin)
        npv = npl.reindex(keys).to_numpy(np.float64)
        cuts = np.nanquantile(npv, [1 / 3, 2 / 3])
        np_band = np.where(np.isnan(npv), "NA", np.where(npv <= cuts[0], "low", np.where(npv <= cuts[1], "mid", "high")))
        mbin = dens.bin.reindex(base_q).to_numpy()
        rec["bands"] = {"np_cuts": list(map(float, cuts))}
        lines += ["", f"分档（NP-likeness 三分位切点 {cuts[0]:.2f} / {cuts[1]:.2f}；密度 = answer_density 的 maxT bin），raw MRR：", "",
                  "| 档 | n | A 存储 → strict（κ） | B 存储 → strict（κ） |", "|---|---:|---|---|"]
        for label, band in [(f"NP {b}", np_band == b) for b in ("low", "mid", "high", "NA")] + [(f"maxT bin {int(b)}", mbin == b) for b in sorted(np.unique(mbin[~pd.isna(mbin)]))]:
            if not band.any():
                continue
            cells = []
            for f in ("A", "B"):
                a0, a1 = rr(stored[f][at][band]).mean(), rr(strict[f][at][band]).mean()
                cells.append(f"{a0:.3f} → {a1:.3f}（{a1 / max(a0, 1e-12):.2f}）")
                rec["bands"][f"{label} {f}"] = {"n": int(band.sum()), "stored": float(a0), "strict": float(a1)}
            lines.append(f"| {label} | {int(band.sum()):,} | {cells[0]} | {cells[1]} |")
        lines += ["", f"B 的门控：s* ≥ 0.8 的合格实例 遮前 {rec['s_star_high']['before']:,} → 遮后 {rec['s_star_high']['after']:,}。", ""]
        out[name] = rec
    pd.DataFrame(rr_cols).to_parquet(OUT / "rr.parquet", index=False)
    (OUT / "read.json").write_text(json.dumps(out, indent=1))
    (OUT / "read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
