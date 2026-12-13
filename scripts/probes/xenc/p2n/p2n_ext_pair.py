#!/usr/bin/env python
"""XENC P2', the external pairing X_P2' - X_P2 (R22-g: the X_P2 side = P2's research-side external lists, the same evidence as X_P2''s
research re-ordering). Run UNCONDITIONALLY, once, after the arm-p2n and the arm-p2r formal external readings (review M1; R23 supplement
1 item 2): R20 supplement 14 makes X_P2 the qualified incumbent once submitted and not vetoed, so P2' takes the "P2 passes" branch and
needs (ii) against X_P2 (R22 supplement 1 item 4), whose external inputs only this pairing gives; the branch itself is decide_p2n.py's
(at the selection time).
Inputs: the two external readings' per-molecule tables written by P2's reader read_x_ext.py (through p2n_ext_read.py): arm p2n
runs/probes/xenc/p2n/ext_read/ext_rr_x[_myco].parquet (X = X_P2') and arm p2r runs/probes/xenc/p2n/ext_read_p2r/ext_rr_x[_myco].parquet
(X = X_P2, research side); every W-side column must be equal in both (the same G6 run, gate, labels, molecules). Per molecule
d = rr_X(p2n) - rr_X(p2r) (= [RR(X_P2') - RR(W)] - [RR(X_P2) - RR(W)]).
Statistics with read_x_ext's own functions (imported unchanged by p2n_ext_read.load_xe): groups = r12_check.groups on the 1,192
(arm_c / source_c), MycoMSBase separately, timsTOF = batch e180 rows (table order) + MycoMSBase rows (table order); summary =
read_x_ext.summary (ext_read_g6.boot: mean, 95 % interval, n, up / down; SE = sd (ddof 1) of 2,000 molecule-bootstrap means, rng seed 0).
Known answers before the marker (each reading's own numbers from its table: d = rr_X - rr_W, d_ext / se_ext / d_myco / se_myco = its
for_decide exactly, d_ext_tims within 1e-15).
(ii) against X_P2 (R22 supplement 1 item 4; the binding judgement is decide_p2n.py's, which recomputes this block and requires equality):
decide_p2n.ii_lines(the CV reading's p2n "R23 (b): CV inputs ..." block, this file's external summaries): (ii-1) T - 1.645 SE_T > 0 and
(ii-2) d_ext >= -SE_ext (decide_p2.combine), (ii-3) T_NP >= -SE_NP (decide_p2.ivw); sigma = R22-g's paired-seed sigma; NaN, missing,
SE <= 0 -> false (fail closed; a dry pairing's zeros fail).
R23 (b) (R22 supplement 1 item 6, report only): the empty set after R20 supplement 13 (P2 failed no statistic line of item 6 after its
external reading, only the point-estimate guards P2-5 / P2-7); the paired ">= 1 SE toward passing" statistics of every item-6 line are
still written (both sigma variants) for the record - they are not lines.
Once (refused unless registration.md carries appendix R23 and this file's, decide_p2n.py's, p2n_ext_read.py's and p2n_ext_lists.py's
sha256): O_EXCL marker runs/probes/xenc/p2n/ext_pair/read.started; --dry: the two readings' dry-w tables and p2n_read's s5 dry read.json
(X := W everywhere: every number exactly 0; (ii) fails closed on the zero SEs) -> runs/probes/xenc/p2n/ext_pair/dry.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ext_pair.py [--dry]
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p2n_ext_read as PER  # noqa: E402
import decide_p2n as DP  # noqa: E402   (P2's decide_p2.py loaded unchanged, sha256 checked; (ii)'s arithmetic)

ROOT = PER.ROOT
P2N = PER.P2N
OUT = P2N / "ext_pair"
K_B = "R23 (b): CV inputs of the statistic lines against X_P2"
K_LINES_B = ("R23 (b) paired >= 1 SE statistics (report only: R23 (b) is the empty set after R20 supplement 13; the binding lines "
             "against X_P2 are (ii), decided by decide_p2n.py)")
W_COLS = ["batch", "set", "subset", "high", "arm_c", "s_star_c", "instrument", "source_c", "rank_AC", "rank_SC", "rank_W_list", "rr_W", "d12",
          "ext_P0", "ext_W"]
TOL = 1e-15


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(d, myco=False):
    t = pd.read_parquet(d / ("ext_rr_x_myco.parquet" if myco else "ext_rr_x.parquet"))
    t["molecule_id"] = t.molecule_id.astype(str)
    return t.set_index("molecule_id")


def own_kat(XE, EX6, t, ty, fd):
    """One reading's own numbers from its tables = its for_decide (the procedure here is read_x_ext's)."""
    d, dy = t.rr_X.to_numpy(np.float64) - t.rr_W.to_numpy(np.float64), ty.rr_X.to_numpy(np.float64) - ty.rr_W.to_numpy(np.float64)
    s_all, s_my = XE.summary(EX6, d), XE.summary(EX6, dy)
    tims = np.concatenate([d[t.batch.to_numpy(object) == "e180"], dy])
    rec = {"d column = rr_X - rr_W": bool(np.array_equal(d, t.d.to_numpy(np.float64)) and np.array_equal(dy, ty.d.to_numpy(np.float64))),
           "d_ext": [s_all["mean"], fd["d_ext"]], "se_ext": [s_all["se_boot"], fd["se_ext"]], "d_myco": [s_my["mean"], fd["d_myco"]],
           "se_myco": [s_my["se_boot"], fd["se_myco"]], "d_ext_tims (mean; order-free)": [float(tims.mean()), fd["d_ext_tims"]]}
    pairs = [v for v in rec.values() if isinstance(v, list)]
    rec["pass"] = bool(rec["d column = rr_X - rr_W"] and len(pairs) == 5 and all(abs(a - b) <= TOL for a, b in pairs))
    st = XE.summary(EX6, tims)
    rec["report: se_ext_tims with e180 rows then MycoMSBase rows (equal iff that is read_x_ext's frame order)"] = [st["se_boot"], fd["se_ext_tims"]]
    return rec


def inv_var(a, sa, b, sb):
    w1, w2 = 1.0 / sa ** 2, 1.0 / sb ** 2
    return (a * w1 + b * w2) / (w1 + w2), (w1 + w2) ** -0.5


def line(stat, se, sign=+1.0):
    """toward passing by at least one SE: sign * stat >= se (se 0: stat toward passing >= 0, i.e. never by luck)."""
    return {"statistic": stat, "SE": se, "toward passing": "+" if sign > 0 else "-", "pass (>= 1 SE toward passing)": bool(sign * stat >= se)}


def run(dry):
    a_dir = P2N / "ext_read" / ("dry/w" if dry else "")
    b_dir = P2N / "ext_read_p2r" / ("dry/w" if dry else "")
    cv_p = P2N / ("read_x/dry/s5/out/read.json" if dry else "read/read.json")
    out = OUT / "dry" if dry else OUT
    need = [a_dir / "ext_read.json", b_dir / "ext_read.json", cv_p, a_dir / "ext_rr_x.parquet", b_dir / "ext_rr_x.parquet"]
    miss = [str(p) for p in need if not p.is_file()]
    if miss:
        raise SystemExit(f"inputs missing: {miss}")
    ja, jb, jc = (json.loads(p.read_text()) for p in need[:3])
    if not dry:
        if (OUT / "read.started").exists() or (OUT / "pair.json").exists():
            raise SystemExit("the pairing runs once; it has started already")
        text = (ROOT / "runs/probes/tune1206/registration.md").read_text(encoding="utf-8")
        miss = [n for n in ("p2n_ext_pair.py", "decide_p2n.py", "p2n_ext_read.py", "p2n_ext_lists.py") if sha256(HERE / n) not in text]
        if miss or "## 附录 R23" not in text:
            raise SystemExit(f"registration.md does not carry appendix R23 / the sha256 of {miss}: refused")
        bad = [n for n, j in (("p2n", ja), ("p2r", jb)) if j.get("mode") != "formal" or j.get("checks_pass") is not True]
        if bad or jc.get("dry") is not False or (jc.get("p2n") or {}).get("dry") is not False:
            raise SystemExit(f"not formal / passing readings: external {bad}, CV dry {jc.get('dry')}")
    else:
        if ja.get("mode") != "dry-w" or jb.get("mode") != "dry-w" or (jc.get("p2n") or {}).get("dry_kind") != "s5":
            raise SystemExit("dry: the inputs are not the two dry-w readings and p2n_read's s5 dry")
    XE = PER.load_xe()
    C = XE.Ctx()
    C.R12 = XE.load_module(XE.R12_PATH, XE.R12_SHA, "xext_r12_check")
    EX6 = C.R12.load_pinned("ext_read_g6.py")
    ta, tb, ya, yb = load_arm(a_dir), load_arm(b_dir), load_arm(a_dir, True), load_arm(b_dir, True)
    rec = {"inputs": {str(p): sha256(p) for p in need + [a_dir / "ext_rr_x_myco.parquet", b_dir / "ext_rr_x_myco.parquet"]}, "dry": dry,
           "script_sha256": sha256(__file__), "read_x_ext_sha256": sha256(PER.XE_PATH), "decide_p2n_sha256": sha256(HERE / "decide_p2n.py"),
           "decide_p2_sha256": sha256(DP.DECIDE_P2_PATH), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    same = {"molecules and order (1,192)": bool(ta.index.equals(tb.index) and len(ta) == 1192),
            "molecules and order (MycoMSBase 161)": bool(ya.index.equals(yb.index) and len(ya) == 161)}
    for c in W_COLS:
        if c in ta.columns:
            x, y = ta[c].to_numpy(), tb[c].to_numpy()
            same[f"main {c}"] = bool(np.array_equal(x, y) if x.dtype.kind not in "f" else np.array_equal(x, y, equal_nan=True))
        if c in ya.columns:
            x, y = ya[c].to_numpy(), yb[c].to_numpy()
            same[f"myco {c}"] = bool(np.array_equal(x, y) if x.dtype.kind not in "f" else np.array_equal(x, y, equal_nan=True))
    rec["W side equal in both readings"] = same
    rec["known answers (each reading's for_decide)"] = {"p2n": own_kat(XE, EX6, ta, ya, ja["for_decide"]), "p2r": own_kat(XE, EX6, tb, yb, jb["for_decide"])}
    ok = all(same.values()) and all(v["pass"] for v in rec["known answers (each reading's for_decide)"].values())
    if not ok:
        raise SystemExit(f"a check before the marker failed: {json.dumps(rec, default=str)[:3000]}")
    out.mkdir(parents=True, exist_ok=True)
    if not dry:
        fd_ = os.open(OUT / "read.started", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd_, f"{rec['started_utc']} pid {os.getpid()} p2n_ext_pair.py {rec['script_sha256']}\n".encode())
        os.close(fd_)
    d = ta.rr_X.to_numpy(np.float64) - tb.rr_X.to_numpy(np.float64)
    dy = ya.rr_X.to_numpy(np.float64) - yb.rr_X.to_numpy(np.float64)
    g_c = C.R12.groups(ta, "arm_c", "source_c", EX6.SOURCES, EX6.BATCHES)
    groups = {g: XE.summary(EX6, d[m]) for g, m in g_c.items() if m.any()}
    groups["MycoMSBase"] = XE.summary(EX6, dy)
    groups["timsTOF (e180 rows then MycoMSBase rows)"] = XE.summary(EX6, np.concatenate([d[ta.batch.to_numpy(object) == "e180"], dy]))
    groups["all without e180 (706, report)"] = XE.summary(EX6, d[ta.batch.to_numpy(object) != "e180"])
    ext = {"d_ext": groups["all"], "T_tims external": groups["timsTOF (e180 rows then MycoMSBase rows)"], "T_NP external (MycoMSBase)": groups["MycoMSBase"],
           "X4 e180": groups["batch e180"], "X4 NP-like": groups["NP-like"], "X6 MycoMSBase": groups["MycoMSBase"]}
    if (ext["d_ext"]["n"], ext["T_tims external"]["n"], ext["T_NP external (MycoMSBase)"]["n"], ext["X4 e180"]["n"], ext["X4 NP-like"]["n"]) != (1192, 647, 161, 486, 500):
        raise SystemExit("denominators")
    b = jc["p2n"]["blocks"][K_B]
    dc = b["combined estimator, CV part (d_cv vs X_P2)"]
    tt = b["T_tims, CV part (d_cv,tims vs X_P2)"]
    tn = b["T_NP, CV part (d_cv,tims,NP vs X_P2; R20 supplement 8 ruling 2)"]
    lines = {}
    for tag, key_cv, key_t, key_np in (("read_x sigma", "SE_cv (read_x sigma)", "SE (read_x sigma)", "SE (read_x sigma; decide_p2's T_NP rule)"),
                                       ("R22-g sigma", "SE_cv (R22-g sigma)", "SE (R22-g sigma)", "SE (R22-g sigma)")):
        T, se_T = inv_var(dc["d_cv"], dc[key_cv], ext["d_ext"]["mean"], ext["d_ext"]["se_boot"]) if ext["d_ext"]["se_boot"] > 0 and dc[key_cv] > 0 else (float("nan"), float("nan"))
        Tt, se_t = inv_var(tt["point"], tt[key_t], ext["T_tims external"]["mean"], ext["T_tims external"]["se_boot"]) if ext["T_tims external"]["se_boot"] > 0 and tt[key_t] > 0 else (float("nan"), float("nan"))
        Tn, se_n = inv_var(tn["point"], tn[key_np], ext["T_NP external (MycoMSBase)"]["mean"], ext["T_NP external (MycoMSBase)"]["se_boot"]) if ext["T_NP external (MycoMSBase)"]["se_boot"] > 0 and tn[key_np] > 0 else (float("nan"), float("nan"))
        lines[f"combined estimator T (CV SE with {tag})"] = line(T, se_T)
        lines[f"T_tims (CV SE with {tag})"] = line(Tt, se_t)
        lines[f"T_NP (CV SE with {tag})"] = line(Tn, se_n)
    lines["d_ext >= 0 (P2-2)"] = line(ext["d_ext"]["mean"], ext["d_ext"]["se_boot"])
    for k in ("X4 e180", "X4 NP-like", "X6 MycoMSBase"):
        lines[k] = line(ext[k]["mean"], ext[k]["se_boot"])
    pl = b.get("placebo, five folds (paired): HM[X'sh - X_P2sh](L2) = HM[X'sh - W] - HM[X_P2sh - W]") or {}
    lines["placebo HM[Xsh - W](L2) (CV only)"] = line(pl.get("point", float("nan")), pl.get("se_boot", float("nan")), sign=-1.0)
    ext_plain = json.loads(json.dumps(ext, default=float))      # plain floats, exactly what decide_p2n.py reads back from pair.json
    ii = DP.ii_lines(b, ext_plain)                 # R22 supplement 1 item 4 (the binding judgement: decide_p2n.py, which recomputes it)
    rec.update({"definition": "d = rr_X(X_P2') - rr_X(X_P2 research side) per molecule; summaries read_x_ext.summary (2,000 molecule bootstrap, "
                              "rng seed 0); inverse-variance combinations as R14 supplement 1",
                "external (X_P2' - X_P2)": ext, "groups (report)": groups, "CV inputs (p2n read.json, R23 (b))": {"d_cv": dc, "T_tims": tt, "T_NP": tn, "placebo": pl},
                DP.PAIR_II: ii, K_LINES_B: lines,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if dry:
        nz = [k for k, v in ext.items() if v["mean"] != 0 or v["se_boot"] != 0] + [k for k, v in lines.items() if v["statistic"] != 0 and not math.isnan(v["statistic"])]
        comb = ii.get("combined estimator (decide_p2.combine)") or {}
        ii_closed = bool(ii.get("pass") is False and "missing_input" not in ii and comb.get("input_problems")
                         and (ii.get("T_NP (decide_p2.ivw)") or {}).get("input_problems"))
        rec["dry_expectations"] = {"nonzero": nz, "(ii) fails closed on the dry zeros (SE_ext 0, MycoMSBase SE 0), every key found": ii_closed,
                                   "pass": bool(not nz and ii_closed)}
    (out / "pair.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    t_ii, t_np = ii.get("combined estimator (decide_p2.combine)") or {}, ii.get("T_NP (decide_p2.ivw)") or {}
    md = [f"# XENC P2′ 外部配对 X_P2′ − X_P2（p2n_ext_pair.py {rec['script_sha256'][:16]}…；decide_p2n.py {rec['decide_p2n_sha256'][:16]}…；"
          f"{'空跑' if dry else '正式'}）", "",
          "## (ii)（R22 补记 1 第 4 条；R20 补记 14 之后 P2′ 走「P2 过线」支；判定以 decide_p2n.py 为准，它重算本块并要求相等）", "",
          "| 条件 | 值 | 过 |", "|---|---|---|",
          f"| (ii-1) T − 1.645·SE_T > 0（σ = R22-g） | T {t_ii.get('T')!r}，SE_T {t_ii.get('SE_T')!r}，下界 {t_ii.get('lower')!r} | {ii.get('(ii-1) T - 1.645 SE_T > 0')} |",
          f"| (ii-2) d_ext ≥ −SE_ext | d_ext {ext_plain['d_ext']['mean']!r}，SE_ext {ext_plain['d_ext']['se_boot']!r} | {ii.get('(ii-2) d_ext >= -SE_ext')} |",
          f"| (ii-3) T_NP ≥ −SE_NP | T_NP {t_np.get('T_NP')!r}，SE_NP {t_np.get('SE_NP')!r} | {ii.get('(ii-3) T_NP >= -SE_NP')} |",
          f"| (ii) 合计（缺值 / 非有限 / SE ≤ 0 判不过） | 问题 {ii.get('input_problems')!r} {(t_ii.get('input_problems') or [])!r} | **{ii.get('pass')}** |", "",
          "## R23 (b) 的配对统计量（只报告：R20 补记 13 之后 (b) 是空集，不是线）", "",
          "| 统计量（对 X_P2 的配对差） | 统计量 | SE | 朝过线方向 ≥ 1 SE |", "|---|---:|---:|---|"]
    md += [f"| {k} | {v['statistic']:+.6f} | {v['SE']:.6f} | {v['pass (>= 1 SE toward passing)']} |" for k, v in lines.items()]
    (out / "pair.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"dry": dry, "(ii) pass": ii.get("pass"), **({"dry_pass": rec["dry_expectations"]["pass"]} if dry else {})}))
    return 0 if (not dry or rec["dry_expectations"]["pass"]) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    sys.exit(run(a.dry))


if __name__ == "__main__":
    main()
