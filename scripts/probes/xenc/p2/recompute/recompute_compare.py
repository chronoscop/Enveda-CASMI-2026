#!/usr/bin/env python
"""XENC P2 - compare the independent recomputation (cv.json, ext.json, world.json) with the two readings and the decision record, and
compute the combined estimators T, T_tims, T_NP from the recomputed inputs (R14 supplement 1, R20 supplements 7-8, R22 supplement 1
item 8: inverse-variance weights, SE_T = (1/SE_1^2 + 1/SE_2^2)^(-1/2); SE_cv = sqrt(se_boot^2 + sigma^2)).
Tolerances: deterministic quantities (points, counts, world-model numbers: fixed seeds) |diff| <= 1e-9; bootstrap SE / quantiles on the
same draws (same component draws default_rng(0); same molecule order and default_rng(0)): bit-identical (diff exactly 0).
Writes runs/probes/xenc/p2/recompute/compare.json and table.md (the rows for recompute.md).
"""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p2/recompute"
READ = ROOT / "runs/probes/xenc/p2/read/read.json"
EXT = ROOT / "runs/probes/xenc/p2/ext_read/ext_read.json"
DEC = ROOT / "runs/probes/xenc/p2/ext_read/decide/decide_p2_2026-12-10T041357Z.json"
WANT = {READ: "2278ece5cd6651dbca6ac23bba65e785412092af604363efb97b81b1a947ef34",
        EXT: "d526c83e6d0dfd624e80598a2fc0c8a66a058f7b08c3a8e57d47598db6838a50",
        DEC: "0cc9b971c4430079f185f3ee6658d48d5058909a4781c22574971847cb4f473e"}
TOL = 1e-9
Z = 1.645


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ivw(d1, s1, d2, s2):
    w1, w2 = 1.0 / s1 ** 2, 1.0 / s2 ** 2
    T = (w1 * d1 + w2 * d2) / (w1 + w2)
    se = (w1 + w2) ** -0.5
    return {"T": T, "SE_T": se, "lower": T - Z * se, "w_cv": w1 / (w1 + w2), "w_ext": w2 / (w1 + w2)}


ROWS = []


def add(section, name, theirs, mine, kind, main=False):
    """kind: det (|diff| <= 1e-9), boot (bit-identical), count (exact)."""
    if isinstance(theirs, (list, tuple)):
        for i, (a, b) in enumerate(zip(theirs, mine)):
            add(section, f"{name}[{i}]", a, b, kind, main)
        if len(theirs) != len(mine):
            ROWS.append({"section": section, "name": name + " (length)", "theirs": len(theirs), "mine": len(mine), "diff": None,
                         "kind": "count", "ok": False, "main": main})
        return
    a, b = float(theirs), float(mine)
    diff = b - a
    ok = (diff == 0.0) if kind in ("boot", "count") else (abs(diff) <= TOL)
    ROWS.append({"section": section, "name": name, "theirs": a, "mine": b, "diff": diff, "kind": kind, "ok": bool(ok), "main": main})


def main():
    shas = {str(p): {"sha256": sha256(p), "expected": w, "equal": sha256(p) == w} for p, w in WANT.items()}
    r = json.loads(READ.read_text())["read_x"]["blocks"]
    e = json.loads(EXT.read_text())
    dec = json.loads(DEC.read_text())["lines"]
    cv = json.loads((OUT / "cv.json").read_text())
    ex = json.loads((OUT / "ext.json").read_text())
    wd = json.loads((OUT / "world.json").read_text())

    # ---------------------------------------------------------------- CV
    S = "CV"
    a, b = r["d_cv = HM[X - W](L1, folds 1-4)"], cv["d_cv (L1)"]
    add(S, "d_cv = HM[X - W](L1) point", a["point"], b["point"], "det", True)
    add(S, "d_cv se_boot", a["se_boot"], b["se_boot"], "boot", True)
    add(S, "d_cv boot95", a["boot95"], b["boot95"], "boot")
    add(S, "d_cv per matcher seed (X_s - W)", a["per_matcher_seed (X_s - W)"], b["per_matcher_seed (X_s - W)"], "det")
    add(S, "d_cv sigma", a["sigma"], b["sigma"], "det", True)
    add(S, "d_cv SE_cv = sqrt(se_boot^2 + sigma^2)", a["SE"], b["SE"], "boot", True)
    add(S, "d_cv halves (dm, cold)", a["halves_dm_cold"], b["halves_dm_cold"], "det", True)
    add(S, "d_cv per fold 0..4", [r["d_cv per fold (report)"][str(f)] for f in range(5)], [cv["per fold"][str(f)] for f in range(5)], "det", True)
    a, b = r["HM[X - W](L2) (report)"], cv["L2"]
    add(S, "HM[X - W](L2) point", a["point"], b["point"], "det", True)
    add(S, "L2 se_boot", a["se_boot"], b["se_boot"], "boot")
    add(S, "L2 boot95", a["boot95"], b["boot95"], "boot")
    add(S, "L2 halves", a["halves_dm_cold"], b["halves_dm_cold"], "det")
    add(S, "L2 per matcher seed", a["per_matcher_seed (X_s - W)"], b["per_matcher_seed (X_s - W)"], "det")
    add(S, "L2 SE", a["SE"], b["SE"], "boot")
    add(S, "leave one of folds 1-4 out", [r["d_cv leave one of folds 1-4 out (report)"][str(f)] for f in (1, 2, 3, 4)],
        [cv["lofo"][str(f)] for f in (1, 2, 3, 4)], "det")
    g, h = r["M4 guards against W (five-fold points)"], cv["M4 vs W"]
    for k in g:
        add(S, f"M4 vs W: {k} point", g[k]["P"][0], h[k]["P"][0], "det", True)
        add(S, f"M4 vs W: {k} 95% (bootstrap quantiles)", g[k]["P"][1:], h[k]["P"][1:], "boot")
        if k != "TNP":
            add(S, f"M4 vs W: {k} n", g[k]["n"], h[k]["n"], "count", k == "B timsTOF NP raw")
        add(S, f"M4 vs W: {k} pass (line {h[k]['line']})", float(g[k]["pass"]), float(h[k]["pass"]), "count")
    add(S, "M4 vs W: TNP se_boot", g["TNP"]["se_boot"], h["TNP"]["se_boot"], "boot")
    for c in g["TNP"]["cells"]:
        add(S, f"M4 vs W: TNP cell {c} (point, 95%)", g["TNP"]["cells"][c]["d"], h["TNP"]["cells"][c]["d"], "det")
        add(S, f"M4 vs W: TNP cell {c} n", g["TNP"]["cells"][c]["n"], h["TNP"]["cells"][c]["n"], "count")
    a, b = r["d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"], cv["d_cv,tims"]
    add(S, "d_cv,tims point", a["point"], b["point"], "det", True)
    add(S, "d_cv,tims se_boot", a["se_boot"], b["se_boot"], "boot", True)
    add(S, "d_cv,tims SE", a["SE"], b["SE"], "boot", True)
    add(S, "d_cv,tims boot95", a["boot95"], b["boot95"], "boot")
    add(S, "d_cv,tims halves", a["halves_dm_cold"], b["halves_dm_cold"], "det")
    add(S, "d_cv,tims instances (L1, timsTOF)", a["instances (L1, timsTOF)"], b["instances (L1, timsTOF)"], "count", True)
    for v in ("A enveda-180", "B", "B_pc", "C_strict"):
        mv = "A_e180" if v == "A enveda-180" else v
        add(S, f"d_cv,tims composition {v}", a["composition (X-free)"][v]["n"], b["composition"][mv], "count")
    add(S, "d_cv,tims five folds (report)", a["five folds (report)"], b["five folds (report)"], "det")
    add(S, "d_cv,tims fold 0 (report)", a["fold 0 (report)"], b["fold 0 (report)"], "det")
    a, b = r["d_cv,tims,NP: is_np instances only (report only)"], cv["d_cv,tims,NP"]
    add(S, "d_cv,tims,NP point", a["point"], b["point"], "det", True)
    add(S, "d_cv,tims,NP se_boot", a["se_boot"], b["se_boot"], "boot", True)
    add(S, "d_cv,tims,NP boot95", a["boot95"], b["boot95"], "boot")
    add(S, "d_cv,tims,NP halves", a["halves_dm_cold"], b["halves_dm_cold"], "det")
    for v in ("A enveda-180", "B", "B_pc", "C_strict"):
        mv = "A_e180" if v == "A enveda-180" else v
        add(S, f"d_cv,tims,NP composition {v}", a["composition (X-free)"][v]["n"], b["composition"][mv], "count")
    a, b = r["HM[Xsh - W](L2) (placebo)"], cv["placebo HM[Xsh - W](L2)"]
    add(S, "placebo HM[Xsh - W](L2) point", a["point"], b["point"], "det", True)
    add(S, "placebo se_boot", a["se_boot"], b["se_boot"], "boot")
    add(S, "placebo boot95", a["boot95"], b["boot95"], "boot")
    add(S, "placebo halves", a["halves_dm_cold"], b["halves_dm_cold"], "det")
    a, b = r["L4: W - P0 (A_np^seen seen rows; A_x raw)"], cv["L4 W - P0"]
    add(S, "L4 W - P0 A_np^seen (point, 95%)", a["A_np^seen"], b["A_np^seen"], "det")
    add(S, "L4 W - P0 A_x (point, 95%)", a["A_x"], b["A_x"], "det")
    rs = json.loads(READ.read_text())
    gsg = rs["guards (line 5, M4, S_g7 - S_g)"]["B timsTOF NP raw"]["P"]
    add(S, "section 3 line 5 cell: B timsTOF NP raw, X - S_g (point, 95%)", gsg, cv["report: B timsTOF NP raw, X - S_g"], "det", True)

    # ---------------------------------------------------------------- world (cv)
    S = "world"
    wr = r["world (cv)"]
    keys = ("d", "d_mc95", "mean_term", "mean_term_mc95", "rest", "d_q05", "d_q95")
    for cold in ("cold", "dpm"):
        for k in keys:
            add(S, f"cv (X, P0) vs (W, P0) [{cold}] {k} (CV reading)", wr[cold]["(X, P0) vs (W, P0)"][k], wd[f"cv only ({cold})"][k], "det",
                cold == "cold" and k == "d")
            add(S, f"cv partner switch [{cold}] {k} (CV reading)", wr[cold]["partner switch E[max(D_X, D_W)] - E[max(D_X, D_P0)]"][k],
                wd[f"partner switch ({cold})"]["cv"][k], "det")
    ew = e["x"]["world"]
    for cold in ("cold", "dpm"):
        for model in ("cv", "ext", "ext2", "ext_ma", "ext2_ma"):
            for k in keys + ("E_new_Bp", "E_old_Bp"):
                add(S, f"{model} (X, P0) vs (W, P0) [{cold}] {k} (external reading)", ew[cold][model][k], wd[f"line ({cold})"][model][k], "det",
                    cold == "cold" and k == "d" and model in ("cv", "ext"))
    for model in ("cv", "ext", "ext2", "ext_ma", "ext2_ma"):
        add(S, f"partner switch {model} [cold] d (external reading for_decide)", e["for_decide"]["partner_switch_cold (R20-P2-i)"][model],
            wd["partner switch (cold)"][model]["d"], "det")

    # ---------------------------------------------------------------- external
    S = "external"
    fd, mf = e["for_decide"], ex["for_decide"]
    for k, kind, mainrow in (("d_ext", "det", True), ("se_ext", "boot", True), ("n_ext", "count", True), ("d_ext_tims", "det", True),
                             ("se_ext_tims", "boot", True), ("n_ext_tims", "count", True), ("d_myco", "det", True), ("se_myco", "boot", True),
                             ("n_myco", "count", True), ("x4_e180", "det", True), ("n_e180", "count", False), ("x4_np_like", "det", True),
                             ("n_np_like", "count", False), ("x6_myco", "det", True), ("a_prime_statistic", "count", True)):
        add(S, f"for_decide {k}", fd[k], mf[k], kind, mainrow)
    eg, mg = e["x"]["groups"], ex["groups"]
    alias = {"all + MycoMSBase (1,353, report)": "all + MycoMSBase (1,353)", "all without e180 (706, report)": "all without e180 (706)"}
    for gname, gv in eg.items():
        m = mg[alias.get(gname, gname)]
        add(S, f"group {gname}: mean", gv["mean"], m["mean"], "det")
        add(S, f"group {gname}: n, up, down", [gv["n"], gv["up"], gv["down"]], [m["n"], m["up"], m["down"]], "count")
        add(S, f"group {gname}: se_boot", gv["se_boot"], m["se_boot"], "boot")
        add(S, f"group {gname}: ci95", gv["ci95"], m["ci95"], "boot")
        add(S, f"group {gname}: se_analytic", gv["se_analytic (report)"], m["se_analytic"], "det")
    t, mt = e["x"]["timsTOF (e180 u MycoMSBase; T_tims external part)"], ex["timsTOF (e180 u MycoMSBase)"]
    add(S, "timsTOF 647: n, up, down", [t["n"], t["up"], t["down"]], [mt["n"], mt["up"], mt["down"]], "count")
    add(S, "timsTOF 647: ci95", t["ci95"], mt["ci95"], "boot")
    mv, mm = e["x"]["moves (report)"], ex["moves"]
    add(S, "moves: lists changed", mv["lists changed (all 1,353 S lists, report)"], mm["lists changed (1,353)"], "count")
    add(S, "moves: first place changed", mv["first place changed (S lists)"], mm["first place changed"], "count")
    add(S, "moves: gate-out molecules", mv["gate-out molecules"], mm["gate-out molecules"], "count")
    add(S, "moves: answer rank up / down (gate-out)", mv["answer rank up / down (gate-out, ranks within 25)"], mm["answer rank up / down (gate-out)"], "count")
    add(S, "moves: gained / lost first place", mv["answer gained / lost first place"], mm["answer gained / lost first place"], "count")

    # ---------------------------------------------------------------- combined (own arithmetic on own inputs)
    S = "combined"
    c = cv["d_cv (L1)"]
    sig = c["sigma"]
    Tm = ivw(c["point"], c["SE"], mf["d_ext"], mf["se_ext"])
    L1 = dec["P2-1 combined estimator: T - 1.645 SE_T > 0 and d_ext >= -SE_ext (R14 supplement 1)"]
    add(S, "T", L1["T"], Tm["T"], "boot", True)
    add(S, "SE_T", L1["SE_T"], Tm["SE_T"], "boot", True)
    add(S, "T - 1.645 SE_T", L1["lower"], Tm["lower"], "boot", True)
    add(S, "weights (cv, ext)", [L1["weights"]["cv"], L1["weights"]["ext"]], [Tm["w_cv"], Tm["w_ext"]], "boot")
    tt = cv["d_cv,tims"]
    Tt = ivw(tt["point"], tt["SE"], mf["d_ext_tims"], mf["se_ext_tims"])
    Lt = dec["T_tims >= 0 (CV d_cv,tims; external e180 u MycoMSBase)"]
    add(S, "T_tims", Lt["T_tims"], Tt["T"], "boot", True)
    add(S, "T_tims SE", Lt["SE_T"], Tt["SE_T"], "boot", True)
    tn = cv["d_cv,tims,NP"]
    se_np = math.sqrt(tn["se_boot"] ** 2 + sig ** 2)
    Tn = ivw(tn["point"], se_np, mf["d_myco"], mf["se_myco"])
    Tn0 = ivw(tn["point"], tn["se_boot"], mf["d_myco"], mf["se_myco"])
    Ln = dec["T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)"]
    add(S, "T_NP", Ln["T_NP"], Tn["T"], "boot", True)
    add(S, "T_NP SE_NP", Ln["SE_NP"], Tn["SE_T"], "boot", True)
    add(S, "T_NP CV SE = sqrt(se_boot^2 + sigma^2)", Ln["cv"]["SE = sqrt(se_boot^2 + sigma^2)"], se_np, "boot")
    add(S, "T_NP weights (cv, ext)", [Ln["weights"]["cv"], Ln["weights"]["ext"]], [Tn["w_cv"], Tn["w_ext"]], "boot")
    add(S, "T_NP report without sigma (T, SE)", [Ln["report: the CV SE without sigma"]["T_NP"], Ln["report: the CV SE without sigma"]["SE_NP"]],
        [Tn0["T"], Tn0["SE_T"]], "boot")
    gl = dec["P2-5 M4 ten guards against W (five-fold points)"]["guards"]
    for k, v in gl.items():
        add(S, f"decision record: M4 {k} point", v["point"], cv["M4 vs W"][k]["P"][0], "det")
    add(S, "decision record: P2-6 placebo point", dec["P2-6 placebo HM[Xsh - W](L2) <= +.0010"]["point"], cv["placebo HM[Xsh - W](L2)"]["point"], "det")
    add(S, "decision record: P2-9 cv (cold)", dec["P2-9 world (X, P0) vs (W, P0) cv (cold) >= 0"]["dEmax (cold)"], wd["cv only (cold)"]["d"], "det")
    add(S, "decision record: P2-9 ext (cold)", dec["P2-9 world (X, P0) vs (W, P0) ext (cold) >= 0"]["dEmax (cold)"], wd["line (cold)"]["ext"]["d"], "det")

    bad = [x for x in ROWS if not x["ok"]]
    out = {"readings": shas, "rows": len(ROWS), "rows_ok": len(ROWS) - len(bad), "not_ok": bad,
           "by_kind": {k: {"rows": sum(1 for x in ROWS if x["kind"] == k), "ok": sum(1 for x in ROWS if x["kind"] == k and x["ok"]),
                           "max_abs_diff": max([abs(x["diff"]) for x in ROWS if x["kind"] == k] or [0.0])} for k in ("det", "boot", "count")},
           "own_combined": {"T": Tm, "T_tims": Tt, "T_NP": Tn, "T_NP without sigma": Tn0},
           "robustness: ext SE on another molecule order": {k: {"mine (sorted order)": v, "reading": {"all": fd["se_ext"], "timsTOF": fd["se_ext_tims"],
                                                                                                         "MycoMSBase": fd["se_myco"]}[k],
                                                                 "relative diff": v / {"all": fd["se_ext"], "timsTOF": fd["se_ext_tims"],
                                                                                       "MycoMSBase": fd["se_myco"]}[k] - 1}
                                                            for k, v in ex["robustness: SE on molecules sorted by id"].items()},
           "rows_detail": ROWS, "script_sha256": sha256(__file__)}
    (OUT / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    lines = ["| 节 | 项 | 读数值 | 复算值 | 差 | 判定 |", "|---|---|---:|---:|---:|---|"]
    for x in ROWS:
        if x["main"]:
            fmt = (lambda v: f"{v:.0f}") if x["kind"] == "count" else (lambda v: f"{v:+.12f}")
            verdict = ("逐位相同" if x["diff"] == 0 else "差 ≤ 1e-9") if x["ok"] else "**不符**"
            lines.append(f"| {x['section']} | {x['name']} | {fmt(x['theirs'])} | {fmt(x['mine'])} | {x['diff']:.1e} | {verdict} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("rows", "rows_ok", "by_kind")}, indent=1))
    for x in bad:
        print("NOT OK", x)


if __name__ == "__main__":
    main()
