#!/usr/bin/env python
"""XENC-M - compares the independent recomputation (cv.json, ext.json, world.json of this directory) with the six reading files, computes
the combined estimators (R14 supplement 1: inverse-variance mean of (d_cv, d_ext), SE_T = (1/SE_cv^2 + 1/SE_ext^2)^(-1/2), lower = T -
1.645 SE_T; T_tims / T_NP the same algebra) from the RECOMPUTED inputs, and the sensitivity of the (ii) lower bound to the sigma rule
(report only). Tolerances: deterministic numbers |diff| <= 1e-9; bootstrap-type numbers (se_boot, boot95, SE, sigma-free SEs, molecule
bootstrap SE / CI, and the combined quantities that carry them) bit-identical, else relative difference <= 5% (explained); counts exact.
Writes runs/probes/xenc/m/recompute/compare.json and table.md.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

ROOT = Path("/root/Enveda-CASMI-2026")
M = ROOT / "runs/probes/xenc/m"
OUT = M / "recompute"
READINGS = {"cv_w": (M / "read/read.json", "0739c70f23266e2688cd7359e6ff2f4c271fb618d0edd47c303d9a4b0126f985"),
            "ext_w": (M / "ext_read/ext_read.json", "933e6a3c0bfd5cf7b17fd5cad6ba5a81b5315657567f9630b4ab01de95a3a66e"),
            "comb_w": (M / "read/combined.json", "f9ebbcc94fa526da"),
            "cv_p": (M / "read_vs_p2/read.json", "5ecd27e533d2d5193f64a127b216bfe53df738281eb2e827913b5319e5e38c2d"),
            "ext_p": (M / "ext_read_vs_p2/ext_read_vs_p2.json", "b14ff59f786bfa1b43b8b3b88b6fdccaea3ff9addb0d0fd69030b53e1dcf68c9"),
            "comb_p": (M / "read_vs_p2/combined.json", "242cd55987c66f0a")}
Z = 1.645
FLOOR = 0.0011 * math.sqrt(2 / 3)
FLOOR_VS = FLOOR * math.sqrt(2.0)
K_DCV = "d_cv = HM[X - W](L1, folds 1-4)"
K_TIMS = "d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"
K_NP = "d_cv,tims,NP: is_np instances only (report only)"
K_SH = "HM[Xsh - W](L2) (placebo)"
K_DEV = "d_cv without the components of M_0's nested dev (L1; R22 supplement 1 item 4)"
K_PSH = "HM[X_M,sh - X_P2,sh](L2): the paired placebo line (supplement 1 item 6)"
ROWS = []
KEYMAP = {"A enveda-180": "A_e180"}          # s2_read's name of the A_e180 view


def km(k):
    return KEYMAP.get(k, k)


def gk(g):
    return g.replace(", report)", ")")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def add(sec, item, read, mine, kind):
    """kind: 'det' (<= 1e-9), 'boot' (identical, else rel <= 5%), 'count' (exact), 'bool' (equal)."""
    if read is None or mine is None:
        ROWS.append({"section": sec, "item": item, "read": read, "mine": mine, "diff": None, "kind": kind, "verdict": "MISSING"})
        return
    if kind in ("count", "bool"):
        ok = read == mine
        ROWS.append({"section": sec, "item": item, "read": read, "mine": mine, "diff": 0 if ok else None, "kind": kind,
                     "verdict": "equal" if ok else "DIFFERS"})
        return
    r, m = float(read), float(mine)
    d = m - r
    if d == 0.0:
        v = "bit-identical"
    elif kind == "det":
        v = "within 1e-9" if abs(d) <= 1e-9 else "DIFFERS"
    else:
        rel = abs(d) / max(abs(r), 1e-300)
        v = f"rel {rel:.2e} <= 5%" if rel <= 0.05 else "DIFFERS"
    ROWS.append({"section": sec, "item": item, "read": r, "mine": m, "diff": d, "kind": kind, "verdict": v})


def line_rows(sec, name, R, Mi, seeded=True, seed_key=None):
    add(sec, f"{name} point", R["point"], Mi["point"], "det")
    for i in range(2):
        add(sec, f"{name} halves[{('dm', 'cold')[i]}]", R["halves_dm_cold"][i], Mi["halves_dm_cold"][i], "det")
    add(sec, f"{name} se_boot", R["se_boot"], Mi["se_boot"], "boot")
    for i in range(2):
        add(sec, f"{name} boot95[{i}]", R["boot95"][i], Mi["boot95"][i], "boot")
    if seeded:
        for s in range(3):
            add(sec, f"{name} per seed s{s}", R[seed_key][s], Mi["per_seed"][s], "det")
        add(sec, f"{name} sigma", R["sigma"], Mi["sigma"], "det")
        add(sec, f"{name} SE = sqrt(se_boot^2 + sigma^2)", R["SE"], Mi["SE"], "boot")


def world_rows(sec, name, R, Mi):
    for k in ("d", "mean_term", "rest", "d_q05", "d_q95"):
        add(sec, f"{name} {k}", R[k], Mi[k], "det")
    for k in ("d_mc95", "mean_term_mc95"):
        for i in range(2):
            add(sec, f"{name} {k}[{i}]", R[k][i], Mi[k][i], "det")


def cv_rows(sec, B, mine, world, vs, dev_block):
    seed_key = "per_matcher_seed (X_M,s - X_P2,s)" if vs else "per_matcher_seed (X_s - W)"
    line_rows(sec, "d_cv(L1)", B[K_DCV], mine["d_cv (L1)"], seed_key=seed_key)
    for f in range(5):
        add(sec, f"d_cv per fold {f} (report)", B["d_cv per fold (report)"][str(f)], mine["per fold"][str(f)], "det")
    line_rows(sec, "L2 (report)", B["HM[X - W](L2) (report)"], mine["L2"], seed_key=seed_key)
    for f in (1, 2, 3, 4):
        add(sec, f"leave fold {f} out (report)", B["d_cv leave one of folds 1-4 out (report)"][str(f)], mine["lofo"][str(f)], "det")
    dv = dev_block
    line_rows(sec, "d_cv without M_0 dev components", dv, mine["d_cv without M_0 dev components (L1)"], seed_key=seed_key)
    g, gm = B["M4 guards against W (five-fold points)"], mine["M4"]
    for nm in g:
        for i, lab in enumerate(("point", "lo95", "hi95")):
            add(sec, f"M4 {nm} {lab}", g[nm]["P"][i], gm[nm]["P"][i], "det" if i == 0 else "boot")
        if nm == "TNP":
            add(sec, "M4 TNP se_boot", g[nm]["se_boot"], gm[nm]["se_boot"], "boot")
            for p, c in g[nm]["cells"].items():
                add(sec, f"M4 TNP cell {p} point", c["d"][0], gm[nm]["cells"][p]["d"][0], "det")
                add(sec, f"M4 TNP cell {p} n", c["n"], gm[nm]["cells"][p]["n"], "count")
        else:
            add(sec, f"M4 {nm} n", g[nm]["n"], gm[nm]["n"], "count")
        add(sec, f"M4 {nm} pass", g[nm]["pass"], gm[nm]["pass"], "bool")
    t, tm = B[K_TIMS], mine["d_cv,tims"]
    line_rows(sec, "d_cv,tims", t, tm, seeded=False)
    add(sec, "d_cv,tims SE", t["SE"], tm["SE"], "boot")
    add(sec, "d_cv,tims instances", t["instances (L1, timsTOF)"], tm["instances (L1, timsTOF)"], "count")
    for v, c in t["composition (X-free)"].items():
        add(sec, f"d_cv,tims composition {v}", c["n"], tm["composition"][km(v)], "count")
    add(sec, "d_cv,tims five folds (report)", t["five folds (report)"], tm["five folds (report)"], "det")
    add(sec, "d_cv,tims fold 0 (report)", t["fold 0 (report)"], tm["fold 0 (report)"], "det")
    n, nm_ = B[K_NP], mine["d_cv,tims,NP"]
    line_rows(sec, "d_cv,tims,NP", n, nm_, seeded=False)
    for v, c in n["composition (X-free)"].items():
        add(sec, f"d_cv,tims,NP composition {v}", c["n"], nm_["composition"][km(v)], "count")
    line_rows(sec, "placebo HM[Xsh - ref](L2)", B[K_SH], mine["placebo HM[Xsh - ref](L2)"], seeded=False)
    if vs:
        line_rows(sec, "paired placebo HM[X_M,sh - X_P2,sh](L2)", B[K_PSH], mine["paired placebo HM[X_M,sh - X_P2,sh](L2)"], seeded=False)
    for cold in ("cold", "dpm"):
        world_rows(sec, f"world cv {cold} (X, P0) vs (ref, P0)", B["world (cv)"][cold]["(X, P0) vs (W, P0)"], world[f"cv ({cold})"])
        world_rows(sec, f"world cv {cold} partner switch", B["world (cv)"][cold]["partner switch E[max(D_X, D_W)] - E[max(D_X, D_P0)]"],
                   world[f"partner switch cv ({cold})"])
    L4, L4m = B["L4: W - P0 (A_np^seen seen rows; A_x raw)"], mine["L4 ref - P0"]
    for k in ("A_np^seen", "A_x"):
        for i in range(3):
            add(sec, f"L4 ref - P0 {k} [{i}] (report)", L4[k][i], L4m[k][i], "det" if i == 0 else "boot")
    cells, cm = B["cells X - W (report)"], mine["cells X - ref (report)"]
    for v in cells:
        for w in cells[v]:
            add(sec, f"cell {v} {w} point (report)", cells[v][w][0], cm[km(v)][w][0], "det")
    z, zm = B["XENC-U exact zeros (A_e180, A_np stored rows, A_x, TNP's A_np^seen; non-zero = a bug)"]["values"], mine["XENC-U exact zeros"]
    for a, b in (("A_e180 raw", "A_e180"), ("A_np stored rows (235) raw", "A_np_guard"), ("A_x raw", "A_x"), ("TNP's A_np^seen term", "TNP seen")):
        add(sec, f"XENC-U zero {a}", z[a], zm[b], "det")
    mv, mvm = B["answer rank moves X vs W, main lists (report)"], mine["answer rank moves (report)"]
    for v in mv:
        for k in ("instances", "up", "down"):
            add(sec, f"rank moves {v} {k} (report)", mv[v][k], mvm[v][k], "count")


def combine(d_cv, se_cv, d_ext, se_ext):
    w_cv, w_ext = 1.0 / se_cv ** 2, 1.0 / se_ext ** 2
    T = (w_cv * d_cv + w_ext * d_ext) / (w_cv + w_ext)
    se = (w_cv + w_ext) ** -0.5
    return {"T": T, "SE_T": se, "lower": T - Z * se, "w_cv": w_cv / (w_cv + w_ext), "pass": bool(T - Z * se > 0 and d_ext >= -se_ext)}


def main():
    rd = {}
    shas = {}
    for k, (p, want) in READINGS.items():
        h = sha256(p)
        shas[k] = {"path": str(p), "sha256": h, "registered prefix matches": h.startswith(want)}
        rd[k] = json.loads(p.read_text())
    cv = json.loads((OUT / "cv.json").read_text())
    ext = json.loads((OUT / "ext.json").read_text())
    wd = json.loads((OUT / "world.json").read_text())
    # ---------------------------------------------------------------- CV
    dvw = rd["cv_w"]["xenc_m"]["blocks"][K_DEV]
    cv_rows("CV vs W", rd["cv_w"]["read_x"]["blocks"], cv["vs_W"], wd["vs_W"], vs=False, dev_block=dvw)
    for k, mk in (("M_0 nested-dev lists", "M_0 nested-dev lists (rebuilt)"), ("their components (reader)", "their components"),
                  ("instances removed (five folds, every view)", "instances removed (all views, five folds)"),
                  ("L1 instances removed", "L1 instances removed"), ("L1 instances kept", "L1 instances kept")):
        add("CV vs W", f"dev exclusion: {k}", dvw["what"][k], cv["dev"][mk], "count")
    cv_rows("CV vs X_P2", rd["cv_p"]["read_x"]["blocks"], cv["vs_P2"], wd["vs_P2"], vs=True, dev_block=rd["cv_p"]["read_x"]["blocks"][K_DEV])
    add("CV vs X_P2", "sigma floor (R22-g) .0011 sqrt(2/3) sqrt 2", rd["cv_p"]["read_x"]["blocks"][K_DCV]["sigma_floor (R22-g)"], FLOOR_VS, "det")
    for k, mk in (("M_0 nested-dev lists", "M_0 nested-dev lists (rebuilt)"), ("their components (reader)", "their components"),
                  ("L1 instances removed", "L1 instances removed")):
        add("CV vs X_P2", f"dev exclusion: {k}", rd["cv_p"]["read_x"]["blocks"][K_DEV]["what"][k], cv["dev"][mk], "count")
    # ---------------------------------------------------------------- external
    for sec, R, mine in (("external vs W", rd["ext_w"]["for_decide"], ext["vs_W"]["for_decide"]),
                         ("external vs X_P2", rd["ext_p"]["for_decide_vs_p2"], ext["vs_P2"]["for_decide"])):
        for k, v in R.items():
            if isinstance(v, dict) or k in ("a_prime_threshold",):
                continue
            kind = "count" if k.startswith("n_") or k == "a_prime_statistic" else ("boot" if k.startswith("se_") else "det")
            add(sec, f"for_decide {k}", v, mine.get(k), kind)
    gw, gwm = rd["ext_w"]["x"]["groups"], ext["vs_W"]["groups"]
    for g in gw:
        add("external vs W", f"group {g} mean", gw[g]["mean"], gwm[gk(g)]["mean"], "det")
        add("external vs W", f"group {g} n", gw[g]["n"], gwm[gk(g)]["n"], "count")
        add("external vs W", f"group {g} se_boot", gw[g]["se_boot"], gwm[gk(g)]["se_boot"], "boot")
        for i in range(2):
            add("external vs W", f"group {g} ci95[{i}]", gw[g]["ci95"][i], gwm[gk(g)]["ci95"][i], "boot")
        add("external vs W", f"group {g} up / down", [gw[g]["up"], gw[g]["down"]], [gwm[gk(g)]["up"], gwm[gk(g)]["down"]], "count")
    tw, twm = rd["ext_w"]["x"]["timsTOF (e180 u MycoMSBase; T_tims external part)"], ext["vs_W"]["timsTOF (e180 u MycoMSBase)"]
    for i in range(2):
        add("external vs W", f"timsTOF 647 ci95[{i}]", tw["ci95"][i], twm["ci95"][i], "boot")
    gp, gpm = rd["ext_p"]["groups"], ext["vs_P2"]["groups"]
    for g in gp:
        add("external vs X_P2", f"group {g} mean", gp[g]["mean"], gpm[gk(g)]["mean"], "det")
        add("external vs X_P2", f"group {g} n", gp[g]["n"], gpm[gk(g)]["n"], "count")
        add("external vs X_P2", f"group {g} se_boot", gp[g]["se_boot"], gpm[gk(g)]["se_boot"], "boot")
    tp = rd["ext_p"]["timsTOF (e180 u MycoMSBase)"]
    add("external vs X_P2", "timsTOF 647 mean", tp["mean"], ext["vs_P2"]["timsTOF (e180 u MycoMSBase)"]["mean"], "det")
    mvp = rd["ext_p"]["moves (report)"]
    add("external vs X_P2", "moves: gate-out molecules", mvp["gate-out molecules"], ext["vs_P2"]["moves"]["gate-out molecules"], "count")
    add("external vs X_P2", "moves: RR differs (gate-out)", mvp["RR differs (gate-out)"], ext["vs_P2"]["moves"]["RR differs (gate-out)"], "count")
    add("external vs X_P2", "moves: X_M better / X_P2 better", mvp["X_M better / X_P2 better"], ext["vs_P2"]["moves"]["better / worse"], "count")
    ap = rd["ext_w"]["a_prime_consistency"]
    add("external vs W", "A' consistency statistic", ap["statistic"], ext["a_prime_consistency"]["statistic"], "count")
    add("external vs W", "A' lists differ (report)", ap["measure"]["a_lists_differ (report)"], ext["a_prime_consistency"]["a_lists_differ (report)"], "count")
    fdw = rd["ext_w"]["for_decide"]
    for cold, key in (("cold", "world_cold"), ("dpm", "world_dpm (report)")):
        for mdl, v in fdw[key].items():
            add("external vs W", f"world {cold} {mdl} (X, P0) vs (W, P0) d", v, wd["vs_W"][f"ext models ({cold})"][mdl]["d"], "det")
    for mdl, v in fdw["partner_switch_cold (R20-P2-i)"].items():
        add("external vs W", f"world cold {mdl} partner switch d", v, wd["vs_W"]["partner switch ext models (cold)"][mdl]["d"], "det")
    # ---------------------------------------------------------------- combined (from the recomputed inputs)
    comb = {}
    for mode, cvk, ek, crd in (("vs W", "vs_W", "vs_W", rd["comb_w"]), ("vs X_P2", "vs_P2", "vs_P2", rd["comb_p"])):
        c, e = cv[cvk], ext[ek]["for_decide"]
        sigma = c["d_cv (L1)"]["sigma"]
        out = {}
        for name, blk in (("d_cv (L1, folds 1-4)", c["d_cv (L1)"]), ("d_cv without M_0 nested-dev components (L1)", c["d_cv without M_0 dev components (L1)"])):
            out[name] = combine(blk["point"], blk["SE"], e["d_ext"], e["se_ext"])
            out[name]["inputs"] = {"d_cv": blk["point"], "se_cv": blk["SE"], "d_ext": e["d_ext"], "se_ext": e["se_ext"]}
            r = crd[f"combined: {name}"]
            for k in ("T", "SE_T", "lower"):
                add(f"combined {mode}", f"{name}: {k}", r[k], out[name][k], "boot")
            add(f"combined {mode}", f"{name}: pass", r["pass"], out[name]["pass"], "bool")
        np_se = math.sqrt(c["d_cv,tims,NP"]["se_boot"] ** 2 + sigma ** 2)
        out["T_NP"] = combine(c["d_cv,tims,NP"]["point"], np_se, e["d_myco"], e["se_myco"])
        out["T_tims"] = combine(c["d_cv,tims"]["point"], c["d_cv,tims"]["SE"], e["d_ext_tims"], e["se_ext_tims"])
        for nm in ("T_NP", "T_tims"):
            add(f"combined {mode}", f"{nm} T", crd[nm]["T"], out[nm]["T"], "boot")
            add(f"combined {mode}", f"{nm} SE", crd[nm]["SE"], out[nm]["SE_T"], "boot")
        add(f"combined {mode}", "T_NP CV-part SE = sqrt(se_boot^2 + sigma^2)", crd["T_NP"]["inputs"]["se_cv"], np_se, "boot")
        comb[mode] = out
    # ---------------------------------------------------------------- (ii): the lower bound's sensitivity to the sigma rule (report)
    c, e = cv["vs_P2"], ext["vs_P2"]["for_decide"]
    sens = {}
    per = c["d_cv (L1)"]["per_seed"]
    sd = float(__import__("numpy").std(per, ddof=1))
    for name, blk in (("full d_cv", c["d_cv (L1)"]), ("dev-excluded d_cv", c["d_cv without M_0 dev components (L1)"])):
        seb = blk["se_boot"]
        perb = blk["per_seed"]
        sdb = float(__import__("numpy").std(perb, ddof=1))
        rows = {}
        for lab, sig in (("registered: max(.0011 sqrt(2/3) sqrt 2, SD_s/sqrt 3)", max(FLOOR_VS, sdb / math.sqrt(3))),
                         ("SD_s/sqrt 3 alone (no floor)", sdb / math.sqrt(3)),
                         ("vs-W floor .0011 sqrt(2/3) (no sqrt 2)", max(FLOOR, sdb / math.sqrt(3))),
                         ("sigma = 0 (se_boot only)", 0.0),
                         ("sigma = 2 x registered floor", 2 * FLOOR_VS)):
            se_cv = math.sqrt(seb ** 2 + sig ** 2)
            r = combine(blk["point"], se_cv, e["d_ext"], e["se_ext"])
            rows[lab] = {"sigma": sig, "SE_cv": se_cv, "T": r["T"], "SE_T": r["SE_T"], "lower": r["lower"], "pass": r["pass"]}
        se_star = None
        # the SE_cv at which the lower bound is exactly 0 (bisection on sigma)
        lo, hi = 0.0, 0.05
        f = lambda s: combine(blk["point"], math.sqrt(seb ** 2 + s ** 2), e["d_ext"], e["se_ext"])["lower"]  # noqa: E731
        if f(lo) > 0 > f(hi):
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
            se_star = {"sigma at lower = 0": lo, "as a multiple of the registered floor": lo / FLOOR_VS}
        r_an = combine(blk["point"], blk["SE"], e["d_ext"], e["se_ext"] * (ext["vs_P2"]["groups"]["all"]["se_analytic"] / e["se_ext"]))
        sens[name] = {"per-seed HM[X_M,s - X_P2,s]": perb, "SD_s": sdb, "SD_s / sqrt 3": sdb / math.sqrt(3), "se_boot": seb, "variants": rows,
                      "break-even": se_star, "with the analytic external SE instead of the bootstrap SE": {"lower": r_an["lower"], "T": r_an["T"]}}
    out = {"kind": "xenc_m_recompute_compare", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "readings": shas,
           "inputs": {n: sha256(OUT / n) for n in ("cv.json", "ext.json", "world.json", "cv_columns.npz", "ext_molecules.parquet")},
           "combined (recomputed)": comb, "sensitivity of the (ii) lower bound (report only)": sens, "rows": ROWS}
    bad = [r for r in ROWS if r["verdict"] in ("DIFFERS", "MISSING")]
    nb = sum(r["verdict"] == "bit-identical" or r["verdict"] == "equal" for r in ROWS)
    out["summary"] = {"rows": len(ROWS), "bit-identical or equal": nb, "within tolerance not identical": len(ROWS) - nb - len(bad),
                      "differs or missing": len(bad), "max |diff| det": max((abs(r["diff"]) for r in ROWS if r["kind"] == "det" and r["diff"] is not None), default=0.0),
                      "bad": bad}
    (OUT / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    lines = ["| section | item | reading | recomputed | diff | verdict |", "|---|---|---:|---:|---:|---|"]
    for r in ROWS:
        fmt = (lambda x: f"{x:+.12f}" if isinstance(x, float) else str(x))
        df = "" if r["diff"] is None else (f"{r['diff']:.1e}" if isinstance(r["diff"], float) else str(r["diff"]))
        lines.append(f"| {r['section']} | {r['item']} | {fmt(r['read'])} | {fmt(r['mine'])} | {df} | {r['verdict']} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(out["summary"], indent=1, default=float)[:3000])
    print(json.dumps(sens, indent=1, default=float))


if __name__ == "__main__":
    main()
