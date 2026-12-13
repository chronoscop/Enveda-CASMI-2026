#!/usr/bin/env python
"""XENC-M CV reading interface (TUNE registration appendix R22-f / R22-g, R22 supplement 1 items 4 and 6). P2's reader
scripts/probes/xenc/p2/read_x.py (sha256 5fba6859..., R20 supplement 8) imported UNCHANGED (it imports S_g7's read_s7.py e56d91ce...
unchanged and patches it for P2) and run with one more role mapping (p3a_read.py's recipe, scripts/probes/xenc/p3/p3a_read.py:44-143):

vs W (default; the formal reading of R22-f, once):
  read_x's candidate "X" (read_s7 "S_g7") := X_M = W (+) M: m/read_x/candview, made by read_x.make_views from m_ranks.py's tables
                                          (m/build; a stand-in's under m/dry for the rehearsals); rank_A_X / _s<s> / Xsh = XENC-M's
  read_x's reference "W" (read_s7 "S_g5") := W = S_g6' alias on, exactly as for P2: m/read_x/wview, wread.json
  P0 := S_g5's archive; the 15 matchers := m/models/f<k>_s<s>/model.pt; the reading's directory := m/read (read_s7's O_EXCL start marker
  m/read/read.started: nothing of X_M is computed before it); the dry runs under m/read_x/dry.
  Rebound in read_x's namespace (nothing else): RX, CANDVIEW, WVIEW, WREAD, Run, model_shas, registration_check_x, gate_records_x, stamp;
  in x2c (this process only): BUILD := m/build, MODELS := m/models (read_x.main's "formal reading reads the real build" check).
  Added after read_x's own blocks (stamp_m, after the marker; R22 supplement 1 item 4): the d_cv of the L1 instances outside the
  components of M_0's nested dev (m_wrapc.m0_dev: the 4,232 dev lists; their reader components (read_s7's component bootstrap units)
  removed whole, every view and fold), with read_x's own se_boot / sigma / SE on that subset; a for_decide block with both d_cv
  versions (full L1 and without the dev components) and the CV parts of T_tims / T_NP; --combine computes the combined estimator
  (R14 supplement 1, combined_g7.combine fa725b32, imported) in BOTH versions from a CV reading and an external reading.
vs X_P2 (--vs-p2; R21 (ii) as amended by R22-g and R22 supplement 1 items 4 / 6; its own reading, once):
  the reference (read_s7 "S_g5") := X_P2 = W (+) S0r: m/read_x_vs_p2/refview = P2's candview (runs/probes/xenc/p2/read_x/candview,
  sha256 = p2/read_x/views.json's record, cand_from p2/build, mode real) with rank_A_S7* renamed rank_A_S5*; its reading := P2's formal
  CV reading p2/read/read.json (real, read_s7 e56d91ce + read_x 5fba6859, its sha256 in registration.md) with the keys "S_g7 - S_g)"
  renamed "S_g5 - S_g)" -> refread.json, so read_s7's D5 reference check must reproduce X_P2's own reading from the refview (1e-12);
  the candidate := X_M with three more column groups: P2m_s<s> := X_P2's single-matcher-seed columns (P2's rank_A_S7m_s<s>), P2sh :=
  X_P2 on the placebo evidence (P2's rank_A_S7sh), Wc := W (m/build's rank_A_W), each gated with A'_P on the gate as read_x's Xm_s.
  read_x's line_x is rebound to line_vs: sigma = max(.0011 sqrt(2/3) sqrt 2, SD_s(HM[X_{M,s} - X_{P2,s}]) / sqrt 3) (R22-g); the world
  known answer uses Wc for W (kat_worlds_vs); stamp_vs = read_x.stamp's body with that floor, plus: the paired placebo line
  HM[X_M,sh - X_P2,sh](L2) (supplement 1 item 6), the dev-excluded d_cv, for_decide_vs_p2 (each line's statistic and paired SE).
  Reading directory m/read_vs_p2 (O_EXCL read.started), views and dry runs under m/read_x_vs_p2.
  Dry runs of --vs-p2 never touch P2's tables or reading: the reference is W (S_g6''s archive, renamed) with W's reading (--ref w),
  P2m_s / P2sh := the reference's own column (a zero matcher). --ref fake:<dry dir> rehearses the formal P2 path on a read_s7 reading of
  known tables (this file's own vs-W dry run: S_g7 := W): renaming, translation and the D5 reproduction (KAT-REF).
The external pairing of (ii) (d_ext etc. of X_M - X_P2 on P2's research-side lists, S7) is m_read_ext.py's (a separate process: it loads
P2's read_x_ext.py, which loads read_x.py by path).

    .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/m/m_read.py --make-views --cand runs/probes/xenc/m/dry/standin_zero_a_sh
    .venv/bin/python -I .../m_read.py --make-dry runs/probes/xenc/m/read_x/dry/s5/ranks --from s5
    .venv/bin/python -I .../m_read.py --dry --kind s5 --ranks runs/probes/xenc/m/read_x/dry/s5/ranks --out runs/probes/xenc/m/read_x/dry/s5/out
    .venv/bin/python -I .../m_read.py --vs-p2 --make-views --cand <dir> --ref w|p2|fake:<dir>   (then --make-dry / --dry with --vs-p2)
    (formal, the main session after registration)  .../m_read.py --make-views --cand runs/probes/xenc/m/build ; .../m_read.py
                                                   .../m_read.py --vs-p2 --make-views --cand runs/probes/xenc/m/build --ref p2 ; .../m_read.py --vs-p2
    .venv/bin/python -I .../m_read.py --combine --cv <read.json> --ext <external reading json> [--vs-p2] --out <json>
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m_wrapc as MC  # noqa: E402

import x2c  # noqa: E402

READ_X_SHA_TESTED = "5fba6859321966c69bcb685121a8d173dcfb70dd5b03d4c78b4c75228cd81713"   # read_x.py (R20 supplement 8) as wired here
_h = x2c.sha256(MC.P2_CODE / "read_x.py")
if _h != READ_X_SHA_TESTED:
    raise SystemExit(f"read_x.py is {_h}, not the tested {READ_X_SHA_TESTED}: re-check the role mapping")
import read_x as RX  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RS7, SR = RX.RS7, RX.SR
X, WN, P0 = RX.X, RX.WN, RX.P0
SIGMA_FLOOR_VS = SR.SIGMA_FLOOR * math.sqrt(2.0)            # R22-g: .0011 sqrt(2/3) sqrt 2
COMBINED_G7 = Path("/root/wt-deploy7/scripts/probes/deploy7/combined_g7.py")
COMBINED_G7_SHA = "fa725b3231e9a98d0afff6bea359ae162b2fcf83508f0f14fe8a3259ce8abaac"     # R14 supplement 4
P2_RX = x2c.P2 / "read_x"                                   # P2's views (formal --vs-p2 only)
P2_READ = x2c.P2 / "read" / "read.json"                     # P2's formal CV reading (formal --vs-p2 only)
P2_STARTED = x2c.P2 / "read" / "read.started"
VS_GROUPS = {**{f"P2m_s{s}": f"A_S7p2m_s{s}" for s in range(3)}, "P2sh": "A_S7p2sh", "Wc": "A_S7w"}
VS_COLS = list(VS_GROUPS.values())
S5_MAIN = ["A_S5", "A_S5_s0", "A_S5_s1", "A_S5_s2", "Aoff_S5"]
S5_SEEN = ["A_S5", "A_S5u"]
STATE = {"vs": False}
K_DCV = "d_cv = HM[X - W](L1, folds 1-4)"
K_TIMS = "d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"
K_NP = "d_cv,tims,NP: is_np instances only (report only)"
K_SH = "HM[Xsh - W](L2) (placebo)"
K_DEV = "d_cv without the components of M_0's nested dev (L1; R22 supplement 1 item 4)"


def dirs(vs):
    mr = MC.OUT / ("read_x_vs_p2" if vs else "read_x")
    return {"RX": mr, "CANDVIEW": mr / "candview", "WVIEW": mr / ("refview" if vs else "wview"),
            "WREAD": mr / ("refread.json" if vs else "wread.json"), "READ": MC.OUT / ("read_vs_p2" if vs else "read")}


class RunM(RX.Run):
    """read_s7's context: build = XENC-M's candview, the reading under m/read (or m/read_vs_p2), dry runs and gates beside the views."""

    def __init__(self):
        super().__init__()
        d = dirs(STATE["vs"])
        self.root, self.build = d["RX"], d["CANDVIEW"]
        self.read, self.dry, self.gates = d["READ"], d["RX"] / "dry", d["RX"] / "gates"


def model_shas_m():
    out = {}
    for k in x2c.FOLDS:
        for s in range(3):
            p = MC.MODELS / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = x2c.sha256(p) if p.is_file() else None
    return out


def code_files():
    f = {f"m/{n}": HERE / n for n in MC.CODE["wrap"] + MC.CODE["core"] + ("mc.py", "m_feats.py", "m_read_ext.py") if (HERE / n).is_file()}
    f.update({f"p2/{n}": MC.P2_CODE / n for n in ("read_x.py", "x2_ranks.py", "build_x.py", "x2_train.py", "x2_pins.py", "x2_placebo.py")})
    return f


def registration_check_m():
    rec = RX.ORIG["registration_check"]()
    text = RS7.Q.REG.read_text()
    pins = {n: x2c.sha256(p) for n, p in code_files().items()}
    ms = model_shas_m()
    rec["appendix_R20"] = "## 附录 R20" in text
    rec["supplement_7"] = "## 附录 R20 补记 7" in text
    rec["appendix_R22"] = "## 附录 R22" in text
    rec["R22_supplement_1"] = "## 附录 R22 补记 1" in text
    rec["xenc_m_pins"] = pins
    rec["xenc_m_pins_in_registration"] = {n: h in text for n, h in pins.items()}
    rec["xenc_m_matchers_in_registration"] = {n: bool(h and h in text) for n, h in ms.items()}
    rec["pass"] = bool(rec["pass"] and rec["appendix_R20"] and rec["supplement_7"] and rec["appendix_R22"] and rec["R22_supplement_1"]
                       and all(rec["xenc_m_pins_in_registration"].values()) and all(rec["xenc_m_matchers_in_registration"].values()))
    if STATE["vs"]:
        p2 = s5_reading_vs()
        rec["P2 reading (the reference)"] = {k: p2.get(k) for k in ("source_sha256", "sha256", "in_registration", "ok")}
        rec["pass"] = bool(rec["pass"] and p2.get("ok"))
    return rec


def _standin_rec(name, mode):
    p = MC.DRY / name / "ranks.json"
    return RX._rec_pass(p, mode=mode, standin_path="a")


def gate_records_m(run, ranks):
    me = x2c.sha256(MC.P2_CODE / "read_x.py")
    rp = RX._rec_pass
    rec = {"KAT-W (p2/w/kat_w.json)": rp(x2c.W / "kat_w.json"),
           "KAT-2' lists (p2/base/base.json)": rp(x2c.BASE / "base.json"),
           "KAT-U pins main, supplement 7 (p2/base/pins.json)": RX._pins_ok(x2c.BASE),
           "KAT-U' pins cs, supplement 7 (p2/base_cs/pins.json)": RX._pins_ok(x2c.BASE_CS),
           "KAT-3' (p2/export/f<k>/kat3.json)": [rp(x2c.EXPORT / f"f{k}" / "kat3.json") for k in x2c.FOLDS],
           "placebo export (p2/export_sh/PLACEBO_DONE, placebo.json)": (x2c.EXPORT_SH / "PLACEBO_DONE").is_file() and rp(x2c.EXPORT_SH / "placebo.json"),
           "XENC-M TRAIN_DONE (m/models)": (MC.MODELS / "TRAIN_DONE").is_file(), "XENC-M train_record": rp(MC.MODELS / "train_record.json"),
           "KAT-M0 with the placebo column, A's zero stand-in (m/dry/standin_zero_a_sh/ranks.json)": _standin_rec("standin_zero_a_sh", "zero"),
           "KAT-MU with the placebo column, A's random stand-in (m/dry/standin_random_a_sh/ranks.json)": _standin_rec("standin_random_a_sh", "random")}
    b = x2c.read_json(MC.BUILD / "ranks.json") if (MC.BUILD / "ranks.json").is_file() else {}
    rec["X_M build (m/build/ranks.json)"] = {"mode": b.get("mode"), "pass": b.get("pass"), "placebo": b.get("placebo"), "matcher": b.get("matcher")}
    ok_v, v = RX.view_ok()
    rec["views"] = v
    rec["candview_from_real_build"] = bool(Path(v.get("cand_from", "")).resolve() == MC.BUILD.resolve() and v.get("cand_mode") == "real")
    rec["candview_has_placebo_column"] = bool(all((x2c.read_json(RX.RX / "views.json").get("placebo_column_present") or {"": False}).values()))
    rec["candidate_dir_is_candview"] = Path(ranks).resolve() == RX.CANDVIEW.resolve()
    dry = {}
    for kind in ("sg", "s5"):
        p = run.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        blk = d.get("read_x") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"), "read_s7_sha256_equal": d.get("reader_sha256") == RX.READ_S7_SHA,
                     "read_x_sha256_equal": blk.get("sha256") == me, "x_blocks_dry_pass": blk.get("dry_x_pass"),
                     "m_read_sha256_equal": (d.get("xenc_m") or {}).get("sha256") == x2c.sha256(__file__),
                     "m_read_dry_pass": (d.get("xenc_m") or {}).get("dry_pass") is True if not STATE["vs"] else blk.get("dry_x_pass"),
                     "kind": d.get("dry_kind") == kind, "made_from": md.get("from") == (str(RX.CANDVIEW) if kind == "sg" else str(RX.WVIEW))}
        if STATE["vs"]:
            dry[kind]["reference_is_w_standin (dry)"] = (d.get("xenc_m") or {}).get("reference") == "w"
    rec["formal dry runs"] = dry
    rec["pass"] = bool(all(v_ for k_, v_ in rec.items() if isinstance(v_, bool)) and all(rec["KAT-3' (p2/export/f<k>/kat3.json)"])
                       and b.get("mode") == "real" and b.get("pass") is True and b.get("placebo") and ok_v
                       and all(all(x for x in d_.values()) for d_ in dry.values()))
    return rec


# ---------------------------------------------------------------------------------------------------------------- the dev exclusion
def dev_excluded(R):
    """L1 instances outside the reader components (read_s7's bootstrap units) that hold any of M_0's 4,232 nested-dev lists (X-free)."""
    _, _, info = MC.m0_dev()
    q = info["qidx"]
    pos = pd.Index(R.q).get_indexer(q)
    if (pos < 0).any():
        raise SystemExit("M_0 dev lists outside the reader's instances")
    comps = np.unique(R.comp[pos])
    keep = ~np.isin(R.comp, comps)
    rec = {"M_0 nested-dev lists": int(len(q)), "their components (reader)": int(len(comps)),
           "their components (results.component_id, report)": int(len(set(info["component_id"].tolist()))),
           "instances removed (five folds, every view)": int((~keep).sum()), "L1 instances removed": int((~keep & R.L1).sum()),
           "L1 instances kept": int((keep & R.L1).sum()), "dev lists' folds": sorted(set(int(x) for x in info["fold"]))}
    return keep, rec


def dev_block(R):
    keep, rec = dev_excluded(R)
    line = RX.line_x(R, R.L1 & keep)
    return {"what": rec, **line}


# ---------------------------------------------------------------------------------------------------------------- vs X_P2 pieces
def line_vs(R, sub, xname=X):
    """read_x.line_x for (ii): HM[X_M - X_P2] on sub; sigma = max(.0011 sqrt(2/3) sqrt 2, SD_s(HM[X_{M,s} - X_{P2,s}]) / sqrt 3)."""
    p, b, halves = R.hm({xname: 1.0, WN: -1.0}, sub)
    lo, hi = np.quantile(b, [0.025, 0.975])
    se = max(float((hi - lo) / 3.92), float(np.std(b, ddof=1)))
    per = [R.hm({f"Xm_s{s}": 1.0, f"P2m_s{s}": -1.0}, sub)[0] for s in range(3)]
    sig = max(SIGMA_FLOOR_VS, float(np.std(per, ddof=1)) / math.sqrt(3))
    return {"point": p, "boot95": [float(lo), float(hi)], "se_boot": se, "per_matcher_seed (X_M,s - X_P2,s)": per, "sigma": sig,
            "sigma_floor (R22-g)": SIGMA_FLOOR_VS, "SE": math.sqrt(se ** 2 + sig ** 2), "halves_dm_cold": halves}


def kat_worlds_vs(R):
    """read_x.kat_worlds with W := Wc (the candidate view's W column; the reference is X_P2 here): R18 jia's cv cold dE of S_g6p."""
    ref = json.loads(RX.R18_READ.read_text())
    want = ref["candidates"]["S_g6p"]["dE"]["cold"]["cv"]["d"]
    a = RX.p2_9(R, "Wc", "Bp_P", P0, "cold")["d"]
    b = RX.partner_switch(R, P0, "Wc", "Bp_P", "cold")["d"]
    sha_ok = x2c.sha256(RX.R18_READ) == RX.R18_READ_SHA
    return {"R18": want, "P2-9 wiring (W := Wc)": {"mine": a, "abs_diff": abs(a - want)},
            "partner-switch wiring (W := Wc)": {"mine": b, "abs_diff": abs(b - want)},
            "R18_read_sha256": x2c.sha256(RX.R18_READ), "pass": bool(abs(a - want) <= RX.TOL and abs(b - want) <= RX.TOL and sha_ok)}


def s5_reading_vs():
    """The reference's reading: --ref p2 = P2's formal CV reading (real, read_s7 e56d91ce with read_x 5fba6859, P2's read.started, its
    sha256 in registration.md); --ref w = W's reading (dry); --ref fake = a read_s7 dry reading of known tables (KAT-REF only)."""
    d = dirs(True)
    vj = d["RX"] / "views.json"
    v = json.loads(vj.read_text()) if vj.is_file() else {}
    kind = v.get("reference")
    p = Path(v.get("reference_reading", {}).get("from", "")) if v else Path("")
    if not d["WREAD"].is_file() or not p.is_file():
        return {"present": False, "ok": False, "reference": kind}
    r = json.loads(p.read_text())
    text = RS7.Q.REG.read_text()
    sha = x2c.sha256(p)
    rec = {"present": True, "reference": kind, "path": str(p), "source_sha256": sha, "translated": str(d["WREAD"]),
           "sha256": x2c.sha256(d["WREAD"]), "translated_sha256_equal_views_record": x2c.sha256(d["WREAD"]) == v["reference_reading"]["sha256"],
           "source_sha256_equal_views_record": sha == v["reference_reading"]["from_sha256"], "dry": r.get("dry"),
           "reader_sha256": r.get("reader_sha256"), "pass_all": (r.get("decision") or {}).get("pass_all")}
    ok_v, vv = RX.view_ok()
    rec["view_ok"] = ok_v
    if kind == "p2":
        rec.update({"reader_is_read_s7": r.get("reader_sha256") == RX.READ_S7_SHA, "read_x_block_sha256": (r.get("read_x") or {}).get("sha256"),
                    "read_x_is_P2s": (r.get("read_x") or {}).get("sha256") == READ_X_SHA_TESTED, "P2_read_started": P2_STARTED.is_file(),
                    "in_registration": sha in text, "is_P2_read_json": p.resolve() == P2_READ.resolve()})
        rec["ok"] = bool(rec["dry"] is False and rec["reader_is_read_s7"] and rec["read_x_is_P2s"] and rec["P2_read_started"] and rec["in_registration"]
                         and rec["is_P2_read_json"] and isinstance(rec["pass_all"], bool) and rec["translated_sha256_equal_views_record"]
                         and rec["source_sha256_equal_views_record"] and ok_v)
    elif kind == "w":
        rec.update({"is_W_reading": p.resolve() == Path(RX.W_SRC["read"]).resolve(), "W_reading_sha256_registered": sha == RX.W_SRC["read_sha256"]})
        rec["ok"] = bool(rec["is_W_reading"] and rec["W_reading_sha256_registered"] and rec["translated_sha256_equal_views_record"] and ok_v)
    else:
        rec["ok"] = bool(kind == "fake" and rec["translated_sha256_equal_views_record"] and rec["source_sha256_equal_views_record"] and ok_v)
    return rec


def s5_source_vs(s5_dir):
    ok, v = RX.view_ok()
    d = dirs(True)
    vj = json.loads((d["RX"] / "views.json").read_text()) if (d["RX"] / "views.json").is_file() else {}
    rec = {"dir": str(s5_dir), "kind": "real", "reference": vj.get("reference"), "is_ref_view": Path(s5_dir).resolve() == d["WVIEW"].resolve(), "view": v,
           "reference_sources_ok": vj.get("reference_sources_ok")}
    rec["ok"] = bool(ok and rec["is_ref_view"] and rec["reference_sources_ok"])
    return rec


def p2_sources():
    """P2's candview as its views.json records it (formal --vs-p2): cand_from p2/build, mode real, pass; every file's sha256 = the record."""
    vj = P2_RX / "views.json"
    v = json.loads(vj.read_text())
    files = v.get("files", {}).get("candview", {})
    ok_files = {f: x2c.sha256(P2_RX / "candview" / f) == h for f, h in files.items()}
    rec = {"views_json": str(vj), "views_json_sha256": x2c.sha256(vj), "cand_from": v.get("cand_from"),
           "cand_mode": (v.get("cand_record") or {}).get("mode"), "views_pass": v.get("pass"), "files_equal_record": [int(sum(ok_files.values())), len(ok_files)]}
    rec["ok"] = bool(v.get("pass") is True and rec["cand_mode"] == "real" and Path(str(v.get("cand_from"))).resolve() == (x2c.P2 / "build").resolve()
                     and len(ok_files) == 15 and all(ok_files.values()))
    return rec, P2_RX / "candview"


def make_views_vs(cand_dir, ref):
    """--vs-p2 views: refview (the reference's tables in read_s7's S_g5 role), refread.json (its reading, keys renamed), candview (X_M with
    read_x's columns + P2m_s<s> / P2sh / Wc). ref: 'p2' (formal), 'w' (dry: the reference := W), 'fake:<dir>' (KAT-REF: a read_s7 dry
    run's tables <dir>/ranks (S_g7 role) and its reading <dir>/out/read.json)."""
    d = dirs(True)
    for k_ in ("RX", "CANDVIEW", "WVIEW"):
        d[k_].mkdir(parents=True, exist_ok=True)
    cand_dir = Path(cand_dir)
    rec = {"reference": ref.split(":")[0], "cand_from": str(cand_dir), "files": {"candview": {}, "wview": {}}, "sources": {}}
    crec = cand_dir / "ranks.json"
    rec["cand_record"] = {"path": str(crec), "sha256": x2c.sha256(crec) if crec.is_file() else None,
                          "mode": x2c.read_json(crec).get("mode") if crec.is_file() else None, "pass": x2c.read_json(crec).get("pass") if crec.is_file() else None}
    if ref == "p2":
        src_rec, src_dir = p2_sources()
        rec["reference_sources"], rec["reference_sources_ok"] = src_rec, src_rec["ok"]
        read_src, ren = P2_READ, {"S_g7 - S_g)": "S_g5 - S_g)"}
        if not src_rec["ok"]:
            raise SystemExit(f"P2's candview is not the recorded real one: {src_rec}")
    elif ref == "w":
        src_dir, read_src, ren = RX.W_SRC["build"], RX.W_SRC["read"], {"S_g6 - S_g)": "S_g5 - S_g)"}
        tabs = RX.build_tables_sha(RX.W_SRC["gates"])
        rec["reference_sources_ok"] = bool(tabs is not None and all(x2c.sha256(src_dir / f) == h for f, h in tabs.items()))
    elif ref.startswith("fake:"):
        fd = Path(ref.split(":", 1)[1])
        src_dir, read_src, ren = fd / "ranks", fd / "out" / "read.json", {"S_g7 - S_g)": "S_g5 - S_g)"}
        md = json.loads((src_dir / "make_dry.json").read_text())
        rec["reference_sources_ok"] = bool(all(x2c.sha256(src_dir / f) == h for f, h in md["files"].items()))
    else:
        raise SystemExit(f"--ref {ref}")
    tag = "S6" if ref == "w" else "S7"
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            rec["sources"][f"ref/{f}"] = x2c.sha256(src_dir / f)
            rec["sources"][f"cand/{f}"] = x2c.sha256(cand_dir / f)
            r = pd.read_parquet(src_dir / f)
            want = S5_SEEN if part == "seen" else S5_MAIN
            mp = {f"rank_A_{tag}": "rank_A_S5", f"rank_Aoff_{tag}": "rank_Aoff_S5", f"rank_A_{tag}u": "rank_A_S5u",
                  **{f"rank_A_{tag}_s{s}": f"rank_A_S5_s{s}" for s in range(3)}}
            o = r[["qidx", "fold"] + (["high_branch"] if part == "cs" and "high_branch" in r.columns else [])].copy()
            for a, b_ in mp.items():
                if a in r.columns:
                    o[b_] = r[a].to_numpy(np.int64)
            missing = [c for c in want if f"rank_{c}" not in o.columns]
            if missing:
                raise SystemExit(f"{src_dir / f}: no column for {missing}")
            o.to_parquet(d["WVIEW"] / f, index=False)
            rec["files"]["wview"][f] = x2c.sha256(d["WVIEW"] / f)
            c = pd.read_parquet(cand_dir / f)
            p0 = pd.read_parquet(RX.P0_BUILD / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5
            cf = RX.cand_frame(c, p0, part).set_index("qidx")
            if ref == "p2" or ref.startswith("fake:"):             # X_P2's own single-seed and placebo columns (P2's candview layout)
                rr = r.set_index("qidx")
                for s in range(3):
                    cf[f"rank_A_S7p2m_s{s}"] = rr[f"rank_A_S7m_s{s}"].reindex(cf.index).to_numpy(np.int64)
                cf["rank_A_S7p2sh"] = rr["rank_A_S7sh"].reindex(cf.index).to_numpy(np.int64)
            else:                                              # a zero matcher on the reference: X_P2,s = X_P2,sh = the reference
                base_col = o.set_index("qidx").rank_A_S5.reindex(cf.index).to_numpy(np.int64)
                for s in range(3):
                    cf[f"rank_A_S7p2m_s{s}"] = base_col
                cf["rank_A_S7p2sh"] = base_col
            cf["rank_A_S7w"] = c.set_index("qidx").rank_A_W.reindex(cf.index).to_numpy(np.int64)
            if cf[VS_COLS_RANK].isna().any().any():
                raise SystemExit(f"{f}: missing values in the (ii) columns")
            cf.reset_index().to_parquet(d["CANDVIEW"] / f, index=False)
            rec["files"]["candview"][f] = x2c.sha256(d["CANDVIEW"] / f)
            rec.setdefault("placebo_column_present", {})[f] = "rank_A_Xsh" in c.columns
    rec["reading"] = translate(read_src, d["WREAD"], ren)
    rec["reference_reading"] = rec["reading"]
    rec["w_sources_equal_build_records"] = True
    rec["p0_sources_equal_build_records"] = bool(RX.build_tables_sha(RX.P0_BUILD.parent / "gates/build_gates.json") is not None)
    rec["pass"] = bool(rec["reference_sources_ok"] and rec["reading"]["values_round_trip"])
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(d["RX"] / "views.json", rec)
    print(json.dumps({"pass": rec["pass"], "reference": rec["reference"], "cand_from": str(cand_dir), "cand_mode": rec["cand_record"]["mode"]}))
    if not rec["pass"]:
        raise SystemExit("vs-p2 views: a source is not the recorded one")


VS_COLS_RANK = [f"rank_{c}" for c in VS_COLS]


def translate(src, dst, ren):
    def walk(x):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                for a, b in ren.items():
                    k = k.replace(a, b)
                out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    r = json.loads(Path(src).read_text())
    Path(dst).write_text(json.dumps(walk(r), indent=1))
    back = json.loads(Path(dst).read_text())
    return {"from": str(src), "from_sha256": x2c.sha256(src), "sha256": x2c.sha256(dst), "renamed": ren, "values_round_trip": walk(r) == back}


def view_ok_vs():
    """read_x.view_ok for the vs-p2 views (its own files + its reference record; W's archive is not the reference here)."""
    d = dirs(True)
    p = d["RX"] / "views.json"
    if not p.is_file():
        return False, {"record": str(p), "pass": False}
    r = x2c.read_json(p)
    out = {"record": str(p), "record_pass": r.get("pass"),
           "wview_unchanged": all(x2c.sha256(d["WVIEW"] / f) == h for f, h in r["files"]["wview"].items()),
           "candview_unchanged": all(x2c.sha256(d["CANDVIEW"] / f) == h for f, h in r["files"]["candview"].items()),
           "wread_unchanged": x2c.sha256(d["WREAD"]) == r["reading"]["sha256"],
           "reference_reading_unchanged": x2c.sha256(r["reading"]["from"]) == r["reading"]["from_sha256"]}
    out["cand_from"] = r["cand_from"]
    out["cand_mode"] = (r.get("cand_record") or {}).get("mode")
    out["reference"] = r.get("reference")
    ok = all(v for k, v in out.items() if k not in ("record", "cand_from", "cand_mode", "reference"))
    out["pass"] = bool(ok)
    return bool(ok), out


def make_dry_vs(out_dir, src):
    """read_x.make_dry_x, then the (ii) columns: P2m_s<s> / P2sh := the dry S_g7 column's reference counterpart (a zero matcher on the
    reference: := the reference column of the refview), Wc := the candview's Wc."""
    _MAKE_DRY_X(out_dir, src)
    d = dirs(True)
    out_dir = Path(out_dir)
    md = json.loads((out_dir / "make_dry.json").read_text())
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            t = pd.read_parquet(out_dir / f)
            ref = pd.read_parquet(d["WVIEW"] / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5.reindex(t.qidx).to_numpy(np.int64)
            for s in range(3):
                t[f"rank_A_S7p2m_s{s}"] = ref
            t["rank_A_S7p2sh"] = ref
            t["rank_A_S7w"] = pd.read_parquet(d["CANDVIEW"] / f, columns=["qidx", "rank_A_S7w"]).set_index("qidx").rank_A_S7w.reindex(t.qidx).to_numpy(np.int64)
            t.to_parquet(out_dir / f, index=False)
            md["files"][f] = x2c.sha256(out_dir / f)
    md["vs_p2_extra_columns"] = {"rank_A_S7p2m_s0..2, rank_A_S7p2sh": "the reference column (refview A_S5): a zero matcher on X_P2",
                                 "rank_A_S7w": "the candview's W column"}
    (out_dir / "make_dry.json").write_text(json.dumps(md, indent=1))


def stamp_vs(od, dry, kind):
    """read_x.stamp's body for the vs-p2 reading (its dry checks with the (ii) sigma floor), plus the (ii) blocks."""
    p, m = Path(od) / "read.json", Path(od) / "read.md"
    r = json.loads(p.read_text())
    R = RX.CAPTURED[-1]
    vok, v = view_ok_vs()
    vj = x2c.read_json(RX.RX / "views.json")
    pres = vj.get("placebo_column_present") or {}
    have_sh = bool(dry) or bool(pres and all(pres.values()))
    blocks = RX.x_blocks(R, have_sh=have_sh)
    blocks["HM[X_M,sh - X_P2,sh](L2): the paired placebo line (supplement 1 item 6)"] = R.line({"S_g7sh": 1.0, "P2sh": -1.0}, None, seeded=False)
    blocks[K_DEV] = dev_block(R)
    kw = kat_worlds_vs(R)
    blk = {"sha256": x2c.sha256(MC.P2_CODE / "read_x.py"), "roles": {"read_s7 'S_g7' (candidate)": "X_M = W (+) XENC-M (15 fold matchers; CV: M_k's 3 seeds)",
                                                                       "read_s7 'S_g5' (reference)": f"X_P2 ({vj.get('reference')})",
                                                                       "extra": {"Xm_s<s>": "W + XENC-M M_k seed s", "P2m_s<s>": "W + S0r M_k seed s (X_P2's)",
                                                                                 "S_g7sh / P2sh": "X_M / X_P2 on the placebo evidence", "Wc": "W", "P0": "S_g5's archive"}},
           "sigma_floor": SIGMA_FLOOR_VS, "views": v, "dry": bool(dry), "dry_kind": kind, "placebo_column_used": have_sh, "blocks": blocks,
           "kat_worlds_N8": dict(kw, wiring="W := Wc (the candidate view's W column; the reference is X_P2 here)"),
           "stamped_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    d = blocks[K_DCV]
    if dry and kind == "s5":
        xw = {k: blocks[k] for k in (K_DCV, "d_cv per fold (report)", "HM[X - W](L2) (report)", "d_cv leave one of folds 1-4 out (report)", K_TIMS, K_NP,
                                     K_SH, "cells X - W (report)", "HM[X_M,sh - X_P2,sh](L2): the paired placebo line (supplement 1 item 6)", K_DEV)}
        nz = [(n, x) for n, x in RX.flat_numbers(xw)
              if x != 0.0 and not any(t in n for t in ("se_boot", "sigma", "SE", "instances", "boot95", "composition", "what"))]
        g = blocks["M4 guards against W (five-fold points)"]
        nz += [(f"M4/{k}", x) for k, gv in g.items() for x in [gv["P"][0]] if x != 0.0]
        wz = blocks["world (cv)"]
        nz += [(f"world/{c}/(X, P0) vs (W, P0)", wz[c]["(X, P0) vs (W, P0)"]["d"]) for c in wz if wz[c]["(X, P0) vs (W, P0)"]["d"] != 0.0]
        sig_floor = (d["sigma"] == SIGMA_FLOOR_VS and all(x == 0.0 for x in d["per_matcher_seed (X_M,s - X_P2,s)"]))
        blk["dry_x_nonzero"] = nz
        blk["dry_x_sigma_is_floor"] = bool(sig_floor)
        blk["dry_x_pass"] = bool(not nz and sig_floor and kw["pass"])
    elif dry:
        blk["sg_reference (X - ref = -D of the reference's reading)"] = RX.sg_reference(blocks)
        blk["dry_x_sigma_is_floor"] = bool(d["sigma"] == SIGMA_FLOOR_VS)
        blk["dry_x_pass"] = bool(kw["pass"] and blk["sg_reference (X - ref = -D of the reference's reading)"]["pass"] and blk["dry_x_sigma_is_floor"])
    blk["for_decide_vs_p2"] = for_decide(blocks, vs=True)
    r["read_x"] = blk
    r["xenc_m"] = {"sha256": x2c.sha256(__file__), "mode": "vs_p2", "reference": vj.get("reference"), "candview": str(RX.CANDVIEW),
                   "refview": str(RX.WVIEW), "refread": str(RX.WREAD), "read_dir": str(dirs(True)["READ"])}
    p.write_text(json.dumps(SR.strip(r), indent=1, default=float))
    if m.is_file():
        t = blocks[K_TIMS]
        dv = blocks[K_DEV]
        head = (f"> XENC-M 对 X_P2 读数接口（m_read.py {x2c.sha256(__file__)[:16]}…；read_x {blk['sha256'][:16]}… 的角色映射）：\"S_g7\" = X_M，"
                f"\"S_g5\" = X_P2（参照 {vj.get('reference')}）；D75 = HM[X_M − X_P2]。σ 下限 .0011·√(2/3)·√2 = {SIGMA_FLOOR_VS:.6f}。\n"
                f"> d_cv = HM[X_M − X_P2](L1) {d['point']:+.6f}，SE {d['SE']:.6f}（se_boot {d['se_boot']:.6f}，σ {d['sigma']:.6f}）；去 M_0 nested dev 组件 "
                f"{dv['point']:+.6f}（SE {dv['SE']:.6f}）；d_cv,tims {t['point']:+.6f}（SE {t['SE']:.6f}）；世界模型已知答案 {kw['pass']}"
                + (f"；空跑：{blk.get('dry_x_pass')}" if dry else "") + "。\n\n")
        m.write_text(head + m.read_text())
    return blk


_STAMP = RX.stamp
_MAKE_DRY_X = RX.make_dry_x


def stamp_m(od, dry, kind):
    """read_x.stamp (unchanged), then the XENC-M blocks: the dev-excluded d_cv and for_decide (both d_cv versions)."""
    blk = _STAMP(od, dry, kind)
    p = Path(od) / "read.json"
    r = json.loads(p.read_text())
    R = RX.CAPTURED[-1]
    extra = {K_DEV: dev_block(R)}
    blocks = dict(blk["blocks"])
    blocks.update(extra)
    xb = {"sha256": x2c.sha256(__file__), "mode": "vs_w", "read_x_sha256": x2c.sha256(MC.P2_CODE / "read_x.py"),
          "roles": {"read_x 'X' (read_s7 'S_g7')": "X_M = W (+) XENC-M (15 fold matchers m/models; CV: M_k's 3 seeds)",
                    "read_x 'W' (read_s7 'S_g5')": "W = S_g6' alias on (as for P2)", "P0": "S_g5's archive (as for P2)",
                    "Xm_s<s>": "W + XENC-M M_k seed s alone (A'_P on the gate)", "S_g7sh": "X_M on P2's placebo evidence"},
          "blocks": SR.strip(extra), "for_decide": for_decide(blocks, vs=False), "candview": str(RX.CANDVIEW), "wview": str(RX.WVIEW),
          "read_dir": str(dirs(False)["READ"])}
    if dry and kind == "s5":
        dv = extra[K_DEV]
        xb["dry_pass"] = bool(dv["point"] == 0.0 and all(h == 0.0 for h in dv["halves_dm_cold"]) and dv["sigma"] == SR.SIGMA_FLOOR
                              and all(x == 0.0 for x in dv["per_matcher_seed (X_s - W)"]))
    elif dry:
        xb["dry_pass"] = bool(math.isfinite(extra[K_DEV]["point"]) and extra[K_DEV]["what"]["L1 instances removed"] > 0)
    r["xenc_m"] = xb
    p.write_text(json.dumps(SR.strip(r), indent=1, default=float))
    m = Path(od) / "read.md"
    dv = extra[K_DEV]
    if dry and not xb.get("dry_pass"):
        blk = dict(blk, dry_x_pass=False)
    if m.is_file():
        m.write_text(f"> XENC-M 读数接口（m_read.py {xb['sha256'][:16]}…）：\"X\" = X_M = W ⊕ XENC-M。去掉 M_0 nested dev 组件的 d_cv(L1) "
                     f"{dv['point']:+.6f}（SE {dv['SE']:.6f}；去掉 {dv['what']['L1 instances removed']:,} 个 L1 实例 / {dv['what']['their components (reader)']:,} 个组件）。\n"
                     + m.read_text())
    return blk


def for_decide(blocks, vs):
    """The CV inputs of the lines: the combined estimator in both d_cv versions (R22 supplement 1 item 4), T_tims / T_NP's CV parts
    (R20 supplement 8 ruling 2: T_NP takes the is_np block with SE = sqrt(se_boot^2 + sigma^2), sigma = d_cv's), the halves, the placebo
    line, the world's cv part (P2's keys; for vs-p2 the paired placebo line too)."""
    d, dv, t, npb = blocks[K_DCV], blocks[K_DEV], blocks[K_TIMS], blocks[K_NP]
    fd = {"d_cv (L1, folds 1-4)": {"point": d["point"], "SE": d["SE"], "se_boot": d["se_boot"], "sigma": d["sigma"], "halves_dm_cold": d["halves_dm_cold"]},
          "d_cv without M_0 nested-dev components (L1)": {"point": dv["point"], "SE": dv["SE"], "se_boot": dv["se_boot"], "sigma": dv["sigma"],
                                                          "halves_dm_cold": dv["halves_dm_cold"]},
          "d_cv,tims (T_tims CV part)": {"point": t["point"], "SE": t["SE"], "se_boot": t["se_boot"]},
          "d_cv,tims,NP (T_NP CV part)": {"point": npb["point"], "se_boot": npb["se_boot"], "SE": math.sqrt(npb["se_boot"] ** 2 + d["sigma"] ** 2)},
          "placebo (L2) point": blocks[K_SH].get("point"),
          "world cv cold (X, P0) vs (ref, P0)": blocks["world (cv)"]["cold"]["(X, P0) vs (W, P0)"]["d"]}
    if vs:
        ps = blocks["HM[X_M,sh - X_P2,sh](L2): the paired placebo line (supplement 1 item 6)"]
        fd["paired placebo HM[X_M,sh - X_P2,sh](L2)"] = {"point": ps["point"], "se_boot": ps["se_boot"],
                                                          "SE with sigma (report)": math.sqrt(ps["se_boot"] ** 2 + d["sigma"] ** 2)}
    return fd


# ---------------------------------------------------------------------------------------------------------------- the combination
def _combined_g7():
    if x2c.sha256(COMBINED_G7) != COMBINED_G7_SHA:
        raise SystemExit(f"{COMBINED_G7} differs from the registered combined_g7.py")
    spec = importlib.util.spec_from_file_location("combined_g7_registered", COMBINED_G7)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def combine_both(cv_read, ext_fd, vs):
    """R14 supplement 1 (combined_g7.combine, registered) in both d_cv versions; both must pass (R22 supplement 1 item 4). vs-p2 adds
    supplement 1 item 4's d_ext(X' - X_P2) >= -SE_ext (= combine's own non-inferiority) and T_NP(X' - X_P2) >= -SE_NP, and the item-6
    paired differences in SE units (for the P2-fail branch)."""
    CG = _combined_g7()
    fd = (cv_read.get("read_x") or {}).get("for_decide_vs_p2") if vs else (cv_read.get("xenc_m") or {}).get("for_decide")
    if not fd:
        raise SystemExit("the CV reading carries no for_decide block of this mode")
    out = {"mode": "vs_p2" if vs else "vs_w", "cv_dry": cv_read.get("dry"), "combined_g7_sha256": x2c.sha256(COMBINED_G7)}
    for name in ("d_cv (L1, folds 1-4)", "d_cv without M_0 nested-dev components (L1)"):
        out[f"combined: {name}"] = CG.combine(fd[name]["point"], fd[name]["SE"], ext_fd.get("d_ext"), ext_fd.get("se_ext"))
    out["combined estimator passes in both versions"] = bool(all(out[f"combined: {n}"]["pass"] for n in ("d_cv (L1, folds 1-4)", "d_cv without M_0 nested-dev components (L1)")))
    rtn = CG.combine(fd["d_cv,tims,NP (T_NP CV part)"]["point"], fd["d_cv,tims,NP (T_NP CV part)"]["SE"], ext_fd.get("d_myco"), ext_fd.get("se_myco"))
    rtt = CG.combine(fd["d_cv,tims (T_tims CV part)"]["point"], fd["d_cv,tims (T_tims CV part)"]["SE"], ext_fd.get("d_ext_tims"), ext_fd.get("se_ext_tims"))
    out["T_NP"] = {"T": rtn.get("T"), "SE": rtn.get("SE_T"), "inputs": rtn.get("inputs"), "input_problems": rtn.get("input_problems")}
    out["T_tims"] = {"T": rtt.get("T"), "SE": rtt.get("SE_T"), "inputs": rtt.get("inputs"), "input_problems": rtt.get("input_problems")}
    if vs:
        tn = out["T_NP"]
        out["(ii) T_NP(X' - X_P2) >= -SE_NP"] = bool(tn["T"] is not None and tn["T"] >= -tn["SE"])
        out["(ii) d_ext(X' - X_P2) >= -SE_ext (= combine's ext_noninferior)"] = out["combined: d_cv (L1, folds 1-4)"].get("ext_noninferior")
        z = {}
        for n, rec in (("combined (full d_cv)", out["combined: d_cv (L1, folds 1-4)"]), ("combined (dev-excluded d_cv)", out["combined: d_cv without M_0 nested-dev components (L1)"])):
            z[n] = None if rec.get("T") is None else rec["T"] / rec["SE_T"]
        for n, k_, se_k in (("d_ext", "d_ext", "se_ext"), ("T_tims external part", "d_ext_tims", "se_ext_tims"), ("MycoMSBase", "d_myco", "se_myco")):
            v, se = ext_fd.get(k_), ext_fd.get(se_k)
            z[n] = None if not (isinstance(v, (int, float)) and isinstance(se, (int, float)) and se > 0) else v / se
        z["T_tims"] = None if out["T_tims"]["T"] is None else out["T_tims"]["T"] / out["T_tims"]["SE"]
        z["T_NP"] = None if tn["T"] is None else tn["T"] / tn["SE"]
        ps = fd.get("paired placebo HM[X_M,sh - X_P2,sh](L2)") or {}
        z["placebo (paired; passing direction is negative)"] = None if not ps.get("se_boot") else ps["point"] / ps["se_boot"]
        out["supplement 1 item 6: paired differences in paired-SE units (X' - X_P2; >= +1 needed toward passing)"] = z
        out["(ii) pass = combined (both versions) and T_NP(X' - X_P2) >= -SE_NP"] = bool(out["combined estimator passes in both versions"]
                                                                                         and out["(ii) T_NP(X' - X_P2) >= -SE_NP"])
    return out


# ---------------------------------------------------------------------------------------------------------------- wiring
def configure(vs):
    STATE["vs"] = bool(vs)
    d = dirs(vs)
    RX.RX, RX.CANDVIEW, RX.WVIEW, RX.WREAD = d["RX"], d["CANDVIEW"], d["WVIEW"], d["WREAD"]
    x2c.BUILD, x2c.MODELS = MC.BUILD, MC.MODELS
    RX.Run = RunM
    RX.model_shas = model_shas_m
    RX.registration_check_x = registration_check_m
    RX.gate_records_x = gate_records_m
    if not vs:
        RX.stamp = stamp_m
        return
    RS7.S7_COLS = RS7.S7_COLS + VS_COLS
    RS7.SEEN_S7 = RS7.SEEN_S7 + VS_COLS
    for g, c in VS_GROUPS.items():
        RS7.GATED[g] = (c, "A_P")
        RS7.SEEN_GATED[g] = (c, "A_P")
    RX.line_x = line_vs
    RX.view_ok = view_ok_vs
    RX.stamp = stamp_vs
    RX.make_dry_x = make_dry_vs
    orig_install = RX.install

    def install_vs(run):
        orig_install(run)
        RS7.s5_source = s5_source_vs
        RS7.s5_reading = s5_reading_vs
    RX.install = install_vs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=True)
    ap.add_argument("--vs-p2", action="store_true")
    ap.add_argument("--ref", help="--vs-p2 --make-views: p2 (formal) | w (dry) | fake:<a vs-W dry run directory> (KAT-REF)")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--cv")
    ap.add_argument("--ext")
    ap.add_argument("--combine-out")
    a, rest = ap.parse_known_args()
    if a.combine:
        cv = json.loads(Path(a.cv).read_text())
        ext = json.loads(Path(a.ext).read_text())
        ext_fd = ext.get("for_decide_vs_p2" if a.vs_p2 else "for_decide") or ext
        out = combine_both(cv, ext_fd, a.vs_p2)
        print(json.dumps(out, indent=1, default=float))
        if a.combine_out:
            Path(a.combine_out).write_text(json.dumps(out, indent=1, default=float))
        return
    configure(a.vs_p2)
    if a.vs_p2 and "--make-views" in rest:
        i = rest.index("--cand") if "--cand" in rest else -1
        if i < 0 or not a.ref:
            raise SystemExit("--vs-p2 --make-views needs --cand <dir> and --ref p2|w|fake:<dir>")
        make_views_vs(rest[i + 1], a.ref)
        return
    formal = not any(x in rest for x in ("--dry", "--make-dry", "--make-views", "--oracle-check"))
    if formal:
        MC.before_read_deadline("the XENC-M CV reading" + (" against X_P2" if a.vs_p2 else ""))
    if a.vs_p2 and formal:
        vj = x2c.read_json(RX.RX / "views.json")
        if vj.get("reference") != "p2":
            raise SystemExit("the formal vs-p2 reading reads P2's real views (--make-views --ref p2)")
    sys.argv = [sys.argv[0]] + rest
    RX.main()


if __name__ == "__main__":
    main()
