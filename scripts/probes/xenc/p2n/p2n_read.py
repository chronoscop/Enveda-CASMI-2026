#!/usr/bin/env python
"""XENC P2' CV reading interface (TUNE registration appendix R23; R20 supplements 7-9 and R22 supplement 1 for the lines). P2's reader
scripts/probes/xenc/p2/read_x.py (sha256 5fba6859..., R20 supplement 8) imported UNCHANGED (it imports read_s7 unchanged and patches it
as for P2) and run with p3/p3a_read.py's role mapping, X := X_P2' = W (+) the masked S0r, plus this file's blocks on the same Reader
after read_s7's O_EXCL start marker (runs/probes/xenc/p2n/read/read.started; nothing of X_P2' is computed before it):
  read_x "X" (read_s7 "S_g7")  := X_P2': p2n/read_x/candview, made by read_x.make_views from p2n_ranks.py's tables (p2n/build; stand-in
                                  tables under p2n/dry for the rehearsals) - plus X_P2's columns from P2's real X tables
                                  runs/probes/xenc/p2/build (ranks.json mode real; every file = the source P2's formal reading's views
                                  recorded, p2/read_x/views.json): rank_A_XP2 (X_P2), rank_A_XP2m_s<s> (W + M_{k,s} of P2 alone) and
                                  rank_A_XP2sh (X_P2 on the placebo evidence), gated as X is (A'_P on s* >= .8): Reader names "XP2",
                                  "XP2m_s<s>", "XP2sh"
  read_x "W" (read_s7 "S_g5")  := W = S_g6' alias on, as for P2 (p2n/read_x/wview, wread.json)
  P0                           := S_g5's archive (as for P2)
  the 15 matchers              := runs/probes/xenc/p2n/models/f<k>_s<s>/model.pt (TRAIN_DONE, train_record.json, training mask audits)
  the reading's directory      := runs/probes/xenc/p2n/read; dry runs, gates and KAT-XP2 under runs/probes/xenc/p2n/read_x
Rebound in read_x's namespace (nothing else): RX, CANDVIEW, WVIEW, WREAD; Run; model_shas; registration_check_x (P2' files, the 15 P2'
model.pt, appendix R23, plus P2's reader files and P2's 15 matchers); gate_records_x (P2's shared input records + P2' training / mask /
build / dry / KAT records); cand_frame (+ X_P2's columns); make_views (+ the X_P2 source record in views.json "p2n"); make_dry_x (+ X_P2's
dry columns); stamp (+ this file's blocks in read.json "p2n" and a head in read.md); in x2c (this process): BUILD := p2n/build, MODELS :=
p2n/models. In read_s7's namespace: S7_COLS / SEEN_S7 += X_P2's columns, GATED / SEEN_GATED += their gated names; claim_started :=
the same O_EXCL marker, refused outside p2n/read and after R23's CV start line 12-10 18:00 AZ (2026-12-11T01:00:00Z).
This file's blocks (statistics, lines and refusals of read_x / read_s7 unchanged):
  R23 (a)  B timsTOF NP raw (five-fold point, n 249): X_P2' - X_P2 = mean over the 249 instances of RR(X_P2') - RR(X_P2) (raw weights =
           1: read_s7's cell "B timsTOF NP raw"); SE: the 249 instances clustered by base query (qidx_base), 2,000 cluster-bootstrap
           means, numpy default_rng(0).integers(0, G, (2000, G)); SE_a = max(SD (ddof 1), (q97.5 - q2.5) / 3.92) (the readers' se_boot
           rule; SD alone and the analytic clustered SE reported); line: point >= +1 SE_a.
  R23 (b)  the statistic lines with W := X_P2 (R22 supplement 1 item 6: "the same reader with W replaced by X_P2"): read_x.x_blocks run
           with its reference name WN := "XP2" (d_cv and its SE (se_boot, sigma = read_x's formula with X_s - X_P2), halves, per fold,
           L2, leave-one-out, M4 cells, d_cv,tims and d_cv,tims,NP (the CV parts of T_tims and T_NP), worlds, XENC-U zeros), plus: sigma
           with paired matcher seeds (R22-g: max(.0011 sqrt(2/3) sqrt 2, SD_s(HM[X'_s - X_P2,s]) / sqrt 3)) and the SE with it; the
           placebo line's paired statistic HM[X'sh - X_P2sh](L2) (= HM[X'sh - W] - HM[X_P2sh - W]); the external parts come from the
           external pairing (p2n_ext_pair.py).
  premise  (report only, R23) X_P2' - X_P2 on B timsTOF NP raw, TNP, d_cv,tims,NP and d_cv, with X_P2' - W and X_P2 - W on the same
           Reader for reference.
Modes (read_x's, plus --kat-xp2):
  --make-views --cand <dir>   candview (+ X_P2 columns), wview, wread -> p2n/read_x
  --make-dry <dir> --from build|s5   read_x's dry tables + X_P2's dry columns: s5 (X := W): X_P2 := W (every X - W and X - X_P2 number
                              exactly 0); sg (X := S_g): X_P2 := W (every X - X_P2 number = read_x's X - W number exactly)
  --dry --kind sg|s5 --ranks <dir> --out <dir>   read_x's dry run + this file's blocks and their dry expectations
  --kat-xp2 --cand <dir>      X-free KAT of the X_P2 wiring: a private view (p2n/read_x/kat_xp2) from a zero stand-in's tables (X' = W)
                              + X_P2's real columns; every vs-X_P2 number = minus P2's formal reading (p2/read/read.json 2278ece5...,
                              R20 supplement 10; <= 1e-12) -> p2n/read_x/kat_xp2/kat_xp2.json
  (no mode)                   the formal reading, once (refuses unless the registration carries this file's, p2n_ranks.py's,
                              p2n_train.py's, p2n_c.py's, p2n_stats.py's and P2's reader files' sha256, the 15 P2' model.pt sha256, P2's
                              15 matchers and appendix R23, and every P2 / P2' record passes; refused after 12-10 18:00 AZ)

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/p2n/p2n_read.py --make-views --cand runs/probes/xenc/p2n/build
    .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/p2n/p2n_read.py
"""
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2n_c  # noqa: E402
import p2n_stats  # noqa: E402

import x2c  # noqa: E402

p2n_c.check_p2_file("read_x.py")
P2_BUILD = x2c.BUILD                     # P2's real X tables (captured before x2c is rebound below)
P2_MODELS = x2c.MODELS
P2_READ = x2c.P2 / "read" / "read.json"
P2_READ_SHA = "2278ece5cd6651dbca6ac23bba65e785412092af604363efb97b81b1a947ef34"      # R20 supplement 10
P2_VIEWS = x2c.P2 / "read_x" / "views.json"
import read_x as RX  # noqa: E402

if Path(RX.__file__).resolve() != (p2n_c.P2_CODE / "read_x.py").resolve():
    raise SystemExit(f"imported another read_x: {RX.__file__}")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RS7, SR = RX.RS7, RX.SR
X, WN, P0 = RX.X, RX.WN, RX.P0
XP2 = "XP2"
XP2_COLS = ["A_XP2", "A_XP2sh"] + [f"A_XP2m_s{s}" for s in range(3)]
XP2_GATED = {XP2: ("A_XP2", "A_P"), "XP2sh": ("A_XP2sh", "A_P"), **{f"XP2m_s{s}": (f"A_XP2m_s{s}", "A_P") for s in range(3)}}
if "A_XP2" not in RS7.S7_COLS:
    RS7.S7_COLS = RS7.S7_COLS + XP2_COLS
    RS7.SEEN_S7 = RS7.SEEN_S7 + XP2_COLS
RS7.GATED.update(XP2_GATED)
RS7.SEEN_GATED.update(XP2_GATED)
TOL = 1e-12
A_REPS, A_SEED, A_VIEW = 2000, 0, "B timsTOF NP"
SIGMA_FLOOR_PAIRED = SR.SIGMA_FLOOR * math.sqrt(2)

P2NR = p2n_c.READX
RX.RX, RX.CANDVIEW, RX.WVIEW, RX.WREAD = P2NR, P2NR / "candview", P2NR / "wview", P2NR / "wread.json"
x2c.BUILD = p2n_c.BUILD
x2c.MODELS = p2n_c.MODELS
KAT_XP2 = P2NR / "kat_xp2"
CV_READ_START_DEADLINE_UTC = "2026-12-11T01:00:00Z"     # R23: the CV reading starts by 12-10 18:00 AZ (past it, P2' is closed)
K_DCV = "d_cv = HM[X - W](L1, folds 1-4)"
K_TIMS = "d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"
K_NP = "d_cv,tims,NP: is_np instances only (report only)"
K_M4 = "M4 guards against W (five-fold points)"
K_SH = "HM[Xsh - W](L2) (placebo)"
K_VS = "R23 (b): read_x.x_blocks with W := X_P2 (R22 supplement 1 item 6; every 'W' in the keys reads X_P2)"
K_A = "R23 (a): B timsTOF NP raw, X_P2' - X_P2 (five folds, n 249; base-query cluster bootstrap 2,000, seed 0)"
K_B = "R23 (b): CV inputs of the statistic lines against X_P2"
K_PRE = "premise check (report only, R23): X_P2' - X_P2 on the timsTOF NP cells and d_cv"


class Run2n(RX.Run):
    """read_s7's context for P2': build = the P2' candview, the reading under p2n/read, dry runs and gates under p2n/read_x."""

    def __init__(self):
        super().__init__()
        self.root, self.build = P2NR, RX.CANDVIEW
        self.read, self.dry, self.gates = p2n_c.READ, P2NR / "dry", P2NR / "gates"


# ---------------------------------------------------------------------------------------------------------------- X_P2's columns
_XP2_TABLES = {}


def xp2_sources_check():
    """X_P2's columns come from P2's real build tables, the very files P2's formal reading's views recorded (p2/read_x/views.json)."""
    b = x2c.read_json(P2_BUILD / "ranks.json")
    v = x2c.read_json(P2_VIEWS)
    files = {}
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            files[f] = [x2c.sha256(P2_BUILD / f), v["sources"].get(f"cand/{f}")]
    rec = {"p2_build": str(P2_BUILD), "ranks_json_sha256": x2c.sha256(P2_BUILD / "ranks.json"), "mode": b.get("mode"), "pass": b.get("pass"),
           "placebo": b.get("placebo"), "p2_views_cand_from": v.get("cand_from"), "p2_views_cand_mode": (v.get("cand_record") or {}).get("mode"),
           "p2_views_cand_record_sha256": (v.get("cand_record") or {}).get("sha256"), "files_equal_p2_reading_sources": {f: a == b_ for f, (a, b_) in files.items()},
           "files_sha256": {f: a for f, (a, _) in files.items()}, "p2_read_json_sha256": x2c.sha256(P2_READ)}
    rec["ok"] = bool(b.get("mode") == "real" and b.get("pass") is True and b.get("placebo") and all(rec["files_equal_p2_reading_sources"].values())
                     and Path(str(v.get("cand_from"))).resolve() == P2_BUILD.resolve() and rec["p2_views_cand_mode"] == "real"
                     and rec["p2_views_cand_record_sha256"] == rec["ranks_json_sha256"] and rec["p2_read_json_sha256"] == P2_READ_SHA)
    return rec


def xp2_table(part):
    if part not in _XP2_TABLES:
        t = pd.concat([pd.read_parquet(P2_BUILD / f"ranks_{part}_f{k}.parquet") for k in x2c.FOLDS], ignore_index=True)
        if t.qidx.duplicated().any():
            raise SystemExit(f"P2's {part} tables: duplicated qidx")
        _XP2_TABLES[part] = t.set_index("qidx")
    return _XP2_TABLES[part]


def add_xp2_columns(o, part):
    t = xp2_table(part)
    idx = t.index.get_indexer(o.qidx.to_numpy())
    if (idx < 0).any() or not np.array_equal(t.fold.to_numpy()[idx], o.fold.to_numpy()):
        raise SystemExit(f"X_P2's {part} rows do not cover the candidate's (or another fold)")
    o["rank_A_XP2"] = t.rank_A_X.to_numpy(np.int64)[idx]
    o["rank_A_XP2sh"] = t.rank_A_Xsh.to_numpy(np.int64)[idx]
    for s in range(3):
        o[f"rank_A_XP2m_s{s}"] = (t.rank_A_X if part == "seen" else t[f"rank_A_X_s{s}"]).to_numpy(np.int64)[idx]
    return o


_cand_frame = RX.cand_frame


def cand_frame_p2n(c, p0, part):
    """read_x.cand_frame (unchanged) + X_P2's columns (P2's real X tables, by qidx; seen: P2's seen rows, = W)."""
    return add_xp2_columns(_cand_frame(c, p0, part), part)


_make_views = RX.make_views


def make_views_p2n(cand_dir):
    chk = xp2_sources_check()
    if not chk["ok"]:
        raise SystemExit(f"X_P2's source tables are not P2's real X tables of its formal reading: {chk}")
    _make_views(cand_dir)
    v = x2c.read_json(RX.RX / "views.json")
    v["p2n"] = {"xp2_columns": XP2_COLS, "xp2_sources": chk, "p2n_read_sha256": x2c.sha256(__file__), "made_utc": p2n_c.utc()}
    x2c.write_json(RX.RX / "views.json", v)


_make_dry_x = RX.make_dry_x


def make_dry_p2n(out_dir, src):
    """read_x.make_dry_x, then X_P2's dry columns: s5 (X := W): X_P2 := the dry S_g7 column (= W); sg (X := S_g): X_P2 := W (the W
    view's A_S5 column), so X - X_P2 = X - W exactly."""
    _make_dry_x(out_dir, src)
    out_dir = Path(out_dir)
    md = json.loads((out_dir / "make_dry.json").read_text())
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            t = pd.read_parquet(out_dir / f)
            if src == "s5":
                v = t.rank_A_S7.to_numpy(np.int64)
            else:
                w = pd.read_parquet(RX.WVIEW / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5
                if not t.qidx.isin(w.index).all():
                    raise SystemExit(f"{f}: W view rows do not cover the dry table")
                v = w.reindex(t.qidx).to_numpy(np.int64)
            for c in XP2_COLS:
                t[f"rank_{c}"] = v
            t.to_parquet(out_dir / f, index=False)
            md["files"][f] = x2c.sha256(out_dir / f)
    md["p2n_extra_columns"] = {f"rank_{c}": ("the dry S_g7 column (= W)" if src == "s5" else "W (the W view's rank_A_S5)") for c in XP2_COLS}
    (out_dir / "make_dry.json").write_text(json.dumps(md, indent=1))


# ---------------------------------------------------------------------------------------------------------------- this file's blocks
def r23a(R, new=X, ref=XP2, reps=A_REPS, seed=A_SEED):
    """R23 (a): mean of RR(new) - RR(ref) over the 249 'B timsTOF NP' instances (raw weights), SE by the base-query cluster bootstrap
    (p2n_stats.cluster_boot_mean: 2,000 draws, seed 0; SE_a = max(SD, (q97.5 - q2.5) / 3.92)); line point >= +1 SE_a."""
    m = R.masks[A_VIEW]
    d = R.combo({new: 1.0, ref: -1.0})[m]
    cb = p2n_stats.cluster_boot_mean(d, R.res.qidx_base.to_numpy()[m], reps, seed)
    point, se = cb["point"], cb["SE"]
    cell = R.cell({new: 1.0, ref: -1.0}, A_VIEW, "raw")
    return {"n": cb["n"], "bases (clusters)": cb["clusters"], "point": point, "line": "point >= +1 SE_a", "SE_a = max(SD, (q97.5 - q2.5) / 3.92)": se,
            "pass": bool(point >= se), "boot": {"reps": reps, "seed": seed, "cluster": "qidx_base", "SD (ddof 1)": cb["SD (ddof 1)"],
                                                "boot95": cb["boot95"], "se_width (q97.5 - q2.5) / 3.92": cb["se_width (q97.5 - q2.5) / 3.92"]},
            "report: line with SE = SD alone": bool(point >= cb["SD (ddof 1)"]), "report: analytic base-clustered SE": cb["analytic clustered SE (report)"],
            "report: read_s7's cell (component bootstrap) [point, 2.5%, 97.5%]": cell,
            "point equals read_s7's cell point (<= 1e-12)": bool(abs(cell[0] - point) <= TOL),
            "up / down / equal (instances)": [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())]}


def vs_xp2_blocks(R, have_sh):
    """read_x.x_blocks with its reference WN := 'XP2' (the same functions, the same Reader and draws)."""
    saved = RX.WN
    RX.WN = XP2
    try:
        return RX.x_blocks(R, have_sh)
    finally:
        RX.WN = saved


def sigma_paired(R, sub):
    per = [R.hm({f"Xm_s{s}": 1.0, f"XP2m_s{s}": -1.0}, sub)[0] for s in range(3)]
    return max(SIGMA_FLOOR_PAIRED, float(np.std(per, ddof=1)) / math.sqrt(3)), per


def b_inputs(R, vs, have_sh):
    d, t, npb = vs[K_DCV], vs[K_TIMS], vs[K_NP]
    sig_p, per_p = sigma_paired(R, R.L1)
    se_np = npb["se_boot"]
    out = {"combined estimator, CV part (d_cv vs X_P2)": {
        "d_cv": d["point"], "se_boot": d["se_boot"], "boot95": d["boot95"], "halves_dm_cold": d["halves_dm_cold"],
        "sigma (read_x's formula, W := X_P2: SD_s HM[X'_s - X_P2] / sqrt 3, floor .0011 sqrt(2/3))": d["sigma"], "per seed (X'_s - X_P2)": d["per_matcher_seed (X_s - W)"],
        "SE_cv (read_x sigma)": d["SE"],
        "sigma (R22-g: SD_s HM[X'_s - X_P2,s] / sqrt 3, floor .0011 sqrt(2/3) sqrt 2)": sig_p, "per seed paired (X'_s - X_P2,s)": per_p,
        "SE_cv (R22-g sigma)": math.sqrt(d["se_boot"] ** 2 + sig_p ** 2)},
        "T_tims, CV part (d_cv,tims vs X_P2)": {"point": t["point"], "se_boot": t["se_boot"], "SE (read_x sigma)": t["SE"],
                                                "SE (R22-g sigma)": math.sqrt(t["se_boot"] ** 2 + sig_p ** 2), "instances": t["instances (L1, timsTOF)"]},
        "T_NP, CV part (d_cv,tims,NP vs X_P2; R20 supplement 8 ruling 2)": {
            "point": npb["point"], "se_boot": se_np, "boot95": npb["boot95"], "halves_dm_cold": npb["halves_dm_cold"],
            "SE (read_x sigma; decide_p2's T_NP rule)": math.sqrt(se_np ** 2 + d["sigma"] ** 2), "SE (R22-g sigma)": math.sqrt(se_np ** 2 + sig_p ** 2),
            "report: SE without sigma": se_np}}
    if have_sh:
        pl = R.line({"S_g7sh": 1.0, "XP2sh": -1.0}, None, seeded=False)
        out["placebo, five folds (paired): HM[X'sh - X_P2sh](L2) = HM[X'sh - W] - HM[X_P2sh - W]"] = {
            **pl, "direction toward passing": "negative (the line is HM[Xsh - W](L2) <= +.0010)"}
    else:
        out["placebo, five folds (paired)"] = {"absent": "no placebo column"}
    out["note"] = ("R22 supplement 1 item 6: for every statistic line P2 failed after its external reading, X_P2' - X_P2 on that line's "
                   "statistic >= 1 paired SE toward passing; the external parts (d_ext, T_tims / T_NP external, X4, X6) come from "
                   "p2n_ext_pair.py; the combination is the main session's (decide), not here. Two sigma variants are given: read_x's "
                   "formula literally with W := X_P2, and R22-g's paired-seed sigma (the larger SE is the conservative choice).")
    return out


def premise(R, vs, own, a):
    """Report only: X_P2' - X_P2 on the timsTOF NP cells and d_cv; X_P2' - W (read_x's own blocks) and X_P2 - W (same Reader)."""
    g, go = vs[K_M4], own[K_M4]
    dx2 = {XP2: 1.0, WN: -1.0}
    p2w_np = R.hm(dx2, R.L1 & (R.res.query_instrument.to_numpy() == "timstof") & R.res.is_np.to_numpy(bool))[0]
    return {"B timsTOF NP raw (n 249)": {"X_P2' - X_P2": g["B timsTOF NP raw"]["P"], "X_P2' - W": go["B timsTOF NP raw"]["P"],
                                         "X_P2 - W": R.cell(dx2, A_VIEW, "raw"), "R23 (a) SE_a": a["SE_a = max(SD, (q97.5 - q2.5) / 3.92)"]},
            "TNP": {"X_P2' - X_P2": g["TNP"]["P"], "X_P2' - W": go["TNP"]["P"], "X_P2 - W": SR.tnp(R, dx2, dx2)["point"]},
            "d_cv,tims,NP (L1)": {"X_P2' - X_P2": [vs[K_NP]["point"], *vs[K_NP]["boot95"]], "X_P2' - W": [own[K_NP]["point"], *own[K_NP]["boot95"]],
                                  "X_P2 - W": p2w_np},
            "d_cv (L1)": {"X_P2' - X_P2": [vs[K_DCV]["point"], *vs[K_DCV]["boot95"]], "X_P2' - W": [own[K_DCV]["point"], *own[K_DCV]["boot95"]],
                          "X_P2 - W": R.hm(dx2, R.L1)[0]},
            "note": "R23: report only; changes no line of P2' and nothing of XENC-M (R22-a)"}


def p2n_blocks(R, have_sh, own):
    vs = vs_xp2_blocks(R, have_sh)
    a = r23a(R)
    return {K_A: a, K_B: b_inputs(R, vs, have_sh), K_PRE: premise(R, vs, own, a), K_VS: vs}


def flat(x, path=""):
    yield from RX.flat_numbers(x, path)


def same_number(a, b):
    """Equal, or both NaN (JSON keeps NaN); a missing number is never equal."""
    if a is None or b is None:
        return False
    return bool(a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)))


def dry_expect(blocks, own, kind):
    """Both dry kinds set X_P2 := W, so read_x.x_blocks with WN := X_P2 must give read_x's own X - W blocks bit for bit (read_x's s5 check
    asserts their zeros). s5 (X := W): (a)'s point and every bootstrap value 0, the paired placebo 0, both sigmas at their floors.
    sg (X := S_g): (a)'s point = read_x's M4 'B timsTOF NP raw' point (<= 1e-12), the paired placebo = read_x's HM[Xsh - W](L2) exactly,
    sigma (R22-g) at its floor (X'_s = S_g and X_P2,s = W for every s)."""
    vs, a, b = blocks[K_VS], blocks[K_A], blocks[K_B]
    mine, theirs = dict(flat(vs)), dict(flat(own))
    diff = [(p, mine.get(p), theirs.get(p)) for p in sorted(set(mine) | set(theirs)) if not same_number(mine.get(p), theirs.get(p))]
    dc = b["combined estimator, CV part (d_cv vs X_P2)"]
    sig_lit = dc["sigma (read_x's formula, W := X_P2: SD_s HM[X'_s - X_P2] / sqrt 3, floor .0011 sqrt(2/3))"]
    sig_p = dc["sigma (R22-g: SD_s HM[X'_s - X_P2,s] / sqrt 3, floor .0011 sqrt(2/3) sqrt 2)"]
    pl = b.get("placebo, five folds (paired): HM[X'sh - X_P2sh](L2) = HM[X'sh - W] - HM[X_P2sh - W]", {})
    rec = {"numbers_compared": len(mine), "vs-X_P2 blocks = read_x's X - W blocks (differing)": diff[:50], "n_differing": len(diff),
           "sigma (R22-g) at its floor .0011 sqrt(2/3) sqrt 2": sig_p == SIGMA_FLOOR_PAIRED}
    ok = not diff and len(mine) > 100 and sig_p == SIGMA_FLOOR_PAIRED
    if kind == "s5":
        rec["(a) point, SD, boot95 exactly 0"] = [a["point"], a["boot"]["SD (ddof 1)"], a["boot"]["boot95"]]
        rec["paired placebo point exactly 0"] = pl.get("point")
        rec["sigma (read_x formula) at its floor"] = sig_lit == SR.SIGMA_FLOOR
        ok = ok and a["point"] == 0.0 and a["boot"]["SD (ddof 1)"] == 0.0 and a["boot"]["boot95"] == [0.0, 0.0] and pl.get("point") == 0.0 \
            and sig_lit == SR.SIGMA_FLOOR and dc["d_cv"] == 0.0
    else:
        cellp = own[K_M4]["B timsTOF NP raw"]["P"][0]
        rec["(a) point = read_x's M4 'B timsTOF NP raw' (<= 1e-12)"] = [a["point"], cellp]
        rec["paired placebo point = read_x's HM[Xsh - W](L2) point (exact)"] = [pl.get("point"), own[K_SH].get("point")]
        ok = ok and abs(a["point"] - cellp) <= TOL and pl.get("point") == own[K_SH].get("point")
    rec["pass"] = bool(ok)
    return rec


_stamp = RX.stamp


def stamp_p2n(od, dry, kind):
    blk = _stamp(od, dry, kind)
    p = Path(od) / "read.json"
    r = json.loads(p.read_text())
    R = RX.CAPTURED[-1]
    have_sh = bool(r["read_x"]["placebo_column_used"])
    own = r["read_x"]["blocks"]
    t0 = time.monotonic()
    blocks = p2n_blocks(R, have_sh, own)
    rec = {"sha256": x2c.sha256(__file__), "read_x_sha256": x2c.sha256(p2n_c.P2_CODE / "read_x.py"), "p2n_stats_sha256": x2c.sha256(HERE / "p2n_stats.py"),
           "roles": {"read_x 'X' (read_s7 'S_g7')": "X_P2' = W (+) the masked S0r (15 P2' fold matchers p2n/models; CV: M'_k's 3 seeds)",
                     "read_x 'W' (read_s7 'S_g5')": "W = S_g6' alias on (as for P2)", "P0": "S_g5's archive (as for P2)",
                     "XP2": "X_P2 = P2's X (p2/build, the tables of P2's formal reading)", "XP2m_s<s>": "W + M_{k,s} of P2 alone (A'_P on the gate)",
                     "XP2sh": "X_P2 on P2's placebo evidence", "Xm_s<s>": "W + M'_{k,s} alone", "S_g7sh": "X_P2' on P2's placebo evidence (masked)"},
           "mask": p2n_c.mask_record(), "candview": str(RX.CANDVIEW), "wview": str(RX.WVIEW), "read_dir": str(p2n_c.READ), "dry": bool(dry),
           "dry_kind": kind, "blocks": blocks, "seconds": round(time.monotonic() - t0, 1), "stamped_utc": p2n_c.utc()}
    if dry:
        rec["dry_expectations"] = dry_expect(blocks, own, kind)
        rec["dry_pass"] = bool(rec["dry_expectations"]["pass"])
        blk["dry_x_pass"] = bool(blk.get("dry_x_pass") and rec["dry_pass"])
    r["p2n"] = rec
    p.write_text(json.dumps(SR.strip(r), indent=1, default=float))
    m = Path(od) / "read.md"
    if m.is_file():
        a, b = blocks[K_A], blocks[K_B]
        dc = b["combined estimator, CV part (d_cv vs X_P2)"]
        head = (f"> XENC P2′ 读数接口（p2n_read.py {rec['sha256'][:16]}…；read_x.py 原样导入，角色：\"S_g7\" = X_P2′（W ⊕ 去仪器与碰撞能的 S0r），"
                f"\"S_g5\" = W；XP2 = P2 的 X）。\n"
                f"> R23 (a) B timsTOF NP raw X_P2′ − X_P2 = {a['point']:+.6f}（n {a['n']}，基查询 {a['bases (clusters)']} 个；SE_a {a['SE_a = max(SD, (q97.5 - q2.5) / 3.92)']:.6f}）"
                f" → 线 ≥ +1 SE_a：{a['pass']}。\n"
                f"> R23 (b) d_cv(X_P2′ − X_P2) {dc['d_cv']:+.6f}，SE（read_x σ）{dc['SE_cv (read_x sigma)']:.6f}，SE（R22-g σ）{dc['SE_cv (R22-g sigma)']:.6f}"
                + (f"；空跑（p2n）：{rec.get('dry_pass')}" if dry else "") + "。\n\n")
        m.write_text(head + m.read_text())
    x2c.log(f"p2n blocks: (a) {blocks[K_A]['point']:+.6f} vs SE_a {blocks[K_A]['SE_a = max(SD, (q97.5 - q2.5) / 3.92)']:.6f} -> {blocks[K_A]['pass']}"
            + (f"; dry {rec.get('dry_pass')}" if dry else ""))
    return blk


# ---------------------------------------------------------------------------------------------------------------- registration / gates
def model_shas_p2n():
    return p2n_c.model_shas()


def p2_model_shas():
    return {f"f{k}_s{s}": x2c.sha256(P2_MODELS / f"f{k}_s{s}" / "model.pt") for k in x2c.FOLDS for s in range(3)}


def registration_check_p2n():
    rec = RX.ORIG["registration_check"]()
    text = RS7.Q.REG.read_text()
    files = {"p2n_read.py": Path(__file__), "p2n_ranks.py": HERE / "p2n_ranks.py", "p2n_train.py": HERE / "p2n_train.py", "p2n_c.py": HERE / "p2n_c.py",
             "p2n_stats.py": HERE / "p2n_stats.py", "read_x.py (P2)": p2n_c.P2_CODE / "read_x.py", "x2_ranks.py (P2)": p2n_c.P2_CODE / "x2_ranks.py", "build_x.py (P2)": p2n_c.P2_CODE / "build_x.py",
             "x2_train.py (P2)": p2n_c.P2_CODE / "x2_train.py", "x2_pins.py (P2)": p2n_c.P2_CODE / "x2_pins.py", "x2_placebo.py (P2)": p2n_c.P2_CODE / "x2_placebo.py"}
    pins = {n: x2c.sha256(p) for n, p in files.items()}
    ms, p2ms = model_shas_p2n(), p2_model_shas()
    rec["appendix_R20"] = "## 附录 R20" in text
    rec["supplement_7"] = "## 附录 R20 补记 7" in text
    rec["appendix_R23"] = p2n_c.REG_MARK in text
    rec["p2n_pins"] = pins
    rec["p2n_pins_in_registration"] = {n: h in text for n, h in pins.items()}
    rec["p2n_matchers_in_registration"] = {n: bool(h and h in text) for n, h in ms.items()}
    rec["p2_matchers_in_registration (X_P2)"] = {n: bool(h and h in text) for n, h in p2ms.items()}
    rec["pass"] = bool(rec["pass"] and rec["appendix_R20"] and rec["supplement_7"] and rec["appendix_R23"]
                       and all(rec["p2n_pins_in_registration"].values()) and all(rec["p2n_matchers_in_registration"].values())
                       and all(rec["p2_matchers_in_registration (X_P2)"].values()))
    return rec


def gate_records_p2n(run, ranks):
    me = x2c.sha256(__file__)
    rp = RX._rec_pass
    ok_tr, _ = p2n_c.audits_ok(p2n_c.MODELS, "train")
    rec = {"KAT-W (p2/w/kat_w.json)": rp(x2c.W / "kat_w.json"),
           "KAT-2' lists (p2/base/base.json)": rp(x2c.BASE / "base.json"),
           "KAT-U pins main, supplement 7 (p2/base/pins.json)": RX._pins_ok(x2c.BASE),
           "KAT-U' pins cs, supplement 7 (p2/base_cs/pins.json)": RX._pins_ok(x2c.BASE_CS),
           "KAT-3' (p2/export/f<k>/kat3.json)": [rp(x2c.EXPORT / f"f{k}" / "kat3.json") for k in x2c.FOLDS],
           "placebo export (p2/export_sh/PLACEBO_DONE, placebo.json)": (x2c.EXPORT_SH / "PLACEBO_DONE").is_file() and rp(x2c.EXPORT_SH / "placebo.json"),
           "P2' TRAIN_DONE (p2n/models)": (p2n_c.MODELS / "TRAIN_DONE").is_file(), "P2' train_record": rp(p2n_c.MODELS / "train_record.json"),
           "P2' training mask audits (p2n/models/mask_audit_train_*)": ok_tr,
           "KAT-mask (p2n/kat/kat_mask.json)": rp(p2n_c.KAT / "kat_mask.json"),
           "KAT-e0 P2' with the placebo column (p2n/dry/standin_zero_sh/ranks.json)": rp(p2n_c.DRY / "standin_zero_sh/ranks.json", mode="zero"),
           "KAT-U P2' under random e, placebo too (p2n/dry/standin_random_sh/ranks.json)": rp(p2n_c.DRY / "standin_random_sh/ranks.json", mode="random"),
           "KAT-XP2 (p2n/read_x/kat_xp2/kat_xp2.json)": bool(rp(KAT_XP2 / "kat_xp2.json") and x2c.read_json(KAT_XP2 / "kat_xp2.json").get("p2n_read_sha256") == me)}
    b = x2c.read_json(p2n_c.BUILD / "ranks.json") if (p2n_c.BUILD / "ranks.json").is_file() else {}
    rec["X_P2' build (p2n/build/ranks.json)"] = {"mode": b.get("mode"), "pass": b.get("pass"), "placebo": b.get("placebo"), "matcher": b.get("matcher"),
                                                 "mask_audit": (b.get("mask_audit") or {}).get("pass")}
    ok_v, v = RX.view_ok()
    rec["views"] = v
    vj = x2c.read_json(RX.RX / "views.json") if (RX.RX / "views.json").is_file() else {}
    xs = xp2_sources_check()
    rec["X_P2 columns: P2's formal reading's real tables (now)"] = xs["ok"]
    rec["X_P2 columns: views.json p2n record = now"] = bool((vj.get("p2n") or {}).get("xp2_sources", {}).get("files_sha256") == xs["files_sha256"])
    rec["candview_from_real_build"] = bool(Path(v.get("cand_from", "")).resolve() == p2n_c.BUILD.resolve() and v.get("cand_mode") == "real")
    rec["candview_has_placebo_column"] = bool(all((vj.get("placebo_column_present") or {"": False}).values()))
    rec["candidate_dir_is_candview"] = Path(ranks).resolve() == RX.CANDVIEW.resolve()
    dry = {}
    for kind in ("sg", "s5"):
        p = run.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"), "read_s7_sha256_equal": d.get("reader_sha256") == RX.READ_S7_SHA,
                     "read_x_sha256_equal": (d.get("read_x") or {}).get("sha256") == p2n_c.P2_SHA["read_x.py"],
                     "x_blocks_dry_pass": (d.get("read_x") or {}).get("dry_x_pass"), "p2n_sha256_equal": (d.get("p2n") or {}).get("sha256") == me,
                     "p2n_dry_pass": (d.get("p2n") or {}).get("dry_pass"), "kind": d.get("dry_kind") == kind,
                     "made_from": md.get("from") == (str(RX.CANDVIEW) if kind == "sg" else str(RX.WVIEW))}
    rec["formal dry runs (p2n/read_x/dry)"] = dry
    rec["pass"] = bool(all(v_ for k_, v_ in rec.items() if isinstance(v_, bool)) and all(rec["KAT-3' (p2/export/f<k>/kat3.json)"])
                       and b.get("mode") == "real" and b.get("pass") is True and b.get("placebo") and (b.get("mask_audit") or {}).get("pass") is True
                       and ok_v and all(all(x for x in d_.values()) for d_ in dry.values()))
    return rec


# ---------------------------------------------------------------------------------------------------------------- KAT-XP2
def kat_xp2(cand_dir):
    """X-free: a private view from a zero stand-in's tables (X' = W) + X_P2's real columns; this file's vs-X_P2 numbers must be minus P2's
    formal reading (p2/read/read.json, R20 supplement 10) within 1e-12 - the X_P2 columns, their gating and the WN swap are P2's."""
    cand_dir = Path(cand_dir)
    crec = x2c.read_json(cand_dir / "ranks.json")
    if crec.get("mode") != "zero" or not crec.get("pass") or not crec.get("placebo"):
        raise SystemExit(f"{cand_dir}: not a passing zero stand-in build with the placebo column")
    if not RX.WVIEW.is_dir() or not RX.view_ok()[0]:
        raise SystemExit("run --make-views first (the W view)")
    if x2c.sha256(P2_READ) != P2_READ_SHA:
        raise SystemExit("P2's formal reading differs from R20 supplement 10")
    xs = xp2_sources_check()
    if not xs["ok"]:
        raise SystemExit(f"X_P2 sources: {xs}")
    cv = KAT_XP2 / "candview"
    cv.mkdir(parents=True, exist_ok=True)
    files = {}
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            c = pd.read_parquet(cand_dir / f)
            if part != "seen" and not (c.rank_A_X == c.rank_A_W).all():
                raise SystemExit(f"{f}: the stand-in's X' is not W")
            p0 = pd.read_parquet(RX.P0_BUILD / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5
            cand_frame_p2n(c, p0, part).to_parquet(cv / f, index=False)
            files[f] = x2c.sha256(cv / f)
    R = RS7.Reader7(str(RX.WVIEW), cv)
    p2r = json.loads(P2_READ.read_text())["read_x"]["blocks"]
    own = {K_M4: SR.guards_m4(R, {X: 1.0, WN: -1.0}, {X: 1.0, WN: -1.0}), K_NP: {"point": 0.0, "boot95": [0.0, 0.0]},
           K_DCV: {"point": 0.0, "boot95": [0.0, 0.0]}}
    blocks = p2n_blocks(R, True, own)
    vs, a, b = blocks[K_VS], blocks[K_A], blocks[K_B]
    pairs = []
    for key in (K_DCV, K_TIMS, K_NP):
        pairs.append((f"{key} point = -P2's", vs[key]["point"], -p2r[key]["point"]))
        pairs.append((f"{key} se_boot = P2's", vs[key]["se_boot"], p2r[key]["se_boot"]))
        pairs += [(f"{key} halves[{i}] = -P2's", vs[key]["halves_dm_cold"][i], -p2r[key]["halves_dm_cold"][i]) for i in range(2)]
    pairs.append(("L2 point = -P2's", vs["HM[X - W](L2) (report)"]["point"], -p2r["HM[X - W](L2) (report)"]["point"]))
    pairs.append(("L2 se_boot = P2's", vs["HM[X - W](L2) (report)"]["se_boot"], p2r["HM[X - W](L2) (report)"]["se_boot"]))
    pairs += [(f"per fold {f} = -P2's", vs["d_cv per fold (report)"][f], -p2r["d_cv per fold (report)"][str(f)]) for f in range(5)]
    pairs += [(f"lofo {f} = -P2's", vs["d_cv leave one of folds 1-4 out (report)"][f], -p2r["d_cv leave one of folds 1-4 out (report)"][str(f)]) for f in (1, 2, 3, 4)]
    pairs += [(f"M4 {n} = -P2's", vs[K_M4][n]["P"][0], -p2r[K_M4][n]["P"][0]) for n in p2r[K_M4]]
    pairs.append(("(a) point = -P2's M4 B timsTOF NP raw", a["point"], -p2r[K_M4]["B timsTOF NP raw"]["P"][0]))
    dc = b["combined estimator, CV part (d_cv vs X_P2)"]
    pairs += [(f"R22-g per seed {s} = -P2's per matcher seed", dc["per seed paired (X'_s - X_P2,s)"][s], -p2r[K_DCV]["per_matcher_seed (X_s - W)"][s]) for s in range(3)]
    pl = b["placebo, five folds (paired): HM[X'sh - X_P2sh](L2) = HM[X'sh - W] - HM[X_P2sh - W]"]
    pairs.append(("placebo paired point = -P2's HM[Xsh - W](L2)", pl["point"], -p2r[K_SH]["point"]))
    pairs.append(("placebo paired se_boot = P2's", pl["se_boot"], p2r[K_SH]["se_boot"]))
    wv, wp = vs["world (cv)"], p2r["world (cv)"]
    pairs += [(f"world {c} (X', P0) vs (X_P2, P0) d = -P2's (X, P0) vs (W, P0)", wv[c]["(X, P0) vs (W, P0)"]["d"], -wp[c]["(X, P0) vs (W, P0)"]["d"]) for c in ("cold", "dpm")]
    diffs = [[n, float(x), float(y), abs(float(x) - float(y))] for n, x, y in pairs]
    mx = max(d[3] for d in diffs)
    lit = dc["sigma (read_x's formula, W := X_P2: SD_s HM[X'_s - X_P2] / sqrt 3, floor .0011 sqrt(2/3))"]
    xu = vs["XENC-U exact zeros (A_e180, A_np stored rows, A_x, TNP's A_np^seen; non-zero = a bug)"]
    rec = {"cand_dir": str(cand_dir), "cand_record_sha256": x2c.sha256(cand_dir / "ranks.json"), "kat_candview": files, "xp2_sources": xs,
           "p2_read_json": str(P2_READ), "p2_read_json_sha256": x2c.sha256(P2_READ), "pairs": diffs, "max_abs_diff": mx,
           "over_tolerance": [d for d in diffs if d[3] > TOL], "sigma (read_x formula, W := X_P2) is the floor (X'_s = W for every s)": lit == SR.SIGMA_FLOOR,
           "XENC-U zeros of X' - X_P2": xu, "(a) block (P2's W - X_P2, for the record)": a, "p2n_read_sha256": x2c.sha256(__file__),
           "read_x_sha256": x2c.sha256(p2n_c.P2_CODE / "read_x.py"), "made_utc": p2n_c.utc()}
    rec["pass"] = bool(mx <= TOL and lit == SR.SIGMA_FLOOR and xu["pass"])
    x2c.write_json(KAT_XP2 / "kat_xp2.json", json.loads(json.dumps(SR.strip(rec), default=float)))
    x2c.log(f"KAT-XP2: {len(diffs)} pairs, max |diff| {mx:.3g} -> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


_claim_started = RS7.claim_started


def claim_started_p2n(od):
    """read_s7's O_EXCL start marker, only in p2n/read and only before R23's start line (looked at again right before the marker)."""
    if Path(od).resolve() != p2n_c.READ.resolve():
        raise SystemExit(f"{od}: the P2' reading's marker belongs in {p2n_c.READ}")
    if p2n_c.utc() > CV_READ_START_DEADLINE_UTC:
        raise SystemExit(f"past R23's CV reading start line {CV_READ_START_DEADLINE_UTC} (12-10 18:00 AZ): P2' is closed")
    return _claim_started(od)


RS7.claim_started = claim_started_p2n
RX.Run = Run2n
RX.model_shas = model_shas_p2n
RX.registration_check_x = registration_check_p2n
RX.gate_records_x = gate_records_p2n
RX.cand_frame = cand_frame_p2n
RX.make_views = make_views_p2n
RX.make_dry_x = make_dry_p2n
RX.stamp = stamp_p2n


def main():
    if "--kat-xp2" in sys.argv:
        i = sys.argv.index("--kat-xp2")
        rest = sys.argv[i + 1:]
        if len(rest) != 2 or rest[0] != "--cand":
            raise SystemExit("usage: p2n_read.py --kat-xp2 --cand <zero stand-in tables with the placebo column>")
        kat_xp2(rest[1])
        return
    formal = not any(a in sys.argv for a in ("--make-views", "--make-dry", "--dry", "--oracle-check", "-h", "--help"))
    if formal and p2n_c.utc() > CV_READ_START_DEADLINE_UTC:
        raise SystemExit(f"past R23's CV reading start line {CV_READ_START_DEADLINE_UTC} (12-10 18:00 AZ): P2' is closed")
    if "--oracle-check" in sys.argv:
        raise SystemExit("--oracle-check is P2's (x2_oracle.py tables); not a P2' mode")
    RX.main()


if __name__ == "__main__":
    main()
