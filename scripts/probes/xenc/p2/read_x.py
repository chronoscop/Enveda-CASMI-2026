#!/usr/bin/env python
"""XENC P2 CV reading interface (R20 supplement 5; design_p2.md 3.2; the lines and the reading itself are registered by the main session
in a later supplement, before any P2 reading). read_s8's recipe: S_g7's reader /root/wt-sg7/scripts/probes/sg7/read_s7.py (sha256
e56d91ce..., TUNE R14 supplement 3) imported UNCHANGED and run on role-mapped tables, then this file's own X-vs-W blocks on the same
Reader (same 2,000 component draws, same masks and weights).

Roles (read_s7's names):
  "S_g7" (candidate) := X      <p2>/read_x/candview: x2_ranks.py's tables (the real build p2/build, or for rehearsals a stand-in's)
                               with rank_A_X -> rank_A_S7, rank_A_X_s<s> -> rank_A_S7_s<s>, rank_Aoff_S7 := rank_Aoff_S6 (W's alias-off:
                               X exists only alias on, so read_s7's "alias off" item is a constant-0 report item), seen: rank_A_S7 :=
                               rank_A_X (= rank_A_W), rank_A_S7u := rank_A_Wu (A_S6u); S_g's columns as S_g6''s archive carries them;
                               two extra columns: rank_A_S7sh := rank_A_Xsh (the placebo-evidence X; absent -> recorded, no Xsh block)
                               and rank_A_P0 := S_g5's archive rank_A_S5 (P0, the partner in the A slot: runs/probes/ffadd/s2/build)
  "S_g5" (reference)  := W     <p2>/read_x/wview: S_g6''s archived build tables runs/probes/sg6/s2/build (= its build records, its
                               RANKS_DONE, its passed build gates) with A_S6* renamed A_S5*; W's reading := S_g6''s read.json
                               (runs/probes/sg6/s2/read/read.json eef5b55e..., read by read_s6 4cb8bd99...) with the keys "S_g6 - S_g)"
                               renamed "S_g5 - S_g)" -> <p2>/read_x/wread.json (values untouched); read_s7's D5 reference check then
                               reproduces W's own reading from the W view (<= 1e-12; design_p2 3.2's [待验])
So read_s7's "D" = HM[X - S_g] (section 3's six lines), "D75" / its combined block = HM[X - W] with read_s7's seed pairing (report
only: X_s is W + M_k seed s, not W's ranker seed s), world (X, B') vs (W, B') (report).
R20 supplement 7 (15:41 AZ) applies: the pins of every X table are the N2 rule (x2_pins.py: library view | restored A_x answer | train
structure of any fold other than the instance's answer); X's single-matcher-seed columns are separate gated names "Xm_s<s>" := (A_S7m_s<s>
off the gate, A'_P on it): rank_A_S7m_s<s> := rank_A_X_s<s> (W + M_k seed s alone; the gate-in and high-branch instances keep W's A'_P, as
X does), so sigma's per-seed differences HM[Xm_s - W] carry the matcher seeds only (read_s7's own S_g7_s<s> pairs A'_P seed s on the gate
and stays read_s7's report item). In the dry tables rank_A_S7m_s<s> := the dry S_g7 column (a zero matcher).
This file's own blocks (the P2 CV inputs; computed once, after read_s7's start marker, on read_s7's Reader):
  d_cv = HM[X - W](L1, folds 1-4); se_boot = max((q97.5 - q2.5) / 3.92, SD); sigma = max(.0011 sqrt(2/3), SD(HM[X_s - W](L1), s = 0..2)
  / sqrt 3) (X_s := W + M_k seed s alone); SE_cv = sqrt(se_boot^2 + sigma^2); the dm / cold halves (L1); per fold; L2; leave one of
  folds 1-4 out; M4 guards against W (five-fold points, s2_read.guards_m4); d_cv,tims = HM[X - W](L1) restricted to instances whose
  query instrument is timsTOF (read_p1's mask; C_strict on its true lists), with its se_boot and SE = sqrt(se_boot^2 + sigma^2);
  HM[Xsh - W](L2); cv world (FR prior, 20,000 worlds, seed 1; cold = dpm_rowkey; dpm report): (X, P0) vs (W, P0), the partner switch
  E[max(D_X, D_W)] - E[max(D_X, D_P0)], L4's W - P0 on A_np^seen (seen rows) and A_x (raw); report cells.
  d_cv,tims is the CV part of both T_tims and T_NP (supplement 7 N1; critique N1: the HM's B / B_pc masks exclude pc_only, so its
  timsTOF instances are enveda-np-examples plus a few non-pc_only enveda-180, with C_strict's timsTOF lists; A_e180 contributes 0 under
  XENC-U); its composition (X-free counts) is written with it; an NP-only variant (B / B_pc / C_strict restricted to is_np) is report only.
  Known answers in every mode (critique N8: every world wiring): world(new, old, partner) of the P2-9 line with (X, W, P0) := (S_g6', B',
  S_g5) and the partner-switch line with (X, W, P0) := (S_g5, S_g6', B') both reproduce R18 jia's cv cold dE of S_g6p
  (runs/probes/bslot/read1/read.json 4306976d..., candidates.S_g6p.dE.cold.cv.d; <= 1e-12), through the same functions as the lines.
Modes:
  --make-views --cand <dir>      candview from <dir> (x2_ranks.py's output), wview, wread (records read_x/views.json)
  --make-dry <dir> --from build|s5   read_s7's make_dry (S_g7 := S_g from candview's S_g columns, or := W from wview) plus the two
                                 extra columns (rank_A_S7sh := the dry S_g7 column; rank_A_P0 := S_g5's archive)
  --dry --kind sg|s5 --ranks <dir> --out <dir>   read_s7's dry run + this file's blocks (kind s5: every X - W number exactly 0 and
                                 sigma = the floor; kind sg: d_cv, its halves, se_boot, L2, the per-fold and leave-one-out numbers and the
                                 M4 points against W = minus W's own reading's D numbers (runs/probes/sg6/s2/read/read.json), <= 1e-12)
  --oracle-check <dir>           N1-U: read_s7's Reader on x2_oracle.py's oracle tables (own view p2/read_x/oracle), read_x's numbers ->
                                 p2/read_x/oracle/reader.json, compared with x2_oracle.py check's independent computation (<= 1e-12)
  (no mode)                      the formal reading, once: read_s7 (its own refusals and its O_EXCL start marker <p2>/read/read.started)
                                 + this file's blocks; refuses unless the registration carries this file's, x2_ranks.py's, build_x.py's,
                                 x2_train.py's and the 15 matchers' model.pt sha256 and every P2 record passed.

    .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/p2/read_x.py --make-views --cand runs/probes/xenc/p2/dry/standin_zero
    .venv/bin/python -I .../read_x.py --make-dry runs/probes/xenc/p2/read_x/dry/s5/ranks --from s5
    .venv/bin/python -I .../read_x.py --dry --kind s5 --ranks runs/probes/xenc/p2/read_x/dry/s5/ranks --out runs/probes/xenc/p2/read_x/dry/s5/out
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x2c  # noqa: E402

SG7_DIR = Path("/root/wt-sg7/scripts/probes/sg7")
READ_S7_SHA = "e56d91ce1f091636a024c98412ef14cd22979eb89aff17af089217bb050b9b25"
if x2c.sha256(SG7_DIR / "read_s7.py") != READ_S7_SHA:
    raise SystemExit("read_s7.py differs from its pinned sha256 (TUNE R14 supplement 3)")
sys.path.insert(0, str(SG7_DIR))
import read_s7 as RS7  # noqa: E402

if Path(RS7.__file__).resolve() != (SG7_DIR / "read_s7.py").resolve():
    raise SystemExit(f"imported another read_s7: {RS7.__file__}")
SR = RS7.SR
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = x2c.ROOT
RX = x2c.P2 / "read_x"
CANDVIEW, WVIEW, WREAD = RX / "candview", RX / "wview", RX / "wread.json"
W_SRC = {"name": "S_g6' (alias on)", "build": ROOT / "runs/probes/sg6/s2/build", "gates": ROOT / "runs/probes/sg6/s2/gates/build_gates.json",
         "ranks_done": ROOT / "runs/probes/sg6/s2/RANKS_DONE", "read": ROOT / "runs/probes/sg6/s2/read/read.json",
         "read_sha256": "eef5b55e8d0fd57f2a342e50169a2c08871f1c5276f3938747b9de57616b1dfb",
         "started": ROOT / "runs/probes/sg6/s2/read/read.started", "reader_sha": "4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310"}
P0_BUILD = ROOT / "runs/probes/ffadd/s2/build"          # S_g5's archived build tables (the A-slot partner P0; read_s7's own default S_g5)
R18_READ = ROOT / "runs/probes/bslot/read1/read.json"
R18_READ_SHA = "4306976d7c4e8721297c7392fb85533e0888ff9a505633af5fc0c2f11885a619"
TO_S5 = {"A_S6": "A_S5", "A_S6_s0": "A_S5_s0", "A_S6_s1": "A_S5_s1", "A_S6_s2": "A_S5_s2", "Aoff_S6": "Aoff_S5", "A_S6u": "A_S5u"}
XM = [f"A_S7m_s{s}" for s in range(3)]
EXTRA = ["A_S7sh", "A_P0"] + XM
X, WN, P0 = "S_g7", "S_g5", "P0"
ORIG = {"s5_source": RS7.s5_source, "s5_reading": RS7.s5_reading, "registration_check": RS7.registration_check}
CAPTURED = []
TOL = 1e-12


# ---- read_s7's namespace: two extra candidate columns (loaded with S_g7's, gated as S_g7 is)
RS7.S7_COLS = RS7.S7_COLS + EXTRA
RS7.SEEN_S7 = RS7.SEEN_S7 + EXTRA
RS7.GATED.update({"S_g7sh": ("A_S7sh", "A_P"), P0: ("A_P0", "A_P"), **{f"Xm_s{s}": (f"A_S7m_s{s}", "A_P") for s in range(3)}})
RS7.SEEN_GATED.update({"S_g7sh": ("A_S7sh", "A_P"), P0: ("A_P0", "A_P"), **{f"Xm_s{s}": (f"A_S7m_s{s}", "A_P") for s in range(3)}})


class CaptureReader(RS7.Reader7):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        CAPTURED.append(self)


RS7.Reader7 = CaptureReader


class Run:
    """The context read_s7.main sees."""

    def __init__(self):
        self.tag, self.root = "s2", RX
        self.build, self.read, self.dry, self.gates = CANDVIEW, x2c.P2 / "read", RX / "dry", RX / "gates"
        self.rankers = ROOT / "runs/probes/sg6/shm_snapshot/models/rankers"
        self.nets = ROOT / "runs/probes/sg6/shm_snapshot/models/nets"


def build_tables_sha(gates_path):
    b = x2c.read_json(gates_path) if Path(gates_path).is_file() else {}
    if b.get("pass") is not True or len(b.get("folds", {})) != 5:
        return None
    return {t: h for v in b["folds"].values() for t, h in v["tables_sha256"].items()}


def translate_reading(src, dst):
    def walk(x):
        if isinstance(x, dict):
            return {k.replace("S_g6 - S_g)", "S_g5 - S_g)"): walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    r = json.loads(Path(src).read_text())
    Path(dst).write_text(json.dumps(walk(r), indent=1))
    back = json.loads(Path(dst).read_text())
    return {"from": str(src), "from_sha256": x2c.sha256(src), "sha256": x2c.sha256(dst), "values_round_trip": walk(r) == back}


def cand_frame(c, p0, part):
    """read_s7's candidate view of one x2_ranks.py table: S_g's archived columns, S_g7 := X (seen: X = W), rank_Aoff_S7 := W's alias off,
    S_g7sh := X on the placebo evidence, P0 := S_g5's archive, S_g7m_s<s> := X with matcher seed s alone."""
    o = c[["qidx", "fold"] + (["high_branch"] if part == "cs" else [])].copy()
    sg_cols = [x for x in c.columns if x.startswith("rank_A_S") and not x.startswith("rank_A_S6") or x == "rank_Aoff_S"]
    for x in sg_cols:
        o[x] = c[x].to_numpy(np.int64)
    if part == "seen":
        o["rank_A_S7"] = c.rank_A_X.to_numpy(np.int64)
        o["rank_A_S7u"] = c.rank_A_Wu.to_numpy(np.int64)
    else:
        o["rank_A_S7"] = c.rank_A_X.to_numpy(np.int64)
        for s in range(3):
            o[f"rank_A_S7_s{s}"] = c[f"rank_A_X_s{s}"].to_numpy(np.int64)
        o["rank_Aoff_S7"] = c.rank_Aoff_S6.to_numpy(np.int64)
    o["rank_A_S7sh"] = (c.rank_A_Xsh if "rank_A_Xsh" in c.columns else c.rank_A_W).to_numpy(np.int64)
    o["rank_A_P0"] = p0.reindex(o.qidx).to_numpy(np.int64)
    for s in range(3):
        o[f"rank_A_S7m_s{s}"] = (c[f"rank_A_X_s{s}"] if part != "seen" else c.rank_A_X).to_numpy(np.int64)
    return o


def make_views(cand_dir):
    cand_dir = Path(cand_dir)
    RX.mkdir(parents=True, exist_ok=True)
    CANDVIEW.mkdir(parents=True, exist_ok=True)
    WVIEW.mkdir(parents=True, exist_ok=True)
    tabs = build_tables_sha(W_SRC["gates"])
    rec = {"W": W_SRC["name"], "w_ranks_done": W_SRC["ranks_done"].is_file(), "w_build_gates_pass": tabs is not None, "cand_from": str(cand_dir),
           "cand_record": None, "files": {"candview": {}, "wview": {}}, "sources": {}}
    crec = cand_dir / "ranks.json"
    rec["cand_record"] = {"path": str(crec), "sha256": x2c.sha256(crec) if crec.is_file() else None,
                          "mode": x2c.read_json(crec).get("mode") if crec.is_file() else None, "pass": x2c.read_json(crec).get("pass") if crec.is_file() else None}
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            rec["sources"][f"W/{f}"] = x2c.sha256(W_SRC["build"] / f)
            rec["sources"][f"cand/{f}"] = x2c.sha256(cand_dir / f)
            rec["sources"][f"P0/{f}"] = x2c.sha256(P0_BUILD / f)
            w = pd.read_parquet(W_SRC["build"] / f)
            w.rename(columns={f"rank_{a}": f"rank_{b}" for a, b in TO_S5.items() if f"rank_{a}" in w.columns}).to_parquet(WVIEW / f, index=False)
            rec["files"]["wview"][f] = x2c.sha256(WVIEW / f)
            c = pd.read_parquet(cand_dir / f)
            p0 = pd.read_parquet(P0_BUILD / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5
            o = cand_frame(c, p0, part)
            o.to_parquet(CANDVIEW / f, index=False)
            rec["files"]["candview"][f] = x2c.sha256(CANDVIEW / f)
            rec.setdefault("placebo_column_present", {})[f] = "rank_A_Xsh" in c.columns
    rec["reading"] = translate_reading(W_SRC["read"], WREAD)
    rec["w_sources_equal_build_records"] = bool(tabs is not None and all(rec["sources"][f"W/{f}"] == h for f, h in tabs.items()))
    p0tabs = build_tables_sha(P0_BUILD.parent / "gates/build_gates.json")
    rec["p0_sources_equal_build_records"] = bool(p0tabs is not None and all(rec["sources"][f"P0/{f}"] == h for f, h in p0tabs.items()))
    rec["pass"] = bool(rec["w_ranks_done"] and rec["w_sources_equal_build_records"] and rec["p0_sources_equal_build_records"]
                       and rec["reading"]["values_round_trip"] and rec["reading"]["from_sha256"] == W_SRC["read_sha256"])
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(RX / "views.json", rec)
    print(json.dumps({"pass": rec["pass"], "cand_from": str(cand_dir), "cand_mode": rec["cand_record"]["mode"]}))
    if not rec["pass"]:
        raise SystemExit("views: a source is not the recorded one")


def view_ok():
    p = RX / "views.json"
    if not p.is_file():
        return False, {"record": str(p), "pass": False}
    r = x2c.read_json(p)
    out = {"record": str(p), "record_pass": r.get("pass"),
           "wview_unchanged": all(x2c.sha256(WVIEW / f) == h for f, h in r["files"]["wview"].items()),
           "candview_unchanged": all(x2c.sha256(CANDVIEW / f) == h for f, h in r["files"]["candview"].items()),
           "wread_unchanged": x2c.sha256(WREAD) == r["reading"]["sha256"], "w_read_unchanged": x2c.sha256(W_SRC["read"]) == W_SRC["read_sha256"]}
    tabs = build_tables_sha(W_SRC["gates"])
    out["w_sources_still_records"] = bool(tabs is not None and all(x2c.sha256(W_SRC["build"] / f) == h for f, h in tabs.items()))
    out["cand_from"] = r["cand_from"]
    out["cand_mode"] = (r.get("cand_record") or {}).get("mode")
    ok = all(v for k, v in out.items() if k not in ("record", "cand_from", "cand_mode"))
    out["pass"] = bool(ok)
    return bool(ok), out


# ---------------------------------------------------------------------------------------------------------------- read_s7 patches
def s5_source_w(s5_dir):
    ok, v = view_ok()
    rec = {"dir": str(s5_dir), "kind": "real", "W": W_SRC["name"], "is_w_view": Path(s5_dir).resolve() == WVIEW.resolve(), "view": v}
    rec["ok"] = bool(ok and rec["is_w_view"])
    return rec


def s5_reading_w():
    p = W_SRC["read"]
    if not p.is_file() or not WREAD.is_file():
        return {"present": False, "ok": False}
    r = json.loads(p.read_text())
    ok, v = view_ok()
    text = RS7.Q.REG.read_text()
    rs = r.get("reader_sha256") or ""
    rec = {"present": True, "W": W_SRC["name"], "path": str(p), "translated": str(WREAD), "sha256": x2c.sha256(WREAD), "source_sha256": x2c.sha256(p),
           "dry": r.get("dry"), "reader_sha256": rs, "reader_is_read_s6": rs == W_SRC["reader_sha"],
           "reader_in_tune_registration": bool(len(rs) == 64 and rs in text), "read_started": W_SRC["started"].is_file(),
           "pass_all": (r.get("decision") or {}).get("pass_all"), "view": v}
    rec["ok"] = bool(rec["dry"] is False and rec["reader_is_read_s6"] and rec["reader_in_tune_registration"] and rec["read_started"]
                     and isinstance(rec["pass_all"], bool) and ok and rec["source_sha256"] == W_SRC["read_sha256"])
    return rec


def model_shas():
    out = {}
    for k in x2c.FOLDS:
        for s in range(3):
            p = x2c.MODELS / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = x2c.sha256(p) if p.is_file() else None
    return out


def registration_check_x():
    rec = ORIG["registration_check"]()
    text = RS7.Q.REG.read_text()
    files = {"read_x.py": Path(__file__), "x2_ranks.py": HERE / "x2_ranks.py", "build_x.py": HERE / "build_x.py", "x2_train.py": HERE / "x2_train.py",
             "x2_pins.py": HERE / "x2_pins.py", "x2_placebo.py": HERE / "x2_placebo.py"}
    pins = {n: x2c.sha256(p) for n, p in files.items()}
    ms = model_shas()
    rec["appendix_R20"] = "## 附录 R20" in text
    rec["supplement_7"] = "## 附录 R20 补记 7" in text
    rec["p2_pins"] = pins
    rec["p2_pins_in_registration"] = {n: h in text for n, h in pins.items()}
    rec["matchers_in_registration"] = {n: bool(h and h in text) for n, h in ms.items()}
    rec["pass"] = bool(rec["pass"] and rec["appendix_R20"] and rec["supplement_7"] and all(rec["p2_pins_in_registration"].values())
                       and all(rec["matchers_in_registration"].values()))
    return rec


def _pins_ok(d):
    p = d / "pins.json"
    if not p.is_file():
        return False
    r = x2c.read_json(p)
    return bool(r.get("pass") and str(r.get("rule", "")).startswith("supplement 7")
                and all(x2c.sha256(d / f) == h for f, h in r.get("pins_sha256", {}).items()) and len(r.get("pins_sha256", {})) == 5)


def _rec_pass(p, **want):
    if not Path(p).is_file():
        return False
    r = x2c.read_json(p)
    return bool(r.get("pass") is True and all(r.get(k) == v for k, v in want.items()))


def gate_records_x(run, ranks):
    me = x2c.sha256(__file__)
    rec = {"KAT-W (w/kat_w.json)": _rec_pass(x2c.W / "kat_w.json"),
           "KAT-2' lists (base/base.json)": _rec_pass(x2c.BASE / "base.json"),
           "KAT-U pins main, supplement 7 (base/pins.json)": _pins_ok(x2c.BASE),
           "KAT-U' pins cs, supplement 7 (base_cs/pins.json)": _pins_ok(x2c.BASE_CS),
           "KAT-3' (export/f<k>/kat3.json)": [_rec_pass(x2c.EXPORT / f"f{k}" / "kat3.json") for k in x2c.FOLDS],
           "TRAIN_DONE": (x2c.MODELS / "TRAIN_DONE").is_file(), "train_record": _rec_pass(x2c.MODELS / "train_record.json"),
           "placebo export (export_sh/PLACEBO_DONE, placebo.json)": (x2c.EXPORT_SH / "PLACEBO_DONE").is_file() and _rec_pass(x2c.EXPORT_SH / "placebo.json"),
           "KAT-e0 with the placebo column (dry/standin_zero_sh/ranks.json)": _rec_pass(x2c.P2 / "dry/standin_zero_sh/ranks.json", mode="zero"),
           "KAT-U under random e, placebo too (dry/standin_random_sh/ranks.json)": _rec_pass(x2c.P2 / "dry/standin_random_sh/ranks.json", mode="random")}
    b = x2c.read_json(x2c.BUILD / "ranks.json") if (x2c.BUILD / "ranks.json").is_file() else {}
    rec["X build (p2/build/ranks.json)"] = {"mode": b.get("mode"), "pass": b.get("pass"), "placebo": b.get("placebo")}
    ok_v, v = view_ok()
    rec["views"] = v
    rec["candview_from_real_build"] = bool(Path(v.get("cand_from", "")).resolve() == x2c.BUILD.resolve() and v.get("cand_mode") == "real")
    rec["candview_has_placebo_column"] = bool(all((x2c.read_json(RX / "views.json").get("placebo_column_present") or {"": False}).values()))
    rec["candidate_dir_is_candview"] = Path(ranks).resolve() == CANDVIEW.resolve()
    dry = {}
    for kind in ("sg", "s5"):
        p = run.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"), "read_s7_sha256_equal": d.get("reader_sha256") == READ_S7_SHA,
                     "read_x_sha256_equal": (d.get("read_x") or {}).get("sha256") == me, "x_blocks_dry_pass": (d.get("read_x") or {}).get("dry_x_pass"),
                     "kind": d.get("dry_kind") == kind, "made_from": md.get("from") == (str(CANDVIEW) if kind == "sg" else str(WVIEW))}
    rec["formal dry runs"] = dry
    rec["pass"] = bool(all(v for k, v in rec.items() if isinstance(v, bool)) and all(rec["KAT-3' (export/f<k>/kat3.json)"])
                       and b.get("mode") == "real" and b.get("pass") is True and b.get("placebo") and ok_v
                       and all(all(x for x in d_.values()) for d_ in dry.values()))
    return rec


def install(run):
    RS7.Q.Ctx = lambda tag: run
    RS7.Q.S5_BUILD = WVIEW
    RS7.Q.S5_READ = WREAD
    RS7.s5_source = s5_source_w
    RS7.s5_reading = s5_reading_w
    RS7.registration_check = registration_check_x
    RS7.gate_records = lambda ctx, ranks: gate_records_x(run, ranks)


def make_dry_x(out_dir, src):
    """read_s7's make_dry, then the extra columns: rank_A_S7sh := the dry S_g7 column, rank_A_P0 := S_g5's archive."""
    RS7.make_dry(src, out_dir, str(WVIEW), str(CANDVIEW))
    out_dir = Path(out_dir)
    md = json.loads((out_dir / "make_dry.json").read_text())
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            t = pd.read_parquet(out_dir / f)
            t["rank_A_S7sh"] = t.rank_A_S7.to_numpy(np.int64)
            for s in range(3):
                t[f"rank_A_S7m_s{s}"] = t.rank_A_S7.to_numpy(np.int64)        # a zero matcher: X_s = X
            t["rank_A_P0"] = pd.read_parquet(P0_BUILD / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5.reindex(t.qidx).to_numpy(np.int64)
            t.to_parquet(out_dir / f, index=False)
            md["files"][f] = x2c.sha256(out_dir / f)
    md["read_x_extra_columns"] = {"rank_A_S7sh": "the dry S_g7 column", "rank_A_P0": str(P0_BUILD) + " rank_A_S5",
                                  "rank_A_S7m_s0..2": "the dry S_g7 column (zero matcher)"}
    (out_dir / "make_dry.json").write_text(json.dumps(md, indent=1))


# ---------------------------------------------------------------------------------------------------------------- this file's blocks
def line_x(R, sub, xname=X):
    """HM[X - W] on sub with read_s7's draws; sigma from X's single matcher seeds (gated Xm_s<s>: W's A'_P on the gate) against the full W."""
    p, b, halves = R.hm({xname: 1.0, WN: -1.0}, sub)
    lo, hi = np.quantile(b, [0.025, 0.975])
    se = max(float((hi - lo) / 3.92), float(np.std(b, ddof=1)))
    per = [R.hm({f"Xm_s{s}": 1.0, WN: -1.0}, sub)[0] for s in range(3)]
    sig = max(SR.SIGMA_FLOOR, float(np.std(per, ddof=1)) / math.sqrt(3))
    return {"point": p, "boot95": [float(lo), float(hi)], "se_boot": se, "per_matcher_seed (X_s - W)": per, "sigma": sig,
            "SE": math.sqrt(se ** 2 + sig ** 2), "halves_dm_cold": halves}


def p2_9(R, x, w, p0, cold):
    """P2-9's world line: E[max(D_x, D_p0)] - E[max(D_w, D_p0)] (world(new = x, old = w, partner = p0))."""
    return SR.world(R, {"line": (x, w, p0)}, cold)["line"]


def partner_switch(R, x, w, p0, cold):
    """R20-P2-i's partner switch: E[max(D_x, D_w)] - E[max(D_x, D_p0)] (world(new = w, old = p0, partner = x))."""
    return SR.world(R, {"switch": (w, p0, x)}, cold)["switch"]


def tims_composition(R, sub):
    """X-free: the instances behind d_cv,tims per HM view (the reader's own masks on sub) by query library."""
    out = {}
    lib = R.res.query_lib.to_numpy().astype(str)
    for v in (RS7.E180, "B", "B_pc", "C_strict"):
        m = R.masks[v] & sub
        vals, cnt = np.unique(lib[m], return_counts=True)
        out[v] = {"n": int(m.sum()), "by_query_lib": {str(a): int(c) for a, c in zip(vals, cnt)}}
    return out


def x_blocks(R, have_sh):
    D = {X: 1.0, WN: -1.0}
    L1 = R.L1
    out = {}
    d = line_x(R, L1)
    out["d_cv = HM[X - W](L1, folds 1-4)"] = d
    out["d_cv per fold (report)"] = {f: R.hm(D, R.fold == f)[0] for f in range(5)}
    out["HM[X - W](L2) (report)"] = line_x(R, None)
    out["d_cv leave one of folds 1-4 out (report)"] = {f: R.hm(D, L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)}
    out["M4 guards against W (five-fold points)"] = SR.guards_m4(R, D, D)
    tims = R.res.query_instrument.to_numpy() == "timstof"
    pt, bt, ht = R.hm(D, L1 & tims)
    lo, hi = np.quantile(bt, [0.025, 0.975])
    se_t = max(float((hi - lo) / 3.92), float(np.std(bt, ddof=1)))
    out["d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"] = {
        "point": pt, "boot95": [float(lo), float(hi)], "se_boot": se_t, "sigma (d_cv's)": d["sigma"], "SE": math.sqrt(se_t ** 2 + d["sigma"] ** 2),
        "halves_dm_cold": ht, "instances (L1, timsTOF)": int((L1 & tims).sum()), "composition (X-free)": tims_composition(R, L1 & tims),
        "five folds (report)": R.hm(D, tims)[0], "fold 0 (report)": R.hm(D, (R.fold == 0) & tims)[0]}
    npm = R.res.is_np.to_numpy(bool)
    pn, bn, hn = R.hm(D, L1 & tims & npm)
    lo, hi = np.quantile(bn, [0.025, 0.975])
    out["d_cv,tims,NP: is_np instances only (report only)"] = {"point": pn, "boot95": [float(lo), float(hi)],
                                                                "se_boot": max(float((hi - lo) / 3.92), float(np.std(bn, ddof=1))), "halves_dm_cold": hn,
                                                                "composition (X-free)": tims_composition(R, L1 & tims & npm)}
    out["HM[Xsh - W](L2) (placebo)"] = (R.line({"S_g7sh": 1.0, WN: -1.0}, None, seeded=False) if have_sh
                                        else {"absent": "the candidate tables carry no rank_A_Xsh"})
    worlds = {}
    for cold in ("cold", "dpm"):
        worlds[cold] = {"(X, P0) vs (W, P0)": p2_9(R, X, WN, P0, cold),
                        "partner switch E[max(D_X, D_W)] - E[max(D_X, D_P0)]": partner_switch(R, X, WN, P0, cold)}
    out["world (cv)"] = worlds
    out["L4: W - P0 (A_np^seen seen rows; A_x raw)"] = {"A_np^seen": R.cell({WN: 1.0, P0: -1.0}, "A_np_guard", "raw", seen=True),
                                                        "A_x": R.cell({WN: 1.0, P0: -1.0}, "A_x", "raw")}
    out["cells X - W (report)"] = {v: {w: R.cell(D, v, w, strict=(v == "C_strict")) for w in ("raw", "dm", "cold")}
                                   for v in ("B", "B_pc", "C_gen", "C_strict", "A_x", RS7.E180, "timsTOF panel", "E_pc", "E_B", "E_gen")}
    g = out["M4 guards against W (five-fold points)"]
    tnp_seen = g["TNP"]["cells"]["A_np_235"]["d"][0]
    exact = {"A_e180 raw": g["A_e180 raw"]["P"][0], "A_np stored rows (235) raw": g["A_np stored rows (235) raw"]["P"][0],
             "A_x raw": g["A_x raw"]["P"][0], "TNP's A_np^seen term": tnp_seen}
    out["XENC-U exact zeros (A_e180, A_np stored rows, A_x, TNP's A_np^seen; non-zero = a bug)"] = {"values": exact,
                                                                                                    "pass": bool(all(v == 0.0 for v in exact.values()))}
    rx, rw = R.RK[X], R.RK[WN]
    views = R.res.view.to_numpy().astype(str)
    out["answer rank moves X vs W, main lists (report)"] = {
        v: {"instances": int((views == v).sum()), "up": int(((rx < rw) & (rx > 0) & (views == v)).sum()),
            "down": int(((rx > rw) & (rw > 0) & (views == v)).sum())} for v in sorted(set(views))}
    return out


def kat_worlds(R):
    """Critique N8: both world wirings reproduce R18 jia's cv cold dE of S_g6p = E[max(S_g6', S_g5)] - E[max(B', S_g5)] (<= 1e-12):
    P2-9 with (X, W, P0) := (S_g6' = W, B', S_g5 = P0); the partner switch with (X, W, P0) := (S_g5 = P0, S_g6' = W, B')."""
    ref = json.loads(R18_READ.read_text())
    want = ref["candidates"]["S_g6p"]["dE"]["cold"]["cv"]["d"]
    a = p2_9(R, WN, "Bp_P", P0, "cold")["d"]
    b = partner_switch(R, P0, WN, "Bp_P", "cold")["d"]
    sha_ok = x2c.sha256(R18_READ) == R18_READ_SHA
    return {"R18": want, "P2-9 wiring": {"mine": a, "abs_diff": abs(a - want)}, "partner-switch wiring": {"mine": b, "abs_diff": abs(b - want)},
            "R18_read_sha256": x2c.sha256(R18_READ), "pass": bool(abs(a - want) <= TOL and abs(b - want) <= TOL and sha_ok)}


def flat_numbers(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat_numbers(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat_numbers(v, f"{path}[{i}]")
    elif isinstance(x, (int, float, np.floating)) and not isinstance(x, bool):
        yield path, float(x)


def sg_reference(blocks):
    """Dry kind sg (candidate := S_g): the X - W numbers are minus W's own reading's D = HM[S_g6' - S_g] numbers (wread; <= 1e-12)."""
    w = json.loads(WREAD.read_text())
    q, rep = w["quantities"], w["report_only"]
    d1, d2 = blocks["d_cv = HM[X - W](L1, folds 1-4)"], blocks["HM[X - W](L2) (report)"]
    pairs = [("d_cv point = -D L1", d1["point"], -q["D L1"]["point"]), ("d_cv se_boot = D L1 se_boot", d1["se_boot"], q["D L1"]["se_boot"]),
             ("L2 point = -D L2", d2["point"], -q["D L2"]["point"]), ("L2 se_boot = D L2 se_boot", d2["se_boot"], q["D L2"]["se_boot"])]
    pairs += [(f"d_cv halves[{i}] = -D L1's", d1["halves_dm_cold"][i], -q["D L1"]["halves_dm_cold"][i]) for i in range(2)]
    pairs += [(f"L2 halves[{i}] = -D L2's", d2["halves_dm_cold"][i], -q["D L2"]["halves_dm_cold"][i]) for i in range(2)]
    pairs += [(f"lofo {f} = -D's", blocks["d_cv leave one of folds 1-4 out (report)"][f], -q["D L1 leave one of folds 1-4 out"][str(f)]) for f in (1, 2, 3, 4)]
    pairs += [(f"per fold {f} = -D's", blocks["d_cv per fold (report)"][f], -rep["D per fold"][str(f)]) for f in range(5)]
    g = blocks["M4 guards against W (five-fold points)"]
    gw = w["guards (line 5, M4, S_g5 - S_g)"]
    pairs += [(f"M4 {n} = -D's", g[n]["P"][0], -gw[n]["P"][0]) for n in g]
    diffs = [[n, float(a), float(b), abs(float(a) - float(b))] for n, a, b in pairs]
    mx = max(x[3] for x in diffs)
    return {"pairs": len(diffs), "max_abs_diff": mx, "pass": bool(mx <= TOL), "over_tolerance": [x for x in diffs if x[3] > TOL],
            "wread_sha256": x2c.sha256(WREAD)}


def stamp(od, dry, kind):
    p, m = Path(od) / "read.json", Path(od) / "read.md"
    r = json.loads(p.read_text())
    R = CAPTURED[-1]
    vok, v = view_ok()
    pres = (x2c.read_json(RX / "views.json").get("placebo_column_present") or {}) if (RX / "views.json").is_file() else {}
    have_sh = bool(dry) or bool(pres and all(pres.values()))      # dry tables: rank_A_S7sh := the dry S_g7 column
    blocks = x_blocks(R, have_sh=have_sh)
    blk = {"sha256": x2c.sha256(__file__), "roles": {"read_s7 'S_g7' (candidate)": "X = W (+) matcher (15 fold matchers; CV: M_k's 3 seeds)",
                                                       "read_s7 'S_g5' (reference)": "W = S_g6' alias on (its archived tables, renamed)",
                                                       "extra": {"S_g7sh": "X on placebo evidence", "P0": "S_g5's archive (the A-slot partner)",
                                                                 "Xm_s<s>": "W + M_k seed s alone (A'_P on the gate)"}},
           "pins": "R20 supplement 7 N2 (x2_pins.py)", "candview": str(CANDVIEW), "wview": str(WVIEW), "wread": str(WREAD), "views": v,
           "dry": bool(dry), "dry_kind": kind, "placebo_column_used": have_sh, "blocks": blocks, "kat_worlds_N8": kat_worlds(R),
           "stamped_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if dry and kind == "s5":
        xw = {k: blocks[k] for k in ("d_cv = HM[X - W](L1, folds 1-4)", "d_cv per fold (report)", "HM[X - W](L2) (report)",
                                     "d_cv leave one of folds 1-4 out (report)", "d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP",
                                     "d_cv,tims,NP: is_np instances only (report only)", "HM[Xsh - W](L2) (placebo)", "cells X - W (report)")}
        nz = [(n, x) for n, x in flat_numbers(xw)
              if x != 0.0 and not any(t in n for t in ("se_boot", "sigma", "SE", "instances", "boot95", "composition"))]
        g = blocks["M4 guards against W (five-fold points)"]
        nz += [(f"M4/{k}", x) for k, gv in g.items() for x in [gv["P"][0]] if x != 0.0]
        wz = blocks["world (cv)"]
        nz += [(f"world/{c}/(X, P0) vs (W, P0)", wz[c]["(X, P0) vs (W, P0)"]["d"]) for c in wz if wz[c]["(X, P0) vs (W, P0)"]["d"] != 0.0]
        sig_floor = (blocks["d_cv = HM[X - W](L1, folds 1-4)"]["sigma"] == SR.SIGMA_FLOOR
                     and all(x == 0.0 for x in blocks["d_cv = HM[X - W](L1, folds 1-4)"]["per_matcher_seed (X_s - W)"]))
        blk["dry_x_nonzero"] = nz
        blk["dry_x_sigma_is_floor"] = bool(sig_floor)
        blk["dry_x_pass"] = bool(not nz and sig_floor and blk["kat_worlds_N8"]["pass"])
    elif dry:
        blk["sg_reference (X - W = -D of W's reading)"] = sg_reference(blocks)
        blk["dry_x_sigma_is_floor"] = bool(blocks["d_cv = HM[X - W](L1, folds 1-4)"]["sigma"] == SR.SIGMA_FLOOR)
        blk["dry_x_pass"] = bool(blk["kat_worlds_N8"]["pass"] and blk["sg_reference (X - W = -D of W's reading)"]["pass"] and blk["dry_x_sigma_is_floor"])
    r["read_x"] = blk
    p.write_text(json.dumps(SR.strip(r), indent=1, default=float))
    if m.is_file():
        d = blocks["d_cv = HM[X - W](L1, folds 1-4)"]
        t = blocks["d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"]
        head = (f"> XENC P2 读数接口（read_x.py {blk['sha256'][:16]}…；钉住 = 补记 7 N2）：下文 read_s7 的名字按角色读——\"S_g7\" = X（W ⊕ 匹配器），"
                f"\"S_g5\" = W = S_g6′（alias 开）；D7 = HM[X − S_g]，D75 = HM[X − W]（read_s7 的种子配对只报告）。\n"
                f"> read_x 自算：d_cv = HM[X − W](L1) {d['point']:+.6f}，SE_cv {d['SE']:.6f}（se_boot {d['se_boot']:.6f}，σ {d['sigma']:.6f}）；"
                f"d_cv,tims（T_tims 与 T_NP 的 CV 部分）{t['point']:+.6f}（SE {t['SE']:.6f}）；世界模型两种接线的已知答案 {blk['kat_worlds_N8']['pass']}"
                + (f"；空跑：{blk.get('dry_x_pass')}" if dry else "") + "。\n\n")
        m.write_text(head + m.read_text())
    return blk


def oracle_check(cand_dir):
    """N1-U: read_s7's Reader on the oracle tables (x2_oracle.py build) in a separate view p2/read_x/oracle/candview (the formal candview and
    views.json are not touched); read_x's own numbers -> p2/read_x/oracle/reader.json (x2_oracle.py check computes them independently)."""
    cand_dir = Path(cand_dir)
    crec = x2c.read_json(cand_dir / "ranks.json")
    if crec.get("mode") != "oracle_u" or not crec.get("pass"):
        raise SystemExit(f"{cand_dir}: not the oracle tables of x2_oracle.py")
    od = RX / "oracle"
    cv = od / "candview"
    cv.mkdir(parents=True, exist_ok=True)
    files = {}
    for k in x2c.FOLDS:
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            c = pd.read_parquet(cand_dir / f)
            p0 = pd.read_parquet(P0_BUILD / f, columns=["qidx", "rank_A_S5"]).set_index("qidx").rank_A_S5
            cand_frame(c, p0, part).to_parquet(cv / f, index=False)
            files[f] = x2c.sha256(cv / f)
    R = RS7.Reader7(str(WVIEW), cv)
    D = {X: 1.0, WN: -1.0}
    tims = R.res.query_instrument.to_numpy() == "timstof"
    nums = {"d_cv L1": line_x(R, R.L1), "L2": line_x(R, None)}
    p, _, h = R.hm(D, R.L1 & tims)
    nums["L1 timsTOF"] = {"point": p, "halves_dm_cold": h}
    for f in x2c.FOLDS:
        p, _, h = R.hm(D, R.fold == f)
        nums[f"fold {f}"] = {"point": p, "halves_dm_cold": h}
    out = {"numbers": {n: {"point": v["point"], "halves_dm_cold": v["halves_dm_cold"]} for n, v in nums.items()},
           "sigma (zero-matcher seeds: the floor)": nums["d_cv L1"]["sigma"], "cand_record_sha256": x2c.sha256(cand_dir / "ranks.json"),
           "oracle_candview": files, "wview": str(WVIEW), "read_x_sha256": x2c.sha256(__file__),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(od / "reader.json", out)
    print(json.dumps({"oracle reader d_cv": out["numbers"]["d_cv L1"]["point"], "L2": out["numbers"]["L2"]["point"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-views", action="store_true")
    ap.add_argument("--cand", help="--make-views: x2_ranks.py's output directory")
    ap.add_argument("--make-dry")
    ap.add_argument("--from", dest="src", choices=["build", "s5"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--kind", choices=["sg", "s5"])
    ap.add_argument("--ranks")
    ap.add_argument("--out")
    ap.add_argument("--oracle-check", help="N1-U: the oracle tables (x2_oracle.py build) -> p2/read_x/oracle/reader.json")
    a = ap.parse_args()
    if a.oracle_check:
        oracle_check(a.oracle_check)
        return
    if a.make_views:
        if not a.cand:
            raise SystemExit("--make-views needs --cand")
        make_views(a.cand)
        return
    run = Run()
    install(run)
    if a.make_dry:
        if a.src not in ("build", "s5"):
            raise SystemExit("--make-dry needs --from build|s5")
        make_dry_x(a.make_dry, a.src)
        return
    ok, v = view_ok()
    if not ok:
        raise SystemExit(f"the views are missing or changed: {v} (run --make-views)")
    argv = ["read_s7.py", "--tag", "s2", "--s5-dir", str(WVIEW)]
    if a.dry:
        if not (a.kind and a.ranks and a.out):
            raise SystemExit("--dry needs --kind, --ranks, --out")
        argv += ["--dry", "--kind", a.kind, "--ranks", a.ranks, "--out", a.out]
    else:
        if a.ranks or a.out or a.kind:
            raise SystemExit("the reading reads <p2>/read_x/candview and writes <p2>/read")
        if v.get("cand_mode") != "real" or Path(v.get("cand_from", "")).resolve() != x2c.BUILD.resolve():
            raise SystemExit("the formal reading reads the real X tables (p2/build): run --make-views --cand runs/probes/xenc/p2/build")
    sys.argv = argv
    RS7.main()
    od = a.out if a.dry else run.read
    blk = stamp(od, a.dry, a.kind)
    print(json.dumps({"read_x": {"dry": bool(a.dry), "kind": a.kind, "dry_x_pass": blk.get("dry_x_pass"), "kat_worlds_N8": blk["kat_worlds_N8"]["pass"]}}))
    if a.dry and not blk.get("dry_x_pass"):
        raise SystemExit("dry run: a read_x number that must be 0 is not, or the world known answer differs")


if __name__ == "__main__":
    main()
