#!/usr/bin/env python
"""XENC P3a CV reading interface (TUNE registration appendix R21: "读数器与 P2 共用（角色映射）"): P2's reader
scripts/probes/xenc/p2/read_x.py imported UNCHANGED (it imports read_s7 unchanged and patches it as for P2) and run with one more role
mapping, X := X_a = W (+) T1r:
  read_x's candidate "X"      := X_a: p3/t1r/read_x/candview, made by read_x.make_views from p3a_ranks.py's tables (p3/t1r/build, or a
                                 stand-in's under p3/t1r/dry for the rehearsals); rank_A_X / _s<s> / Xsh = T1r's (M^T_{k,s})
  read_x's reference "W"      := W = S_g6' alias on, exactly as for P2 (S_g6''s archived tables renamed, S_g6''s reading translated):
                                 p3/t1r/read_x/wview, wread.json
  partner P0                  := S_g5's archive (as for P2)
  the 15 matchers             := p3/t1r/models/f<k>_s<s>/model.pt (T1r); TRAIN_DONE / train_record.json there
  the reading's directory     := p3/t1r/read (read_s7's O_EXCL start marker read.started), the dry runs under p3/t1r/read_x/dry
Rebound in read_x's namespace (nothing else): RX, CANDVIEW, WVIEW, WREAD (-> p3/t1r/read_x), Run (-> the p3/t1r directories),
model_shas (-> the T1r models), registration_check_x (-> P3a's files and models in registration.md, appendix R21 present, plus P2's
reader files), gate_records_x (-> P2's shared input records + P3a's training / build / dry records); and in x2c (this process only):
BUILD := p3/t1r/build, MODELS := p3/t1r/models (read_x.main's "formal reading reads the real build" check).
Statistics, lines, refusals and the start-marker discipline are read_x's / read_s7's, unchanged. The P2-specific header line of read.md
("XENC P2 读数接口") is followed by this file's role block in read.json ("p3a").
X_a vs X_P2 (R21 selection rule (ii), only when P2's X passes its lines): not a mode of this file yet; draft in handback_p3a.md.

    .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/p3/p3a_read.py --make-views --cand runs/probes/xenc/p3/t1r/dry/standin_zero_sh
    .venv/bin/python -I .../p3a_read.py --make-dry runs/probes/xenc/p3/t1r/read_x/dry/s5/ranks --from s5
    .venv/bin/python -I .../p3a_read.py --dry --kind s5 --ranks runs/probes/xenc/p3/t1r/read_x/dry/s5/ranks --out runs/probes/xenc/p3/t1r/read_x/dry/s5/out
    (formal, the main session after registration) .venv/bin/python -I .../p3a_read.py --make-views --cand runs/probes/xenc/p3/t1r/build
                                                  .venv/bin/python -I .../p3a_read.py
"""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3ac  # noqa: E402

import x2c  # noqa: E402

READ_X_SHA_TESTED = "5fba6859321966c69bcb685121a8d173dcfb70dd5b03d4c78b4c75228cd81713"   # read_x.py as wired and tested here
h = x2c.sha256(p3ac.P2_CODE / "read_x.py")
if h != READ_X_SHA_TESTED and os.environ.get("P3A_ALLOW_READX_SHA") != h:
    raise SystemExit(f"read_x.py is {h}, not the tested {READ_X_SHA_TESTED}: re-check the role mapping (or set P3A_ALLOW_READX_SHA={h})")
import read_x as RX  # noqa: E402

P3R = p3ac.OUT / "read_x"
RX.RX, RX.CANDVIEW, RX.WVIEW, RX.WREAD = P3R, P3R / "candview", P3R / "wview", P3R / "wread.json"
x2c.BUILD = p3ac.BUILD
x2c.MODELS = p3ac.MODELS


class Run3(RX.Run):
    """read_s7's context for P3a: build = the P3a candview, the reading under p3/t1r/read, dry runs and gates under p3/t1r/read_x."""

    def __init__(self):
        super().__init__()
        self.root, self.build = P3R, RX.CANDVIEW
        self.read, self.dry, self.gates = p3ac.OUT / "read", P3R / "dry", P3R / "gates"


def model_shas_t1r():
    out = {}
    for k in x2c.FOLDS:
        for s in range(3):
            p = p3ac.MODELS / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = x2c.sha256(p) if p.is_file() else None
    return out


def registration_check_p3a():
    rec = RX.ORIG["registration_check"]()
    text = RX.RS7.Q.REG.read_text()
    files = {"p3a_read.py": Path(__file__), "p3a_ranks.py": HERE / "p3a_ranks.py", "p3a_train.py": HERE / "p3a_train.py", "p3ac.py": HERE / "p3ac.py",
             "p3a_ext_rerank.py": HERE / "p3a_ext_rerank.py", "read_x.py (P2)": p3ac.P2_CODE / "read_x.py", "x2_ranks.py (P2)": p3ac.P2_CODE / "x2_ranks.py",
             "build_x.py (P2)": p3ac.P2_CODE / "build_x.py", "x2_train.py (P2)": p3ac.P2_CODE / "x2_train.py", "x2_pins.py (P2)": p3ac.P2_CODE / "x2_pins.py",
             "x2_placebo.py (P2)": p3ac.P2_CODE / "x2_placebo.py", "xenc_t1r.py (P1)": x2c.XENC / "xenc_t1r.py"}
    pins = {n: x2c.sha256(p) for n, p in files.items()}
    ms = model_shas_t1r()
    rec["appendix_R20"] = "## 附录 R20" in text
    rec["supplement_7"] = "## 附录 R20 补记 7" in text
    rec["appendix_R21"] = "## 附录 R21" in text
    rec["p3a_pins"] = pins
    rec["p3a_pins_in_registration"] = {n: h_ in text for n, h_ in pins.items()}
    rec["t1r_matchers_in_registration"] = {n: bool(h_ and h_ in text) for n, h_ in ms.items()}
    rec["pass"] = bool(rec["pass"] and rec["appendix_R20"] and rec["supplement_7"] and rec["appendix_R21"]
                       and all(rec["p3a_pins_in_registration"].values()) and all(rec["t1r_matchers_in_registration"].values()))
    return rec


def gate_records_p3a(run, ranks):
    me = x2c.sha256(p3ac.P2_CODE / "read_x.py")
    rp = RX._rec_pass
    rec = {"KAT-W (p2/w/kat_w.json)": rp(x2c.W / "kat_w.json"),
           "KAT-2' lists (p2/base/base.json)": rp(x2c.BASE / "base.json"),
           "KAT-U pins main, supplement 7 (p2/base/pins.json)": RX._pins_ok(x2c.BASE),
           "KAT-U' pins cs, supplement 7 (p2/base_cs/pins.json)": RX._pins_ok(x2c.BASE_CS),
           "KAT-3' (p2/export/f<k>/kat3.json)": [rp(x2c.EXPORT / f"f{k}" / "kat3.json") for k in x2c.FOLDS],
           "placebo export (p2/export_sh/PLACEBO_DONE, placebo.json)": (x2c.EXPORT_SH / "PLACEBO_DONE").is_file() and rp(x2c.EXPORT_SH / "placebo.json"),
           "T1r TRAIN_DONE (p3/t1r/models)": (p3ac.MODELS / "TRAIN_DONE").is_file(), "T1r train_record": rp(p3ac.MODELS / "train_record.json"),
           "KAT-e0 T1r with the placebo column (p3/t1r/dry/standin_zero_sh/ranks.json)": rp(p3ac.DRY / "standin_zero_sh/ranks.json", mode="zero"),
           "KAT-U T1r under random e, placebo too (p3/t1r/dry/standin_random_sh/ranks.json)": rp(p3ac.DRY / "standin_random_sh/ranks.json", mode="random")}
    b = x2c.read_json(p3ac.BUILD / "ranks.json") if (p3ac.BUILD / "ranks.json").is_file() else {}
    rec["X_a build (p3/t1r/build/ranks.json)"] = {"mode": b.get("mode"), "pass": b.get("pass"), "placebo": b.get("placebo"), "matcher": b.get("matcher")}
    ok_v, v = RX.view_ok()
    rec["views"] = v
    rec["candview_from_real_build"] = bool(Path(v.get("cand_from", "")).resolve() == p3ac.BUILD.resolve() and v.get("cand_mode") == "real")
    rec["candview_has_placebo_column"] = bool(all((x2c.read_json(RX.RX / "views.json").get("placebo_column_present") or {"": False}).values()))
    rec["candidate_dir_is_candview"] = Path(ranks).resolve() == RX.CANDVIEW.resolve()
    dry = {}
    for kind in ("sg", "s5"):
        p = run.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"), "read_s7_sha256_equal": d.get("reader_sha256") == RX.READ_S7_SHA,
                     "read_x_sha256_equal": (d.get("read_x") or {}).get("sha256") == me, "x_blocks_dry_pass": (d.get("read_x") or {}).get("dry_x_pass"),
                     "kind": d.get("dry_kind") == kind, "made_from": md.get("from") == (str(RX.CANDVIEW) if kind == "sg" else str(RX.WVIEW))}
    rec["formal dry runs (p3/t1r/read_x/dry)"] = dry
    rec["pass"] = bool(all(v_ for k_, v_ in rec.items() if isinstance(v_, bool)) and all(rec["KAT-3' (p2/export/f<k>/kat3.json)"])
                       and b.get("mode") == "real" and b.get("pass") is True and b.get("placebo") and ok_v
                       and all(all(x for x in d_.values()) for d_ in dry.values()))
    return rec


RX.Run = Run3
RX.model_shas = model_shas_t1r
RX.registration_check_x = registration_check_p3a
RX.gate_records_x = gate_records_p3a
_stamp = RX.stamp


def stamp_p3a(od, dry, kind):
    blk = _stamp(od, dry, kind)
    p = Path(od) / "read.json"
    r = json.loads(p.read_text())
    r["p3a"] = {"sha256": x2c.sha256(__file__), "read_x_sha256": x2c.sha256(p3ac.P2_CODE / "read_x.py"),
                "roles": {"read_x 'X' (read_s7 'S_g7')": "X_a = W (+) T1r (15 T1r fold matchers p3/t1r/models; CV: M^T_k's 3 seeds)",
                          "read_x 'W' (read_s7 'S_g5')": "W = S_g6' alias on (as for P2)", "P0": "S_g5's archive (as for P2)",
                          "Xm_s<s>": "W + M^T_k seed s alone (A'_P on the gate)", "S_g7sh": "X_a on P2's placebo evidence"},
                "candview": str(RX.CANDVIEW), "wview": str(RX.WVIEW), "read_dir": str(p3ac.OUT / "read")}
    p.write_text(json.dumps(r, indent=1, default=float))
    return blk


RX.stamp = stamp_p3a

if __name__ == "__main__":
    RX.main()
