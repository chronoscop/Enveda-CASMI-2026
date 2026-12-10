#!/usr/bin/env python
"""XENC P3b reading interface (TUNE registration appendix R21: "读数器与 P2 共用（角色映射）"): P2's read_x.py (imported unchanged; it imports
S_g7's read_s7.py e56d91ce... unchanged) run with P3b's tables and records:
  - x2c.P2 := runs/probes/xenc/p3/b (env XENC_P2_OUT, set before any P2 module is imported), so read_x's views live in
    runs/probes/xenc/p3/b/read_x/{candview,wview,wread.json}, the formal reading's directory / start marker is runs/probes/xenc/p3/b/read/
    (read.started, O_EXCL by read_s7), and "the real build" is runs/probes/xenc/p3/b/build (p3b_build.py; its ranks.json is written by
    --stage gates);
  - the candidate's role mapping (cand_frame), read_s7's names:
      "S_g7" := X_b: rank_A_S7 := rank_A_X; rank_A_S7_s<s> := rank_A_X_s<s> (the four groups' ranker seed s); rank_Aoff_S7 := rank_Aoff_X
                (X_b alias off); seen: rank_A_S7 := rank_A_X, rank_A_S7u := rank_A_Xu
      "S_g7sh" := X_b on the placebo XENC columns (main / C_strict; seen := X_b, no placebo evidence for the 46 seen lists)
      "Xm_s<s>" := X_b with ranker seed s alone (read_x's sigma: max(.0011 sqrt(2/3), SD_s HM[X_b,s - W](L1) / sqrt 3); the P3b analog of
                P2's single-matcher-seed columns: X_b's seed noise is the rankers')
      "P0" := S_g5's archive; S_g's columns as S_g6''s archive carries them; "S_g5" (reference) := W = S_g6' (read_x's wview / wread).
  - refusals of the formal reading (replacing P2's): appendix R21 present; the registration carries the sha256 of p3b_read.py,
    p3b_build.py, p3b_xenc_cols.py, p3b_seen.py, p3b_inputs.py, p3b_gc.py, p3b_c.py, of gates/models_manifest.json (the 30 P3b fold models'
    files) and of P2's fifteen matchers' model.pt; records: xenc real (main, cs, seen) and real_sh pass, the five input tables = their
    records, gates/gc.json, gates/build_gates.json pass, TRAIN_END = P3B_TRAIN_DONE, views from the real build, the two formal dry runs.
Modes (as read_x): --make-views --cand runs/probes/xenc/p3/b/build | --make-dry <dir> --from build|s5 | --dry --kind sg|s5 --ranks <dir>
--out <dir> | (none: the formal reading, once; the main session's, after registration). The dry runs never read X_b's columns.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p3/b"
os.environ["XENC_P2_OUT"] = str(OUT)
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

sys.path.insert(0, str(P.P2S))
import x2c  # noqa: E402

if x2c.P2.resolve() != OUT.resolve():
    raise SystemExit("x2c was imported before XENC_P2_OUT was set")
import read_x as RX  # noqa: E402

import numpy as np  # noqa: E402

READ_X_SHA = P.sha256(P.P2S / "read_x.py")


def cand_frame_p3b(c, p0, part):
    o = c[["qidx", "fold"] + (["high_branch"] if part == "cs" else [])].copy()
    sg_cols = [x for x in c.columns if x.startswith("rank_A_S") and not x.startswith("rank_A_S6") or x == "rank_Aoff_S"]
    for x in sg_cols:
        o[x] = c[x].to_numpy(np.int64)
    o["rank_A_S7"] = c.rank_A_X.to_numpy(np.int64)
    for s in range(3):
        o[f"rank_A_S7_s{s}"] = c[f"rank_A_X_s{s}"].to_numpy(np.int64)
    if part == "seen":
        o["rank_A_S7u"] = c.rank_A_Xu.to_numpy(np.int64)
    else:
        o["rank_Aoff_S7"] = c.rank_Aoff_X.to_numpy(np.int64)
    o["rank_A_S7sh"] = c.rank_A_Xsh.to_numpy(np.int64)
    o["rank_A_P0"] = p0.reindex(o.qidx).to_numpy(np.int64)
    for s in range(3):
        o[f"rank_A_S7m_s{s}"] = c[f"rank_A_X_s{s}"].to_numpy(np.int64)
    if part == "seen":
        o = o[["qidx", "fold"] + sg_cols + ["rank_A_S7", "rank_A_S7_s0", "rank_A_S7_s1", "rank_A_S7_s2", "rank_A_S7u", "rank_A_S7sh", "rank_A_P0"]
              + [f"rank_A_S7m_s{s}" for s in range(3)]]
    return o


CODE = {"p3b_read.py": HERE / "p3b_read.py", "p3b_build.py": HERE / "p3b_build.py", "p3b_xenc_cols.py": HERE / "p3b_xenc_cols.py",
        "p3b_seen.py": HERE / "p3b_seen.py", "p3b_inputs.py": HERE / "p3b_inputs.py", "p3b_gc.py": HERE / "p3b_gc.py", "p3b_c.py": HERE / "p3b_c.py"}


def p2_matcher_shas():
    out = {}
    for k in P.FOLDS:
        for s in range(3):
            p = P.P2 / "models" / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = P.sha256(p) if p.is_file() else None
    return out


def registration_check_p3b():
    rec = RX.ORIG["registration_check"]()
    text = RX.RS7.Q.REG.read_text()
    pins = {n: P.sha256(p) for n, p in CODE.items()}
    mm = P.GATES / "models_manifest.json"
    rec["appendix_R21"] = "## 附录 R21" in text
    rec["p3b_code"] = pins
    rec["p3b_code_in_registration"] = {n: h in text for n, h in pins.items()}
    rec["models_manifest_sha256"] = P.sha256(mm) if mm.is_file() else None
    rec["models_manifest_in_registration"] = bool(rec["models_manifest_sha256"] and rec["models_manifest_sha256"] in text)
    ms = p2_matcher_shas()
    rec["p2_matchers_in_registration"] = {n: bool(h and h in text) for n, h in ms.items()}
    rec["read_x_sha256"] = READ_X_SHA
    rec["pass"] = bool(rec["pass"] and rec["appendix_R21"] and all(rec["p3b_code_in_registration"].values())
                       and rec["models_manifest_in_registration"] and all(rec["p2_matchers_in_registration"].values()))
    return rec


def gate_records_p3b(run, ranks):
    def ok(p):
        return P.ok_json(p)
    te = (OUT / "TRAIN_END").read_text() if (OUT / "TRAIN_END").is_file() else ""
    rec = {"xenc real main / cs (xenc/real/xenc.json)": ok(P.XCOLS / "real" / "xenc.json"),
           "xenc real seen (xenc/real/xenc_seen.json)": ok(P.XCOLS / "real" / "xenc_seen.json"),
           "xenc placebo (xenc/real_sh/xenc.json)": ok(P.XCOLS / "real_sh" / "xenc.json"),
           "input tables (gates/inputs_f<k>.json)": all(ok(P.GATES / f"inputs_f{k}.json") for k in P.FOLDS),
           "G-c (gates/gc.json)": ok(P.GATES / "gc.json"), "build gates (gates/build_gates.json)": ok(P.GATES / "build_gates.json"),
           "TRAIN_END": te.startswith("P3B_TRAIN_DONE")}
    b = x2c.read_json(OUT / "build" / "ranks.json") if (OUT / "build" / "ranks.json").is_file() else {}
    rec["X_b build (build/ranks.json)"] = {"mode": b.get("mode"), "pass": b.get("pass")}
    ok_v, v = RX.view_ok()
    rec["views"] = v
    rec["candview_from_real_build"] = bool(Path(v.get("cand_from", "")).resolve() == (OUT / "build").resolve() and v.get("cand_mode") == "real")
    rec["candidate_dir_is_candview"] = Path(ranks).resolve() == RX.CANDVIEW.resolve()
    dry = {}
    for kind in ("sg", "s5"):
        p = run.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"), "read_s7_sha256_equal": d.get("reader_sha256") == RX.READ_S7_SHA,
                     "read_x_sha256_equal": (d.get("read_x") or {}).get("sha256") == READ_X_SHA, "x_blocks_dry_pass": (d.get("read_x") or {}).get("dry_x_pass"),
                     "kind": d.get("dry_kind") == kind, "made_from": md.get("from") == (str(RX.CANDVIEW) if kind == "sg" else str(RX.WVIEW)),
                     "p3b_stamp": (d.get("p3b") or {}).get("read_x_wrapper") == P.sha256(HERE / "p3b_read.py")}
    rec["formal dry runs"] = dry
    rec["pass"] = bool(all(v_ for k_, v_ in rec.items() if isinstance(v_, bool)) and b.get("mode") == "real" and b.get("pass") is True and ok_v
                       and all(all(x for x in d_.values()) for d_ in dry.values()))
    return rec


ROLES = {"read_s7 'S_g7' (candidate)": "X_b = the four groups retrained on S_g6''s 85 features + 4 XENC columns (P2's S0r fold matchers, OOF)",
         "read_s7 'S_g5' (reference)": "W = S_g6' alias on (its archived tables, renamed)",
         "extra": {"S_g7sh": "X_b on the placebo XENC columns (seen: X_b)", "P0": "S_g5's archive (the A-slot partner)",
                   "Xm_s<s>": "X_b with ranker seed s alone (A'_P on the gate)"}}


def restamp(out_dir):
    """read_x's stamp wrote P2's role texts: P3b's roles and this wrapper's sha256 are added (values untouched)."""
    p = Path(out_dir) / "read.json"
    if not p.is_file():
        return
    r = json.loads(p.read_text())
    if "read_x" in r:
        r["read_x"]["roles_p2_text"] = r["read_x"].get("roles")
        r["read_x"]["roles"] = ROLES
    r["p3b"] = {"read_x_wrapper": P.sha256(HERE / "p3b_read.py"), "read_x_sha256": READ_X_SHA, "out": str(OUT),
                "note": "read_x's numbers are X_b's: 'X' in read_x's block names is X_b; sigma's per-seed columns are ranker seeds"}
    p.write_text(json.dumps(r, indent=1, default=float))
    m = Path(out_dir) / "read.md"
    if m.is_file():
        m.write_text("> XENC P3b（p3b_read.py 包装 read_x.py）：下文 \"X\" = X_b（XENC 四列进四组排序器、重训），σ 的逐种子列 = 排序器种子；\"S_g5\" = W = S_g6′。\n\n" + m.read_text())


def main():
    RX.cand_frame = cand_frame_p3b
    RX.registration_check_x = registration_check_p3b
    RX.gate_records_x = gate_records_p3b
    argv = sys.argv[1:]
    RX.main()
    if "--dry" in argv and "--out" in argv:
        restamp(argv[argv.index("--out") + 1])
    elif not any(a in argv for a in ("--make-views", "--make-dry", "--oracle-check")):
        restamp(OUT / "read")


if __name__ == "__main__":
    main()
