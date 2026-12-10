#!/usr/bin/env python
"""XENC-M external reading (TUNE registration appendix R22-f: "外部读数用研究侧外部重排（m_ext_rerank，ext_export 证据）"; R22-g (ii) with
S7; R22 supplement 1 items 4, 6, 8). P2's external reader scripts/probes/xenc/p2/read_x_ext.py imported by path (sha256 below: the file
this wiring was tested against) and run with a role mapping, as m_read.py maps read_x.py:

vs W (default; one formal run, its own O_EXCL start marker runs/probes/xenc/m/ext_read/read.started):
  X := X_M's research-side lists runs/probes/xenc/m/ext/lists_f<b>.parquet (m_ext_rerank.py with the 15 XENC-M fold matchers ->
       m_ext_lists.py; the W side = P2's src_e2e lists byte for byte, checked column by column here). read_x_ext's own W side, gating,
       per-molecule RR, groups, molecule bootstrap, X4 / X6, A' consistency and world model run unchanged; its CV columns come from
       m_read.py's role-mapped read_x (m/read_x views, m/build), the very module object m_read configures (load_module is patched to
       hand it over instead of executing read_x.py a second time).
  Rebound in read_x_ext's namespace: the output paths (OUT ... DRY_DIR -> m/ext_read), DRY_S5_TABLES (-> m_read's vs-W dry tables),
  MODEL_SHAS (-> the 15 XENC-M model.pt), REG_MARKS (+ R22, R22 supplement 1), load_module (read_x := m_read's), replay_checks /
  overlay_checks (-> the X_M lists' records: m/ext/lists.json, research.json, the converter gate, the 15 models), load_lists (key_x
  from X_M's lists; 'standin' = the zero stand-in rows of m_ext_rerank --gate converted by m_ext_lists.convert), registration_state
  (+ this file's sha256 in registration.md).
vs X_P2 (--vs-p2; R22-g (ii), S7; its own O_EXCL marker runs/probes/xenc/m/ext_read_vs_p2/read.started): the same W side and known
  answers, then per molecule d = RR(X_M) - RR(X_P2) with both lists from the research side (X_P2: m_ext_lists --p2-research, = P2's src_l1
  by the L1 gate), the gate of G6 (gate-in molecules: both G6's A', d = 0) and read_x_ext's list_ranks / gated_rr / summary; groups as
  read_x_ext's x_quantities (all 1,192, batches, NP-like, class-1-like, MycoMSBase 161, timsTOF = e180 u MycoMSBase 647, all without
  e180); for_decide_vs_p2 = d_ext / T_tims external / MycoMSBase / X4 / X6 of the paired difference, each with its molecule-bootstrap SE
  (2,000, seed 0) - the external inputs of supplement 1 item 4 and of item 6's paired differences.
Dry runs never read X_M's or X_P2's key_x: --dry w (X := W), --dry zero (X := the zero stand-in lists); --vs-p2 --dry w (X_M := W, X_P2 :=
W: every d exactly 0), --vs-p2 --dry zero (X_M := zero stand-in lists, X_P2 := W).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_read_ext.py --dry w|zero [--vs-p2]
    (formal, the main session after registration)  .../m_read_ext.py ; .../m_read_ext.py --vs-p2
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m_read as MR  # noqa: E402      (imports P2's read_x.py once; MR.configure(False) maps it to XENC-M's views)
import m_wrapc as MC  # noqa: E402
import x2c  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

XE_PATH = MC.P2_CODE / "read_x_ext.py"
XE_SHA_TESTED = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"     # read_x_ext.py as wired and tested here
OUT = MC.OUT / "ext_read"
OUT_VS = MC.OUT / "ext_read_vs_p2"
X_LISTS = MC.OUT / "ext"                                  # m_ext_rerank (rows) + m_ext_lists (lists) of the 15 XENC-M matchers
P2R_LISTS = MC.OUT / "ext_p2research"                     # m_ext_lists --p2-research
ZERO_ROWS = MC.OUT / "ext_gate" / "zero"                  # m_ext_rerank --gate, A's zero stand-in rows
LIST_COLS = ["batch", "molecule_id", "qidx", "s_star", "gate_out", "pos", "key_w"]


def load_xe():
    h = x2c.sha256(XE_PATH)
    if h != XE_SHA_TESTED and os.environ.get("XENC_M_ALLOW_XE_SHA") != h:
        raise SystemExit(f"read_x_ext.py is {h}, not the tested {XE_SHA_TESTED}: re-check the role mapping (or set XENC_M_ALLOW_XE_SHA={h})")
    spec = importlib.util.spec_from_file_location("read_x_ext", XE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_x_ext"] = mod
    spec.loader.exec_module(mod)
    return mod, h


XE, XE_SHA = load_xe()
MR.configure(False)
RX = MR.RX
_ORIG = {n: getattr(XE, n) for n in ("load_module", "load_lists", "registration_state")}


def model_shas_m():
    return {n: h for n, h in MR.model_shas_m().items()}


def x_lists_record():
    """The X_M lists' provenance (formal): m/ext/lists.json by m_ext_lists (converter gate passed, this script's sha256) from
    m_ext_rerank's rows with the 15 registered XENC-M fold matchers."""
    import m_ext_lists as ML
    lj = X_LISTS / "lists.json"
    rec = {"lists_json": str(lj), "exists": lj.is_file()}
    if not lj.is_file():
        return rec, False
    L = json.loads(lj.read_text())
    rr = json.loads((X_LISTS / "research.json").read_text()) if (X_LISTS / "research.json").is_file() else {}
    models = {Path(m["path"]).parent.name: m.get("sha256") for m in (rr.get("models") or [])}
    want = model_shas_m()
    rec.update({"lists_json_sha256": x2c.sha256(lj), "converter_sha256": L.get("script_sha256"), "converter_is_this_m_ext_lists": L.get("script_sha256") == x2c.sha256(ML.__file__),
                "research_json_sha256": x2c.sha256(X_LISTS / "research.json") if (X_LISTS / "research.json").is_file() else None,
                "research_json_equal_lists_record": L.get("research_json_sha256") == (x2c.sha256(X_LISTS / "research.json") if (X_LISTS / "research.json").is_file() else None),
                "models (research.json)": models, "15 models = m/models' fold matchers": bool(models == want and len(models) == 15 and all(want.values())),
                "lists files = record": {b: x2c.sha256(X_LISTS / f"lists_f{b}.parquet") == v.get("lists_sha256") for b, v in L.get("batches", {}).items()},
                "rows files = record": {b: x2c.sha256(X_LISTS / f"rows_f{b}.parquet") == v.get("rows_sha256") for b, v in L.get("batches", {}).items()}})
    ok = bool(rec["converter_is_this_m_ext_lists"] and rec["research_json_equal_lists_record"] and rec["15 models = m/models' fold matchers"]
              and len(rec["lists files = record"]) == 5 and all(rec["lists files = record"].values()) and all(rec["rows files = record"].values()))
    return rec, ok


MODE = {"mode": None}


def replay_checks_m(rep):
    """read_x_ext.replay_checks -> the X_M lists' records (P2's replay is only the W side's source here). Required in the formal run;
    the dry / kat runs (stand-in lists, run before any real XENC-M model exists) record them without requiring them."""
    rec, ok = x_lists_record()
    out = {"X_M lists (m/ext/lists.json)": rec, "W side": "P2's src_e2e lists (replay.json pinned, unchanged)", "required": MODE["mode"] == "formal"}
    return out, bool(ok or MODE["mode"] != "formal")


def overlay_checks_m():
    ms = model_shas_m()
    text = XE.REG.read_text(encoding="utf-8")
    rec = {"XENC-M fold matchers": {n: {"sha256": h, "registered": bool(h and h in text)} for n, h in ms.items()}, "required": MODE["mode"] == "formal"}
    ok = bool(len(ms) == 15 and all(v["sha256"] and v["registered"] for v in rec["XENC-M fold matchers"].values()))
    rec["models_pass"] = ok
    rec["pass"] = bool(ok or MODE["mode"] != "formal")
    return rec


def load_module_m(path, want, name):
    """read_x.py -> m_read's configured module (the same file, sha256 checked; never executed twice); anything else unchanged."""
    if Path(path).resolve() == Path(XE.READ_X_PATH).resolve():
        got = x2c.sha256(path)
        if got != want or Path(RX.__file__).resolve() != Path(path).resolve():
            XE.refuse(f"{path}: SHA256 {got} is not the pinned {want}, or m_read imported another read_x")
        sys.modules[name] = RX
        return RX
    return _ORIG["load_module"](path, want, name)


def _swap_key_x(t, src_dir, what):
    """t: read_x_ext's W-side frame (key_x := key_w); key_x replaced by src_dir's lists_f<b> after their W side is checked equal."""
    out = []
    for b, name in enumerate(XE.BATCH_ORDER):
        tb = t[t.batch_name == name].reset_index(drop=True)
        s = pd.read_parquet(src_dir / f"lists_f{b}.parquet", columns=LIST_COLS + ["key_x"])
        s["molecule_id"] = s.molecule_id.astype(str)
        same = bool(len(s) == len(tb) and all(np.array_equal(s[c].to_numpy(), tb[c].to_numpy()) for c in ("batch", "molecule_id", "qidx", "gate_out", "pos", "key_w"))
                    and np.array_equal(s.s_star.to_numpy(np.float64), tb.s_star.to_numpy(np.float64), equal_nan=True))
        if not same:
            raise XE.PreMarkerFail(f"batch {name}: {what}'s W side differs from P2's src_e2e lists")
        tb["key_x"] = s.key_x.to_numpy(object)
        out.append(tb)
    return pd.concat(out, ignore_index=True)


def zero_lists_dir():
    """The zero stand-in's lists (m_ext_rerank --gate rows, A's zero stand-in, converted by m_ext_lists.convert into a private dir)."""
    import m_ext_lists as ML
    d = OUT / "_zero_lists"
    d.mkdir(parents=True, exist_ok=True)
    for b in range(5):
        lists, keys = ML.src(b)
        x, chk = ML.convert(pd.read_parquet(ZERO_ROWS / f"rows_f{b}.parquet"), lists, keys)
        if not chk["ok"]:
            raise XE.PreMarkerFail(f"zero stand-in rows of batch {b}: converter checks failed")
        x.to_parquet(d / f"lists_f{b}.parquet", index=False)
    return d


def load_lists_m(x_source):
    """read_x_ext.load_lists with X := X_M: 'lists' (formal) key_x from m/ext/lists_f<b>; 'w' unchanged (key_x := key_w); 'standin' =
    the zero stand-in's lists. The W side always read_x_ext's own (src_e2e, replay.json's SHA256)."""
    t, rep, rec = _ORIG["load_lists"]("w")
    rec["x_source"] = x_source
    if x_source == "lists":
        t = _swap_key_x(t, X_LISTS, "X_M's lists")
        rec["x_lists"] = {b: x2c.sha256(X_LISTS / f"lists_f{b}.parquet") for b in range(5)}
    elif x_source == "standin":
        d = zero_lists_dir()
        t = _swap_key_x(t, d, "the zero stand-in's lists")
        rec["standin"] = {"rows": str(ZERO_ROWS), "lists": {b: x2c.sha256(d / f"lists_f{b}.parquet") for b in range(5)}}
    return t, rep, rec


def registration_state_m(me, formal):
    rec, text = _ORIG["registration_state"](me, formal)
    mine = x2c.sha256(__file__)
    rec["m_read_ext_sha256"] = mine
    rec["m_read_ext_registered"] = mine in text
    rec["m_read_sha256_registered"] = x2c.sha256(MR.__file__) in text
    if not (rec["m_read_ext_registered"] and rec["m_read_sha256_registered"]):
        rec["problems"] = rec["problems"] + ["m_read_ext.py / m_read.py not registered"]
        rec["pass"] = False
        if formal:
            XE.refuse("the TUNE registration: m_read_ext.py / m_read.py sha256 missing")
    return rec, text


def install(out):
    XE.OUT = out
    XE.OUT_JSON, XE.OUT_MD, XE.OUT_STARTED, XE.OUT_STOPPED = out / "ext_read.json", out / "ext_read.md", out / "read.started", out / "ext_read_stopped.json"
    XE.OUT_RR, XE.OUT_RR_MYCO = out / "ext_rr_x.parquet", out / "ext_rr_x_myco.parquet"
    XE.FORMAL_OUTPUTS = (XE.OUT_JSON, XE.OUT_MD, XE.OUT_STARTED, XE.OUT_STOPPED, XE.OUT_RR, XE.OUT_RR_MYCO)
    XE.KAT_DIR, XE.DRY_DIR = out / "kat", out / "dry"
    XE.DRY_S5_TABLES = MR.dirs(False)["RX"] / "dry" / "s5" / "ranks"
    XE.MODEL_SHAS = {n: (h or f"<missing m/models/{n}/model.pt>") for n, h in model_shas_m().items()}   # a missing model is never registered
    XE.REG_MARKS = tuple(XE.REG_MARKS) + ("## 附录 R22", "## 附录 R22 补记 1")
    XE.load_module = load_module_m
    XE.replay_checks = replay_checks_m
    XE.overlay_checks = overlay_checks_m
    XE.load_lists = load_lists_m
    XE.registration_state = registration_state_m
    XE.READ_START_DEADLINE_UTC = MC.READ_START_DEADLINE_UTC          # R22-i: 12-11 18:00 AZ (P2's was 12-13 03:00 AZ)


# ---------------------------------------------------------------------------------------------------------------- vs X_P2 (ii)
def pair_lists(C, src_m, src_p):
    """Per molecule (C.frame order) the gated RR of two key_x sources: 'w' (key_w), 'x_m' (m/ext), 'zero' (the zero stand-in), 'p2r'
    (m/ext_p2research); the W side checked equal to src_e2e's for each."""
    t, _, _ = _ORIG["load_lists"]("w")
    f = C.frame
    out = {}
    for tag, src in (("m", src_m), ("p", src_p)):
        if src == "w":
            lt = t
        elif src == "x_m":
            lt = _swap_key_x(t, X_LISTS, "X_M's lists")
        elif src == "zero":
            lt = _swap_key_x(t, zero_lists_dir(), "the zero stand-in's lists")
        elif src == "p2r":
            lt = _swap_key_x(t, P2R_LISTS, "X_P2's research-side lists")
        else:
            raise SystemExit(src)
        col = "key_w" if src == "w" else "key_x"
        rank = XE.list_ranks(lt, C.lab, col).reindex(f.index).to_numpy(np.int64)
        out[tag] = XE.gated_rr(C.EX6, f.arm_c.to_numpy(object), f.rank_AC.to_numpy(), rank)
    return out["m"], out["p"]


def vs_quantities(C, rr_m, rr_p):
    f = C.frame
    d = pd.Series(np.asarray(rr_m, np.float64) - np.asarray(rr_p, np.float64), index=f.index)
    gated = f.arm_c.to_numpy(object) == "a_prime"
    if (d.to_numpy()[gated] != 0).any():
        raise XE.Stopped("a gate-in molecule with X_M != X_P2 (both are G6's A')")
    main, myco = C.main, C.myco
    dm, dy = d.reindex(main.index).to_numpy(np.float64), d.reindex(myco.index).to_numpy(np.float64)
    groups = {g: XE.summary(C.EX6, dm[m]) for g, m in C.g_c.items() if m.any()}
    groups["MycoMSBase"] = XE.summary(C.EX6, dy)
    groups["all + MycoMSBase (1,353, report)"] = XE.summary(C.EX6, np.concatenate([dm, dy]))
    groups["all without e180 (706, report)"] = XE.summary(C.EX6, dm[main.batch.to_numpy(object) != "e180"])
    tims_mask = f.batch.isin(["e180", "myco"]).to_numpy()
    if not (np.array_equal(tims_mask, f.instrument.to_numpy(object) == "timstof") and int(tims_mask.sum()) == XE.N_TIMS):
        raise XE.Stopped("the timsTOF molecules are not e180 u MycoMSBase")
    tims = XE.summary(C.EX6, d.to_numpy()[tims_mask])
    allg = groups["all"]
    fd = {"d_ext": allg["mean"], "se_ext": allg["se_boot"], "n_ext": allg["n"], "d_ext_tims": tims["mean"], "se_ext_tims": tims["se_boot"],
          "n_ext_tims": tims["n"], "d_myco": groups["MycoMSBase"]["mean"], "se_myco": groups["MycoMSBase"]["se_boot"], "n_myco": groups["MycoMSBase"]["n"],
          "x4_e180": groups["batch e180"]["mean"], "se_x4_e180": groups["batch e180"]["se_boot"], "n_e180": groups["batch e180"]["n"],
          "x4_np_like": groups["NP-like"]["mean"], "se_x4_np_like": groups["NP-like"]["se_boot"], "n_np_like": groups["NP-like"]["n"],
          "x6_myco": groups["MycoMSBase"]["mean"], "se_x6_myco": groups["MycoMSBase"]["se_boot"]}
    if (fd["n_ext"], fd["n_ext_tims"], fd["n_myco"], fd["n_e180"], fd["n_np_like"]) != (XE.N_EXT, XE.N_TIMS, XE.N_MYCO, 486, 500):
        raise XE.Stopped(f"denominators {fd}")
    gout = ~gated
    moves = {"gate-out molecules": int(gout.sum()), "RR differs (gate-out)": int(((d != 0).to_numpy() & gout).sum()),
             "X_M better / X_P2 better": [int((d > 0).sum()), int((d < 0).sum())]}
    return fd, groups, tims, moves


def run_vs_p2(mode):
    """mode: formal | dry-w | dry-zero."""
    me = x2c.sha256(XE_PATH)
    formal = mode == "formal"
    if Path.cwd().resolve() != XE.ROOT.resolve():
        XE.refuse(f"run from {XE.ROOT}")
    out_dir = OUT_VS if formal else OUT_VS / "dry" / mode.split("-", 1)[1]
    started = OUT_VS / "read.started"
    rec = {"kind": "xenc_m_ext_read_vs_p2", "mode": mode, "read_x_ext_sha256": me, "m_read_ext_sha256": x2c.sha256(__file__), "started_utc": XE.utc_now()}
    if formal and (started.exists() or (OUT_VS / "ext_read_vs_p2.json").exists()):
        XE.refuse(f"the vs-p2 external pairing runs once; {started} exists")
    if formal and XE.utc_now() > MC.READ_START_DEADLINE_UTC:
        XE.refuse(f"past XENC-M's reading start deadline {MC.READ_START_DEADLINE_UTC} (12-11 18:00 AZ, R22-i)")
    reg, _ = XE.registration_state(me, formal)
    rec["registration"] = reg
    rec["memory"] = XE.admit()
    C = XE.Ctx()
    XE.load_modules(C)
    rec["inputs_sha256"] = XE.pinned_inputs()
    try:
        lists, _, lrec = _ORIG["load_lists"]("w")
        XE.per_molecule(C)
        lrec["structure"] = XE.structure_checks(C, lists, check_x=False)
        if not lrec["structure"]["pass"]:
            raise XE.PreMarkerFail("the W lists' structure")
        kw = XE.w_columns(C, lists)
        rec["known_answers_w"] = kw
        if not kw["pass"]:
            raise XE.PreMarkerFail("a W known answer failed")
        if formal:
            xr, xok = x_lists_record()
            pr = json.loads((P2R_LISTS / "lists.json").read_text()) if (P2R_LISTS / "lists.json").is_file() else {}
            p_ok = bool(pr.get("what", "").startswith("X_P2 research-side lists") and all(v.get("equal_src_l1 (L1)") for v in pr.get("batches", {}).values())
                        and len(pr.get("batches", {})) == 5 and all(x2c.sha256(P2R_LISTS / f"lists_f{b}.parquet") == v.get("lists_sha256")
                                                                     for b, v in pr.get("batches", {}).items()))
            rec["X_M lists"], rec["X_P2 research lists"] = xr, {"record": str(P2R_LISTS / "lists.json"), "pass": p_ok}
            if not (xok and p_ok):
                raise XE.PreMarkerFail("the X_M / X_P2 lists' records")
    except XE.PreMarkerFail as e:
        rec["failed_before_marker"] = str(e)
        XE.write_json(out_dir / "ext_read_vs_p2_failed_before_marker.json", rec)
        print(f"CHECK FAILED BEFORE THE MARKER: {e}", file=sys.stderr, flush=True)
        return 4
    if formal:
        OUT_VS.mkdir(parents=True, exist_ok=True)
        fd_ = os.open(started, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd_, f"{XE.utc_now()} pid {os.getpid()} m_read_ext.py --vs-p2 {x2c.sha256(__file__)}\n".encode())
        os.close(fd_)
        rec["started_marker"] = str(started)
    src_m, src_p = {"formal": ("x_m", "p2r"), "dry-w": ("w", "w"), "dry-zero": ("zero", "w")}[mode]
    rr_m, rr_p = pair_lists(C, src_m, src_p)
    fd, groups, tims, moves = vs_quantities(C, rr_m, rr_p)
    rec.update({"for_decide_vs_p2": fd, "groups": groups, "timsTOF (e180 u MycoMSBase)": tims, "moves (report)": moves,
                "definition": "d = RR(X_M) - RR(X_P2) per molecule in G6 (both research-side lists on the same ext_export evidence; gate-in: "
                              "both G6's A', d = 0); SE = sd (ddof 1) of 2,000 molecule-bootstrap means, rng seed 0 (read_x_ext.summary)",
                "sources": {"X_M": src_m, "X_P2": src_p}})
    if not formal:
        rec["dry_expectations"] = {"every d exactly 0": bool(np.array_equal(rr_m, rr_p)),
                                   "every group mean 0 and SE 0": all(v["mean"] == 0 and v["se_boot"] == 0 for v in groups.values())}
        rec["checks_pass"] = bool(all(rec["dry_expectations"].values()))
    else:
        rec["checks_pass"] = True
    rec["finished_utc"] = XE.utc_now()
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = XE.write_json(out_dir / "ext_read_vs_p2.json", rec)
    XE.log(f"written {out_dir / 'ext_read_vs_p2.json'} (sha256 {sha}); checks_pass {rec['checks_pass']}")
    return 0 if rec["checks_pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kat", action="store_true", help="read_x_ext's known answers only (no X) -> m/ext_read/kat/kat.json")
    g.add_argument("--dry", choices=["w", "zero"])
    ap.add_argument("--vs-p2", action="store_true")
    a = ap.parse_args()
    install(OUT)
    if a.vs_p2:
        if a.kat:
            raise SystemExit("--kat is the vs-W reader's")
        sys.exit(run_vs_p2(f"dry-{a.dry}" if a.dry else "formal"))
    mode = "kat" if a.kat else (f"dry-{a.dry}" if a.dry else "formal")
    MODE["mode"] = mode
    sys.exit(XE.run(mode))


if __name__ == "__main__":
    main()
