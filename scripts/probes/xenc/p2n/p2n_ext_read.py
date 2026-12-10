#!/usr/bin/env python
"""XENC P2' external reading (TUNE registration appendix R23: "外部：研究侧重排（x2_ext_rerank 的口径加同一掩码）→ 名单 → P2 的外部读数器
（sha 登记后），key_x := X_P2′"). P2's external reader scripts/probes/xenc/p2/read_x_ext.py is loaded UNCHANGED (by path, its sha256
checked: READ_X_EXT_SHA_TESTED or P2N_ALLOW_XE_SHA) and run with these rebindings in its namespace - nothing else:
  OUT, OUT_JSON, OUT_MD, OUT_STARTED, OUT_STOPPED, OUT_RR, OUT_RR_MYCO, FORMAL_OUTPUTS, KAT_DIR, DRY_DIR
                  -> runs/probes/xenc/p2n/ext_read (arm p2n: X = X_P2') or runs/probes/xenc/p2n/ext_read_p2r (arm p2r: X = X_P2's research-side
                     lists, R22-g / R23 (b): the X_P2 side of the external pairing; run only after P2's formal external reading)
  MODEL_SHAS      -> the X lists' matchers: arm p2n the 15 P2' model.pt (registration_state then requires them in registration.md);
                     arm p2r P2's 15 (unchanged)
  REG_MARKS       -> + "## 附录 R23"
  registration_state -> its own, plus: this file's, p2n_ext_lists.py's, p2n_c.py's (arm p2n also p2n_ext_rerank.py's, p2n_read.py's and
                     p2n_stats.py's) sha256 and appendix R23 in registration.md (formal: refused otherwise)
  overlay_checks  -> its own check run with P2's matchers (the W side: the src_e2e replay whose key_w is read, unchanged) + the X lists'
                     provenance: lists.json (p2n_ext_lists.py, gate passed, this converter's sha256) -> research.json (sha256 recorded) whose
                     models are MODEL_SHAS (arm p2n: and the mask record); required in the formal run, reported in dry / kat runs
  load_lists      -> its own load_lists("w") for the W side (src_e2e lists, SHA256 = replay.json's; key_x never read there), then key_x from
                     the X lists (lists_f<b>.parquet, SHA256 = lists.json's) after checking that their W columns (batch, molecule_id, qidx,
                     s_star, gate_out, pos, key_w) equal src_e2e's row for row; x_source "standin" (dry zero) -> P2''s zero stand-in lists
                     runs/probes/xenc/p2n/ext_lists_gate/zero (gate Z: key_x = key_w); "w" unchanged
  arm p2n only:   load_module -> for "read_x": the read_x module p2n_read.py imported and role-mapped (same file, sha256 checked; a second
                     load would re-apply read_x's read_s7 patches); DRY_S5_TABLES -> runs/probes/xenc/p2n/read_x/dry/s5/ranks (p2n_read's
                     formal dry tables, kind s5). So the cv columns of the world model are X_P2''s and the formal reading requires p2n_read's
                     views of the real X_P2' build and its gate records.
  arm p2r:        read_x loaded by read_x_ext itself (P2's views and records: the cv columns are X_P2's).
Everything else - refusals, W known answers, world model, the O_EXCL marker <out>/read.started, ext_rr_x.parquet / ext_rr_x_myco.parquet,
for_decide - is read_x_ext's own; its output files are not touched (this file writes <out_dir>/p2n_wrapper.json beside them).
Why key_w is not swapped for X_P2's lists: read_x_ext's W known answers pin key_w to G6's S-arm dump (structure_checks, w_columns); the
paired external statistics X_P2' - X_P2 are taken per molecule from the two readings' tables (p2n_ext_pair.py): RR(X_P2') - RR(X_P2r) =
[RR(X_P2') - RR(W)] - [RR(X_P2r) - RR(W)], the same molecules, the same gate, the same labels.
Modes: --kat | --dry w | --dry zero | (none: formal, once); --arm p2n (default) | p2r.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ext_read.py --dry w
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ext_read.py                  (formal, arm p2n, once)
"""
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/root/Enveda-CASMI-2026")
XE_PATH = HERE.parent / "p2" / "read_x_ext.py"
READ_X_EXT_SHA_TESTED = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"
P2N = ROOT / "runs/probes/xenc/p2n"
P2_EXT_READ_JSON = ROOT / "runs/probes/xenc/p2/ext_read/ext_read.json"
LISTS_GATE = P2N / "ext_lists_gate"
ARMS = {"p2n": {"out": P2N / "ext_read", "lists": P2N / "ext", "files": ("p2n_ext_read.py", "p2n_ext_lists.py", "p2n_c.py", "p2n_ext_rerank.py", "p2n_read.py",
                                                                       "p2n_stats.py")},
        "p2r": {"out": P2N / "ext_read_p2r", "lists": P2N / "ext_p2r", "files": ("p2n_ext_read.py", "p2n_ext_lists.py", "p2n_c.py")}}
STATE = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_xe():
    h = sha256(XE_PATH)
    if h != READ_X_EXT_SHA_TESTED and os.environ.get("P2N_ALLOW_XE_SHA") != h:
        raise SystemExit(f"read_x_ext.py is {h}, not the tested {READ_X_EXT_SHA_TESTED}: re-check the rebindings (or set P2N_ALLOW_XE_SHA={h})")
    spec = importlib.util.spec_from_file_location("read_x_ext", XE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_x_ext"] = mod
    spec.loader.exec_module(mod)
    return mod


def p2n_model_shas():
    out = {}
    for k in range(5):
        for s in range(3):
            p = P2N / "models" / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = sha256(p) if p.is_file() else None
    return out


def x_lists_provenance(XE, lists_dir, arm, model_shas):
    rec = {"dir": str(lists_dir)}
    lj_p = lists_dir / "lists.json"
    if not lj_p.is_file():
        rec.update({"lists.json": None, "pass": False})
        return rec
    lj = json.loads(lj_p.read_text())
    gate_p = LISTS_GATE / "gate.json"
    g = json.loads(gate_p.read_text()) if gate_p.is_file() else {}
    rows_dir = Path(lj["rows_dir"])
    research = json.loads((rows_dir / "research.json").read_text()) if (rows_dir / "research.json").is_file() else {}
    rshas = sorted(m.get("sha256") for m in research.get("models") or [])
    rec.update({"lists.json": sha256(lj_p), "converter = p2n_ext_lists.py now": lj.get("script_sha256") == sha256(HERE / "p2n_ext_lists.py"),
                "lists gate passed (ext_lists_gate/gate.json)": bool(g.get("pass") is True and lj.get("gate_json_sha256") == sha256(gate_p)
                                                                     and g.get("script_sha256") == lj.get("script_sha256")),
                "research.json = the recorded": bool((rows_dir / "research.json").is_file() and sha256(rows_dir / "research.json") == lj.get("research_json_sha256")),
                "research models = MODEL_SHAS (15)": bool(len(rshas) == 15 and rshas == sorted(model_shas.values())),
                "lists files = lists.json's": {b: bool((lists_dir / f"lists_f{b}.parquet").is_file()
                                                       and sha256(lists_dir / f"lists_f{b}.parquet") == lj["batches"][str(b)]["lists_sha256"]) for b in range(5)}})
    if arm == "p2n":
        sys.path.insert(0, str(HERE))
        import p2n_c
        rec["mask record = P2''s"] = research.get("mask") == p2n_c.mask_record()
        rec["P2' rerank: every FoldInputs passed the mask audit"] = bool((research.get("mask_audit") or {}).get("all_pass") is True
                                                                         and (research.get("mask_audit") or {}).get("with_tokens", 0) >= 5)
    rec["pass"] = bool(all(v for k, v in rec.items() if isinstance(v, bool)) and all(rec["lists files = lists.json's"].values()))
    return rec


def install(XE, arm, mode):
    a = ARMS[arm]
    out = a["out"]
    STATE.update({"arm": arm, "mode": mode, "out": out})
    XE.OUT = out
    XE.OUT_JSON, XE.OUT_MD, XE.OUT_STARTED, XE.OUT_STOPPED = out / "ext_read.json", out / "ext_read.md", out / "read.started", out / "ext_read_stopped.json"
    XE.OUT_RR, XE.OUT_RR_MYCO = out / "ext_rr_x.parquet", out / "ext_rr_x_myco.parquet"
    XE.FORMAL_OUTPUTS = (XE.OUT_JSON, XE.OUT_MD, XE.OUT_STARTED, XE.OUT_STOPPED, XE.OUT_RR, XE.OUT_RR_MYCO)
    XE.KAT_DIR, XE.DRY_DIR = out / "kat", out / "dry"
    if "## 附录 R23" not in XE.REG_MARKS:
        XE.REG_MARKS = tuple(XE.REG_MARKS) + ("## 附录 R23",)
    p2_shas = dict(XE.MODEL_SHAS)
    if arm == "p2n":
        sys.path.insert(0, str(HERE))
        import p2n_read            # imports P2's read_x and applies P2''s role mapping to it
        rx = sys.modules["read_x"]
        STATE["p2n_read"] = p2n_read.__file__
        if Path(rx.__file__).resolve() != Path(XE.READ_X_PATH).resolve() or sha256(XE.READ_X_PATH) != XE.READ_X_SHA:
            raise SystemExit("p2n_read's read_x is not read_x_ext's pinned read_x.py")
        ms = p2n_model_shas()
        if mode == "formal" and not all(ms.values()):
            raise SystemExit("P2' models missing")
        XE.MODEL_SHAS = ms
        XE.DRY_S5_TABLES = P2N / "read_x/dry/s5/ranks"
        orig_load_module = XE.load_module

        def load_module(path, want, name):
            if name == "read_x":
                mod = sys.modules["read_x"]
                if Path(mod.__file__).resolve() != Path(path).resolve() or sha256(path) != want:
                    XE.refuse(f"read_x: {mod.__file__} is not the pinned {path}")
                return mod
            return orig_load_module(path, want, name)
        XE.load_module = load_module
    orig_overlay, orig_load_lists, orig_reg = XE.overlay_checks, XE.load_lists, XE.registration_state

    def overlay_checks():
        saved = XE.MODEL_SHAS
        XE.MODEL_SHAS = p2_shas
        try:
            p2 = orig_overlay()
        finally:
            XE.MODEL_SHAS = saved
        xl = x_lists_provenance(XE, a["lists"], arm, XE.MODEL_SHAS)
        need = STATE["mode"] == "formal"
        return {"xenc_spec.json": p2.get("xenc_spec.json"), "W side: P2's overlay check (P2's matchers; the src_e2e replay)": p2,
                "X lists provenance": xl, "X lists provenance required (formal)": need, "pass": bool(p2["pass"] and (xl["pass"] or not need))}

    def load_lists(x_source):
        lists, rep, rec = orig_load_lists("w")
        rec["x_source"] = x_source
        if x_source == "w":
            return lists, rep, rec
        src_dir = a["lists"] if x_source == "lists" else LISTS_GATE / "zero"
        lj = json.loads((src_dir / "lists.json").read_text())
        keyx, prov = [], {}
        for b, name in enumerate(XE.BATCH_ORDER):
            p = src_dir / f"lists_f{b}.parquet"
            want = lj["batches"][str(b)]["lists_sha256"] if "batches" in lj else lj["lists_sha256"][str(b)]
            got = sha256(p)
            if got != want:
                raise XE.PreMarkerFail(f"{p}: SHA256 {got} differs from {src_dir / 'lists.json'}")
            s = pd.read_parquet(p, columns=XE.LIST_COLS + ["key_x"])
            s["molecule_id"] = s.molecule_id.astype(str)
            w = lists[lists.batch_name.to_numpy(object) == name]
            same = bool(len(s) == len(w) and all(np.array_equal(s[c].to_numpy(), w[c].to_numpy()) for c in ("batch", "molecule_id", "qidx", "gate_out", "pos", "key_w"))
                        and np.array_equal(s.s_star.to_numpy(np.float64), w.s_star.to_numpy(np.float64), equal_nan=True))
            if not same:
                raise XE.PreMarkerFail(f"batch {name}: the X lists' W columns differ from src_e2e's")
            keyx.append(s.key_x.to_numpy(object))
            prov[name] = {"file": str(p), "sha256": got, "w_columns_equal_src_e2e": same}
        lists = lists.copy()
        lists["key_x"] = np.concatenate(keyx)
        rec["p2n_x_lists"] = {"dir": str(src_dir), "lists.json": sha256(src_dir / "lists.json"), "batches": prov}
        return lists, rep, rec

    def registration_state(me, formal):
        rec, text = orig_reg(me, formal)
        files = {n: sha256(HERE / n) for n in a["files"]}
        rec["p2n_files"] = {n: [h, h in text] for n, h in files.items()}
        rec["p2n_appendix_R23"] = "## 附录 R23" in text
        probs = [f"p2n file {n}" for n, (h, ok) in rec["p2n_files"].items() if not ok] + ([] if rec["p2n_appendix_R23"] else ["appendix R23"])
        rec["problems"] = list(rec.get("problems", [])) + probs
        rec["pass"] = bool(rec.get("pass") and not probs)
        if formal and probs:
            XE.refuse("the TUNE registration (P2'): " + "; ".join(probs))
        return rec, text

    XE.overlay_checks, XE.load_lists, XE.registration_state = overlay_checks, load_lists, registration_state
    return {"arm": arm, "out": str(out), "x_lists": str(a["lists"]), "model_shas": XE.MODEL_SHAS, "p2_model_shas (W side)": p2_shas,
            "dry_s5_tables": str(XE.DRY_S5_TABLES), "reg_marks": list(XE.REG_MARKS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kat", action="store_true")
    g.add_argument("--dry", choices=["w", "zero"])
    ap.add_argument("--arm", choices=list(ARMS), default="p2n")
    a = ap.parse_args()
    mode = "kat" if a.kat else (f"dry-{a.dry}" if a.dry else "formal")
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    if a.arm == "p2r" and mode == "formal" and not P2_EXT_READ_JSON.is_file():
        raise SystemExit(f"arm p2r reads X_P2's research lists against W: only after P2's formal external reading ({P2_EXT_READ_JSON} missing)")
    XE = load_xe()
    inst = install(XE, a.arm, mode)
    t0 = time.time()
    rc = XE.run(mode)
    out_dir = XE.OUT if mode == "formal" else (XE.KAT_DIR if mode == "kat" else XE.DRY_DIR / mode.split("-", 1)[1])
    rec = {"wrapper": "p2n_ext_read.py", "wrapper_sha256": sha256(__file__), "read_x_ext_sha256": sha256(XE_PATH), "mode": mode, "exit": rc,
           "install": inst, "seconds": round(time.time() - t0, 1), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "p2n_wrapper.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
