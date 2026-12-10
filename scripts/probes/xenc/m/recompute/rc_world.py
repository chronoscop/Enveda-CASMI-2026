#!/usr/bin/env python
"""XENC-M - the world models of the independent recomputation: world_g6.world (/root/wt-deploy5/scripts/probes/deploy5/world_g6.py,
sha256 4f4ef869..., a pure function imported unchanged as the task allows; = s2_read.world's computation) with its dependencies
FINAL-REVIEW's fr_common and popkey's world module (weights) from the b9cf63d snapshot, fed with THIS recomputation's own columns
(rc_cv.py's cv_columns.npz: gated RR / strict RR of X_M, W, X_P2, P0 and its own popularity bins; rc_ext.py's ext_molecules.parquet:
P0 = ext_rr_g5 rr_N_pk, W = clip(P0 + d12_6, 0, 1), X_M = clip(W + d, 0, 1)). Names as the readings' (candidate "S_g7", reference
"S_g5", partner "P0"; world_g6 sorts them).
  vs W     cv: (X_M, P0) vs (W, P0) and the partner switch, cold and dpm; external (cv / ext / ext2 / ext_ma / ext2_ma) cold and dpm
  vs X_P2  cv: (X_M, P0) vs (X_P2, P0) and the partner switch, cold and dpm
Writes runs/probes/xenc/m/recompute/world.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/m/recompute"
SNAP = ROOT / "runs/probes/nnrlong/5fold/code_b9cf63d"
WORLD_G6 = Path("/root/wt-deploy5/scripts/probes/deploy5/world_g6.py")
PINS = {"world_g6.py": "4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c",
        "fr_common.py": "2766ff988978324013f2b84bf11785a57392cea6c573054986b03af1fc1a384a",
        "world.py (popkey, weights)": "d1f9b15ad3124669d30cd0a83377cf736cd4327e84e92cf7caad1f529dee13b2"}
N = 20000
X, REF, P0 = "S_g7", "S_g5", "P0"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def modules():
    sys.path.insert(0, str(SNAP / "scripts/probes/nmstack"))
    import nm_core as C
    sys.path.insert(0, str(C.WT / "scripts/probes/final_review"))
    import fr_common as F
    import world as Wm
    spec = importlib.util.spec_from_file_location("world_g6_pure", WORLD_G6)
    W6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W6)
    files = {"world_g6.py": str(WORLD_G6), "fr_common.py": F.__file__, "world.py (popkey, weights)": Wm.__file__}
    got = {k: sha256(p) for k, p in files.items()}
    if got != PINS:
        raise SystemExit(f"module files differ from the readings' pins: {files} {got}")
    return F, Wm, W6, {k: {"path": str(Path(files[k]).resolve()), "sha256": got[k]} for k in files}


def main():
    F, Wm, W6, mods = modules()
    cvz = np.load(OUT / "cv_columns.npz", allow_pickle=False)
    R = SimpleNamespace(bins=(cvz["bin_coco"], cvz["bin_best"], cvz["ref_share"]))
    RS = SimpleNamespace(F=F, W=Wm)
    d0 = F.Data(reps=10, guards=False)
    if not np.array_equal(d0.qidx, cvz["qidx"]) or not np.array_equal(d0.P, cvz["P"]):
        raise SystemExit("the world's Data rows / C_strict set differ from the recomputation's")
    del d0
    em = pd.read_parquet(OUT / "ext_molecules.parquet")
    m = em[em.batch != "myco"]
    if len(m) != 1192:
        raise SystemExit("not 1,192 external molecules")
    col = {k: (cvz[f"RR_{k}"], cvz[f"ST_{k}"]) for k in ("X", "W", "P", "P0")}
    ext = {"X": pd.Series(m.ext_X.to_numpy(np.float64), index=m.index), "W": pd.Series(m.ext_W.to_numpy(np.float64), index=m.index),
           "P0": pd.Series(m.ext_P0.to_numpy(np.float64), index=m.index)}
    out = {"kind": "xenc_m_recompute_world", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "modules": mods,
           "inputs": {"cv_columns.npz": sha256(OUT / "cv_columns.npz"), "ext_molecules.parquet": sha256(OUT / "ext_molecules.parquet")}, "worlds": N}
    for mode, ref in (("vs_W", "W"), ("vs_P2", "P")):
        cvonly = {X: (*col["X"], None), REF: (*col[ref], None), P0: (*col["P0"], None)}
        o = {}
        for cold in ("cold", "dpm"):
            log(f"{mode}: (X, P0) vs (ref, P0), {cold}, cv only")
            o[f"cv ({cold})"] = W6.world(RS, R, cold, cvonly, X, REF, P0, N, with_ext=False)["cv"]
            log(f"{mode}: partner switch, {cold}, cv only")
            o[f"partner switch cv ({cold})"] = W6.world(RS, R, cold, cvonly, REF, P0, X, N, with_ext=False)["cv"]
            if mode == "vs_W":
                tabs = {X: (*col["X"], ext["X"]), REF: (*col["W"], ext["W"]), P0: (*col["P0"], ext["P0"])}
                log(f"{mode}: (X, P0) vs (W, P0), {cold}, with the external columns")
                o[f"ext models ({cold})"] = W6.world(RS, R, cold, tabs, X, REF, P0, N, with_ext=True)
                if cold == "cold":
                    log(f"{mode}: partner switch, cold, with the external columns")
                    o["partner switch ext models (cold)"] = W6.world(RS, R, cold, tabs, REF, P0, X, N, with_ext=True)
        out[mode] = o
        log(f"{mode}: cv (cold) {o['cv (cold)']['d']:+.12f}" + (f"; ext (cold) {o['ext models (cold)']['ext']['d']:+.12f}" if mode == "vs_W" else ""))
    out["vs_W"]["cv value with ext = cv only (cold, exact)"] = out["vs_W"]["ext models (cold)"]["cv"] == out["vs_W"]["cv (cold)"]
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - T0
    (OUT / "world.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"wrote world.json; peak {out['peak_rss_gb']:.1f} GB")


if __name__ == "__main__":
    main()
