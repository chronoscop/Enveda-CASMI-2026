#!/usr/bin/env python
"""GNN-long step 2, world models of the external reading (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix
D): (S_g, B'_P) against (A'_P, B'_P), Delta E[max] under the cv, ext and ext2 models (ext_ma / ext2_ma reported), split into the mean
term E[D_S_g - D_A'] and the rest. FINAL-REVIEW's monte_carlo (prior FR, 20,000 worlds, seed 1), the cold slot weighted by dpm_rowkey
(the line) and by the stored dpm (reported). NNR-LONG's world_nl.py (nnrlong d4f0d23) with the GNN-long five-fold reader:

  CV (93,348 instances): the GNN-long reader's Reader (scripts/probes/gnnlong5f/s2_read.py, SHA256 a1eb1f10..., the file of the
     five-fold reading) on its rank tables runs/probes/gnnlong/5fold/s2/build: S_g, A'_P = A_P, B'_P = Bp_P (the gate splice of the
     reading), added as s2_read.world() adds them (names nm_<name>, cons ["A", "B", ...] sorted), plus the external RR column
  external (1,192 molecules; ext_read_gl.py's ext_rr_gl.parquet): A' = rr_A_pk (POPKEY s69), S_g = rr_N_pk = clip(rr_A_pk + d, 0, 1),
     B' = rr_B_pk (POPKEY B69)
Lines (registration section 5): Delta E[max] >= 0 under cv and ext (cold = dpm_rowkey); ext2 (and ext_ma, ext2_ma) report only.
Built-in check (real): the cv model's Delta E[max] and mean term for cold and dpm equal the five-fold reading's world entry
(runs/probes/gnnlong/5fold/s2/read/read.json "world (line 4)") within 1e-12; the reading's decision must be "pass_1_to_4": true.

  real   after ext_read_gl.py (refused without STEP2_GO, its ext_rr_gl.parquet / ext_read_gl.json, when world_gl.json exists, or when
         registration_5fold_appendix_D.md does not match its .sha256 file or does not carry this file's SHA256)
  --dry --ranks <dir>  S_g := A'_P on the CV (the Reader on dry tables, s2_read.py --make-dry <dir>: S := A'_NL from NNR-LONG's
         archive, no S rank) and the external table <dry-dir>/ext_rr_gl_dry.parquet (rr_N_pk = rr_A_pk): every Delta must be exactly 0.
         Known-answer test in the same run: the cv model with the ungated dry S (= A'_NL) against A'_P must reproduce NNR-LONG's five-fold
         world entry (runs/probes/nnrlong/5fold/read/read.json, "A'_NL vs A'_P ...") within 1e-12 (d and mean term, cold and dpm)

    PYTHONPATH=runs/probes/nnrlong/5fold/code_b9cf63d/src python world_gl.py [--runs runs/probes/gnnlong/step2/ext]
Writes <runs>/world_gl.json (with --dry <dry-dir>/world_gl_dry.json).
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
S2_READ = ROOT / "scripts/probes/gnnlong5f/s2_read.py"
S2_READ_SHA = "a1eb1f1076d38c8e631a1b3f12a2110d03faa7312bc83207addfb5e6dbeffb62"
S2 = ROOT / "runs/probes/gnnlong/5fold/s2"
READ_JSON = S2 / "read/read.json"
LABEL = "S_g vs A'_P (P world: (S_g, B'_P) vs (A'_P, B'_P))"
NL_READ_JSON = ROOT / "runs/probes/nnrlong/5fold/read/read.json"
NL_READ_SHA = "01f442ade5b53b7d111df30e4080956389965ad9cf2dd814e0ad11944f630427"
NL_LABEL = "A'_NL vs A'_P (P world: (A'_NL, B'_P) vs (A'_P, B'_P))"
GO = ROOT / "runs/probes/gnnlong/STEP2_GO"
MODELS = ("cv", "ext", "ext2", "ext_ma", "ext2_ma")
LINE_MODELS = ("cv", "ext")
TOL = 1e-12
APPX_D = ROOT / "runs/probes/gnnlong/registration_5fold_appendix_D.md"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_s2_read():
    if sha256(S2_READ) != S2_READ_SHA:
        raise SystemExit(f"{S2_READ} differs from the five-fold reading's reader")
    spec = importlib.util.spec_from_file_location("s2_read", S2_READ)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s2_read"] = mod
    spec.loader.exec_module(mod)
    return mod


def models(SR, R, cold, ext, new_rr, new_st, n=20000):
    """s2_read.world with the external column: per model the switch value statistics of (new, B'_P) vs (A'_P, B'_P)."""
    F, W = SR.F, SR.W
    data = F.Data(reps=10, guards=False)
    if cold == "cold":
        data.stick.weights["dpm"] = W.weights(data, "dpm_rowkey", R.bins)
    tables = {"S_g": (new_rr, new_st, ext["rr_N_pk"]), "A_P": (R.RR["A_P"], R.ST["A_P"], ext["rr_A_pk"]),
              "Bp_P": (R.RR["Bp_P"], R.ST["Bp_P"], ext["rr_B_pk"])}
    names = sorted(tables)
    alias = {nm: f"nm_{nm}" for nm in names}
    for nm in names:
        rr_, st_, ex = tables[nm]
        data.add(alias[nm], cv_rr=rr_, strict_rr=np.where(data.P, st_, np.nan), ext_rr=ex)
    cons = ["A", "B"] + [alias[nm] for nm in names]
    _, mods = F.monte_carlo(data, "FR", n=n, seed=1, cons=cons)
    out = {}
    for model in MODELS:
        cl, M = mods[model]
        j = {c: i for i, c in enumerate(cl)}
        if not {alias["S_g"], alias["A_P"], alias["Bp_P"]} <= set(j):
            out[model] = None
            continue
        x, ya, yb = M[:, j[alias["S_g"]]], M[:, j[alias["A_P"]]], M[:, j[alias["Bp_P"]]]
        d = np.maximum(x, yb) - np.maximum(ya, yb)
        mt = x - ya
        bidx = np.random.default_rng(5).integers(0, len(M), (200, len(M)))
        bm, bt = d[bidx].mean(axis=1), mt[bidx].mean(axis=1)
        out[model] = {"d": float(d.mean()), "d_mc95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                      "mean_term": float(mt.mean()), "mean_term_mc95": [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
                      "rest": float(d.mean() - mt.mean()), "d_q05": float(np.quantile(d, .05)), "d_q95": float(np.quantile(d, .95)),
                      "E_new_Bp": float(np.maximum(x, yb).mean()), "E_Aprime_Bp": float(np.maximum(ya, yb).mean())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/probes/gnnlong/step2/ext"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dry-dir", help="--dry: the folder with ext_rr_gl_dry.parquet (written there too)")
    ap.add_argument("--ranks", help="--dry: the dry S tables (s2_read.py --make-dry <dir>)")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    if args.dry and not (args.dry_dir and args.ranks):
        raise SystemExit("--dry needs --dry-dir and --ranks")
    out_dir = Path(args.dry_dir) if args.dry else Path(args.runs)
    tag = "_dry" if args.dry else ""
    out_file = out_dir / f"world_gl{tag}.json"
    if not args.dry:
        if out_file.exists():
            raise SystemExit(f"{out_file} exists: the reading runs once")
        if not GO.is_file():
            raise SystemExit(f"{GO} missing")
        d_sha = sha256(APPX_D) if APPX_D.is_file() else None
        sha_file = APPX_D.with_suffix(".sha256")
        if d_sha is None or not sha_file.is_file() or sha_file.read_text().split()[0] != d_sha or sha256(__file__) not in APPX_D.read_text():
            raise SystemExit("appendix D is missing, does not match its .sha256 file, or does not carry this script's SHA256")
    ext_file, reading_file = out_dir / f"ext_rr_gl{tag}.parquet", out_dir / f"ext_read_gl{tag}.json"
    reading = json.loads(reading_file.read_text())
    if (reading.get("mode") == "dry") != bool(args.dry):
        raise SystemExit("the external reading's mode differs from this run's")
    ext = pd.read_parquet(ext_file).set_index("molecule_id")
    if len(ext) != 1192:
        raise SystemExit(f"{ext_file}: {len(ext)} molecules")
    SR = load_s2_read()
    res = {"dry": args.dry, "worlds": args.n, "prior": "FR", "seed": 1, "ext_file": str(ext_file), "ext_file_sha256": sha256(ext_file),
           "reading_file_sha256": sha256(reading_file), "s2_read_sha256": S2_READ_SHA, "script_sha256": sha256(__file__)}
    checks = {}
    if args.dry:
        R = SR.Reader(Path(args.ranks))
        res["ranks"] = str(args.ranks)
        if sha256(NL_READ_JSON) != NL_READ_SHA:
            raise SystemExit(f"{NL_READ_JSON} changed")
        stored = json.loads(NL_READ_JSON.read_text())["world"]
        for cold in ("cold", "dpm"):   # known answer: the ungated dry S (= A'_NL) against A'_P reproduces NNR-LONG's world entry
            got = models(SR, R, cold, ext, R.RR["A_S"], R.ST["A_S"], args.n)["cv"]
            for k in ("d", "mean_term"):
                checks[f"known_answer_cv_{cold}_{k}"] = {"got": got[k], "want": stored[cold][NL_LABEL][k],
                                                         "equal": bool(abs(got[k] - stored[cold][NL_LABEL][k]) <= TOL)}
        for cold in ("cold", "dpm"):   # S_g := A'_P (CV) and rr_N_pk = rr_A_pk (the dry external table)
            res[cold] = models(SR, R, cold, ext, R.RR["A_P"], R.ST["A_P"], args.n)
        res["dry_all_zero"] = all(res[c][m]["d"] == 0 and res[c][m]["mean_term"] == 0 for c in ("cold", "dpm") for m in MODELS if res[c][m])
    else:
        s2 = json.loads(READ_JSON.read_text())
        if not (s2.get("decision") or {}).get("pass_1_to_4"):
            raise SystemExit("the five-fold reading did not pass lines 1-4")
        res["five_fold_read_json_sha256"] = sha256(READ_JSON)
        R = SR.Reader(S2 / "build")
        stored = s2["world (line 4)"]
        for cold in ("cold", "dpm"):
            res[cold] = models(SR, R, cold, ext, R.RR["S_g"], R.ST["S_g"], args.n)
            for k in ("d", "mean_term"):
                checks[f"cv_{cold}_{k}_reproduces_read_json"] = {"got": res[cold]["cv"][k], "want": stored[cold][LABEL][k],
                                                                 "equal": bool(abs(res[cold]["cv"][k] - stored[cold][LABEL][k]) <= TOL)}
    res["checks"] = checks
    if args.n == 20000 and not all(v["equal"] for v in checks.values()):
        (out_dir / f"world_gl_stopped{tag}.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit(f"the cv model does not reproduce its reference: {checks}")
    main_w = res["cold"]
    res["lines"] = {m: {"d": main_w[m]["d"], "mean_term": main_w[m]["mean_term"], "rest": main_w[m]["rest"], "pass": bool(main_w[m]["d"] >= 0)}
                    for m in LINE_MODELS}
    res["lines"]["passes"] = all(v["pass"] for k, v in res["lines"].items() if k != "passes")
    res["report_only"] = {m: {"d": main_w[m]["d"], "mean_term": main_w[m]["mean_term"]} for m in ("ext2", "ext_ma", "ext2_ma") if main_w[m]}
    out_file.write_text(json.dumps(res, indent=1, default=float))
    for cold in ("cold", "dpm"):
        for m in MODELS:
            v = res[cold][m]
            if v:
                print(f"{cold:5s} {m:8s} dE[max] {v['d']:+.6f} {[round(t, 6) for t in v['d_mc95']]}  mean {v['mean_term']:+.6f}  rest {v['rest']:+.6f}")
    print(json.dumps({"lines": res["lines"], "checks": checks, **({"dry_all_zero": res["dry_all_zero"]} if args.dry else {})}, default=float))
    if args.dry and not res["dry_all_zero"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
