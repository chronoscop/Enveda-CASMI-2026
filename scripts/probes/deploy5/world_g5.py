#!/usr/bin/env python
"""S_g5 deployment step 3 (FFADD registration runs/probes/ffadd/registration.md section 2 = GNN768-ADD's step 3; appendix C; deploy5
review item 5): the world models of the external reading, (S_g5, B') against (S_g, B'), Delta E[max] under the cv, ext and ext2 models
(ext_ma / ext2_ma reported), split into the mean term E[D_S_g5 - D_S_g] and the rest. The Monte Carlo of the CV reading's line 6 and of
S_g's world_gl.py (gnnlong-step2 73e504c; NMSTACK's world_g2c.py): FINAL-REVIEW's monte_carlo (prior FR, 20,000 worlds, seed 1), the
cold slot weighted by dpm_rowkey (the line) and by the stored dpm (reported).

  CV (93,348 instances): S_g5's reader /root/wt-ffadd/scripts/probes/ffadd/read_s5.py (sha256 d997a0b4..., FFADD appendix B; imported
     unchanged: its Reader5, S_g's s2_read.py and FINAL-REVIEW's fr_common / world) on S_g5's rank tables runs/probes/ffadd/s2/build
     (SHA256 = their build records): S_g5 and S_g gated as the reading (s* >= .8 -> A'_P's list), B'_P = Bp_P; added as s2_read.world
     adds them (names nm_<name>, cons ["A", "B", "nm_Bp_P", "nm_S_g", "nm_S_g5"]), plus the external RR column
  external (1,192 molecules; ext_read_g5.py's ext_rr_g5.parquet): S_g = rr_A_pk (S_g's external RR of S_g's reading), S_g5 = rr_N_pk =
     clip(rr_A_pk + d, 0, 1), B'_P = rr_B_pk
Lines (registration section 2, step 3): Delta E[max] >= 0 under cv and ext (cold = dpm_rowkey); ext2, ext_ma, ext2_ma and the dpm
slot report only.
Built-in check (every mode, before anything external is computed): the cv model of (S_g5, B') vs (S_g, B'), computed first without any
external column exactly as the reading's line 6, must equal S_g5's reading runs/probes/ffadd/s2/read/read.json (ddfbf888...) "world
(line 6)" within 1e-12 (cold and dpm: d, its MC interval, the mean term and its interval, rest, q05, q95; cold d = +.0035564394971862264),
else stop; the cv values of the pass with the external columns must equal it exactly.

  real   one run after ext_read_g5.py's reading (--runs, default runs/probes/deploy5/ext). Refused without the GO marker, when the
         registration (--registration, default FFADD's) does not match the first field of its .sha256 file or does not carry this file's
         SHA256, when <runs>/ext_read_g5.json is not a real reading by a reader whose SHA256 the registration carries, or when
         <runs>/world_g5.json, world_g5_stopped.json or world_g5.started exists. The run creates world_g5.started (exclusively) after
         the built-in check and before it reads the external table: from then on a second run is refused, even after a crash (the main
         session decides). A failed built-in check writes world_g5_stopped.json (the cv values only; nothing external is read) and
         exits 1.
  --dry --out DIR   (1) the built-in check; (2) known answer, the A' reference: (S_g, B') vs (A'_P, B') with S_g's external table
         runs/probes/gnnlong/step2/ext/ext_rr_gl.parquet (A'_P = rr_A_pk, S_g = rr_N_pk, B' = rr_B_pk) must reproduce S_g's world reading
         world_gl.json (8804f96e...: every model, cold and dpm, every number) within 1e-12; (3) S_g5 := S_g on the CV and rr_N_pk :=
         rr_A_pk outside (--ext: a dry external table such as ext_read_g5.py --dry's ext_rr_g5_dry.parquet; default made from S_g's
         reading: rr_A_pk = rr_N_pk = S_g's rr_N_pk, rr_B_pk = S_g's) -> every Delta of every model exactly 0; (4) rehearsal of the
         reading's path: (S_g5, B') vs (S_g, B') with the dry external table -> its cv values exactly the built-in check's (the external
         columns do not move the cv model; only this equality is recorded). Exit 0 when all pass.
Writes <runs>/world_g5.json (--dry: DIR/world_g5_dry.json).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy5/scripts/probes/deploy5/world_g5.py [--runs runs/probes/deploy5/ext]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
READ_S5 = Path("/root/wt-ffadd/scripts/probes/ffadd/read_s5.py")
READ_S5_SHA = "d997a0b44347260990da5ea0a8798f2aeefa0eb1f45ff8b9baac15715b84b6a5"        # FFADD appendix B.1
S5_READ_JSON = ROOT / "runs/probes/ffadd/s2/read/read.json"
S5_READ_JSON_SHA = "ddfbf888773422ee849e6eb3e440ef2c78a313592a6e1c36d5b009e55cbae86b"    # FFADD appendix C (S_g5's reading)
LINE6 = "(S_g5, B') vs (S_g, B')"
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
SG_EXT_RR, SG_EXT_RR_SHA = SG_EXT / "ext_rr_gl.parquet", "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236"
SG_WORLD, SG_WORLD_SHA = SG_EXT / "world_gl.json", "8804f96e48f44d4e46fe75d576452b6da9f6484d65a97206e47c4de72cc31faf"
REG = ROOT / "runs/probes/ffadd/registration.md"
GO = ROOT / "runs/probes/ffadd/STEP3_GO"
MODELS = ("cv", "ext", "ext2", "ext_ma", "ext2_ma")
LINE_MODELS = ("cv", "ext")
COLDS = ("cold", "dpm")
TOL = 1e-12
N_EXT = 1192


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_read_s5():
    """S_g5's reader, imported unchanged (no bytecode written): Reader5, its s2_read (SR) and FINAL-REVIEW's F / W."""
    if sha256(READ_S5) != READ_S5_SHA:
        raise SystemExit(f"{READ_S5} differs from S_g5's reader")
    spec = importlib.util.spec_from_file_location("read_s5", READ_S5)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_s5"] = mod
    spec.loader.exec_module(mod)
    return mod


def cv_inputs_ok(RS):
    """S_g5's reading and rank tables are the ones the reading used: read.json's SHA256 and pass_all, each build table's SHA256 = its
    build record, the archived NMSTACK / S_g / S_g4 tables (read_s5.archived_ok)."""
    rec = {"read_json_sha256": sha256(S5_READ_JSON)}
    rec["read_json_is_s5_reading"] = rec["read_json_sha256"] == S5_READ_JSON_SHA
    rj = json.loads(S5_READ_JSON.read_text())
    rec["reading_pass_all"] = bool((rj.get("decision") or {}).get("pass_all")) and rj.get("dry") is False
    tables = []
    for k in range(5):
        b = json.loads((RS.Q.BUILD / f"build_f{k}.json").read_text())
        tables += [sha256(RS.Q.BUILD / t) == h for t, h in b["tables_sha256"].items()]
    rec["build_tables_equal_records"] = [int(sum(tables)), len(tables)]
    rec["archived"] = RS.archived_ok()
    rec["pass"] = bool(rec["read_json_is_s5_reading"] and rec["reading_pass_all"] and len(tables) == 15 and all(tables)
                       and rec["archived"]["pass"])
    return rec, rj["world (line 6)"]


def world(RS, R, cold, tables, new, old, b, n, with_ext):
    """s2_read.world (S_g5's line 6) / world_gl.models: the switch value statistics of (new, b) vs (old, b) per model; tables = {name:
    (cv RR, strict RR, external RR Series or None)}."""
    F, W = RS.F, RS.W
    data = F.Data(reps=10, guards=False)
    if cold == "cold":
        data.stick.weights["dpm"] = W.weights(data, "dpm_rowkey", R.bins)
    names = sorted(tables)
    alias = {nm: f"nm_{nm}" for nm in names}
    for nm in names:
        rr_, st_, ex = tables[nm]
        data.add(alias[nm], cv_rr=rr_, strict_rr=np.where(data.P, st_, np.nan), ext_rr=ex if with_ext else None)
    cons = ["A", "B"] + [alias[nm] for nm in names]
    _, mods = F.monte_carlo(data, "FR", n=n, seed=1, cons=cons)
    out = {}
    for model in (MODELS if with_ext else ("cv",)):
        cl, M = mods[model]
        j = {c: i for i, c in enumerate(cl)}
        if not {alias[new], alias[old], alias[b]} <= set(j):
            out[model] = None
            continue
        x, ya, yb = M[:, j[alias[new]]], M[:, j[alias[old]]], M[:, j[alias[b]]]
        d = np.maximum(x, yb) - np.maximum(ya, yb)
        mt = x - ya
        bidx = np.random.default_rng(5).integers(0, len(M), (200, len(M)))
        bm, bt = d[bidx].mean(axis=1), mt[bidx].mean(axis=1)
        out[model] = {"d": float(d.mean()), "d_mc95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                      "mean_term": float(mt.mean()), "mean_term_mc95": [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
                      "rest": float(d.mean() - mt.mean()), "d_q05": float(np.quantile(d, .05)), "d_q95": float(np.quantile(d, .95)),
                      "E_new_Bp": float(np.maximum(x, yb).mean()), "E_old_Bp": float(np.maximum(ya, yb).mean())}
    return out


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def compare(mine, theirs, rename=None):
    """Every numeric leaf of `theirs` against `mine` (keys renamed by `rename`): count, max |diff|, all within TOL."""
    rename = rename or {}
    a = dict(leaves(mine))
    diffs, missing = [], []
    for p, v in leaves(theirs):
        q = p
        for old, new in rename.items():
            q = q.replace(old, new)
        if q not in a:
            missing.append(p)
        else:
            diffs.append(abs(a[q] - v))
    return {"values": len(diffs), "missing": missing, "max_abs_diff": max(diffs) if diffs else None,
            "pass": bool(diffs and not missing and max(diffs) <= TOL)}


def cv_reproduction(RS, R, tabs, stored, n):
    """The built-in check: the cv model without external columns = read.json's line 6 (cold, dpm)."""
    res, chk = {}, {}
    for cold in COLDS:
        res[cold] = world(RS, R, cold, {k: (v[0], v[1], None) for k, v in tabs.items()}, "S_g5", "S_g", "Bp_P", n, with_ext=False)["cv"]
        chk[cold] = compare(res[cold], stored[cold][LINE6])
    chk["pass"] = all(chk[c]["pass"] for c in COLDS)
    return res, chk


def ext_table(path):
    ext = pd.read_parquet(path).set_index("molecule_id")
    ext.index = ext.index.astype(str)
    if len(ext) != N_EXT or ext.index.duplicated().any():
        raise SystemExit(f"{path}: {len(ext)} molecules (expected {N_EXT}, unique)")
    for c in ("rr_A_pk", "rr_N_pk", "rr_B_pk"):
        v = ext[c].to_numpy(np.float64)
        if np.isnan(v).any() or (v < 0).any() or (v > 1).any():
            raise SystemExit(f"{path}: {c} missing or outside [0, 1]")
    return ext


def dry_ext_from_sg(out_dir):
    """The dry external table made from S_g's reading: rr_A_pk = rr_N_pk = S_g's rr_N_pk (= clip(rr_A_pk + 0, 0, 1)), rr_B_pk = S_g's."""
    if sha256(SG_EXT_RR) != SG_EXT_RR_SHA:
        raise SystemExit(f"{SG_EXT_RR} changed")
    sg = pd.read_parquet(SG_EXT_RR)
    t = pd.DataFrame({"molecule_id": sg.molecule_id.astype(str), "rr_A_pk": sg.rr_N_pk.to_numpy(np.float64),
                      "rr_N_pk": np.clip(sg.rr_N_pk.to_numpy(np.float64) + 0.0, 0.0, 1.0), "rr_B_pk": sg.rr_B_pk.to_numpy(np.float64)})
    p = Path(out_dir) / "ext_rr_g5_dry_from_sg.parquet"
    t.to_parquet(p, index=False)
    return p


def refusals(args, runs):
    outs = [runs / n for n in ("world_g5.json", "world_g5_stopped.json", "world_g5.started")]
    existing = [str(p) for p in outs if p.exists()]
    if existing:
        raise SystemExit(f"the world reading runs once; these exist: {existing}")
    go, reg = Path(args.go), Path(args.registration)
    if not go.is_file():
        raise SystemExit(f"{go} missing")
    sha_file = reg.with_suffix(".sha256")
    recorded = sha_file.read_text().split()[0] if sha_file.is_file() else None
    if recorded != sha256(reg):
        raise SystemExit(f"{reg}: SHA256 differs from {sha_file}")
    text = reg.read_text()
    me = sha256(__file__)
    if me not in text:
        raise SystemExit(f"this script's SHA256 {me} is not in {reg}")
    reading_file, ext_file = runs / "ext_read_g5.json", runs / "ext_rr_g5.parquet"
    if not (reading_file.is_file() and ext_file.is_file()):
        raise SystemExit(f"{reading_file} / {ext_file} missing: ext_read_g5.py's reading first")
    reading = json.loads(reading_file.read_text())
    if reading.get("mode") != "real" or not reading.get("preconditions") or reading.get("reader_sha256") not in text:
        raise SystemExit(f"{reading_file} is not a real reading by a registered ext_read_g5.py")
    return {"script_sha256": me, "registration_sha256": recorded, "go": {"file": str(go), "sha256": sha256(go)},
            "reading_file": str(reading_file), "reading_file_sha256": sha256(reading_file), "reading_reader_sha256": reading.get("reader_sha256"),
            "reading_lines_passes (ext_read_g5, for the record)": (reading.get("lines") or {}).get("passes")}, ext_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/probes/deploy5/ext"))
    ap.add_argument("--go", default=str(GO))
    ap.add_argument("--registration", default=str(REG))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", help="--dry: the output folder")
    ap.add_argument("--ext", help="--dry: a dry external table (rr_N_pk = rr_A_pk); default made from S_g's reading")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    runs = Path(args.runs)
    if args.dry and not args.out:
        raise SystemExit("--dry writes to its own --out folder")
    if args.n != 20000 and not args.dry:
        raise SystemExit("the reading uses 20,000 worlds")
    res = {"dry": args.dry, "worlds": args.n, "prior": "FR", "seed": 1, "script_sha256": sha256(__file__), "read_s5_sha256": READ_S5_SHA}
    if not args.dry:
        pre, ext_file = refusals(args, runs)
        res["preconditions"] = pre
    else:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        ext_file = Path(args.ext) if args.ext else dry_ext_from_sg(out_dir)
    RS = load_read_s5()
    inputs, stored = cv_inputs_ok(RS)
    res["cv_inputs"] = inputs
    if not inputs["pass"]:
        raise SystemExit(f"S_g5's reading / rank tables are not the reading's: {inputs}")
    log("S_g5 reader: building Reader5 on the S_g5 rank tables")
    R = RS.Reader5(RS.Q.BUILD)
    tabs = {nm: (R.RR[nm], R.ST[nm]) for nm in ("S_g5", "S_g", "Bp_P", "A_P")}
    # ---- (1) the built-in check: line 6 without any external column
    log("built-in check: cv model of (S_g5, B') vs (S_g, B') against read.json line 6")
    cv_only, chk = cv_reproduction(RS, R, {k: tabs[k] for k in ("S_g5", "S_g", "Bp_P")}, stored, args.n)
    res["builtin_cv_line6"] = {"values": cv_only, "check": chk}
    log(f"built-in check: {'pass' if chk['pass'] else 'FAIL'} (max |diff| cold {chk['cold']['max_abs_diff']}, dpm {chk['dpm']['max_abs_diff']})")
    if not chk["pass"]:
        target = (runs / "world_g5_stopped.json") if not args.dry else (Path(args.out) / "world_g5_dry_stopped.json")
        target.write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit(f"the cv model does not reproduce S_g5's line 6 within {TOL}: no external number is computed ({target})")
    if not args.dry:   # from here on the external table is read: a second run is refused, even after a crash
        fd = os.open(runs / "world_g5.started", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid {os.getpid()} started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
        os.close(fd)
    ext = ext_table(ext_file)
    res["ext_file"], res["ext_file_sha256"] = str(ext_file), sha256(ext_file)
    if args.dry:
        checks = {"builtin_cv_line6": chk["pass"]}
        # ---- (2) known answer (the A' reference): S_g's world reading
        if sha256(SG_WORLD) != SG_WORLD_SHA or sha256(SG_EXT_RR) != SG_EXT_RR_SHA:
            raise SystemExit("S_g's world reading or its external table changed")
        sgx = pd.read_parquet(SG_EXT_RR).set_index("molecule_id")
        sgx.index = sgx.index.astype(str)
        sgw = json.loads(SG_WORLD.read_text())
        ka = {}
        for cold in COLDS:
            log(f"known answer ({cold}): (S_g, B') vs (A'_P, B') with S_g's external table")
            got = world(RS, R, cold, {"S_g": (*tabs["S_g"], sgx.rr_N_pk), "A_P": (*tabs["A_P"], sgx.rr_A_pk),
                                      "Bp_P": (*tabs["Bp_P"], sgx.rr_B_pk)}, "S_g", "A_P", "Bp_P", args.n, with_ext=True)
            ka[cold] = {"values": got, "check": compare(got, sgw[cold], rename={"E_Aprime_Bp": "E_old_Bp"})}
        ka["pass"] = all(ka[c]["check"]["pass"] for c in COLDS)
        res["known_answer_aprime_reference"] = ka
        checks["known_answer_world_gl"] = ka["pass"]
        # ---- (3) S_g5 := S_g, rr_N_pk = rr_A_pk: every Delta exactly 0
        if not np.array_equal(ext.rr_N_pk.to_numpy(np.float64), ext.rr_A_pk.to_numpy(np.float64)):
            raise SystemExit(f"{ext_file}: not a dry external table (rr_N_pk != rr_A_pk)")
        for cold in COLDS:
            log(f"dry ({cold}): S_g5 := S_g")
            res[cold] = world(RS, R, cold, {"S_g5": (*tabs["S_g"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                            "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g5", "S_g", "Bp_P", args.n, with_ext=True)
        zero = {f"{c}/{m}": bool(res[c][m] is not None and all(res[c][m][k] == 0 for k in ("d", "mean_term", "rest", "d_q05", "d_q95"))
                                 and res[c][m]["d_mc95"] == [0.0, 0.0])
                for c in COLDS for m in MODELS}
        res["dry_all_zero"] = zero
        checks["dry_all_zero"] = all(zero.values())
        # ---- (4) rehearsal of the reading's path with the dry external table: only the cv equality is kept
        reh = {}
        for cold in COLDS:
            log(f"rehearsal ({cold}): (S_g5, B') vs (S_g, B') with the dry external table, cv only kept")
            got = world(RS, R, cold, {"S_g5": (*tabs["S_g5"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                      "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g5", "S_g", "Bp_P", args.n, with_ext=True)["cv"]
            c = compare(got, cv_only[cold])
            reh[cold] = {**c, "exactly_equal": c["max_abs_diff"] == 0}
        res["rehearsal_cv_equal_without_external"] = reh
        checks["rehearsal_cv_exactly_equal"] = all(v["exactly_equal"] and v["pass"] for v in reh.values())
        res["checks"] = checks
        res["pass"] = all(checks.values())
        (Path(args.out) / "world_g5_dry.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({"checks": checks, "pass": res["pass"], "known_answer_max_abs_diff": {c: ka[c]["check"]["max_abs_diff"] for c in COLDS},
                          "builtin_max_abs_diff": {c: chk[c]["max_abs_diff"] for c in COLDS}}, default=float))
        sys.exit(0 if res["pass"] else 1)
    # ---- the reading
    for cold in COLDS:
        log(f"reading ({cold}): (S_g5, B') vs (S_g, B') with the external table")
        res[cold] = world(RS, R, cold, {"S_g5": (*tabs["S_g5"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                        "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g5", "S_g", "Bp_P", args.n, with_ext=True)
    same = {c: compare(res[c]["cv"], cv_only[c]) for c in COLDS}
    res["cv_equal_without_external"] = {c: {**v, "exactly_equal": v["max_abs_diff"] == 0} for c, v in same.items()}
    if not all(v["max_abs_diff"] == 0 and v["pass"] for v in same.values()):
        (runs / "world_g5_stopped.json").write_text(json.dumps({k: v for k, v in res.items() if k not in COLDS}, indent=1, default=float))
        raise SystemExit("the cv values changed when the external columns were added: stopped (the external numbers are not written)")
    main_w = res["cold"]
    res["lines"] = {m: {"d": main_w[m]["d"], "mean_term": main_w[m]["mean_term"], "rest": main_w[m]["rest"], "pass": bool(main_w[m]["d"] >= 0)}
                    for m in LINE_MODELS}
    res["lines"]["passes"] = all(v["pass"] for k, v in res["lines"].items() if k != "passes")
    res["report_only"] = {f"{c} {m}": {"d": res[c][m]["d"], "mean_term": res[c][m]["mean_term"]} for c in COLDS for m in MODELS
                          if res[c][m] and not (c == "cold" and m in LINE_MODELS)}
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_file = runs / "world_g5.json"
    tmp = out_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(out_file)
    for cold in COLDS:
        for m in MODELS:
            v = res[cold][m]
            if v:
                print(f"{cold:5s} {m:8s} dE[max] {v['d']:+.6f} {[round(t, 6) for t in v['d_mc95']]}  mean {v['mean_term']:+.6f}  rest {v['rest']:+.6f}")
    print(json.dumps({"lines": res["lines"]}, default=float))


if __name__ == "__main__":
    main()
