#!/usr/bin/env python
"""S_g6 deployment step 3 (TUNE-1206 registration runs/probes/tune1206/registration.md section 3 "外部集 ... 照 S_g5 第 3 步", appendix
R8 and its supplement 1): the world models of S_g6's external reading, (S_g6, B') against (S_g, B'), Delta E[max] under the cv, ext and
ext2 models (ext_ma / ext2_ma reported), split into the mean term E[D_S_g6 - D_S_g] and the rest. world_g5.py's computation unchanged
(the Monte Carlo of the CV reading's line 6 = s2_read.world and of S_g's world_gl.py: FINAL-REVIEW's monte_carlo, prior FR, 20,000
worlds, seed 1, cons ["A", "B"] + the sorted nm_<name> aliases, MC intervals from rng(5) with 200 resamples; the cold slot weighted by
dpm_rowkey (the line) and by the stored dpm (reported)) with S_g6 in place of S_g5:

  CV (93,348 instances): S_g6's reader /root/wt-sg6/scripts/probes/sg6/read_s6.py (sg6 c89db27, sha256 4cb8bd99..., registration
     appendix D supplement 2; imported unchanged, no bytecode written: its Reader6, s2_read and FINAL-REVIEW's F / W) on S_g6's rank
     tables runs/probes/sg6/s2/build (SHA256 = the build records gates/build_gates.json) with S_g5's build tables (as the reading):
     S_g6 and S_g gated as the reading (s* >= .8 -> A'_P's list), B'_P = Bp_P; added as s2_read.world adds them (names nm_<name>,
     cons ["A", "B", "nm_Bp_P", "nm_S_g", "nm_S_g6"]), plus the external RR column
  external (1,192 molecules; ext_read_g6.py's ext_rr_g6.parquet): S_g = rr_A_pk (S_g's external RR of S_g's reading), S_g6 = rr_N_pk =
     clip(rr_A_pk + d6, 0, 1), B'_P = rr_B_pk
Lines (registration section 3 = S_g5's step 3): Delta E[max] >= 0 under cv and ext (cold = dpm_rowkey); ext2, ext_ma, ext2_ma and the
dpm slot report only.
Built-in check (every mode, before anything external is read): the cv model of (S_g6, B') vs (S_g, B'), computed first without any
external column exactly as the reading's line 6, must equal the S_g6 reading's "world (line 6)" within 1e-12 (cold and dpm: d, its MC
interval, the mean term and its interval, rest, q05, q95), else stop; the cv values of the pass with the external columns must equal
it exactly. The reading must be read_s6.py's (its reader_sha256) on the same rank tables and S_g5 tables (its ranks_dir, s5_dir).
N5 (deploy5 recheck; every mode, before the start marker, reading only the table's S_g and B' columns): the external table's rr_A_pk =
S_g's archived external table runs/probes/gnnlong/step2/ext/ext_rr_gl.parquet rr_N_pk (S_g's external RR) and its rr_B_pk = that
table's rr_B_pk, per molecule exactly (the same 1,192 molecules); after the marker, rr_N_pk = clip(rr_A_pk + d6, 0, 1) exactly.

  real   one run after ext_read_g6.py's reading (--runs, default runs/probes/deploy5/ext6). Refused without the GO marker
         (runs/probes/sg6/STEP3_GO), when the registration (--registration, default TUNE-1206's) has another frozen prefix (its first
         5,289 bytes), does not match the first field of its .sha256 file or does not carry this file's SHA256, when <runs>/ext_read_g6.json
         is not a real reading by a reader whose SHA256 the registration carries or ext_rr_g6.parquet is not the file that reading wrote
         (its outputs_sha256), when S_g6's reading runs/probes/sg6/s2/read/read.json does not exist yet, is a dry run, is not read_s6.py's,
         did not pass its lines, its SHA256 is not in the registration, or was not made on runs/probes/sg6/s2/build and S_g5's build
         tables, when those tables differ from their records (S_g6's gates/build_gates.json; S_g5's via read_s6.s5_source) or the
         archived tables changed (read_s5.archived_ok), or when <runs>/world_g6.json, world_g6_stopped.json or world_g6.started exists.
         The run creates world_g6.started (exclusively) after the built-in check and N5's S_g / B' columns and before it reads the S_g6
         column: from then on a second run is refused, even after a crash (the main session decides). A failed built-in check or N5
         writes world_g6_stopped.json and exits 1.
  --dry --out DIR [--ranks D] [--reading F] [--s5-dir D] [--ext F]   (the S_g6 reading does not exist yet: dry runs on dry tables, e.g.
         read_s6.py --make-dry tables and the formal dry run's read.json made on them; default the real tables and reading)
         (1) the built-in check against --reading's line 6 (made on --ranks and --s5-dir; the tables = their make_dry.json or build
         records); (2) known answer, the A' reference: (S_g, B') vs (A'_P, B') with S_g's external table ext_rr_gl.parquet (A'_P = rr_A_pk,
         S_g = rr_N_pk, B' = rr_B_pk) must reproduce S_g's world reading world_gl.json (8804f96e...: every model, cold and dpm, every
         number) within 1e-12; (3) S_g6 := S_g on the CV and rr_N_pk := rr_A_pk outside (--ext: a dry external table such as
         ext_read_g6.py --dry's ext_rr_g6_dry.parquet; default made from S_g's reading: rr_A_pk = rr_N_pk = S_g's rr_N_pk, rr_B_pk =
         S_g's) -> every Delta of every model exactly 0; (4) rehearsal of the reading's path: (S_g6, B') vs (S_g, B') with the dry external
         table -> its cv values exactly the built-in check's; (5) N5 on the dry external table. Exit 0 when all pass.
Writes <runs>/world_g6.json (--dry: DIR/world_g6_dry.json).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy5/scripts/probes/deploy5/world_g6.py [--runs runs/probes/deploy5/ext6]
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
READ_S6 = Path("/root/wt-sg6/scripts/probes/sg6/read_s6.py")
READ_S6_SHA = "4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310"        # TUNE appendix D supplement 2 (sg6 c89db27)
S6_ROOT = ROOT / "runs/probes/sg6/s2"
S6_BUILD = S6_ROOT / "build"
S6_READ_JSON = S6_ROOT / "read/read.json"
S6_BUILD_GATES = S6_ROOT / "gates/build_gates.json"
S5_BUILD = ROOT / "runs/probes/ffadd/s2/build"                                           # = g6c.S5_BUILD (the reading's S_g5 tables)
LINE6 = "(S_g6, B') vs (S_g, B')"
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
SG_EXT_RR, SG_EXT_RR_SHA = SG_EXT / "ext_rr_gl.parquet", "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236"
SG_WORLD, SG_WORLD_SHA = SG_EXT / "world_gl.json", "8804f96e48f44d4e46fe75d576452b6da9f6484d65a97206e47c4de72cc31faf"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"   # = g6c's
GO = ROOT / "runs/probes/sg6/STEP3_GO"
EXT_RUNS = ROOT / "runs/probes/deploy5/ext6"
MODELS = ("cv", "ext", "ext2", "ext_ma", "ext2_ma")
LINE_MODELS = ("cv", "ext")
COLDS = ("cold", "dpm")
TOL = 1e-12
N_EXT = 1192
OUTS = ("world_g6.json", "world_g6_stopped.json", "world_g6.started")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def absolute(p):
    p = Path(p)
    return (p if p.is_absolute() else ROOT / p).resolve()


def load_read_s6():
    """S_g6's reader, imported unchanged (no bytecode written): Reader6, s5_source, its read_s5 (RS5.archived_ok), s2_read (SR) and
    FINAL-REVIEW's F / W."""
    if sha256(READ_S6) != READ_S6_SHA:
        raise SystemExit(f"{READ_S6} differs from S_g6's reader (appendix D supplement 2)")
    spec = importlib.util.spec_from_file_location("read_s6", READ_S6)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_s6"] = mod
    spec.loader.exec_module(mod)
    return mod


def reading_problems(reading, ranks, s5_dir, real):
    """The S_g6 reading the built-in check reproduces: read_s6.py's, on these rank tables and S_g5 tables, with line 6; for the real run
    also a real reading (not a dry run) that passed its lines."""
    w = reading.get("world (line 6)") or {}
    checks = [("read_s6.py's reading (reader_sha256)", reading.get("reader_sha256") == READ_S6_SHA),
              ("made on these rank tables (ranks_dir)", bool(reading.get("ranks_dir")) and absolute(reading["ranks_dir"]) == absolute(ranks)),
              ("made with these S_g5 tables (s5_dir)", bool(reading.get("s5_dir")) and absolute(reading["s5_dir"]) == absolute(s5_dir)),
              ("line 6 present (cold, dpm)", all(isinstance((w.get(c) or {}).get(LINE6), dict) for c in COLDS))]
    if real:
        checks += [("a real reading (dry false)", reading.get("dry") is False),
                   ("S_g6 passed its lines (decision.pass_all)", (reading.get("decision") or {}).get("pass_all") is True)]
    return [k for k, ok in checks if not ok]


def tables_record(ranks, real, gates_file=None):
    """The rank tables are the ones their record names: S_g6's build records (gates/build_gates.json: pass, build_dir, five folds'
    tables_sha256) or, for dry tables, their make_dry.json (15 files)."""
    ranks = absolute(ranks)
    md = ranks / "make_dry.json"
    if not real and md.is_file():
        files = json.loads(md.read_text())["files"]
        got = [sha256(ranks / t) == h for t, h in files.items()]
        return {"kind": "make_dry", "record": str(md), "tables_equal_record": [int(sum(got)), len(got)],
                "pass": bool(len(got) == 15 and all(got))}
    gf = Path(gates_file or S6_BUILD_GATES)
    b = json.loads(gf.read_text()) if gf.is_file() else {}
    got = [sha256(ranks / t) == h for v in (b.get("folds") or {}).values() for t, h in v["tables_sha256"].items()]
    rec = {"kind": "build", "record": str(gf), "record_pass": b.get("pass") is True, "tables_equal_record": [int(sum(got)), len(got)],
           "build_dir_is_these_tables": bool(b.get("build_dir")) and absolute(b["build_dir"]) == ranks, "folds": len(b.get("folds") or {})}
    rec["pass"] = bool(rec["record_pass"] and rec["build_dir_is_these_tables"] and rec["folds"] == 5 and len(got) == 15 and all(got))
    return rec


def cv_inputs_ok(RS, reading_file, ranks, s5_dir, real, reg_text=None):
    """The reading, the rank tables and S_g5's tables the built-in check uses (no statistic of any of them is computed here); the real run
    also needs the reading's SHA256 in the registration (as world_g5.py pins S_g5's registered reading)."""
    rec = {"reading": str(reading_file), "ranks": str(ranks), "s5_dir": str(s5_dir)}
    if not Path(reading_file).is_file():
        raise SystemExit(f"{reading_file} does not exist: S_g6's reading first (before it only --dry runs on dry tables with --reading)")
    rj = json.loads(Path(reading_file).read_text())
    rec["reading_sha256"] = sha256(reading_file)
    rec["reading_problems"] = reading_problems(rj, ranks, s5_dir, real)
    if real and rec["reading_sha256"] not in (reg_text or ""):
        rec["reading_problems"].append("the reading's SHA256 in the registration")
    rec["reading_choice (only-one rule, for the record)"] = ((rj.get("decision") or {}).get("only_one_rule") or {}).get("choice")
    if real:
        rec["reading_started_marker"] = (Path(reading_file).parent / "read.started").is_file()
    rec["tables"] = tables_record(ranks, real)
    rec["s5_tables"] = RS.s5_source(str(s5_dir))
    rec["archived"] = RS.RS5.archived_ok()
    rec["pass"] = bool(not rec["reading_problems"] and rec["tables"]["pass"] and rec["s5_tables"].get("ok") and rec["archived"]["pass"])
    return rec, rj.get("world (line 6)")


def world(RS, R, cold, tables, new, old, b, n, with_ext):
    """s2_read.world (the S_g6 reading's line 6) / world_gl.models: the switch value statistics of (new, b) vs (old, b) per model; tables =
    {name: (cv RR, strict RR, external RR Series or None)} (world_g5.world, unchanged)."""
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
    """The built-in check: the cv model without external columns = the reading's line 6 (cold, dpm)."""
    res, chk = {}, {}
    for cold in COLDS:
        res[cold] = world(RS, R, cold, {k: (v[0], v[1], None) for k, v in tabs.items()}, "S_g6", "S_g", "Bp_P", n, with_ext=False)["cv"]
        chk[cold] = compare(res[cold], stored[cold][LINE6])
    chk["pass"] = all(chk[c]["pass"] for c in COLDS)
    return res, chk


def sg_external():
    if sha256(SG_EXT_RR) != SG_EXT_RR_SHA:
        raise SystemExit(f"{SG_EXT_RR} changed")
    sg = pd.read_parquet(SG_EXT_RR, columns=["molecule_id", "rr_N_pk", "rr_B_pk"]).set_index("molecule_id")
    sg.index = sg.index.astype(str)
    return sg


def n5_check(path):
    """N5: the external table's S_g and B' columns are S_g's archived external table's (rr_A_pk = its rr_N_pk, rr_B_pk = its rr_B_pk),
    per molecule exactly, on the same 1,192 molecules; only those two columns are read (nothing of S_g6)."""
    sg = sg_external()
    t = pd.read_parquet(path, columns=["molecule_id", "rr_A_pk", "rr_B_pk"]).set_index("molecule_id")
    t.index = t.index.astype(str)
    same = bool(len(t) == len(sg) == N_EXT and not t.index.duplicated().any() and set(t.index) == set(sg.index))
    rec = {"file": str(path), "molecules": int(len(t)), "same_1192_molecules_as_S_g": same}
    if same:
        a, b = t.rr_A_pk.to_numpy(np.float64), t.rr_B_pk.to_numpy(np.float64)
        sa, sb = sg.rr_N_pk.reindex(t.index).to_numpy(np.float64), sg.rr_B_pk.reindex(t.index).to_numpy(np.float64)
        rec["rr_A_pk = S_g's rr_N_pk"] = bool(np.array_equal(a, sa))
        rec["rr_B_pk = S_g's rr_B_pk"] = bool(np.array_equal(b, sb))
        rec["molecules_differing"] = int(((a != sa) | (b != sb)).sum())
    rec["pass"] = bool(same and rec["rr_A_pk = S_g's rr_N_pk"] and rec["rr_B_pk = S_g's rr_B_pk"])
    return rec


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


def n_consistency(ext):
    """rr_N_pk = clip(rr_A_pk + d6, 0, 1) exactly (ext_read_g6.py's construction), when the table carries d6."""
    if "d6" not in ext.columns:
        return {"d6_column": False, "pass": True}
    want = np.clip(ext.rr_A_pk.to_numpy(np.float64) + ext.d6.to_numpy(np.float64), 0.0, 1.0)
    ok = np.asarray(ext.rr_N_pk.to_numpy(np.float64) == want)
    return {"d6_column": True, "molecules_differing": int((~ok).sum()), "pass": bool(ok.all())}


def dry_ext_from_sg(out_dir):
    """The dry external table made from S_g's reading: rr_A_pk = rr_N_pk = S_g's rr_N_pk (= clip(rr_A_pk + 0, 0, 1)), rr_B_pk = S_g's."""
    sg = sg_external()
    t = pd.DataFrame({"molecule_id": sg.index.to_numpy(object), "rr_A_pk": sg.rr_N_pk.to_numpy(np.float64),
                      "rr_N_pk": np.clip(sg.rr_N_pk.to_numpy(np.float64) + 0.0, 0.0, 1.0), "rr_B_pk": sg.rr_B_pk.to_numpy(np.float64)})
    p = Path(out_dir) / "ext_rr_g6_dry_from_sg.parquet"
    t.to_parquet(p, index=False)
    return p


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def refusals(args, runs):
    outs = [runs / n for n in OUTS]
    existing = [str(p) for p in outs if p.exists()]
    if existing:
        raise SystemExit(f"the world reading runs once; these exist: {existing}")
    go, reg = Path(args.go), Path(args.registration)
    if not go.is_file():
        raise SystemExit(f"{go} missing")
    if prefix_sha256(reg) != REG_PREFIX_SHA:
        raise SystemExit(f"{reg}: the frozen prefix (first {REG_PREFIX_BYTES} bytes) changed")
    sha_file = reg.with_suffix(".sha256")
    recorded = sha_file.read_text().split()[0] if sha_file.is_file() else None
    if recorded != sha256(reg):
        raise SystemExit(f"{reg}: SHA256 differs from {sha_file}")
    text = reg.read_text()
    me = sha256(__file__)
    if me not in text:
        raise SystemExit(f"this script's SHA256 {me} is not in {reg}")
    reading_file, ext_file = runs / "ext_read_g6.json", runs / "ext_rr_g6.parquet"
    if not (reading_file.is_file() and ext_file.is_file()):
        raise SystemExit(f"{reading_file} / {ext_file} missing: ext_read_g6.py's reading first")
    reading = json.loads(reading_file.read_text())
    if reading.get("mode") != "real" or not reading.get("preconditions") or reading.get("reader_sha256") not in text:
        raise SystemExit(f"{reading_file} is not a real reading by a registered ext_read_g6.py")
    if (reading.get("outputs_sha256") or {}).get("ext_rr_g6") != sha256(ext_file):
        raise SystemExit(f"{ext_file} is not the table that reading wrote (its outputs_sha256)")
    return {"script_sha256": me, "registration_sha256": recorded, "go": {"file": str(go), "sha256": sha256(go)},
            "reading_file": str(reading_file), "reading_file_sha256": sha256(reading_file), "reading_reader_sha256": reading.get("reader_sha256"),
            "reading_lines_passes (ext_read_g6, for the record)": (reading.get("lines") or {}).get("passes"),
            "reading_stop_rule (for the record)": reading.get("stop_rule")}, ext_file


def stop_file(res, target, why):
    Path(target).write_text(json.dumps({**res, "stopped": why}, indent=1, default=float))
    raise SystemExit(f"{why} ({target})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(EXT_RUNS))
    ap.add_argument("--go", default=str(GO))
    ap.add_argument("--registration", default=str(REG))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", help="--dry: the output folder")
    ap.add_argument("--ranks", help="--dry: S_g6 rank tables (default runs/probes/sg6/s2/build)")
    ap.add_argument("--reading", help="--dry: the read_s6.py reading made on --ranks (default runs/probes/sg6/s2/read/read.json)")
    ap.add_argument("--s5-dir", help="--dry: the S_g5 tables that reading used (default S_g5's build)")
    ap.add_argument("--ext", help="--dry: a dry external table (rr_N_pk = rr_A_pk); default made from S_g's reading")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT} (the readers' archived paths are relative to it)")
    runs = Path(args.runs)
    if args.dry and not args.out:
        raise SystemExit("--dry writes to its own --out folder")
    if not args.dry and (args.n != 20000 or args.ranks or args.reading or args.s5_dir or args.ext or args.out):
        raise SystemExit("the reading uses 20,000 worlds, S_g6's reading, its build tables and S_g5's, and writes to --runs")
    res = {"dry": args.dry, "worlds": args.n, "prior": "FR", "seed": 1, "script_sha256": sha256(__file__), "read_s6_sha256": READ_S6_SHA}
    if not args.dry:
        pre, ext_file = refusals(args, runs)
        res["preconditions"] = pre
        reading_file, ranks, s5_dir = S6_READ_JSON, S6_BUILD, S5_BUILD
        stopped = runs / "world_g6_stopped.json"
    else:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        reading_file = Path(args.reading) if args.reading else S6_READ_JSON
        ranks = Path(args.ranks) if args.ranks else S6_BUILD
        s5_dir = Path(args.s5_dir) if args.s5_dir else S5_BUILD
        ext_file = Path(args.ext) if args.ext else dry_ext_from_sg(out_dir)
        stopped = out_dir / "world_g6_dry_stopped.json"
    RS = load_read_s6()
    inputs, stored = cv_inputs_ok(RS, reading_file, ranks, s5_dir, real=not args.dry,
                                  reg_text=None if args.dry else Path(args.registration).read_text())
    res["cv_inputs"] = inputs
    if not inputs["pass"]:
        raise SystemExit(f"S_g6's reading / rank tables / S_g5's tables are not usable: {json.dumps(inputs, default=str)[:3000]}")
    log(f"S_g6 reader: building Reader6 on {ranks} (S_g5 tables {s5_dir})")
    R = RS.Reader6(str(s5_dir), Path(ranks))
    tabs = {nm: (R.RR[nm], R.ST[nm]) for nm in ("S_g6", "S_g", "Bp_P", "A_P")}
    # ---- (1) the built-in check: line 6 without any external column
    log("built-in check: cv model of (S_g6, B') vs (S_g, B') against the reading's line 6")
    cv_only, chk = cv_reproduction(RS, R, {k: tabs[k] for k in ("S_g6", "S_g", "Bp_P")}, stored, args.n)
    res["builtin_cv_line6"] = {"values": cv_only, "check": chk}
    log(f"built-in check: {'pass' if chk['pass'] else 'FAIL'} (max |diff| cold {chk['cold']['max_abs_diff']}, dpm {chk['dpm']['max_abs_diff']})")
    if not chk["pass"]:
        stop_file(res, stopped, f"the cv model does not reproduce the reading's line 6 within {TOL}: nothing external is read")
    # ---- N5 on the S_g and B' columns (nothing of S_g6 read)
    n5 = n5_check(ext_file)
    res["n5_external_S_g_and_Bp_columns"] = n5
    log(f"N5: {'pass' if n5['pass'] else 'FAIL'} ({json.dumps(n5)[:300]})")
    if not n5["pass"]:
        stop_file(res, stopped, "N5: the external table's rr_A_pk / rr_B_pk are not S_g's archived external table's")
    if not args.dry:   # from here on the S_g6 column is read: a second run is refused, even after a crash
        fd = os.open(runs / "world_g6.started", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid {os.getpid()} started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
        os.close(fd)
    ext = ext_table(ext_file)
    res["ext_file"], res["ext_file_sha256"] = str(ext_file), sha256(ext_file)
    nc = n_consistency(ext)
    res["rr_N_pk = clip(rr_A_pk + d6, 0, 1)"] = nc
    if not nc["pass"]:
        stop_file(res, stopped, "the external table's rr_N_pk is not clip(rr_A_pk + d6, 0, 1)")
    if args.dry:
        checks = {"builtin_cv_line6": chk["pass"], "n5": n5["pass"], "n_consistency": nc["pass"]}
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
        # ---- (3) S_g6 := S_g, rr_N_pk = rr_A_pk: every Delta exactly 0
        if not np.array_equal(ext.rr_N_pk.to_numpy(np.float64), ext.rr_A_pk.to_numpy(np.float64)):
            raise SystemExit(f"{ext_file}: not a dry external table (rr_N_pk != rr_A_pk)")
        for cold in COLDS:
            log(f"dry ({cold}): S_g6 := S_g")
            res[cold] = world(RS, R, cold, {"S_g6": (*tabs["S_g"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                            "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g6", "S_g", "Bp_P", args.n, with_ext=True)
        zero = {f"{c}/{m}": bool(res[c][m] is not None and all(res[c][m][k] == 0 for k in ("d", "mean_term", "rest", "d_q05", "d_q95"))
                                 and res[c][m]["d_mc95"] == [0.0, 0.0])
                for c in COLDS for m in MODELS}
        res["dry_all_zero"] = zero
        checks["dry_all_zero"] = all(zero.values())
        # ---- (4) rehearsal of the reading's path with the dry external table: only the cv equality is kept
        reh = {}
        for cold in COLDS:
            log(f"rehearsal ({cold}): (S_g6, B') vs (S_g, B') with the dry external table, cv only kept")
            got = world(RS, R, cold, {"S_g6": (*tabs["S_g6"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                      "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g6", "S_g", "Bp_P", args.n, with_ext=True)["cv"]
            c = compare(got, cv_only[cold])
            reh[cold] = {**c, "exactly_equal": c["max_abs_diff"] == 0}
        res["rehearsal_cv_equal_without_external"] = reh
        checks["rehearsal_cv_exactly_equal"] = all(v["exactly_equal"] and v["pass"] for v in reh.values())
        res["checks"] = checks
        res["pass"] = all(checks.values())
        (Path(args.out) / "world_g6_dry.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({"checks": checks, "pass": res["pass"], "known_answer_max_abs_diff": {c: ka[c]["check"]["max_abs_diff"] for c in COLDS},
                          "builtin_max_abs_diff": {c: chk[c]["max_abs_diff"] for c in COLDS},
                          "builtin_cold_d": cv_only["cold"]["d"]}, default=float))
        sys.exit(0 if res["pass"] else 1)
    # ---- the reading
    for cold in COLDS:
        log(f"reading ({cold}): (S_g6, B') vs (S_g, B') with the external table")
        res[cold] = world(RS, R, cold, {"S_g6": (*tabs["S_g6"], ext.rr_N_pk), "S_g": (*tabs["S_g"], ext.rr_A_pk),
                                        "Bp_P": (*tabs["Bp_P"], ext.rr_B_pk)}, "S_g6", "S_g", "Bp_P", args.n, with_ext=True)
    same = {c: compare(res[c]["cv"], cv_only[c]) for c in COLDS}
    res["cv_equal_without_external"] = {c: {**v, "exactly_equal": v["max_abs_diff"] == 0} for c, v in same.items()}
    if not all(v["max_abs_diff"] == 0 and v["pass"] for v in same.values()):
        stop_file({k: v for k, v in res.items() if k not in COLDS}, stopped,
                  "the cv values changed when the external columns were added: stopped (the external numbers are not written)")
    main_w = res["cold"]
    res["lines"] = {m: {"d": main_w[m]["d"], "mean_term": main_w[m]["mean_term"], "rest": main_w[m]["rest"], "pass": bool(main_w[m]["d"] >= 0)}
                    for m in LINE_MODELS}
    res["lines"]["passes"] = all(v["pass"] for k, v in res["lines"].items() if k != "passes")
    res["report_only"] = {f"{c} {m}": {"d": res[c][m]["d"], "mean_term": res[c][m]["mean_term"]} for c in COLDS for m in MODELS
                          if res[c][m] and not (c == "cold" and m in LINE_MODELS)}
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_file = runs / "world_g6.json"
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
