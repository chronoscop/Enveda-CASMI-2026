#!/usr/bin/env python
"""S_g8 reading (TUNE R16 draft: section 3's lines against S_g, and the CV inputs of R14 supplement 1's combined estimator against W).

The statistics, lines, splice, known-answer tests and refusals are S_g7's reader sg7/read_s7.py (sha256 e56d91ce..., TUNE R14
supplement 3), imported UNCHANGED and run on role-mapped tables:
  read_s7 role "S_g7" (candidate) := S_g8   case a: this run's build tables (build_s7 wrote S_g8's constructions as A_S7*)
                                            case b: <run>/candview = this run's build tables with A_S5* renamed A_S7* (every other
                                                    column copied unchanged; record candview.json = the build records' sha256)
  read_s7 role "S_g5" (reference)  := W     case a: <run>/wview = S_g7's build tables (runs/probes/sg7/cv/s2/build; = its build records,
                                                    its RANKS_DONE and passed build gates) with A_S7* renamed A_S5* (record wview.json);
                                                    W's reading := S_g7's read.json (a real reading by read_s7 e56d91ce) with the keys
                                                    "(S_g7 - S_g)" renamed "(S_g5 - S_g)" -> <run>/wread.json (values untouched;
                                                    record in wview.json); read_s7's D5 reference check then reproduces S_g7's own
                                                    reading from the W view (<= 1e-12), its known answers use it
                                            case b: S_g5's build tables and reading (read_s7's defaults, unchanged)
So "D7" = HM[S_g8 - S_g] (section 3's six lines, unchanged), "D75" / the combined-estimator block = HM[S_g8 - W] (d_cv, se_boot, sigma,
SE_cv = sqrt(se_boot^2 + sigma^2)), world (S_g8, B') vs (W, B'). read.json gets a "read_s8" block (roles, case, this file's sha256,
the view records); read.md gets a header line with the roles.
Patched in read_s7's namespace (call-time lookups): Q.Ctx -> this run (build := the candidate directory), Q.S5_BUILD / Q.S5_READ ->
W's (case a), s5_source / s5_reading (case a: W = S_g7), gate_records (this pipeline's records: inputs, trees manifest (a) / repro
report (b), R3 record, build gates incl. G-c8, views, both formal dry runs by THIS reader), registration_check (R14 as before AND
appendix R16 carrying read_s8.py, the build, gate_c8.py, g8c.py). read_s7's real-run guard "--tag s2" is satisfied by passing --tag s2
to its main (its only other use, Q.Ctx, is patched).

    .venv/bin/python -I /root/wt-sg8/scripts/probes/sg8/read_s8.py --tag s3a --make-views
    .venv/bin/python -I .../read_s8.py --tag s3a --make-dry <dir> --from build|s5
    .venv/bin/python -I .../read_s8.py --tag s3a --dry --kind sg|s5 --ranks <dir> --out <dir>
    .venv/bin/python -I .../read_s8.py --tag s3a                                   (the reading; once)
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402

sys.path.insert(0, str(Q.SG7_DIR))
import read_s7 as RS7  # noqa: E402   (pinned by g8c.PINS)

if Path(RS7.__file__).resolve() != (Q.SG7_DIR / "read_s7.py").resolve() or RS7.Q is not Q.Q7:
    raise SystemExit(f"imported another read_s7 / g7c: {RS7.__file__}")
import pandas as pd  # noqa: E402

S7_COLS = RS7.S7_COLS + ["A_S7u"]                        # candidate names (main / cs + seen's unseen variant)
S5_COLS = RS7.S5_COLS + ["A_S5u"]
TO_S5 = dict(zip(S7_COLS, S5_COLS))
TO_S7 = dict(zip(S5_COLS, S7_COLS))
BUILD_FILES = {"a": "build_s8a.py", "b": "build_s8b.py"}
ORIG = {"s5_source": RS7.s5_source, "s5_reading": RS7.s5_reading, "registration_check": RS7.registration_check}
# W = S_g7's run (case a): its build tables, build gates, RANKS_DONE, reading (by read_s7), the reading's start marker
W_SRC = {"name": "S_g7", "build": Q.S7_BUILD, "gates": Q.S7_RUN / "gates/build_gates.json", "ranks_done": Q.S7_RUN / "RANKS_DONE",
         "read": Q.S7_READ, "started": Q.S7_RUN / "read/read.started", "reader_sha": Q.S7_READER_SHA}
# --rehearse (smoke tags only): the whole path on S_g5's archive - case a: W := S_g5 posing as S_g7 (its build, gates, reading by
# read_s5) and the candidate's S_g columns from S_g5's build; case b: candidate := S_g5's build tables (renamed A_S5 -> A_S7 in the view)
REHEARSE_W = {"name": "S_g5 (rehearsal stand-in for S_g7)", "build": Q.Q7.S5_BUILD, "gates": Q.Q7.S5_GATES / "build_gates.json",
              "ranks_done": Q.Q7.S5_RANKS_DONE, "read": Q.Q7.S5_READ, "started": None, "reader_sha": Q.Q6.S5_PINS["read_s5.py"]}


class Run:
    """The context read_s7.main sees: build = the candidate directory."""

    def __init__(self, ctx, rehearse=False):
        if rehearse and not ctx.tag.startswith("smoke"):
            raise SystemExit("--rehearse is for smoke tags only")
        self.ctx, self.rehearse = ctx, rehearse
        self.tag, self.root, self.read, self.dry, self.gates = ctx.tag, ctx.root, ctx.read, ctx.dry, ctx.gates
        self.rankers, self.nets = ctx.rankers, ctx.nets
        self.build = (Q.Q7.S5_BUILD if rehearse else ctx.build) if ctx.case == "a" else ctx.root / "candview"
        self.wdir = ctx.root / "wview" if ctx.case == "a" else Q.Q7.S5_BUILD
        self.wread = ctx.root / "wread.json" if ctx.case == "a" else Q.Q7.S5_READ
        self.w = REHEARSE_W if rehearse else W_SRC
        self.cand_src = ((Q.Q7.S5_BUILD, Q.Q7.S5_GATES / "build_gates.json") if rehearse else (ctx.build, ctx.gates / "build_gates.json"))


def rename_cols(src, dst, mapping, files_sha=None):
    """Copy the 15 rank tables of src into dst with the rank columns of `mapping` renamed (every other column unchanged)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rec = {"from": str(src), "mapping": mapping, "files": {}, "source_sha256": {}}
    for k in range(5):
        for part in ("main", "cs", "seen"):
            f = f"ranks_{part}_f{k}.parquet"
            rec["source_sha256"][f] = Q.sha256(Path(src) / f)
            t = pd.read_parquet(Path(src) / f)
            t = t.rename(columns={f"rank_{a}": f"rank_{b}" for a, b in mapping.items() if f"rank_{a}" in t.columns})
            t.to_parquet(dst / f, index=False)
            rec["files"][f] = Q.sha256(dst / f)
    rec["sources_equal_build_records"] = None if files_sha is None else bool(files_sha == rec["source_sha256"])
    return rec


def build_tables_sha(gates_path):
    b = Q.read_json(gates_path) if Path(gates_path).is_file() else {}
    if b.get("pass") is not True or len(b.get("folds", {})) != 5:
        return None
    return {t: h for v in b["folds"].values() for t, h in v["tables_sha256"].items()}


def translate_reading(src, dst):
    """S_g7's read.json with every key containing "S_g7 - S_g)" renamed to "S_g5 - S_g)" (read_s7's reference / known-answer code reads
    W's reading under S_g5's key names); values untouched."""
    def walk(x):
        if isinstance(x, dict):
            return {k.replace("S_g7 - S_g)", "S_g5 - S_g)"): walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    r = json.loads(Path(src).read_text())
    Path(dst).write_text(json.dumps(walk(r), indent=1))
    back = json.loads(Path(dst).read_text())
    return {"from": str(src), "from_sha256": Q.sha256(src), "sha256": Q.sha256(dst), "values_round_trip": walk(r) == back}


def make_views(run):
    ctx = run.ctx
    if ctx.case == "a":
        w = run.w
        tabs = build_tables_sha(w["gates"])
        rec = {"W": w["name"], "w_ranks_done": Path(w["ranks_done"]).is_file(), "w_build_gates_pass": tabs is not None, "rehearsal": run.rehearse}
        rec["tables"] = rename_cols(w["build"], run.wdir, TO_S5, tabs)
        rec["reading"] = translate_reading(w["read"], run.wread)
        rec["pass"] = bool(rec["w_ranks_done"] and tabs is not None and rec["tables"]["sources_equal_build_records"]
                           and rec["reading"]["values_round_trip"])
        ctx.root.mkdir(parents=True, exist_ok=True)
        Q.write_json(ctx.root / "wview.json", rec)
    else:
        src, gates = run.cand_src
        tabs = build_tables_sha(gates)
        rec = {"candidate": "S_g8 (case b)" if not run.rehearse else "S_g5 (rehearsal stand-in)", "build_gates_pass": tabs is not None,
               "rehearsal": run.rehearse}
        rec["tables"] = rename_cols(src, run.build, TO_S7, tabs)
        rec["pass"] = bool(tabs is not None and rec["tables"]["sources_equal_build_records"])
        Q.write_json(ctx.root / "candview.json", rec)
    print(json.dumps({"pass": rec["pass"]}))
    if not rec["pass"]:
        raise SystemExit("views: a source is not the recorded one")


def view_ok(run):
    ctx = run.ctx
    p = ctx.root / ("wview.json" if ctx.case == "a" else "candview.json")
    if not Q.ok_json(p):
        return False, {"record": str(p), "pass": False}
    r = Q.read_json(p)
    d = run.wdir if ctx.case == "a" else run.build
    files_ok = all(Q.sha256(Path(d) / f) == h for f, h in r["tables"]["files"].items())
    out = {"record": str(p), "files_unchanged": files_ok}
    if ctx.case == "a":
        tabs = build_tables_sha(run.w["gates"])
        out["sources_still_w_records"] = bool(tabs == r["tables"]["source_sha256"])
        out["wread_unchanged"] = Q.sha256(run.wread) == r["reading"]["sha256"]
        out["w_read_unchanged"] = Q.sha256(run.w["read"]) == r["reading"]["from_sha256"]
        ok = files_ok and out["sources_still_w_records"] and out["wread_unchanged"] and out["w_read_unchanged"]
    else:
        tabs = build_tables_sha(run.cand_src[1])
        out["sources_still_build_records"] = bool(tabs == r["tables"]["source_sha256"])
        ok = files_ok and out["sources_still_build_records"]
    out["pass"] = bool(ok)
    return bool(ok), out


# ---------------------------------------------------------------------------------------------------------------- patches (case a: W = S_g7)
def s5_source_w(s5_dir, run):
    if run.ctx.case == "b":
        return ORIG["s5_source"](s5_dir)
    ok, v = view_ok(run)
    rec = {"dir": str(s5_dir), "kind": "real", "W": run.w["name"], "is_w_view": Path(s5_dir).resolve() == Path(run.wdir).resolve(), "view": v}
    rec["ok"] = bool(ok and rec["is_w_view"])
    return rec


def s5_reading_w(run):
    if run.ctx.case == "b":
        return ORIG["s5_reading"]()
    w = run.w
    p = Path(w["read"])
    if not p.is_file() or not Path(run.wread).is_file():
        return {"present": False, "ok": False}
    r = json.loads(p.read_text())
    ok, v = view_ok(run)
    text = Q.REG.read_text() if not run.rehearse else Q.G5.REG.read_text()
    rs = r.get("reader_sha256") or ""
    rec = {"present": True, "W": w["name"], "path": str(p), "translated": str(run.wread), "sha256": Q.sha256(run.wread),
           "source_sha256": Q.sha256(p), "dry": r.get("dry"), "reader_sha256": rs, "reader_is_read_s7": rs == w["reader_sha"],
           "reader_in_tune_registration": bool(len(rs) == 64 and rs in text),
           "read_started": True if w["started"] is None else Path(w["started"]).is_file(),
           "pass_all": (r.get("decision") or {}).get("pass_all"), "view": v, "rehearsal": run.rehearse}
    rec["ok"] = bool(rec["dry"] is False and rec["reader_is_read_s7"] and rec["reader_in_tune_registration"] and rec["read_started"]
                     and isinstance(rec["pass_all"], bool) and ok)
    return rec


def registration_check_8(run):
    rec = ORIG["registration_check"]()
    files = {"read_s8.py": Path(__file__), BUILD_FILES[run.ctx.case]: Q.HERE / BUILD_FILES[run.ctx.case], "gate_c8.py": Q.HERE / "gate_c8.py",
             "g8c.py": Q.HERE / "g8c.py"}
    rec["appendix_R16_pins"] = {n: Q.sha256(p) for n, p in files.items()}
    rec["appendix_R16"] = Q.appendix_r16_pins(*files.values())
    rec["pass"] = bool(rec["pass"] and rec["appendix_R16"])
    return rec


def gate_records_8(run, ranks):
    ctx = run.ctx
    rec = {}
    if ctx.case == "a":
        rec["inputs8 (X-s2)"] = [Q.ok_json(ctx.gates / f"inputs8_f{k}.json") for k in range(5)]
        rec["ml48_source_problems"] = Q.Q7.ml48_problems()
        t = Q.read_json(ctx.gates / "trees_copy.json") if (ctx.gates / "trees_copy.json").is_file() else {}
        rec["trees_copy_manifest_pass"] = t.get("pass") is True
        ok = all(rec["inputs8 (X-s2)"]) and not rec["ml48_source_problems"] and rec["trees_copy_manifest_pass"]
    else:
        rec["inputs5 (E5-b)"] = [Q.ok_json(ctx.gates / f"inputs5_f{k}.json") for k in range(5)]
        rec["trees_repro (report)"] = (Q.read_json(ctx.gates / "trees_repro.json") or {}).get("all_equal") if (ctx.gates / "trees_repro.json").is_file() else None
        ok = all(rec["inputs5 (E5-b)"])
    p = ctx.root / "nets_recipe.json"
    rec["nets_recipe_R3"] = bool(p.is_file() and Q.json_text_equal(Q.read_json(p), Q.nets_recipe_record()))
    bg = ctx.gates / "build_gates.json"
    b = json.loads(bg.read_text()) if bg.is_file() else {}
    rec["build_gates"] = {x: b.get(x) for x in ("G_a_pass", "per_fold_pass", "code_same_in_every_fold", "pass")}
    rec["build_gates"]["G_d"] = b.get("G_d")
    gc = b.get("G_c7") or b.get("G_c5") or {}
    rec["build_gates"]["G_c8"] = gc.get("pass") if gc.get("gate") == "G-c8" else f"not G-c8 ({gc.get('gate')})"
    tabs = build_tables_sha(bg)
    rec["tables_equal_build_records"] = bool(tabs is not None and Path(b.get("build_dir", "")).resolve() == ctx.build.resolve()
                                             and all(Q.sha256(ctx.build / t) == h for t, h in tabs.items()))
    vok, rec["view"] = view_ok(run)
    rec["candidate_dir_is_run_build_or_view"] = Path(ranks).resolve() == Path(run.build).resolve()
    dry = {}
    me = Q.sha256(__file__)
    for kind in ("sg", "s5"):
        p = ctx.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"),
                     "read_s7_sha256_equal": d.get("reader_sha256") == Q.S7_READER_SHA,
                     "read_s8_sha256_equal": (d.get("read_s8") or {}).get("sha256") == me, "kind": d.get("dry_kind") == kind,
                     "made_from": md.get("from") == (str(run.build) if kind == "sg" else str(run.wdir)),
                     "s5_real": (d.get("s5_source") or {}).get("kind") == "real"}
    rec["formal dry runs"] = dry
    rec["pass"] = bool(ok and rec["nets_recipe_R3"] and b.get("pass") is True and rec["build_gates"]["G_c8"] is True
                       and rec["tables_equal_build_records"] and vok and rec["candidate_dir_is_run_build_or_view"]
                       and all(all(v.values()) for v in dry.values()))
    return rec


def install(run):
    RS7.Q.Ctx = lambda tag: run
    if run.ctx.case == "a":
        RS7.Q.S5_BUILD = run.wdir
        RS7.Q.S5_READ = run.wread
    RS7.s5_source = lambda d: s5_source_w(d, run)
    RS7.s5_reading = lambda: s5_reading_w(run)
    RS7.registration_check = lambda: registration_check_8(run)
    RS7.gate_records = lambda ctx, ranks: gate_records_8(run, ranks)


def stamp(run, od, dry):
    """Add the read_s8 block to <od>/read.json and the roles line to read.md (same process, right after read_s7 wrote them)."""
    p, m = Path(od) / "read.json", Path(od) / "read.md"
    r = json.loads(p.read_text())
    ctx = run.ctx
    r["read_s8"] = {"sha256": Q.sha256(__file__), "case": ctx.case, "tag": ctx.tag, "dry": bool(dry),
                    "roles": {"read_s7 'S_g7' (candidate)": "S_g8 = W + R3 networks", "read_s7 'S_g5' (reference)": f"W = {ctx.w}"},
                    "candidate_dir": str(run.build), "w_dir": str(run.wdir), "w_reading": str(run.wread),
                    "build": BUILD_FILES[ctx.case], "build_sha256": Q.sha256(Q.HERE / BUILD_FILES[ctx.case]),
                    "gate_c8_sha256": Q.sha256(Q.HERE / "gate_c8.py"), "g8c_sha256": Q.sha256(Q.HERE / "g8c.py"),
                    "stamped_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p.write_text(json.dumps(r, indent=1, default=float))
    if m.is_file():
        head = (f"> S_g8 读数（read_s8.py {Q.sha256(__file__)[:16]}…，情形 {ctx.case}）：下文 read_s7 的名字按角色读——"
                f"\"S_g7\" = S_g8（W + R3 网络），\"S_g5\" = W = {ctx.w}；D7 = HM[S_g8 − S_g]，D75 / 合并估计量 = HM[S_g8 − W]。\n\n")
        m.write_text(head + m.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--make-views", action="store_true")
    ap.add_argument("--make-dry")
    ap.add_argument("--from", dest="src", choices=["build", "s5"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--kind", choices=["sg", "s5"])
    ap.add_argument("--ranks")
    ap.add_argument("--out")
    ap.add_argument("--rehearse", action="store_true", help="smoke tags only: W / candidate stand-ins from S_g5's archive")
    a = ap.parse_args()
    run = Run(Q.Ctx8(a.tag), rehearse=a.rehearse)
    if a.make_views:
        make_views(run)
        return
    install(run)
    argv = ["read_s7.py", "--tag", "s2"]
    if a.make_dry:
        if a.src not in ("build", "s5"):
            raise SystemExit("--make-dry needs --from build|s5")
        argv += ["--make-dry", a.make_dry, "--from", a.src, "--s5-dir", str(run.wdir)]
    elif a.dry:
        if not (a.kind and a.ranks and a.out):
            raise SystemExit("--dry needs --kind, --ranks, --out")
        argv += ["--dry", "--kind", a.kind, "--ranks", a.ranks, "--out", a.out, "--s5-dir", str(run.wdir)]
    else:
        if a.ranks or a.out or a.kind:
            raise SystemExit("the reading reads this run's candidate tables and writes <run>/read")
        argv += ["--s5-dir", str(run.wdir)]
    if not a.make_dry:
        ok, v = view_ok(run)
        if not ok:
            raise SystemExit(f"the {'W' if run.ctx.case == 'a' else 'candidate'} view is missing or changed: {v} (run --make-views)")
    sys.argv = argv
    RS7.main()
    if not a.make_dry:
        stamp(run, a.out if a.dry else run.read, a.dry)


if __name__ == "__main__":
    main()
