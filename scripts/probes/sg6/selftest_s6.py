#!/usr/bin/env python
"""S_g6 self-test of the end-of-pipeline aggregators that the smokes cannot reach (appendix D): build_s6.gates() (needs five full fold
builds) and read_s6.gate_records() (needs the real run's records). Synthetic inputs in a scratch folder; no model, no rank statistic.

  build gates  five synthetic build folders: S_g's archived rank tables (runs/probes/gnnlong/5fold/s2/build) with the S_g6 columns := the
               S_g columns, and build_f<k>.json records made from the smoke build record's keys (every gate True); gate_c6 stubbed
               (it needs trained S_g6 models). Cases: all pass -> pass; one fold's G-L6 False -> fail; one table changed after its
               record -> fail; a smoke record -> fail; arms differ -> fail.
  reader gates synthetic run folder (arms, inputs6 x5, assembled runs, path / residual records, build_gates.json, both formal dry runs,
               and - appendix D supplement 2, review item 1 - synthetic passing fresh-fold gate readings stoploss_<family>.json in a
               scratch folder (g6c.FRESH_GATE_DIR pointed at it)) -> pass; each record removed or altered in turn -> fail, among them
               each field of a gate reading (mode, family, arm, new_model, strict, reader, line.pass, pass), a missing or unreadable
               reading -> fail.
  only-one     (appendix R7-1) read_s6.only_one on synthetic values: S_g6 replaces S_g5 only when L2, L1 (folds 1-4) and E_pc u E_B
               points are all >= 0 (0 counts as >= 0, NaN fails); one passing -> it; neither -> (S_g, B'); S_g5 unknown -> no choice;
               the record carries each condition's value and verdict. S_g5's real reading is read for its decision fields only
               (s5_reading: dry, reader_sha256, decision.pass_all) and fed to the rule with synthetic S_g6 values.
  started      (review item 7) read_s6.main() with every check stubbed (call order recorded) and a stand-in reader whose first
               statistic raises: read.started exists at the first statistic and not yet at the last check (the reference check); a
               second run refuses before any check; with the marker absent, a failing check refuses without creating it; claim_started
               twice -> the second refuses.
  retries      (review item 8) g6c.retry_true: false, false, true -> true after 3 looks; always false -> false after 4 looks; an
               exception counts as false; g6c.registration_ok() on the registration now -> true at the first look;
               read_s6.registration_check: a mismatching sha256 file twice, then matching -> 3 looks.
Writes <scratch>/selftest_s6.json; exit 1 when a case does not behave as expected.
    .venv/bin/python -I selftest_s6.py <scratch dir> <template smoke build_f0.json>
"""
import copy
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402
import build_s6 as BS6  # noqa: E402
import read_s6 as RS6  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(sys.argv[1])
TEMPLATE = Path(sys.argv[2])
CASES = {}


def make_build(ctx, arms):
    """Five synthetic fold builds in ctx.build."""
    if ctx.build.exists():
        shutil.rmtree(ctx.build)
    ctx.build.mkdir(parents=True)
    tpl = json.loads(TEMPLATE.read_text())
    sg_b = BS6.SG_BUILD
    for k in range(5):
        tables = {}
        for part, cols in (("main", BS6.S6_COLS["main"]), ("cs", BS6.S6_COLS["cs"]), ("seen", BS6.S6_COLS["seen"])):
            t = pd.read_parquet(sg_b / f"ranks_{part}_f{k}.parquet")
            for c6, cg in zip(cols, BS6.SG_COLS[part]):
                t[f"rank_{c6}"] = t[f"rank_{cg}"].to_numpy(np.int64)
            t.to_parquet(ctx.build / f"ranks_{part}_f{k}.parquet", index=False)
            tables[f"ranks_{part}_f{k}.parquet"] = Q.sha256(ctx.build / f"ranks_{part}_f{k}.parquet")
        r = copy.deepcopy(tpl)
        r.update({"fold": k, "smoke": False, "sg_only": False, "trees_only": False, "standin_s5": False, "arms": arms,
                  "tables_sha256": tables, "G_c6_fold": {"pass": True}})
        r["main"]["G_d"] = {f"{g}_s{s}": {"bit_equal": True} for g in list(BS6.S4) + list(BS6.S66) for s in range(3)}
        for part in ("main", "cstrict", "seen"):
            r[part]["G_a"] = {"pass": True}
        (ctx.build / f"build_f{k}.json").write_text(json.dumps(r))


def run_gates(ctx):
    BS6.CTX = ctx
    ctx.gates.mkdir(parents=True, exist_ok=True)
    try:
        BS6.gates()
        return True
    except SystemExit:
        return False


def case(name, got, want):
    CASES[name] = {"got": got, "want": want, "ok": got == want}
    print(f"{name}: got {got}, want {want} -> {'ok' if got == want else 'WRONG'}", flush=True)


def build_cases():
    arms = {"mlp": "MS1", "gnn": "GC3"}
    ctx = Q.Ctx("smoke_selftest", "MS1", "GC3")
    ctx.root = OUT / "run"
    ctx.gates, ctx.logs, ctx.cv, ctx.runs = ctx.root / "gates", ctx.root / "logs", ctx.root / "cv", ctx.root / "runs"
    ctx.build, ctx.read, ctx.dry = ctx.root / "build", ctx.root / "read", ctx.root / "dry"
    BS6.setup(ctx)
    BS6.gate_c6 = lambda k=None: {"pass": True, "stub": "selftest: no S_g6 models"}
    make_build(ctx, arms)
    case("build gates: all pass", run_gates(ctx), True)
    rec = json.loads((ctx.gates / "build_gates.json").read_text())
    case("build gates: G-a' 3 parts, G-d 120/120", [rec["G_a_pass"], rec["G_d"]["bit_equal"]], [True, [120, 120]])
    b = ctx.build / "build_f2.json"
    keep = b.read_text()
    r = json.loads(keep)
    r["main"]["G_L6"]["pass"] = False
    b.write_text(json.dumps(r))
    case("build gates: fold 2 G-L6 False", run_gates(ctx), False)
    b.write_text(keep)
    r = json.loads(keep)
    r["smoke"] = True
    b.write_text(json.dumps(r))
    case("build gates: a smoke record", run_gates(ctx), False)
    b.write_text(keep)
    r = json.loads(keep)
    r["arms"] = {"mlp": "MB5", "gnn": "GC3"}
    b.write_text(json.dumps(r))
    case("build gates: other arms in a record", run_gates(ctx), False)
    b.write_text(keep)
    t = pd.read_parquet(ctx.build / "ranks_main_f3.parquet")
    t.loc[0, "rank_A_S6"] = t.loc[0, "rank_A_S6"] + 1
    t.to_parquet(ctx.build / "ranks_main_f3.parquet", index=False)
    case("build gates: a table changed after its record", run_gates(ctx), False)
    make_build(ctx, arms)
    case("build gates: rebuilt synthetic folds pass again", run_gates(ctx), True)
    return ctx


GATE_OK = {"mode": "real", "registration": {"strict": True}, "reader_sha256": Q.FRESH_GATE_READER_SHA, "line": {"pass": True}, "pass": True}


def gate_reading(fam, arm, over=None):
    """A synthetic fresh-fold gate reading with the fields tune_final.sh / read_s6 check (no statistic)."""
    d = {**GATE_OK, "family": fam, "arm": arm, "new_model": f"folds/{arm}/f1..f4（{arm} 配方的第 1–4 折）"}
    for k, v in (over or {}).items():
        if k == "strict":
            d["registration"] = {"strict": v}
        elif k == "line_pass":
            d["line"] = {"pass": v}
        else:
            d[k] = v
    return d


def reader_cases(ctx):
    """read_s6.gate_records on the synthetic run folder (its build_gates.json from the passing case above)."""
    gdir = OUT / "tune1206"
    gdir.mkdir(parents=True, exist_ok=True)
    Q.FRESH_GATE_DIR = gdir
    for fam, arm in (("mlp", "MS1"), ("gnn", "GC3")):
        Q.write_json(gdir / f"stoploss_{fam}.json", gate_reading(fam, arm))
    for k in range(5):
        Q.write_json(ctx.gates / f"inputs6_f{k}.json", {"pass": True, "table_sha256": "x"})
    for fam in ("mlp", "gnn"):
        d = ctx.cv_dir(fam)
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"qidx": [1]}).to_parquet(d / "scores.parquet", index=False)
        Q.write_json(d / "coverage.json", {"pass": True, "scores_sha256": Q.sha256(d / "scores.parquet")})
        Q.write_json(ctx.gates / f"path_{fam}.json", {"pass": True})
        Q.write_json(ctx.gates / f"res_{fam}.json", {"pass": True})
    me = Q.sha256(RS6.__file__)
    for kind in ("sg", "s5"):
        Q.write_json(ctx.dry / kind / "out/read.json", {"dry_pass": True, "known_answer_test": {"pass": True}, "reference_check": {"pass": True},
                                                       "reader_sha256": me, "dry_kind": kind,
                                                       "make_dry": {"from": str(ctx.build) if kind == "sg" else str(Q.S5_BUILD)},
                                                       "s5_source": {"kind": "real"}})
    case("reader gates: all records pass", RS6.gate_records(ctx, ctx.build)["pass"], True)
    alters = [("inputs6 fold 3 missing", lambda: (ctx.gates / "inputs6_f3.json").unlink()),
              ("residual gnn not pass", lambda: Q.write_json(ctx.gates / "res_gnn.json", {"pass": False})),
              ("assembled mlp changed", lambda: pd.DataFrame({"qidx": [2]}).to_parquet(ctx.cv_dir("mlp") / "scores.parquet", index=False)),
              ("dry s5 made from a stand-in", lambda: Q.write_json(ctx.dry / "s5/out/read.json", {**json.loads((ctx.dry / "s5/out/read.json").read_text()),
                                                                                                 "s5_source": {"kind": "standin"}})),
              ("dry sg by another reader", lambda: Q.write_json(ctx.dry / "sg/out/read.json", {**json.loads((ctx.dry / "sg/out/read.json").read_text()),
                                                                                               "reader_sha256": "0" * 64})),
              ("build gates of other arms", lambda: Q.write_json(ctx.gates / "build_gates.json", {**json.loads((ctx.gates / "build_gates.json").read_text()),
                                                                                                   "arms": {"mlp": "MB5", "gnn": "GC3"}})),
              ("fresh-fold gate reading of mlp missing", lambda: (gdir / "stoploss_mlp.json").unlink()),
              ("fresh-fold gate reading of gnn unreadable", lambda: (gdir / "stoploss_gnn.json").write_text("{not json")),
              ("fresh-fold gate reading of gnn not a JSON object", lambda: (gdir / "stoploss_gnn.json").write_text("[1, 2]"))]
    for field, over in (("mode dry", {"mode": "dry"}), ("mode dry-real copy", {"mode": "real (dry-real copy: /x)"}), ("family", {"family": "gnn"}),
                        ("arm", {"arm": "MB5"}), ("new_model", {"new_model": "folds/MB5/f1..f4"}), ("strict false", {"strict": False}),
                        ("reader", {"reader_sha256": "0" * 64}), ("line.pass false", {"line_pass": False}), ("pass false", {"pass": False}),
                        ("pass missing", {"pass": None})):
        alters.append((f"fresh-fold gate reading of mlp: {field}",
                       lambda over=over: Q.write_json(gdir / "stoploss_mlp.json", gate_reading("mlp", "MS1", over))))
    snap = {p: p.read_bytes() for p in list(ctx.gates.glob("*.json")) + list(ctx.cv.rglob("*")) + list(ctx.dry.rglob("*.json"))
            + list(gdir.glob("*.json")) if p.is_file()}
    for name, f in alters:
        f()
        case(f"reader gates: {name}", RS6.gate_records(ctx, ctx.build)["pass"], False)
        for p, data in snap.items():
            p.write_bytes(data)
    rec = RS6.gate_records(ctx, ctx.build)
    case("reader gates: restored records pass again", rec["pass"], True)
    case("reader gates: the fresh-fold gate record names both families' readings", sorted(rec["fresh-fold gate"]), ["gnn", "mlp"])
    one = Q.Ctx("smoke_selftest", None, "GC3")
    one.root, one.gates, one.cv, one.dry, one.build = ctx.root, ctx.gates, ctx.cv, ctx.dry, ctx.build
    case("reader gates: one family replaced -> only its gate reading is read", sorted(RS6.gate_records(one, ctx.build)["fresh-fold gate"]), ["gnn"])


def rule_cases():
    """appendix R7-1: the only-one rule."""
    nan = float("nan")
    for name, args, want in (("all three >= 0", (True, True, .001, .001, .001), "S_g6"),
                             ("L1 (folds 1-4) < 0 alone", (True, True, .001, -.0001, .001), "S_g5"),
                             ("L2 < 0 alone", (True, True, -.0001, .001, .001), "S_g5"),
                             ("E_pc u E_B < 0 alone", (True, True, .001, .001, -.0001), "S_g5"),
                             ("all three exactly 0", (True, True, 0.0, 0.0, 0.0), "S_g6"),
                             ("L1 NaN", (True, True, .001, nan, .001), "S_g5"),
                             ("only S_g6 passes", (True, False, -.01, -.01, -.01), "S_g6"),
                             ("only S_g5 passes", (False, True, .01, .01, .01), "S_g5"),
                             ("neither passes", (False, False, .01, .01, .01), "(S_g, B′) 维持"),
                             ("S_g5 unknown (dry run)", (True, None, .01, .01, .01), "S_g5 的读数不在（空跑）：不判")):
        case(f"only-one: {name}", RS6.only_one(*args)["choice"], want)
    r = RS6.only_one(True, True, .002, -.001, .003)
    cond = r["conditions (S_g6 replaces S_g5 only when all three hold; appendix R7-1)"]
    case("only-one: the record gives each condition's value and verdict",
         [[n, c["value"], c["pass"]] for n, c in cond.items()],
         [[RS6.ONLY_ONE[0], .002, True], [RS6.ONLY_ONE[1], -.001, False], [RS6.ONLY_ONE[2], .003, True]])
    case("only-one: flat verdict keys (L2, L1, E) and all-three", [r[n] for n in RS6.ONLY_ONE] + [r["all three hold"]], [True, False, True, False])
    s5 = RS6.s5_reading()          # S_g5's real reading: decision fields only
    case("only-one: S_g5's reading read for its decision (present, real, its reader in the FFADD registration, pass_all a bool)",
         [s5["present"], s5["dry"], s5["reader_in_ffadd_registration"], s5["ffadd_registration_ok"], isinstance(s5["pass_all"], bool), s5["ok"]],
         [True, False, True, True, True, True])
    case("only-one: with S_g5's pass_all, a passing S_g6 with L1 < 0 -> S_g5", RS6.only_one(True, s5["pass_all"], .001, -.001, .001)["choice"],
         "S_g5" if s5["pass_all"] else "S_g6")
    case("only-one: with S_g5's pass_all, a passing S_g6 with all three >= 0 -> S_g6", RS6.only_one(True, s5["pass_all"], .001, .001, .001)["choice"],
         "S_g6")


class FirstStatistic(Exception):
    pass


def started_cases():
    """review item 7: read.started after every check, before any S_g6 statistic; a second run refuses."""
    root = OUT / "started"
    (root / "s2").mkdir(parents=True)
    (root / "s2/arms.json").write_text(json.dumps({"mlp": "MS1", "gnn": "GC3"}))
    od = root / "s2/read"
    calls, seen = [], {}
    ok = {"pass": True}

    class FakeReader:
        trr_sha256, checks, masks, L1 = "x", {}, {}, None

        def line(self, *a, **k):
            calls.append("first statistic")
            seen["marker_at_first_statistic"] = (od / "read.started").is_file()
            raise FirstStatistic()

    def stub(name, value):
        def f(*a, **k):
            calls.append(name)
            if name == "reference_check":
                seen["marker_at_reference_check"] = (od / "read.started").is_file()
            return value
        return f
    saved = {"P6": Q.P6, "argv": sys.argv}
    patches = [(RS6, "registration_check", stub("registration_check", {**ok, "frozen_prefix_sha256": "x", "file_sha256": "x"})),
               (RS6.RS5, "archived_ok", stub("archived_ok", ok)), (RS6, "s5_source", stub("s5_source", {"ok": True, "kind": "real"})),
               (RS6, "s5_reading", stub("s5_reading", {"ok": True, "pass_all": True})), (RS6, "gate_records", stub("gate_records", ok)),
               (RS6.RS5, "build_vs_archive", stub("build_vs_archive", ok)), (RS6, "Reader6", stub("Reader6", FakeReader())),
               (RS6.RS5, "builtin_checks", stub("builtin_checks", ({}, []))),
               (RS6, "reference_check", stub("reference_check", ({"D4": {"pass": True, "max_abs_diff": 0.0}, "D5": {"pass": True, "max_abs_diff": 0.0},
                                                                    "pass": True}, None, None)))]
    old = [(m, n, getattr(m, n)) for m, n, _ in patches]
    try:
        for m, n, v in patches:
            setattr(m, n, v)
        Q.P6 = root
        sys.argv = ["read_s6.py"]
        try:
            RS6.main()
            got = "no exception"
        except FirstStatistic:
            got = "stopped at the first statistic"
        case("started: the reading runs to its first statistic", got, "stopped at the first statistic")
        case("started: every check before the marker, the first statistic after it",
             calls, ["registration_check", "archived_ok", "s5_source", "s5_reading", "gate_records", "build_vs_archive", "Reader6",
                     "builtin_checks", "reference_check", "first statistic"])
        case("started: read.started absent at the last check, present at the first statistic",
             [seen.get("marker_at_reference_check"), seen.get("marker_at_first_statistic")], [False, True])
        n0 = len(calls)
        try:
            RS6.main()
            got = "ran"
        except SystemExit as e:
            got = "refused: read.started" if "read.started" in str(e) else f"refused otherwise: {e}"
        case("started: a second run refuses before any check", [got, calls[n0:]], ["refused: read.started", []])
        (od / "read.started").unlink()
        RS6.gate_records = stub("gate_records", {"pass": False})
        try:
            RS6.main()
            got = "ran"
        except SystemExit as e:
            got = "refused: gate record" if "gate record" in str(e) else f"refused otherwise: {e}"
        case("started: a failing check refuses without creating read.started", [got, (od / "read.started").exists()], ["refused: gate record", False])
        d2 = root / "claim"
        RS6.claim_started(d2)
        try:
            RS6.claim_started(d2)
            got = "claimed twice"
        except SystemExit:
            got = "second claim refused"
        case("started: claim_started twice (O_EXCL)", got, "second claim refused")
    finally:
        for m, n, v in old:
            setattr(m, n, v)
        Q.P6 = saved["P6"]
        sys.argv = saved["argv"]


def retry_cases():
    """review item 8: registration_ok and the reader's registration check look again (3 times, 60 s apart) while a sha256 mismatches."""
    seq, looks = [False, False, True], []

    def check():
        looks.append(1)
        return seq[len(looks) - 1]
    case("retries: false, false, true -> true after 3 looks", [Q.retry_true(check, wait_s=0), len(looks)], [True, 3])
    looks2 = []
    case("retries: always false -> false after 4 looks (3 retries)", [Q.retry_true(lambda: looks2.append(1) or False, wait_s=0), len(looks2)], [False, 4])
    it = iter([IndexError, True])

    def raising():
        v = next(it)
        if v is IndexError:
            raise IndexError("half-written sha256 file")
        return v
    case("retries: an exception counts as false", Q.retry_true(raising, wait_s=0), True)
    case("retries: defaults are 3 retries 60 s apart", [Q.REG_RETRIES, Q.REG_RETRY_WAIT_S], [3, 60])
    t0 = time.monotonic()
    case("retries: registration_ok() on the registration now -> true at the first look", [Q.registration_ok(), time.monotonic() - t0 < 30], [True, True])
    real_once, wait = RS6.registration_check_once, Q.REG_RETRY_WAIT_S
    n = []

    def once():
        n.append(1)
        rec = real_once()
        if len(n) < 3:
            rec = {**rec, "sha256_file_first_line": "0" * 64}
        return rec
    try:
        RS6.registration_check_once, Q.REG_RETRY_WAIT_S = once, 0
        rec = RS6.registration_check()
        case("retries: the reader's registration check, a mismatching sha256 file twice -> 3 looks, then the real comparison",
             [rec["looks"], rec["file_sha256"] == rec["sha256_file_first_line"]], [3, True])
    finally:
        RS6.registration_check_once, Q.REG_RETRY_WAIT_S = real_once, wait


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ctx = build_cases()
    reader_cases(ctx)
    rule_cases()
    started_cases()
    retry_cases()
    ok = all(v["ok"] for v in CASES.values())
    (OUT / "selftest_s6.json").write_text(json.dumps({"cases": CASES, "pass": ok, "build_s6_sha256": Q.sha256(BS6.__file__),
                                                      "read_s6_sha256": Q.sha256(RS6.__file__), "template": str(TEMPLATE)}, indent=1))
    print(f"SELFTEST {'PASS' if ok else 'FAIL'} ({sum(v['ok'] for v in CASES.values())} / {len(CASES)})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
