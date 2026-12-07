#!/usr/bin/env python
"""S_g6 self-test of the end-of-pipeline aggregators that the smokes cannot reach (appendix D): build_s6.gates() (needs five full fold
builds) and read_s6.gate_records() (needs the real run's records). Synthetic inputs in a scratch folder; no model, no rank statistic.

  build gates  five synthetic build folders: S_g's archived rank tables (runs/probes/gnnlong/5fold/s2/build) with the S_g6 columns := the
               S_g columns, and build_f<k>.json records made from the smoke build record's keys (every gate True); gate_c6 stubbed
               (it needs trained S_g6 models). Cases: all pass -> pass; one fold's G-L6 False -> fail; one table changed after its
               record -> fail; a smoke record -> fail; arms differ -> fail.
  reader gates synthetic run folder (arms, inputs6 x5, assembled runs, path / residual records, build_gates.json, both formal dry runs)
               -> pass; each record removed or altered in turn -> fail.
Writes <scratch>/selftest_s6.json; exit 1 when a case does not behave as expected.
    .venv/bin/python -I selftest_s6.py <scratch dir> <template smoke build_f0.json>
"""
import copy
import json
from pathlib import Path
import shutil
import sys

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


def reader_cases(ctx):
    """read_s6.gate_records on the synthetic run folder (its build_gates.json from the passing case above)."""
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
                                                                                                   "arms": {"mlp": "MB5", "gnn": "GC3"}}))]
    snap = {p: p.read_bytes() for p in list(ctx.gates.glob("*.json")) + list(ctx.cv.rglob("*")) + list(ctx.dry.rglob("*.json")) if p.is_file()}
    for name, f in alters:
        f()
        case(f"reader gates: {name}", RS6.gate_records(ctx, ctx.build)["pass"], False)
        for p, data in snap.items():
            p.write_bytes(data)
    case("reader gates: restored records pass again", RS6.gate_records(ctx, ctx.build)["pass"], True)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ctx = build_cases()
    reader_cases(ctx)
    ok = all(v["ok"] for v in CASES.values())
    (OUT / "selftest_s6.json").write_text(json.dumps({"cases": CASES, "pass": ok, "build_s6_sha256": Q.sha256(BS6.__file__),
                                                      "read_s6_sha256": Q.sha256(RS6.__file__), "template": str(TEMPLATE)}, indent=1))
    print(f"SELFTEST {'PASS' if ok else 'FAIL'} ({sum(v['ok'] for v in CASES.values())} / {len(CASES)})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
