#!/usr/bin/env python
"""Known answers for build_s7.gate_c7 (G-c7: an S_g7 model's config may differ from S_g5's model record only by the six added features,
the hot91 views, its own tables and, networks, flag columns >= 85). Fake S_g7 model folders are made under the smoke tag smoke7c from S_g5's
model records (runs/probes/ffadd/s2/model_records) with exactly the allowed changes (dumps -> S_g7's tables, features + fwd48_*, hot_runs
-> the hot91 views; weights.parquet copied; placeholder fold files; NC7: the driver's command line in a fake logs/train7.log), then:
  A  as made                                   -> pass (12 / 12)
  B  one tree's threads 27 -> 26               -> that model fails ("threads" differs)
  C  one network's epochs 24 -> 8              -> fails
  D  one tree's features with fwd48_* last two swapped -> fails
  E  one network's flag_columns + [80] (< 85)  -> fails;  + [88] (>= 85) -> passes
  F  one tree's weights.parquet altered        -> fails
  G  NC7's command line absent from the log    -> NC7 fails
Writes runs/probes/sg7/cv/smoke7c/selftest_c7.json; exit 1 when an answer differs.
"""
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g7c as Q  # noqa: E402
import build_s7 as BS7  # noqa: E402


def make(ctx):
    root = ctx.models
    if root.exists():
        shutil.rmtree(root)
    mine_base = [str(ctx.input_path(j)) for j in range(5)]
    for sub, names in (("rankers", ["hot_base", "hot_C"]), ("nets", ["M2", "C"])):
        for nm in names:
            for s in range(3):
                src, dst = Q.S5_RECORDS / sub / f"{nm}_s{s}", root / sub / f"{nm}_s{s}"
                dst.mkdir(parents=True)
                c = json.loads((src / "config.json").read_text())
                c["features"] = list(c["features"]) + Q.FWD48
                c["hot_runs"] = ctx.hot91
                if sub == "rankers":
                    c["dumps"] = {str(j): [mine_base[j]] + ([Q.C_DUMPS[j]] if nm == "hot_C" else []) for j in range(5)}
                    shutil.copy(src / "weights.parquet", dst / "weights.parquet")
                    (dst / "fits.json").write_text(json.dumps({f"fold_{j}": {} for j in range(5)}))
                    for j in range(5):
                        (dst / f"fold_{j}.txt").write_text("placeholder")
                        (dst / f"oof_f{j}.npy").write_text("placeholder")
                else:
                    if nm == "M2":
                        c["dumps"] = mine_base
                    (dst / "history.json").write_text(json.dumps({str(j): {} for j in range(5)}))
                    for j in range(5):
                        (dst / f"fold_{j}.pt").write_text("placeholder")
                        (dst / f"oof_f{j}.npy").write_text("placeholder")
                (dst / "config.json").write_text(json.dumps(c, indent=1))
    ctx.logs.mkdir(parents=True, exist_ok=True)
    (ctx.logs / "train7.log").write_text("nets C: command: scripts/train_nn_rankers.py --table C --seeds 0,1,2 --folds 0,1,2,3,4 --epochs 24 "
                                         f"--hot-runs x --m1-run y --base-dumps {','.join(mine_base)} --c-dumps z\n")


def edit(path, fn):
    c = json.loads(Path(path).read_text())
    fn(c)
    Path(path).write_text(json.dumps(c, indent=1))


def main():
    ctx = Q.Ctx("smoke7c")
    BS7.setup(ctx)
    make(ctx)
    out, bad = {}, []

    def run(name, want):
        g = BS7.gate_c7(None)
        got = {k: v["pass"] for k, v in g["models"].items()}
        ok = all(got[k] == want.get(k, True) for k in got) and len(got) == 12
        out[name] = {"got": got, "want_failing": sorted(k for k, v in want.items() if not v), "ok": ok,
                     "differing_keys": {k: v.get("differing_keys_vs_s5") for k, v in g["models"].items() if not v["pass"]}}
        if not ok:
            bad.append(name)
    rk, nt = ctx.rankers, ctx.nets
    run("A as made", {})
    edit(rk / "hot_base_s1/config.json", lambda c: c.update(threads=26))
    run("B tree threads 26", {"H7_s1": False})
    make(ctx)
    edit(nt / "M2_s2/config.json", lambda c: c.update(epochs=8))
    run("C net epochs 8", {"NM7_s2": False})
    make(ctx)
    edit(rk / "hot_C_s0/config.json", lambda c: c.update(features=c["features"][:-2] + c["features"][-1:] + c["features"][-2:-1]))
    run("D tree features swapped", {"HC7_s0": False})
    make(ctx)
    edit(nt / "C_s1/config.json", lambda c: c.update(flag_columns=list(c.get("flag_columns", [])) + [80]))
    run("E1 net flag column 80", {"NC7_s1": False})
    make(ctx)
    edit(nt / "C_s1/config.json", lambda c: c.update(flag_columns=list(c.get("flag_columns", [])) + [88]))
    run("E2 net flag column 88", {})
    make(ctx)
    (rk / "hot_base_s0/weights.parquet").write_bytes((rk / "hot_base_s0/weights.parquet").read_bytes() + b"x")
    run("F tree weights altered", {"H7_s0": False})
    make(ctx)
    (ctx.logs / "train7.log").write_text("nothing\n")
    run("G NC7 command line absent", {"NC7_s0": False, "NC7_s1": False, "NC7_s2": False})
    shutil.rmtree(ctx.models)
    shutil.rmtree(ctx.logs)
    res = {"cases": out, "pass": not bad, "failed": bad, "script_sha256": Q.sha256(__file__), "build_s7_sha256": Q.sha256(BS7.__file__)}
    Q.write_json(ctx.root / "selftest_c7.json", res)
    print(json.dumps({k: v["ok"] for k, v in out.items()} | {"pass": not bad}, indent=1))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
