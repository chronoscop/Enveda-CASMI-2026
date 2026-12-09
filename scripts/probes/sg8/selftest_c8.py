#!/usr/bin/env python
"""Known answers of G-c8 and of the tree copy (no GPU, no S_g7 file touched; ~2 min, < 2 GB).

  N  networks (case b context, fold 0): the NNRREG2 premise's own fold-0 networks (runs/probes/nnrreg2/nets/<arm>/<table>_s<s>, trained
     on S_g5's disk copies, TUNE R15) through gate_c8.net_check at the config level (command line / folds-trained parts are this run's
     and are not asked): R3 (the arm that passed) -> every config condition true (differing keys within {dumps} + recipe keys, recipe
     values hidden 1024 / dropout .3 / weight_decay 1e-4 / ema 0, features / hot views / dumps / flag columns as S_g5's); R0 (hidden 512,
     dropout .1), R2 (dropout only), R5 (36 epochs, weight decay, EMA) -> recipe values or keys wrong (must fail).
  T  tree copy (case a smoke context smoke8a_selftest): s8_trees.copy from a stand-in source with S_g7's layout (S_g6's tree runs in
     runs/probes/sg6/shm_snapshot/models/rankers, only read), then: verify passes; tree_check's copy-manifest part passes (the other
     parts fail by design: these are S_g6's 85-feature trees, not S_g7's); one byte flipped in a copied oof_f2.npy -> verify and the
     manifest part fail; restored -> pass; a copied fold_4.txt removed -> fail. The copies are deleted at the end (deletions.log).
Writes runs/probes/sg8/prep/selftest_c8.json; exit 0 iff every expectation holds.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402
import gate_c8 as G  # noqa: E402
import s8_trees as T  # noqa: E402

OUT = Q.ROOT / "runs/probes/sg8/prep/selftest_c8.json"
NNR = Q.ROOT / "runs/probes/nnrreg2/nets"
STANDIN_TREES = Q.ROOT / "runs/probes/sg6/shm_snapshot/models/rankers"
CONFIG_KEYS = ("recipe", "features_ok", "hot_runs_ok", "dumps_ok", "flag_columns_ok")


def config_level(v):
    allowed = {"dumps"} | set(Q.RECIPE_WANT)
    return bool(set(v["differing_keys_vs_s5"]) <= allowed and v["recipe"]["values_ok"] and v["features_ok"] and v["hot_runs_ok"]
                and v["dumps_ok"] and v["flag_columns_ok"])


def main():
    res, ok = {"N": {}, "T": {}}, True
    ctx_b = Q.Ctx8("s3b")
    for arm, want in (("R3", True), ("R0", False), ("R2", False), ("R5", False)):
        for t in ("M2", "C"):
            for s in range(3):
                run = NNR / arm / f"{t}_s{s}"
                v = G.net_check(ctx_b, run, [0], log_text="")
                got = config_level(v)
                e = {"config_level_pass": got, "expected": want, "differing_keys_vs_s5": v["differing_keys_vs_s5"],
                     "recipe_got": v["recipe"]["got"], "as_expected": got == want}
                res["N"][f"{arm}/{t}_s{s}"] = e
                ok = ok and e["as_expected"]
    ctx = Q.Ctx8("smoke8a_selftest")
    if ctx.root.exists():
        shutil.rmtree(ctx.root)
    T.copy(ctx, STANDIN_TREES)
    v0 = T.verify(ctx)
    man = Q.read_json(ctx.gates / "trees_copy.json")
    tc = {r: G.tree_check(ctx, ctx.rankers / r, list(range(5)), man)["copy_manifest"]["pass"] for r in Q.TREE_RUNS}
    p = ctx.rankers / "hot_C_s1/oof_f2.npy"
    b = bytearray(p.read_bytes()[-1:])
    with open(p, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        f.write(bytes([b[0] ^ 1]))
    v1 = T.verify(ctx)
    t1 = G.tree_check(ctx, ctx.rankers / "hot_C_s1", list(range(5)), man)["copy_manifest"]
    with open(p, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        f.write(bytes(b))
    v2 = T.verify(ctx)
    q = ctx.rankers / "hot_base_s2/fold_4.txt"
    q.unlink()
    v3 = T.verify(ctx)
    t3 = G.tree_check(ctx, ctx.rankers / "hot_base_s2", list(range(5)), man)["copy_manifest"]
    res["T"] = {"source": str(STANDIN_TREES), "manifest_pass": man["pass"], "files": v0["files"],
                "verify_after_copy": v0["pass"], "manifest_part_of_tree_check": tc,
                "byte_flip": {"verify": v1["pass"], "bad": v1["bad"], "tree_check_manifest_part": t1["pass"], "differing": t1["differing"]},
                "restored": v2["pass"], "file_removed": {"verify": v3["pass"], "bad": v3["bad"], "tree_check_manifest_part": t3["pass"]}}
    exp = (man["pass"] is True and v0["pass"] and all(tc.values()) and not v1["pass"] and v1["bad"] == ["hot_C_s1/oof_f2.npy"]
           and not t1["pass"] and v2["pass"] and not v3["pass"] and not t3["pass"])
    res["T"]["as_expected"] = bool(exp)
    ok = ok and exp
    sz = sum(f.stat().st_size for f in ctx.root.rglob("*") if f.is_file())
    shutil.rmtree(ctx.root)
    with open(Q.ROOT / "deletions.log", "a") as f:
        f.write(f"{__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime())} S_g8 (selftest_c8.py) deleted {ctx.root} "
                f"({sz / 1e6:.0f} MB: the tree-copy self-test's copies of S_g6's snapshot tree runs; regenerable)\n")
    res["pass"] = bool(ok)
    res["sha256"] = {"selftest_c8.py": Q.sha256(__file__), "gate_c8.py": Q.sha256(Q.HERE / "gate_c8.py"), "s8_trees.py": Q.sha256(Q.HERE / "s8_trees.py"),
                     "g8c.py": Q.sha256(Q.HERE / "g8c.py")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"N": {k: v["as_expected"] for k, v in res["N"].items()}, "T": res["T"]["as_expected"], "pass": res["pass"]}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
