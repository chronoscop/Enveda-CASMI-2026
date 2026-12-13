#!/usr/bin/env python
"""S_g8 case a (W = S_g7): the rank tables (TUNE R16 draft). S_g7's build, sg7/build_s7.py (sha256 c4584913..., TUNE R14 supplement 3),
imported UNCHANGED and driven with this run's context (g8c.Ctx8("s3a")):
  - build_s7.setup(ctx): the table paths -> this run's S_g7 tables (s8_inputs.py; = S_g7's records), the groups H7 / HC7 -> this run's
    copies of S_g7's tree runs (<run>/models/rankers; s8_trees.py --copy, manifest gates/trees_copy.json), NM7 / NC7 -> the R3 networks
    (<run>/models/nets). The "S_g7" constructions of build_s7 (A_S7, A_S7_s<s>, Aoff_S7; seen A_S7, A_S7u) are therefore S_g8's in this
    run's tables (the reader maps the names; g8c / read_s8.py).
  - build_s7.gate_c7 := gate_c8.gate_c8(ctx, k) (build_s7.build_fold and gates() call it by its module name): G-c8 instead of G-c7.
  - everything else is build_s7's: G-L / G-L768 / G-FFL / G-F48, G-d (R13: trees bit-equal - for the copied trees this re-proves the
    byte-for-byte reuse on the predictions -, networks bit-equal or max |d| <= 1e-3), G-a' against S_g's archive, r3 / r3-768 / r3-ffl /
    r3-48, G-s / G-s4 / G-s5 / G-s48, build gates.
Before a real (non-smoke) build: appendix R16 must carry this file's, read_s8.py's, gate_c8.py's and g8c.py's sha256; the tree copies
must equal the manifest (s8_trees.verify); appendix R14's pins of build_s7 / read_s7 / g7c are build_s7's own check.

    S8_BUILD_THREADS=12 .venv/bin/python -I /root/wt-sg8/scripts/probes/sg8/build_s8a.py --tag s3a --stage build --fold 0
    .venv/bin/python -I .../build_s8a.py --tag s3a --stage c8 [--fold k]      (G-c8 alone, JSON on stdout)
    .venv/bin/python -I .../build_s8a.py --tag s3a --stage gates
    .venv/bin/python -I .../build_s8a.py --tag s3a --stage check              (imports, groups, paths; no data)
"""
import argparse
import json
import os
from pathlib import Path
import sys

MAX_THREADS = int(os.environ.get("S8_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    for _n in ("S7_BUILD_THREADS", "S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS"):
        os.environ[_n] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402
import gate_c8 as G  # noqa: E402
import s8_trees as T  # noqa: E402

sys.path.insert(0, str(Q.SG7_DIR))
import build_s7 as BS7  # noqa: E402   (pinned by g8c.PINS; imports build_s5 -> build_s4 -> s2_build, all pinned)

if Path(BS7.__file__).resolve() != (Q.SG7_DIR / "build_s7.py").resolve() or BS7.Q is not Q.Q7:
    raise SystemExit(f"imported another build_s7 / g7c: {BS7.__file__}")
C = BS7.C
CTX = None
_BS7_CODE_SHA = BS7.code_sha


def code_sha():
    return {"build_s8a.py": Q.sha256(__file__), "gate_c8.py": Q.sha256(Q.HERE / "gate_c8.py"), "g8c.py": Q.sha256(Q.HERE / "g8c.py"),
            "s8_trees.py": Q.sha256(Q.HERE / "s8_trees.py"), **_BS7_CODE_SHA()}


def setup(ctx):
    global CTX
    if ctx.case != "a":
        raise SystemExit("build_s8a.py is case a (W = S_g7); case b is build_s8b.py")
    CTX = ctx
    BS7.setup(ctx)                                  # table paths + the four S_g7 group names -> this run's models
    BS7.gate_c7 = lambda k=None: G.gate_c8(ctx, k)  # G-c8 replaces G-c7 everywhere build_s7 calls it
    BS7.code_sha = code_sha                         # the build records (build_f<k>.json, build_gates.json) carry this pipeline's sha256 too
    want = {"H7": [ctx.rankers / f"hot_base_s{s}" for s in range(3)], "HC7": [ctx.rankers / f"hot_C_s{s}" for s in range(3)],
            "NM7": [ctx.nets / f"M2_s{s}" for s in range(3)], "NC7": [ctx.nets / f"C_s{s}" for s in range(3)]}
    for g, runs in want.items():
        if [Path(r) for r in C.GROUPS[g][1]] != runs:
            raise SystemExit(f"group {g} not registered on this run's models: {C.GROUPS[g][1]}")
    return want


def real_build_preconditions():
    bad = []
    if not Q.appendix_r16_pins(Path(__file__), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py"):
        bad.append("appendix R16 does not carry build_s8a.py / read_s8.py / gate_c8.py / g8c.py sha256")
    v = T.verify(CTX)
    if not v["pass"]:
        bad.append(f"tree copies vs manifest: {json.dumps(v)[:300]}")
    p = CTX.root / "nets_recipe.json"
    if not (p.is_file() and Q.json_text_equal(Q.read_json(p), Q.nets_recipe_record())):
        bad.append(f"{p} is not the R3 record")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", choices=["build", "gates", "c8", "check"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sg-only", action="store_true")
    ap.add_argument("--trees-only", action="store_true")
    a = ap.parse_args()
    ctx = Q.Ctx8(a.tag)
    groups = setup(ctx)
    if a.stage == "check":
        print(json.dumps({"tag": ctx.tag, "case": ctx.case, "root": str(ctx.root), "inputs": ctx.base_dumps(), "hot_views": ctx.hot91,
                          "groups": {g: [str(r) for r in v] for g, v in groups.items()}, "build_dir": str(ctx.build),
                          "gate_c7_is_gate_c8": BS7.gate_c7.__code__.co_filename == __file__, "code_sha256": code_sha(),
                          "appendix_r16_pins": Q.appendix_r16_pins(Path(__file__), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py"),
                          "appendix_r14_pins (build_s7's own check)": Q.Q7.appendix_pins(Q.SG7_DIR / "build_s7.py", Q.SG7_DIR / "read_s7.py",
                                                                                         Q.SG7_DIR / "g7c.py")}, indent=1))
        return
    if a.stage == "c8":
        r = G.gate_c8(ctx, a.fold)
        print(json.dumps(r, indent=1, default=str))
        sys.exit(0 if r["pass"] else 1)
    if not a.smoke or a.stage == "gates":
        bad = real_build_preconditions()
        if bad:
            raise SystemExit("S_g8 build refused: " + "; ".join(bad))
    if a.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        BS7.build_fold(a.fold, smoke=a.smoke, sg_only=a.sg_only, trees_only=a.trees_only)
    else:
        BS7.gates()


if __name__ == "__main__":
    main()
