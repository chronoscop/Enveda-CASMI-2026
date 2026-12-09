#!/usr/bin/env python
"""S_g8 case b (W = S_g5): the rank tables (TUNE R16 draft). S_g5's build, ffadd/build_s5.py (sha256 4791d989..., FFADD appendix B),
imported UNCHANGED after g5c's run paths are rebound to this run (g8c.Ctx8("s3b")) - before the import, because build_s5 binds its
groups and table paths at import:
  g5c.INPUT   -> S_g5's disk copies (read in place; sha256 = S_g5's records, s8_inputs.py -> <run>/gates/inputs5_f<k>.json)
  g5c.RANKERS -> <run>/models/rankers  (S_g5's recipe retrained: s8_train.sh; S_g5's 4090 fold models no longer exist)
  g5c.NETS    -> <run>/models/nets     (R3)
  g5c.BUILD, GATES, LOGS, MODELS, SHM, S4_REGEN, SG_REGEN -> this run (S_g5's archive runs/probes/ffadd/s2 is never written: checked
  after the import), build_s5.SCRATCH -> <run>/smoke_scratch
  build_s5.gate_c5 := gate_c8.gate_c8(ctx, k).
The "S_g5" constructions of build_s5 (A_S5, A_S5_s<s>, Aoff_S5; seen A_S5, A_S5u) are S_g8's in this run's tables (read_s8.py renames
them to the reader's candidate names in a view). G-d is build_s5's (bit-equal for every model; stricter than R13's network tolerance).

    S8_BUILD_THREADS=12 .venv/bin/python -I /root/wt-sg8/scripts/probes/sg8/build_s8b.py --tag s3b --stage build --fold 0
    .venv/bin/python -I .../build_s8b.py --tag s3b --stage c8|gates|check
"""
import argparse
import json
import os
from pathlib import Path
import sys

MAX_THREADS = int(os.environ.get("S8_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    for _n in ("S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS"):
        os.environ[_n] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402
import gate_c8 as G  # noqa: E402

G5 = Q.G5
S5_ARCHIVE = (G5.S2.resolve(), Path("/dev/shm/casmi_ffadd"))


def _tag_from_argv():
    for i, x in enumerate(sys.argv):
        if x == "--tag" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if x.startswith("--tag="):
            return x.split("=", 1)[1]
    raise SystemExit("--tag is required")


CTX = Q.Ctx8(_tag_from_argv()) if __name__ == "__main__" else None


def rebind(ctx):
    if ctx.case != "b":
        raise SystemExit("build_s8b.py is case b (W = S_g5); case a is build_s8a.py")
    G5.INPUT = ctx.input
    G5.SHM, G5.MODELS, G5.RANKERS, G5.NETS = ctx.shm, ctx.models, ctx.rankers, ctx.nets
    G5.BUILD, G5.GATES, G5.LOGS = ctx.build, ctx.gates, ctx.logs
    G5.S4_REGEN, G5.SG_REGEN = ctx.s4regen, ctx.sgregen


if CTX is not None:
    rebind(CTX)
FF = Q.Q6.FFADD_DIR
sys.path.insert(0, str(FF))
import build_s5 as BS5  # noqa: E402   (pinned by g8c.PINS; imports build_s4 -> s2_build, pinned)

if Path(BS5.__file__).resolve() != (FF / "build_s5.py").resolve() or BS5.Q is not G5:
    raise SystemExit(f"imported another build_s5 / g5c: {BS5.__file__}")
C = BS5.C
_BS5_CODE_SHA = BS5.code_sha


def code_sha():
    return {"build_s8b.py": Q.sha256(__file__), "gate_c8.py": Q.sha256(Q.HERE / "gate_c8.py"), "g8c.py": Q.sha256(Q.HERE / "g8c.py"),
            **_BS5_CODE_SHA()}


def setup(ctx):
    """After the import: every path build_s5 writes or binds is this run's; G-c8 replaces G-c5."""
    BS5.SCRATCH = ctx.root / "smoke_scratch"
    BS5.gate_c5 = lambda k=None: G.gate_c8(ctx, k)
    BS5.code_sha = code_sha
    want = {"H5": [ctx.rankers / f"hot_base_s{s}" for s in range(3)], "HC5": [ctx.rankers / f"hot_C_s{s}" for s in range(3)],
            "NM5": [ctx.nets / f"M2_s{s}" for s in range(3)], "NC5": [ctx.nets / f"C_s{s}" for s in range(3)]}
    bad = [g for g, runs in want.items() if [Path(r) for r in C.GROUPS[g][1]] != runs]
    bound = {"g5c.INPUT": G5.INPUT, "g4c.INPUT": BS5.Q.Q4.INPUT, "s2_build.SWAPPED": BS5.SB.SWAPPED, "g5c.BUILD": G5.BUILD,
             "g5c.GATES": G5.GATES, "build_s5.SCRATCH": BS5.SCRATCH}
    for name, p in bound.items():
        if any(str(Path(str(p)).resolve()).startswith(str(x)) for x in S5_ARCHIVE):
            bad.append(f"{name} -> {p} (S_g5's run)")
    if str(BS5.SB.SWAPPED) != str(ctx.input) or str(BS5.Q.Q4.INPUT) != str(ctx.input):
        bad.append("table paths not rebound to S_g5's disk copies")
    if bad:
        raise SystemExit(f"build_s8b setup: {bad}")
    return want, {k: str(v) for k, v in bound.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", choices=["build", "gates", "c8", "check"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sg-only", action="store_true")
    ap.add_argument("--trees-only", action="store_true")
    a = ap.parse_args()
    ctx = CTX
    groups, bound = setup(ctx)
    if a.stage == "check":
        print(json.dumps({"tag": ctx.tag, "case": ctx.case, "groups": {g: [str(r) for r in v] for g, v in groups.items()}, "bound": bound,
                          "gate_c5_is_gate_c8": BS5.gate_c5.__code__.co_filename == __file__, "code_sha256": code_sha(),
                          "appendix_r16_pins": Q.appendix_r16_pins(Path(__file__), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py"),
                          "ffadd appendix B pins (build_s5's own check)": G5.appendix_b_pins(FF / "build_s5.py", FF / "read_s5.py", FF / "g5c.py")},
                         indent=1))
        return
    if a.stage == "c8":
        r = G.gate_c8(ctx, a.fold)
        print(json.dumps(r, indent=1, default=str))
        sys.exit(0 if r["pass"] else 1)
    if not a.smoke or a.stage == "gates":
        bad = []
        if not Q.appendix_r16_pins(Path(__file__), Q.HERE / "read_s8.py", Q.HERE / "gate_c8.py", Q.HERE / "g8c.py"):
            bad.append("appendix R16 does not carry build_s8b.py / read_s8.py / gate_c8.py / g8c.py sha256")
        p = ctx.root / "nets_recipe.json"
        if not (p.is_file() and Q.json_text_equal(Q.read_json(p), Q.nets_recipe_record())):
            bad.append(f"{p} is not the R3 record")
        if bad:
            raise SystemExit("S_g8 build refused: " + "; ".join(bad))
    if a.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        BS5.build_fold(a.fold, smoke=a.smoke, sg_only=a.sg_only, trees_only=a.trees_only)
    else:
        BS5.gates()


if __name__ == "__main__":
    main()
