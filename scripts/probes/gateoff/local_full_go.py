#!/usr/bin/env python
"""R50 GATE-OFF deployment gate G2: a full local run (the scoring rerun's configuration: smoke 0, every molecule of the placeholder
test, not strict, the bundle's gate threshold) of v3.run through the deploy worktree's local_run_x.py (kernel v58 / v59 / v60's local
runner, unchanged), with bundle_dir replaced by --bundle (as scripts/probes/v60/local_run_v60.py does) and three pure observers that
change no computation, so that a non-strict run leaves the records a strict run writes:

  - casmi.submission.v3.GLGate is replaced by a subclass whose __init__ also keeps the instance (the gate of the batch: s*, the arm
    taken per molecule and every arm's index lists: "a_prime" = A', "s" = S + XENC, "s_w" = S before XENC);
  - casmi.submission.xenc.XencRun likewise (its per-row record, rows_frame());
  - casmi.submission.v3.list_text is wrapped to keep the `smiles` array the submission's cells are read from (the arms' index lists
    index the same array).
After the run: <out>/gl_gate.csv and gl_gate_arm_<arm>.csv written by v3.write_gate_files itself (the strict runs' writer, unchanged),
<out>/xenc_rows.parquet as v3.run writes it (rows_frame() + the gate's arm per molecule), and the observer record in local_run.json.

    CASMI_CPUS=4 NUMBA_NUM_THREADS=4 taskset -c 0-7 .venv/bin/python -I -B scripts/probes/gateoff/local_full_go.py \
        --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go --expect-head 61f5842 -- \
        --overlay runs/probes/v60/overlay --out <dir> --work <dir> --smoke 0
"""
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path("/root/wt-xenc-deploy")
RUNNER = WT / "scripts/probes/xenc_deploy/local_run_x.py"


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: local_full_go.py --bundle DIR --expect-head SHA -- <local_run_x.py arguments>")
    mine, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    opts = dict(zip(mine[::2], mine[1::2]))
    bundle = str(Path(opts["--bundle"]).resolve())
    want = opts["--expect-head"]
    if "--smoke" not in rest or rest[rest.index("--smoke") + 1] != "0":
        raise SystemExit("G2 is a full run: pass --smoke 0")
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    head, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", "src")
    if not head.startswith(want) or dirty:
        raise SystemExit(f"{WT}: HEAD {head} (want {want}), uncommitted under src: {dirty!r}")
    sys.path.insert(0, str(WT / "src"))
    import casmi
    from casmi.submission import v3
    from casmi.submission import xenc as X
    if not Path(casmi.__file__).resolve().is_relative_to(WT / "src"):
        raise SystemExit(f"casmi imported from {casmi.__file__}")
    seen = {"gates": [], "xenc": [], "smiles": None, "smiles_ids": set(), "list_text_calls": 0}

    class RecGate(v3.GLGate):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["gates"].append(self)

    class RecXenc(X.XencRun):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["xenc"].append(self)

    list_text = v3.list_text

    def rec_list_text(final, smiles, top_k):
        seen["smiles"] = smiles
        seen["smiles_ids"].add(id(smiles))
        seen["list_text_calls"] += 1
        return list_text(final, smiles, top_k)

    v3.GLGate, X.XencRun, v3.list_text = RecGate, RecXenc, rec_list_text
    original = v3.run

    def run(*args, **kwargs):
        kwargs["bundle_dir"] = bundle
        return original(*args, **kwargs)

    v3.run = run
    print(f"local_full_go: bundle {bundle}; worktree {head}; observers GLGate / XencRun / list_text", flush=True)
    sys.argv = [str(RUNNER), *rest]
    runpy.run_path(str(RUNNER), run_name="__main__")
    v3.list_text = list_text
    out = Path(rest[rest.index("--out") + 1])
    import numpy as np
    import pandas as pd
    obs = {"gates": len(seen["gates"]), "xenc_runs": len(seen["xenc"]), "list_text_calls": seen["list_text_calls"],
           "smiles_arrays": len(seen["smiles_ids"])}
    if len(seen["gates"]) != 1 or len(seen["smiles_ids"]) != 1:
        raise SystemExit(f"observers: {obs} (want one gate and one smiles array)")
    gate = seen["gates"][0]
    if gate.take_a is None:
        raise SystemExit("the gate was not applied (the S arm fell back?)")
    submission = pd.read_csv(out / "submission.csv", dtype=str, keep_default_na=False)
    obs["gate_files"] = v3.write_gate_files(out, submission, gate, seen["smiles"], 25)
    obs["gate_record"] = gate.record()
    obs["arms"] = sorted(gate.arms)
    if seen["xenc"]:
        xr = seen["xenc"][0]
        frame = xr.rows_frame()
        arm = dict(zip(gate.molecule_ids, np.where(gate.take_a, "a_prime", "s")))
        frame["arm"] = frame.molecule_id.map(arm)
        frame.to_parquet(out / "xenc_rows.parquet", index=False)
        obs["xenc_rows"] = int(len(frame))
        obs["xenc_info"] = {k: v for k, v in xr.info.items() if k in ("active", "molecules", "re_ranked", "kept", "lists_changed",
                                                                         "first_place_changed", "kappa", "seconds", "disabled")}
    rec = json.loads((out / "local_run.json").read_text())
    rec["gateoff"] = {"bundle": bundle, "worktree_head": git("rev-parse", "HEAD"), "runner": str(RUNNER),
                      "casmi": str(Path(casmi.__file__).parent), "observers": obs}
    (out / "local_run.json").write_text(json.dumps(rec, indent=1, default=str))
    print("local_full_go observers: " + json.dumps(obs, default=str), flush=True)


if __name__ == "__main__":
    main()
