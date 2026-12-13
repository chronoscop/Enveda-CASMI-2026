#!/usr/bin/env python
"""XENC P2' five-fold OOF matchers (TUNE registration appendix R23): P2's trainer scripts/probes/xenc/p2/x2_train.py (sha256 1554db41...,
R20 supplement 8) imported and run UNCHANGED - x2_train.main: M'_{k,s}, k = 0..4, s = 0, 1, 2 (15 matchers) + per k the seed-0
shuffled-label self-check; R20-c's S0r recipe (xenc_train.fit_one / norm_stats / make_s0), XENC-U with the supplement-7 pins, training
population = the lists of folds != k, early stopping on the nested dev, the epoch-0-included selection, self-checks (a) and (b) (R20
supplement 2 ruling 2), TRAIN_DONE only when all 20 runs exist, every (a) and (b) passed and the code did not change since the start -
with exactly these rebindings in this process (nothing else):
  xenc_feats.FoldInputs := p2n_c.MaskedFoldInputs   (R23's one variable: token columns 19-28 := 0 after P2's constructor; audited)
  x2c.MODELS            := runs/probes/xenc/p2n/models   (x2_train.main reads it at call time: its --out default and its TRAIN_DONE
                                                          rule "args.out == str(x2c.MODELS)")
  x2_train.code_sha     := P2's record + p2n_c.py and p2n_train.py (the "code unchanged since the start" check covers them)
  x2_train.inputs_record := P2's record + the mask record "p2n_mask" (DONE.json and tables.json carry it)
  xenc_export.GpuGate   := p2n_c's strict gate (/tmp/casmi_gpu.lock held per run as P2; never a CPU fallback: x2_train.main trains on
                           the CPU when GpuGate(60).acquire() returns False - here a run waits up to P2N_GPU_WAIT_MIN (720) minutes,
                           then stops)
The mask audit of every FoldInputs built here is written to <out>/mask_audit_train_<stamp>_<pid>.json (also when the run stops).
Arguments are x2_train.main's (--folds, --seeds, --device, --epochs, --no-shuffle-check, --out, --smoke-lists).

    cd /root/Enveda-CASMI-2026 && XENC_THREADS=24 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_train.py
    (smoke) ... p2n_train.py --folds 0 --seeds 0 --no-shuffle-check --epochs 2 --smoke-lists 300 --out runs/probes/xenc/p2n/smoke/models
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "24")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2n_c  # noqa: E402

p2n_c.check_p2_file("x2_train.py")
import x2c  # noqa: E402
import x2_train as X2T  # noqa: E402      (points P1's xc.OUT at p2 and sets XT.dev_flags, as in P2)

if Path(X2T.__file__).resolve() != (p2n_c.P2_CODE / "x2_train.py").resolve():
    raise SystemExit(f"imported another x2_train: {X2T.__file__}")
ORIG = {"code_sha": X2T.code_sha, "inputs_record": X2T.inputs_record}


def install():
    """The rebindings listed in the docstring; returns the record written with the audit."""
    masked, orig = p2n_c.install_mask()
    p2n_c.install_gpu_gate()
    x2c.MODELS = p2n_c.MODELS
    X2T.code_sha = lambda: {**ORIG["code_sha"](), **{f"p2n/{n}": h for n, h in p2n_c.code_sha("train").items() if n.startswith("p2n_")}}
    X2T.inputs_record = lambda: {**ORIG["inputs_record"](), "p2n_mask": p2n_c.mask_record()}
    import xenc_feats as XF
    import xenc_train as XT
    return {"FoldInputs": f"{masked.__module__}.{masked.__qualname__} (P2's {orig.__module__}.{orig.__qualname__} + mask)",
            "every path reads xenc_feats.FoldInputs": {"x2_train.XF": X2T.XF is XF, "xenc_train.XF": XT.XF is XF},
            "x2c.MODELS": str(x2c.MODELS), "x2_train.py sha256": p2n_c.sha256(X2T.__file__)}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", default=str(p2n_c.MODELS))
    a, _ = ap.parse_known_args()
    rec = install()
    p2n_c.log(f"P2' training: {rec}")
    if not all(rec["every path reads xenc_feats.FoldInputs"].values()):
        raise SystemExit("x2_train / xenc_train do not read the xenc_feats module the mask is installed in")
    out = Path(a.out)
    try:
        X2T.main()
    finally:
        p = p2n_c.write_audit(out, "train")
        s = p2n_c.audit_summary()
        p2n_c.log(f"mask audit -> {p}: {s}")
    if not s["all_pass"]:
        raise SystemExit("mask audit failed")
    if out.resolve() == p2n_c.MODELS.resolve() and (out / "TRAIN_DONE").is_file():
        bad = []
        for k in p2n_c.FOLDS:
            for n in [f"f{k}_s{s_}" for s_ in range(3)] + [f"f{k}_s0_shufflelabels"]:
                d = p2n_c.read_json(out / n / "DONE.json")
                if d.get("inputs", {}).get("p2n_mask") != p2n_c.mask_record():
                    bad.append(n)
        if bad:
            raise SystemExit(f"DONE.json without the mask record: {bad}")
        p2n_c.log("TRAIN_DONE present; every run's DONE.json carries the mask record")


if __name__ == "__main__":
    main()
