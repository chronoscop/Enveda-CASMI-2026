#!/usr/bin/env python
"""XENC P3a: test of p3a_train.py's run list and TRAIN_DONE rule after the hand-over edit (main-session ruling: shuffled-label self-check
on folds 0 and 1 only; --parallel 1). No training, no GPU, no statistic: fake DONE.json records under a scratch XENC_P3A_OUT, the trainer
run with its defaults (formal; nothing to do) or with --folds 0 (so that a missing fold-1 record does not start a training).
Cases:
  T1  15 fold matchers + shuffle checks f0, f1 (all passing)              -> TRAIN_DONE, train_record pass, shuffle_check_folds [0, 1]
  T2  as T1 plus a (passing) f2 shuffle record                            -> TRAIN_DONE (records outside --shuffle-folds are not required, not read)
  T3  f1's shuffle record missing (run with --folds 0)                    -> no TRAIN_DONE ("not all 17 runs done yet")
  T4  f1's shuffle check (b) failing                                      -> exit 1, train_record pass False, no TRAIN_DONE
  T5  --shuffle-folds 0 (not a superset of {0, 1})                        -> not formal: no train_record, no TRAIN_DONE
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_test_train_done.py <scratch dir> [<json out>]
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
TRAIN = Path(__file__).resolve().parent / "p3a_train.py"
P2_TABLES = ROOT / "runs/probes/xenc/p2/models/tables.json"


def fake(models, name, k, s, shuffle, b_pass=True):
    d = models / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {"model_sha256": "0" * 64, "selected_epoch": 3, "alpha_selected": 1.8, "train_folds": [j for j in range(5) if j != k],
           "device": "cuda", "code_unchanged_since_start": True, "resumed_after_epoch": None, "shuffle_labels": shuffle,
           "selfcheck": {"pass": True}, "roundtrip": {"logits_equal": True, "e_equal": True, "finite": True}}
    if shuffle:
        rec["selfcheck_b_shuffled_labels"] = {"pass": b_pass}
    (d / "DONE.json").write_text(json.dumps(rec))


def setup(root, extra_f2=False, drop_f1=False, fail_f1=False):
    if root.exists():
        shutil.rmtree(root)
    models = root / "models"
    models.mkdir(parents=True)
    for k in range(5):
        for s in range(3):
            fake(models, f"f{k}_s{s}", k, s, False)
    for k in (0, 1) + ((2,) if extra_f2 else ()):
        if k == 1 and drop_f1:
            continue
        fake(models, f"f{k}_s0_shufflelabels", k, 0, True, b_pass=not (k == 1 and fail_f1))
    per_k = json.loads(P2_TABLES.read_text()).get("per_k", {})
    (models / "tables.json").write_text(json.dumps({"per_k": per_k}))
    return models


def run(root, *args):
    env = dict(os.environ, XENC_P3A_OUT=str(root), XENC_THREADS="2")
    p = subprocess.run([sys.executable, "-I", "-B", str(TRAIN), *args], env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout + p.stderr


def main():
    scratch = Path(sys.argv[1])
    out = {}
    cases = [("T1", {}, ()), ("T2", {"extra_f2": True}, ()), ("T3", {"drop_f1": True}, ("--folds", "0")),
             ("T4", {"fail_f1": True}, ()), ("T5", {}, ("--shuffle-folds", "0", "--folds", "0"))]
    for name, kw, args in cases:
        root = scratch / name
        models = setup(root, **kw)
        rc, txt = run(root, *args)
        rec_p = models / "train_record.json"
        rec = json.loads(rec_p.read_text()) if rec_p.is_file() else None
        out[name] = {"rc": rc, "train_done": (models / "TRAIN_DONE").is_file(), "record_pass": None if rec is None else rec["pass"],
                     "shuffle_check_folds": None if rec is None else rec.get("shuffle_check_folds"),
                     "selfcheck_b_keys": None if rec is None else sorted(rec["selfcheck_b"]),
                     "log_tail": [ln[:200] for ln in txt.strip().splitlines()[-2:]]}
    want = {"T1": (0, True, True), "T2": (0, True, True), "T3": (0, False, None), "T4": (1, False, False), "T5": (0, False, None)}
    out["pass"] = bool(all((out[n]["rc"], out[n]["train_done"], out[n]["record_pass"]) == w for n, w in want.items())
                       and out["T1"]["shuffle_check_folds"] == [0, 1] and out["T1"]["selfcheck_b_keys"] == ["f0_s0_shufflelabels", "f1_s0_shufflelabels"]
                       and out["T2"]["selfcheck_b_keys"] == ["f0_s0_shufflelabels", "f1_s0_shufflelabels"]
                       and any("not all 17 runs done yet" in ln for ln in out["T3"]["log_tail"]))
    out["trainer_sha256"] = subprocess.run(["sha256sum", str(TRAIN)], capture_output=True, text=True).stdout.split()[0]
    txt = json.dumps(out, indent=1)
    print(txt)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(txt + "\n")
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
