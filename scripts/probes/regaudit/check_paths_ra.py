#!/usr/bin/env python
"""REGAUDIT appendix G: checks of the F2 replica and fresh-fold training commands, without training anything.

For every candidate arm (L24 W D B R RL):
  - the F1 arm's command = train_arms.sh's CMD[<arm>] expanded by bash from the driver's own assignment lines and parsed by the trainer's
    own argparse parser (main()'s statements up to parse_args, taken by ast, as selftest_ra.py does) gives the arm's run config.json as
    the trainer wrote it on 12-06 (every key but the git state);
  - f2_arm.sh <arm> --print-cmd, parsed the same way, passes read_ra.check_replica_config against that real run config (the F2
    reading's own check: only seed = 4321 and ema_decay may differ);
  - mlp_folds.sh <arm> --print-cmd k (k = 1..4), parsed the same way, differs from the real run config in fold only (= k).
Optionally (--partial DIR): config.json / vocab.npz written by the real trainer for these commands, run on the CPU with no GPU visible up
to its first GPU call (DIR/runs_F2rep: f2_arm.sh L24's command; DIR/runs_fold<k>: mlp_folds.sh L24's fold-k command): the replica's
config passes check_replica_config against L24's run config; each fold's config differs from it in fold only; each fold's vocab.npz =
the production fold-k MLP's vocab.npz (runs/fwdcv_20261020T132042Z's fold models), the replica's = the production fold-0 vocab.
Also: f2_arm.sh's scoring function = score_gpu.sh's score_arm (sha of the text), and the lines in which mlp_folds.sh's score_fold
differs from it. Opens no score file.
    .venv/bin/python -I check_paths_ra.py [--partial DIR] [--out JSON]
"""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_ra  # noqa: E402  (the F2 reading's own config checks)

R = Path("/root/Enveda-CASMI-2026")
O = R / "runs" / "probes" / "regaudit"
W = Path("/root/wt-regaudit")
TRAINER = W / "scripts" / "train_forward.py"
DRIVER = HERE / "train_arms.sh"
F2SH, FOLDSH, SGPU = HERE / "f2_arm.sh", HERE / "mlp_folds.sh", HERE / "score_gpu.sh"
CANDIDATES = ("L24", "W", "D", "B", "R", "RL")
GIT = {"git_commit": "x", "git_dirty": False, "git_diff_sha256": None, "git_untracked_code": None}
ARCHIVE_CFG = R / "runs" / "fwdcv_20261020T132042Z" / "config.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def trainer_parser():
    """The trainer's argparse parser: main()'s statements up to parse_args (parser = ...; parser.add_argument(...) only)."""
    tree = ast.parse(TRAINER.read_text(encoding="utf-8"))
    consts = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in ("M1_RUN", "M2_RUN")]
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = []
    for st in main.body:
        if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and getattr(st.value.func, "attr", None) == "parse_args":
            break
        ok = ((isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name) and st.targets[0].id == "parser")
              or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "attr", None) == "add_argument"))
        if not ok:
            raise SystemExit(f"unexpected statement before parse_args: {ast.dump(st)[:200]}")
        body.append(st)
    ns = {"argparse": argparse, "__doc__": ast.get_docstring(tree)}
    exec(compile(ast.Module(body=consts + body, type_ignores=[]), str(TRAINER), "exec"), ns)
    return ns["parser"], len(body)


def driver_cmd(arm):
    lines = [s for s in DRIVER.read_text(encoding="utf-8").splitlines() if s.startswith(("MLP_BASE=", "declare -A CMD", "L24B=", "CMD["))]
    out = subprocess.run(["bash", "-c", "\n".join(lines + [f"printf '%s\\n' ${{CMD[{arm}]}}"])], capture_output=True, text=True, check=True)
    return out.stdout.split()


def script_cmd(script, *args):
    out = subprocess.run(["bash", str(script), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"{script.name} {' '.join(args)}: rc {out.returncode}: {out.stderr.strip()}")
    return out.stdout.split()


def as_config(parser, argv, binned):
    return {**vars(parser.parse_args(argv)), "binned_dir": binned, **GIT}


def diff_keys(a, b):
    return sorted(k for k in (set(a) | set(b)) - read_ra.RUN_SPECIFIC if not read_ra.same(a.get(k, read_ra._MISSING), b.get(k, read_ra._MISSING)))


def function_text(path, name):
    lines, on = [], False
    for s in Path(path).read_text(encoding="utf-8").splitlines():
        if s.startswith(f"{name}() {{"):
            on = True
        if on:
            lines.append(s)
            if s == "}":
                break
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", help="directory of the CPU-only partial trainer runs (runs_F2rep, runs_fold1..4)")
    ap.add_argument("--out", help="write the record here (JSON)")
    args = ap.parse_args()
    parser, n_stmt = trainer_parser()
    res = {"trainer": str(TRAINER), "trainer_sha256": sha(TRAINER), "parser_statements": n_stmt, "driver_sha256": sha(DRIVER),
           "f2_arm_sh_sha256": sha(F2SH), "mlp_folds_sh_sha256": sha(FOLDSH), "read_ra_sha256": sha(HERE / "read_ra.py"), "arms": {}}
    bad = []
    for arm in CANDIDATES:
        rd = Path((O / "runs" / f"{arm}.rundir").read_text(encoding="utf-8").strip())
        real = json.loads((rd / "config.json").read_text(encoding="utf-8"))      # the arm's run config (no score file is opened)
        binned = real["binned_dir"]
        f1 = as_config(parser, driver_cmd(arm), binned)
        f2 = as_config(parser, script_cmd(F2SH, arm, "--print-cmd"), binned)
        rec = {"run": str(rd), "driver_cmd_vs_run_config": diff_keys(f1, real),
               "f2_check_replica_config": read_ra.check_replica_config(f2, real), "f2_vs_run_config": diff_keys(f2, real),
               "f2_seed": f2["seed"], "folds": {}}
        if rec["driver_cmd_vs_run_config"]:
            bad.append(f"{arm}: the driver's command does not parse to the run's config ({rec['driver_cmd_vs_run_config']})")
        if rec["f2_check_replica_config"] or rec["f2_vs_run_config"] != ["seed"] or f2["seed"] != 4321:
            bad.append(f"{arm}: F2 command {rec['f2_check_replica_config']} {rec['f2_vs_run_config']}")
        for k in (1, 2, 3, 4):
            fk = as_config(parser, script_cmd(FOLDSH, arm, "--print-cmd", str(k)), binned)
            d = diff_keys(fk, real)
            rec["folds"][str(k)] = {"vs_run_config": d, "fold": fk["fold"], "seed": fk["seed"]}
            if d != ["fold"] or fk["fold"] != k or fk["seed"] != real["seed"]:
                bad.append(f"{arm} fold {k}: {d}, fold {fk['fold']}, seed {fk['seed']}")
        res["arms"][arm] = rec
    if args.partial:
        P = Path(args.partial)
        one = lambda d: next((P / d).glob("fwd_*"))  # noqa: E731
        l24 = json.loads((Path((O / "runs" / "L24.rundir").read_text(encoding="utf-8").strip()) / "config.json").read_text(encoding="utf-8"))
        prod = {int(k): R / v for k, v in json.loads(ARCHIVE_CFG.read_text(encoding="utf-8"))["models"].items()}
        rep = one("runs_F2rep")
        rcfg = json.loads((rep / "config.json").read_text(encoding="utf-8"))
        part = {"F2rep": {"run": str(rep), "check_replica_config_vs_L24": read_ra.check_replica_config(rcfg, l24),
                          "vs_L24_run_config": diff_keys(rcfg, l24), "seed": rcfg["seed"], "vocab_sha256": sha(rep / "vocab.npz"),
                          "prod_fold0_vocab_sha256": sha(prod[0] / "vocab.npz")}}
        if part["F2rep"]["check_replica_config_vs_L24"] or part["F2rep"]["vocab_sha256"] != part["F2rep"]["prod_fold0_vocab_sha256"]:
            bad.append(f"partial F2rep: {part['F2rep']}")
        for k in (1, 2, 3, 4):
            run = one(f"runs_fold{k}")
            c = json.loads((run / "config.json").read_text(encoding="utf-8"))
            part[f"fold{k}"] = {"run": str(run), "vs_L24_run_config": diff_keys(c, l24), "fold": c["fold"], "vocab_sha256": sha(run / "vocab.npz"),
                                "prod_vocab_sha256": sha(prod[k] / "vocab.npz"), "prod_run": str(prod[k])}
            q = part[f"fold{k}"]
            if q["vs_L24_run_config"] != ["fold"] or q["fold"] != k or q["vocab_sha256"] != q["prod_vocab_sha256"]:
                bad.append(f"partial fold {k}: {q}")
        res["partial"] = part
    # f2_arm.sh evaluates score_gpu.sh's score_arm (sed range '/^score_arm() {/,/^}$/') and refuses to run unless the text's sha256 is
    # its PIN_SCORE_ARM; mlp_folds.sh's score_fold is its own copy for fold k (the differing lines are listed)
    sa, sf = function_text(SGPU, "score_arm"), function_text(FOLDSH, "score_fold")
    pin = re.search(r"^PIN_SCORE_ARM=([0-9a-f]{64})", F2SH.read_text(encoding="utf-8"), re.M).group(1)
    chk = subprocess.run(["bash", str(F2SH), "L24", "--check"], capture_output=True, text=True)
    res["scoring"] = {"score_gpu_sh_sha256": sha(SGPU), "score_gpu_score_arm_sha256": hashlib.sha256(sa.encode()).hexdigest(),
                      "f2_arm_pin_score_arm": pin, "f2_arm_check_rc": chk.returncode, "f2_arm_check_last_line": chk.stdout.strip().splitlines()[-1],
                      "f2_arm_uses_score_arm_verbatim": hashlib.sha256(sa.encode()).hexdigest() == pin and chk.returncode == 0,
                      "mlp_folds_score_fold_vs_score_arm": [x for x in difflib.unified_diff(sa.splitlines(), sf.splitlines(), lineterm="", n=0)
                                                            if x[:1] in "+-" and not x.startswith(("+++", "---"))]}
    if not res["scoring"]["f2_arm_uses_score_arm_verbatim"]:
        bad.append("f2_arm.sh's scoring function is not score_gpu.sh's score_arm")
    res["problems"] = bad
    res["pass"] = not bad
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for arm, rec in res["arms"].items():
        print(f"{arm}: driver cmd = run config {not rec['driver_cmd_vs_run_config']}; F2 check_replica_config {rec['f2_check_replica_config'] or 'ok'} "
              f"(differs in {rec['f2_vs_run_config']}, seed {rec['f2_seed']}); folds differ in "
              + ", ".join(f"{k}:{v['vs_run_config']}={v['fold']}" for k, v in rec["folds"].items()))
    for k, v in res.get("partial", {}).items():
        print(f"partial {k}: {json.dumps({x: y for x, y in v.items() if x != 'run'})}")
    print(f"scoring: f2_arm uses score_arm verbatim {res['scoring']['f2_arm_uses_score_arm_verbatim']} "
          f"({res['scoring']['score_gpu_score_arm_sha256'][:16]}); score_fold differs from score_arm in "
          f"{len(res['scoring']['mlp_folds_score_fold_vs_score_arm'])} lines")
    print(f"PASS {res['pass']}" + (f": {bad}" if bad else ""))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
