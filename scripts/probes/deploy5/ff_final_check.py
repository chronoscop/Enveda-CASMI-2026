#!/usr/bin/env python
"""S_g5 / S_g6 deployment (deploy5 review item 1; FFADD registration appendix C, change 1): the automatic recipe and selection gate of
the FF-L24 final model that ff_final.sh trains (the only newly trained model of the deployment chain). Reads the run's own files only.

  recipe      the registered recipe run is unchanged: FF-LEN fold 0 (FFADD appendix A), config.json aab40a3c..., best.pt 00cd3323...;
              scripts/train_fragforward.py = main 5b45970's (241ead8d..., ff_final.sh's pin)
  config      <run>/config.json = the recipe's config except the git fields and "fold"; fold = -1; all_structures = false; epochs 24;
              support v1; git_commit = the recipe's (main 5b45970). --smoke: max_steps may differ too
  history     <run>/history.json: the untrained record (epoch -1) first, then epochs 0..23, each once and in order (--smoke: a prefix
              with at least epoch 0); every trained record has train_nll and dev_mrr; every number of every record finite
  selection   best.pt's epoch = the first epoch with the largest dev_mrr (train_fragforward.py keeps an epoch only when its dev_mrr is
              strictly better than every earlier one, so a tie keeps the earlier epoch)
  checkpoint  best.pt: encoder fragfwd, support v1, the architecture keys = the recipe's fold-0 best.pt's, the same parameter names and
              shapes, every weight finite, not the recipe's file; when last.pt is still there (ff_final.sh deletes it only after this
              check passed): its history = history.json and its best = the largest dev_mrr
Writes --out (JSON: "kind": "ff_final_check", "smoke", "pass", "stop", "checks", "best_pt_sha256", "best_pt_epoch", ...); exit 0 =
pass, 1 = stop. The record is a gate of ext_read_g5.py (--gates; the external runs' ffwdl slot must carry its best_pt_sha256) and
pins the deployment bundle's ffwdl slot in bundle_check_g5.py (--expect-slot ffwdl=@<record>); a --smoke record pins nothing.

    .venv/bin/python -I -B scripts/probes/deploy5/ff_final_check.py --run "$(cat runs/probes/deploy5/ff_final/final.rundir)" \
        --out runs/probes/deploy5/ff_final/ff_final_check.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path("/root/Enveda-CASMI-2026")
RECIPE = ROOT / "runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z"
RECIPE_CONFIG_SHA = "aab40a3cc2a3ee3dcaaa5ccfc82388acd49f7d69b48e0031cd9d4caaa70ac0de"   # FFADD appendix A (FF-LEN fold 0's config)
RECIPE_BEST_SHA = "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd"     # FF-LEN fold 0's best.pt (FFADD appendix A)
TRAINER = ROOT / "scripts/train_fragforward.py"
TRAINER_SHA = "241ead8d03d6dbf8ccce4bb438caff85fdcfec5538ba91a13778bc5e1f34dbb0"           # main 5b45970 (ff_final.sh's pin)
GIT_KEYS = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
SMOKE_MAY_DIFFER = {"max_steps"}
EPOCHS = 24
ARCH = ("encoder", "n_extra", "dim", "layers", "frag_dim", "hidden", "dropout", "null_prior", "null_tau", "context", "inducing",
        "weight_power", "support")
ARCH_DEFAULTS = {"context": 0, "inducing": 16, "weight_power": 1.0, "support": "v1"}   # casmi.models.fragforward.load_fragforward
RECIPE_CHECK = "recipe: the registered FF-LEN fold-0 run (config / best.pt SHA256) and main 5b45970's trainer"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def numbers(x):
    """Every number in a history record (nested dicts / lists included), as floats; booleans, None and strings are not numbers."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return []
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, dict):
        return [v for y in x.values() for v in numbers(y)]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in numbers(y)]
    return []


def first_best_epoch(history):
    """train_fragforward.py's rule: the first epoch (>= 0) whose dev_mrr is strictly better than every earlier one = the first
    maximum. (epoch, dev_mrr)."""
    best, at = -math.inf, None
    for e in history:
        if e.get("epoch", -1) >= 0 and e.get("dev_mrr", -math.inf) > best:
            best, at = e["dev_mrr"], e["epoch"]
    return at, (best if at is not None else None)


def check(run, smoke, recipe=RECIPE):
    import torch
    run, recipe = Path(run), Path(recipe)
    rec = {"kind": "ff_final_check", "smoke": bool(smoke), "run": str(run), "recipe": str(recipe), "script_sha256": sha256(__file__),
           "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["recipe_config_sha256"] = sha256(recipe / "config.json")
    rec["recipe_best_pt_sha256"] = sha256(recipe / "best.pt")
    rec["trainer_sha256"] = sha256(TRAINER) if TRAINER.is_file() else None
    checks = {RECIPE_CHECK: bool(recipe.resolve() == RECIPE.resolve() and rec["recipe_config_sha256"] == RECIPE_CONFIG_SHA
                                 and rec["recipe_best_pt_sha256"] == RECIPE_BEST_SHA and rec["trainer_sha256"] == TRAINER_SHA)}
    # ---- config
    cfg = json.loads((run / "config.json").read_text())
    ref = json.loads((recipe / "config.json").read_text())
    diff = sorted(k for k in (set(cfg) | set(ref)) - GIT_KEYS if cfg.get(k, "<missing>") != ref.get(k, "<missing>"))
    allowed = {"fold"} | (SMOKE_MAY_DIFFER if smoke else set())
    rec["config_differences_vs_recipe"] = {k: [ref.get(k, "<missing>"), cfg.get(k, "<missing>")] for k in diff}
    rec["fold"], rec["all_structures"], rec["epochs_config"] = cfg.get("fold"), cfg.get("all_structures"), cfg.get("epochs")
    rec["git_commit"], rec["git_dirty"] = cfg.get("git_commit"), cfg.get("git_dirty")
    checks.update({"config: only fold (and the git fields) differ from the recipe" + (" (smoke: max_steps too)" if smoke else ""): set(diff) <= allowed,
                   "config: fold = -1": cfg.get("fold") == -1,
                   "config: all_structures = false": cfg.get("all_structures") is False,
                   "config: epochs = 24": cfg.get("epochs") == EPOCHS,
                   "config: support v1": cfg.get("support") == "v1",
                   "config: git_commit = the recipe's (main 5b45970)": cfg.get("git_commit") is not None and cfg.get("git_commit") == ref.get("git_commit")})
    # ---- history
    hist = json.loads((run / "history.json").read_text())
    epochs = [e.get("epoch") for e in hist]
    want = [-1] + list(range(EPOCHS))
    ok_epochs = (len(epochs) >= 2 and epochs == want[:len(epochs)]) if smoke else epochs == want
    finite = {str(e.get("epoch")): bool(numbers(e)) and all(math.isfinite(v) for v in numbers(e)) for e in hist}
    keys_ok = all("dev_mrr" in e and (e.get("epoch") == -1 or "train_nll" in e) for e in hist)
    rec["history"] = {"records": len(hist), "epochs": epochs, "trained_epochs": sum(1 for x in epochs if isinstance(x, int) and x >= 0),
                      "non_finite_records": [k for k, v in finite.items() if not v], "dev_mrr": {str(e.get("epoch")): e.get("dev_mrr") for e in hist}}
    checks["history: the untrained record, then epochs 0..23 once and in order" + (" (smoke: a prefix)" if smoke else "")] = bool(ok_epochs)
    checks["history: every trained record has train_nll and dev_mrr"] = bool(keys_ok)
    checks["history: every number of every record finite"] = bool(all(finite.values()))
    first, best = first_best_epoch(hist) if (ok_epochs and keys_ok and all(finite.values())) else (None, None)
    rec["first_max_dev_epoch"], rec["max_dev_mrr"] = first, best
    # ---- best.pt
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    ck_ref = torch.load(recipe / "best.pt", map_location="cpu", weights_only=False)
    rec["best_pt_sha256"] = sha256(run / "best.pt")
    rec["best_pt_epoch"] = ck.get("epoch")
    rec["best_dev_mrr"] = next((e.get("dev_mrr") for e in hist if e.get("epoch") == ck.get("epoch")), None)
    rec["support"] = ck.get("support")
    arch = {k: [ck_ref.get(k, ARCH_DEFAULTS.get(k)), ck.get(k, ARCH_DEFAULTS.get(k))] for k in ARCH}
    rec["architecture_vs_recipe_best_pt"] = arch
    model, model_ref = ck.get("model"), ck_ref.get("model") or {}
    weights_ok = isinstance(model, dict) and set(model) == set(model_ref) and all(
        tuple(model[k].shape) == tuple(model_ref[k].shape) and bool(torch.isfinite(model[k].float()).all()) for k in model_ref)
    checks["best.pt: epoch = the first maximum of dev_mrr"] = bool(first is not None and ck.get("epoch") == first)
    checks["best.pt: encoder fragfwd, support v1"] = bool(ck.get("encoder") == "fragfwd" and ck.get("support") == "v1")
    checks["best.pt: architecture = the recipe's fold-0 model's"] = bool(all(a == b for a, b in arch.values()))
    checks["best.pt: the recipe model's parameter names and shapes, every weight finite"] = bool(weights_ok)
    checks["best.pt: not the recipe's fold-0 file"] = rec["best_pt_sha256"] != rec["recipe_best_pt_sha256"]
    # ---- last.pt (ff_final.sh deletes it after this check passed)
    last = run / "last.pt"
    rec["last_pt_present"] = last.is_file()
    if last.is_file():
        st = torch.load(last, map_location="cpu", weights_only=False)
        same_hist = json.loads(json.dumps(st.get("history"))) == hist
        rec["last_pt"] = {"epoch": st.get("epoch"), "best": st.get("best"), "history_equal": bool(same_hist)}
        checks["last.pt: history = history.json, best = the largest dev_mrr"] = bool(same_hist and best is not None and st.get("best") == best)
    rec["checks"] = checks
    rec["stop"] = [k for k, v in checks.items() if not v]
    rec["pass"] = not rec["stop"]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the FF-L24 final run directory (ff_final.sh's final.rundir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="ff_final.sh FF_SMOKE=1 (--max-steps 40): a prefix of the epochs, max_steps may differ")
    ap.add_argument("--recipe", default=str(RECIPE), help="tests only: another recipe run (the record then does not pass: RECIPE_CHECK)")
    args = ap.parse_args()
    rec = check(args.run, args.smoke, args.recipe)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    tmp.replace(out)
    print(json.dumps({"pass": rec["pass"], "stop": rec["stop"], "best_pt_sha256": rec["best_pt_sha256"], "best_pt_epoch": rec["best_pt_epoch"],
                      "first_max_dev_epoch": rec["first_max_dev_epoch"], "smoke": rec["smoke"], "out": str(out)}, default=str))
    raise SystemExit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
