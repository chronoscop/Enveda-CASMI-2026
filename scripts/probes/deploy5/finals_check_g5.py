#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md section 3): T1 / T2 and the recipe checks of the twelve final models of the
four S groups (finals5.sh), from their training records only (a final has no test fold; no CV row, rank table or fold metric is read).
S_g's finals_check_gl.py with S_g5's references.

  nets (NM / NC finals, <finals>/nets/<T>_s<k>)
    structure  config.json = the candidate's fold run's (--fold-records <dir>/nets/<T>_s<k>/config.json: S_g5's model_records) except the
               git fields; and = S_g's final's (runs/probes/gnnlong/step2/finals/nets/<T>_s<k>) except features / hot_runs / git, and
               except the keys of the network recipe that rides along (S_g6, TUNE registration section 3; deploy5 recheck S6-2):
               --nets-recipe, default <fold-records>/../nets_recipe.json when it exists (S_g6's s6_train.sh writes
               runs/probes/sg6/s2/nets_recipe.json: {"recipe", "trainer", "args"}), else none (S_g5: R0, no key rides along). A recipe
               R1..R5 (NNRREG's trainer copy) lets its keys differ from S_g's final - weight_decay and ema_decay (that trainer records
               both) and the keys its arguments set (build_s6.py's NETS_RECIPES: R1 weight_decay .01, R2 dropout .3, R3 hidden 1024 and
               dropout .3, R4 ema_decay .999, R5 epochs 36, hidden 1024, dropout .3, weight_decay .01, ema_decay .999) - and each of them
               must hold the recipe's value in the final's and the fold run's config alike; the recipe record's name, arguments and
               trainer must agree;
               as many epoch records as the fold run's config "epochs" (S_g5: 24); the saved epoch = the best nested-dev epoch; train /
               dev queries = S_g's final's; final.pt's features = the hot85 list, hidden / dropout = the fold run's config's, flag columns
               = S_g's + only columns >= 73
    T1         every epoch's train loss and dev MRR finite
    T2         best dev below S_g's final's by more than .002 -> stop
  trees (H / HC finals, <finals>/trees/hot_<arm>_s<k>)
    structure  config.json = the candidate's fold run's except git and the base dump paths, each base dump of the final = a table whose
               SHA256 is the candidate's record (--table-sha: S_g5's inputs5_f<k>.json table_sha256; the finals read regenerated
               copies); weights.parquet byte-identical to the incumbent's (runs/probes/hot_c/hot_C_s0); final.txt's features = the
               hot85 list; train / dev rows = S_g's final's
    T1         the booster loads, best_iteration > 0, dev map@25 finite, scores of 2,000 random rows finite
    T2         dev map@25 (fits.json final) below S_g's final's (same arm, seed) by more than .002 -> stop
Writes --out (JSON); exit 0 = pass, 1 = stop.

    python finals_check_g5.py --finals runs/probes/deploy5/finals5 --fold-records runs/probes/ffadd/s2/model_records \
        --hot runs/probes/ffadd/s2/hot85/m3_20261025T063530Z --out runs/probes/deploy5/finals5/finals_check.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
SG_FINALS = ROOT / "runs/probes/gnnlong/step2/finals"
HOT_C = ROOT / "runs/probes/hot_c"
S5_GATES = ROOT / "runs/probes/ffadd/s2/gates"
GIT_KEYS = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
T2_MARGIN = 0.002
# the network recipes that may ride into S_g6 (TUNE registration section 3, NNRREG; s6_train.sh --nets-recipe R0..R5, recorded in
# runs/probes/sg6/s2/nets_recipe.json): the config keys each sets and their values (= build_s6.py's NETS_RECIPES, sg6 c89db27)
NETS_RECIPES = {"R0": {}, "R1": {"weight_decay": 0.01}, "R2": {"dropout": 0.3}, "R3": {"hidden": 1024, "dropout": 0.3},
                "R4": {"ema_decay": 0.999}, "R5": {"epochs": 36, "hidden": 1024, "dropout": 0.3, "weight_decay": 0.01, "ema_decay": 0.999}}
NNRREG_KEYS = {"weight_decay": 1e-4, "ema_decay": 0.0}   # train_nn_rankers_reg.py records both (its defaults = the production values)
RECIPE_FLAGS = {"--epochs": ("epochs", int), "--hidden": ("hidden", int), "--dropout": ("dropout", float),
                "--weight-decay": ("weight_decay", float), "--ema-decay": ("ema_decay", float)}
PROD_TRAINER = "scripts/train_nn_rankers.py"
NNRREG_TRAINER = "train_nn_rankers_reg.py"
RECIPE_KEY_ORDER = ("epochs", "hidden", "dropout", "weight_decay", "ema_decay")
N_MAIN = 73
NETS = [f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]
TREES = [f"hot_{a}_s{s}" for a in ("base", "C") for s in range(3)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def strip(cfg, extra=()):
    return {k: v for k, v in cfg.items() if k not in GIT_KEYS and k not in extra}


def diff_keys(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def nets_recipe(path):
    """S_g6's network recipe record (s6_train.sh's nets_recipe.json: {"recipe", "trainer", "args"}) -> (record, the ride-along values).
    R0 = the production trainer and command: nothing rides along; R1..R5 = NNRREG's trainer copy: weight_decay / ema_decay (it records
    both; its defaults) and the recipe's keys, with the recipe's values. The name, the arguments and the trainer must agree, else stop."""
    path = Path(path)
    try:
        rec = json.loads(path.read_text())
        name, trainer, args = rec.get("recipe"), str(rec.get("trainer", "")), str(rec.get("args", ""))
    except (OSError, ValueError, AttributeError) as error:
        raise SystemExit(f"{path}: not a readable network recipe record ({error!r})")
    if name not in NETS_RECIPES:
        raise SystemExit(f"{path}: recipe {name!r} is not one of {sorted(NETS_RECIPES)}")
    toks, given = args.split(), {}
    if len(toks) % 2:
        raise SystemExit(f"{path}: arguments {args!r} are not flag / value pairs")
    for flag, value in zip(toks[::2], toks[1::2]):
        if flag not in RECIPE_FLAGS or RECIPE_FLAGS[flag][0] in given:
            raise SystemExit(f"{path}: argument {flag} is not a recipe flag (or given twice)")
        key, kind = RECIPE_FLAGS[flag]
        try:
            given[key] = kind(value)
        except ValueError:
            raise SystemExit(f"{path}: argument {flag} {value!r} is not a {kind.__name__}")
    want_args = {"epochs": NETS_RECIPES[name].get("epochs", 24), **NETS_RECIPES[name]}
    if given != want_args:
        raise SystemExit(f"{path}: recipe {name}'s arguments {args!r} are not {want_args}")
    if (name == "R0") != (trainer == PROD_TRAINER) or (name != "R0" and Path(trainer).name != NNRREG_TRAINER):
        raise SystemExit(f"{path}: trainer {trainer} does not go with recipe {name}")
    values = {} if name == "R0" else {**NNRREG_KEYS, **NETS_RECIPES[name]}
    t = Path(trainer) if Path(trainer).is_absolute() else ROOT / trainer
    return {"file": str(path), "sha256": sha256(path), "recipe": name, "trainer": trainer, "args": args,
            "trainer_sha256": sha256(t) if t.is_file() else None, "ride_along_values": values}, values


def check_net(finals, records, m, stop, features, epochs, smoke, table_sha, recipe=None):
    """One network final against its fold run's record and S_g's final. epochs: the expected number of epoch records (None = the fold
    run's config "epochs"); recipe: the ride-along values of nets_recipe() (None / {} = none: S_g5, R0)."""
    import torch
    want = dict(recipe or {})
    new_dir, fold_dir, sg_dir = finals / "nets" / m, records / "nets" / m, SG_FINALS / "nets" / m
    r = {}
    cfg = json.loads((new_dir / "config.json").read_text())
    cfg_fold = json.loads((fold_dir / "config.json").read_text())
    cfg_sg = json.loads((sg_dir / "config.json").read_text())
    epochs = cfg_fold["epochs"] if epochs is None else epochs
    r["config_differences_vs_fold_run (dumps compared by content)"] = diff_keys(strip(cfg, ("dumps",)), strip(cfg_fold, ("dumps",)))
    if r["config_differences_vs_fold_run (dumps compared by content)"] not in ([], ["epochs"] if smoke else []):
        stop.append(f"net {m}: config differs from the candidate's fold run's: {r['config_differences_vs_fold_run (dumps compared by content)']}")
    if m.startswith("M2"):   # the M2 table's config records the base dumps (regenerated copies: their SHA256 = the record)
        ok = len(cfg["dumps"]) == 5 and all(sha256(cfg["dumps"][k]) == table_sha[k] for k in range(5))
    else:                    # the C table's config records the production C dumps
        ok = cfg["dumps"] == cfg_fold["dumps"]
    r["dumps_ok"] = ok
    if not ok:
        stop.append(f"net {m}: dumps are not the candidate's tables / C dumps")
    r["config_differences_vs_S_g_final"] = diff_keys(strip(cfg), strip(cfg_sg))
    ride = [k for k in RECIPE_KEY_ORDER if k in want and k in cfg and k in cfg_fold and cfg[k] == cfg_fold[k] == want[k]]
    r["ride_along_keys_equal_fold_run"] = {k: cfg[k] for k in ride}
    if want:            # the recipe's keys hold its values in the final's and the fold run's config alike
        off = {k: [cfg.get(k), cfg_fold.get(k), v] for k, v in want.items() if k not in ride}
        r["nets_recipe_values"] = {"recipe": want, "final = fold run = recipe": not off, "differing (final, fold run, recipe)": off}
        if off:
            stop.append(f"net {m}: the network recipe's keys do not hold its values in the final's and the fold run's config "
                        f"(final, fold run, recipe): {off}")
    allowed = {"features", "hot_runs", "dumps"} | set(ride) | ({"epochs"} if smoke else set())
    if not set(r["config_differences_vs_S_g_final"]) <= allowed:
        stop.append(f"net {m}: config differs from S_g's final beyond features / hot_runs (/ ride-along keys equal to the fold run's): "
                    f"{r['config_differences_vs_S_g_final']}")
    if cfg.get("features") != features:
        stop.append(f"net {m}: config features are not the hot85 list")
    h = json.loads((new_dir / "history.json").read_text())["final"]
    h_sg = json.loads((sg_dir / "history.json").read_text())["final"]
    records_ = h["records"]
    finite = all(math.isfinite(x["train_loss"]) and math.isfinite(x["dev_mrr"]) for x in records_)
    r["T1_finite"], r["epochs_recorded"] = finite, len(records_)
    if not finite:
        stop.append(f"net {m}: T1 non-finite train loss / dev MRR")
    if len(records_) != epochs:
        stop.append(f"net {m}: {len(records_)} epoch records, expected {epochs}")
    best_epoch = int(max(records_, key=lambda x: x["dev_mrr"])["epoch"]) if finite and records_ else None
    if best_epoch != h["best_epoch"]:
        stop.append(f"net {m}: saved epoch {h['best_epoch']} is not the best-dev epoch {best_epoch}")
    r.update(best_epoch=h["best_epoch"], best_dev=h["best_dev"], s_g_final={"best_epoch": h_sg["best_epoch"], "best_dev": h_sg["best_dev"]},
             dev_delta_vs_s_g=h["best_dev"] - h_sg["best_dev"])
    r["T2_regression"] = bool(h["best_dev"] < h_sg["best_dev"] - T2_MARGIN)
    if r["T2_regression"] and not smoke:
        stop.append(f"net {m}: T2 best dev {h['best_dev']:.6f} below S_g's final's {h_sg['best_dev']:.6f} by more than {T2_MARGIN}")
    q, q_sg = [h["train_queries"], h["dev_queries"]], [h_sg["train_queries"], h_sg["dev_queries"]]
    r["queries"] = q
    if q != q_sg:
        stop.append(f"net {m}: train / dev queries {q} differ from S_g's final's {q_sg}")
    blob = torch.load(str(new_dir / "final.pt"), map_location="cpu", weights_only=True)
    blob_sg = torch.load(str(sg_dir / "final.pt"), map_location="cpu", weights_only=True)
    flags, flags_sg = list(blob["flag_columns"]), list(blob_sg["flag_columns"])
    same = {"features": list(blob["features"]) == features, "hidden": blob["hidden"] == cfg_fold["hidden"],
            "dropout": blob["dropout"] == cfg_fold["dropout"],
            "flag_columns": flags[:len(flags_sg)] == flags_sg and all(c >= N_MAIN for c in flags[len(flags_sg):])}
    r["final_pt"] = {"sha256": sha256(new_dir / "final.pt"), "structure": same, "extra": blob.get("extra")}
    if not all(same.values()):
        stop.append(f"net {m}: final.pt structure {same}")
    if (blob.get("extra") or {}).get("best_epoch") != h["best_epoch"]:
        stop.append(f"net {m}: final.pt's best epoch {blob.get('extra')} differs from the history's {h['best_epoch']}")
    r["minutes"], r["gpu_peak_gb"], r["peak_rss_gb"] = h.get("minutes"), h.get("gpu_peak_gb"), h.get("peak_rss_gb")
    return r


def tree_dev(run_dir):
    return json.loads((Path(run_dir) / "fits.json").read_text()).get("final") or {}


def check_tree(finals, records, m, stop, features, table_sha, smoke):
    import lightgbm as lgb
    import numpy as np
    new_dir, fold_dir, sg_dir = finals / "trees" / m, records / "rankers" / m, SG_FINALS / "trees" / m
    r = {}
    cfg = json.loads((new_dir / "config.json").read_text())
    cfg_fold = json.loads((fold_dir / "config.json").read_text())
    extra = ("dumps",) + (("rounds", "threads") if smoke else ())
    d = diff_keys(strip(cfg, extra), strip(cfg_fold, extra))
    r["config_differences_vs_fold_run (dumps compared by content)"] = d
    if d:
        stop.append(f"tree {m}: config differs from the candidate's fold run's: {d}")
    dumps, dumps_fold = {int(k): v for k, v in cfg["dumps"].items()}, {int(k): v for k, v in cfg_fold["dumps"].items()}
    base_ok = {k: sha256(dumps[k][0]) == table_sha[k] for k in range(5)}
    rest_ok = all(dumps[k][1:] == dumps_fold[k][1:] for k in range(5))
    r["base_dumps_sha_equal_record"], r["other_dumps_equal"] = base_ok, rest_ok
    if not (all(base_ok.values()) and rest_ok):
        stop.append(f"tree {m}: base dumps {base_ok}, other dumps equal {rest_ok}")
    w_new, w_inc = sha256(new_dir / "weights.parquet"), sha256(HOT_C / "hot_C_s0/weights.parquet")
    r["weights_parquet_equal_incumbent"] = w_new == w_inc
    if w_new != w_inc:
        stop.append(f"tree {m}: weights.parquet differs from the incumbent's")
    fit, ref = tree_dev(new_dir), tree_dev(sg_dir)
    booster = lgb.Booster(model_file=str(new_dir / "final.txt"))
    x = np.random.default_rng(0).normal(size=(2000, len(features))).astype(np.float32)
    pred = booster.predict(x, num_threads=4)
    r["T1"] = {"best_iteration": fit.get("best_iteration"), "dev_map25_finite": bool(math.isfinite(fit.get("dev_map25", float("nan")))),
               "trees": booster.num_trees(), "random_rows_scores_finite": bool(np.isfinite(pred).all())}
    if not (fit.get("best_iteration", 0) > 0 and r["T1"]["dev_map25_finite"] and r["T1"]["random_rows_scores_finite"]):
        stop.append(f"tree {m}: T1 failed {r['T1']}")
    if booster.feature_name() != features:
        stop.append(f"tree {m}: final.txt's features are not the hot85 list")
    r["dev_map25"], r["s_g_dev_map25"] = fit.get("dev_map25"), ref.get("dev_map25")
    r["rows"], r["s_g_rows"] = [fit.get("train_rows"), fit.get("dev_rows")], [ref.get("train_rows"), ref.get("dev_rows")]
    if r["rows"] != r["s_g_rows"]:
        stop.append(f"tree {m}: train / dev rows {r['rows']} differ from S_g's final's {r['s_g_rows']}")
    if ref.get("dev_map25") is None:
        stop.append(f"tree {m}: no S_g final dev map@25 ({sg_dir})")
    else:
        r["dev_delta_vs_s_g"] = fit["dev_map25"] - ref["dev_map25"]
        r["T2_regression"] = bool(fit["dev_map25"] < ref["dev_map25"] - T2_MARGIN)
        if r["T2_regression"] and not smoke:
            stop.append(f"tree {m}: T2 dev map@25 {fit['dev_map25']:.6f} below S_g's final's {ref['dev_map25']:.6f} by more than {T2_MARGIN}")
    r["final_txt_sha256"] = sha256(new_dir / "final.txt")
    r["minutes"] = fit.get("minutes")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", required=True)
    ap.add_argument("--fold-records", default=str(ROOT / "runs/probes/ffadd/s2/model_records"),
                    help="the candidate's fold models' records (rankers/hot_<arm>_s<k>, nets/<T>_s<k>: config / fits / history)")
    ap.add_argument("--hot", default=str(ROOT / "runs/probes/ffadd/s2/hot85/m3_20261025T063530Z"), help="a hot view (its features)")
    ap.add_argument("--table-sha", help="five sha256 of the candidate's input tables (comma separated, fold order); default S_g5's records")
    ap.add_argument("--nets-recipe", help="S_g6: the network recipe record (s6_train.sh's nets_recipe.json); default "
                    "<fold-records>/../nets_recipe.json when it exists, else none (S_g5: no key rides along)")
    ap.add_argument("--smoke", action="store_true", help="finals5.sh GL5_SMOKE=1 products: only M2_s0 / C_s0 / hot_base_s0 / hot_C_s0, "
                    "epochs / rounds / threads may differ, T2 reported only")
    ap.add_argument("--t2-nets", choices=("per-model", "group-mean"), default="per-model",
                    help="T2 for the networks: per model (default) or on each group's three-seed mean (FFADD registration appendix C "
                         "supplement 3: a training-health gate; one seed's dev below S_g's by more than the margin while its group's mean "
                         "is not is seed variance, not a broken final; trees stay per model)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    finals, records = Path(args.finals), Path(args.fold_records)
    features = json.loads((Path(args.hot) / "config.json").read_text())["features"]
    if args.table_sha:
        table_sha = dict(enumerate(args.table_sha.split(",")))
    else:
        table_sha = {k: json.loads((S5_GATES / f"inputs5_f{k}.json").read_text())["table_sha256"] for k in range(5)}
    recipe_file = Path(args.nets_recipe) if args.nets_recipe else records.parent / "nets_recipe.json"
    recipe_rec, recipe = nets_recipe(recipe_file) if (args.nets_recipe or recipe_file.is_file()) else (None, {})
    nets = ["M2_s0", "C_s0"] if args.smoke else NETS
    trees = ["hot_base_s0", "hot_C_s0"] if args.smoke else TREES
    rec, stop = {"finals": str(finals), "fold_records": str(records), "features": len(features), "smoke": args.smoke, "nets": {},
                 "trees": {}}, []
    if recipe_rec is not None:
        rec["nets_recipe"] = recipe_rec
    for m in nets:
        try:
            rec["nets"][m] = check_net(finals, records, m, stop, features, 1 if args.smoke else None, args.smoke, table_sha, recipe)
        except (OSError, KeyError, ValueError) as error:
            stop.append(f"net {m}: missing or unreadable record ({error!r})")
    for m in trees:
        try:
            rec["trees"][m] = check_tree(finals, records, m, stop, features, table_sha, args.smoke)
        except (OSError, KeyError, ValueError) as error:
            stop.append(f"tree {m}: missing or unreadable record ({error!r})")
    if args.t2_nets == "group-mean":
        stop = [x for x in stop if not (x.startswith("net ") and ": T2 best dev " in x)]
        rec["T2_nets_rule"] = "group-mean (FFADD registration appendix C supplement 3)"
        rec["T2_nets_group_mean"] = {}
        for g in ("M2", "C"):
            deltas = {m: r["dev_delta_vs_s_g"] for m, r in rec["nets"].items() if m.startswith(g + "_s") and "dev_delta_vs_s_g" in r}
            if not deltas:
                continue
            mean = sum(deltas.values()) / len(deltas)
            regression = bool(mean < -T2_MARGIN)
            rec["T2_nets_group_mean"][g] = {"deltas": deltas, "mean": mean, "regression": regression}
            if regression and not args.smoke:
                stop.append(f"nets {g}: T2 three-seed mean dev delta {mean:+.6f} vs S_g's finals below -{T2_MARGIN}")
    else:
        rec["T2_nets_rule"] = "per-model"
    rec["T2_margin"] = T2_MARGIN
    rec["stop"] = stop
    rec["pass"] = not stop
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    for m, r in rec["nets"].items():
        print(f"net {m}: epoch {r['best_epoch']} dev {r['best_dev']:.6f}; S_g final {r['s_g_final']['best_dev']:.6f} "
              f"({r['dev_delta_vs_s_g']:+.6f}); T1 {r['T1_finite']}")
    for m, r in rec["trees"].items():
        print(f"tree {m}: dev map@25 {r['dev_map25']}; S_g final {r['s_g_dev_map25']} ({r.get('dev_delta_vs_s_g', float('nan')):+.6f})")
    print(json.dumps({"stop": stop, "pass": rec["pass"]}))
    raise SystemExit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
