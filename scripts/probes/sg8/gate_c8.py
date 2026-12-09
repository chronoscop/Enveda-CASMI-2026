#!/usr/bin/env python
"""G-c8: S_g8's twelve models against their references (TUNE R16 draft; replaces build_s7.gate_c7 (case a) / build_s5.gate_c5 (case b)
inside the S_g8 builds; also run alone by s8_train.sh before the build and by the smokes).

Trees
  case a (reused S_g7 trees): every file of <run>/models/rankers/hot_{base,C}_s<s> (config, fits, weights, fold_<j>.txt, oof_f<j>.npy)
      has the sha256 of the copy manifest <run>/gates/trees_copy.json, whose source is S_g7's RAM run (s8_trees.py --copy; and = S_g7's
      model records where they exist); the copied config.json against S_g5's model record exactly as G-c7 did (only dumps / features /
      hot_runs differ; features = S_g5's 85 + fwd48_*; hot_runs = S_g7's hot91 views; dumps = S_g7's own RAM table strings; weights.parquet
      byte-identical to S_g5's; no flag_columns); fold j trained.
  case b (S_g5's recipe retrained on this machine): config.json against S_g5's model record: only dumps (and git_*) differ, dumps = S_g5's
      disk copies (S_g5's = its RAM strings), features / hot_runs / threads / rounds / params / seed equal, weights.parquet byte-identical.
Networks (both cases; R3 = TUNE R15 supplement 3)
  against S_g5's model record: the differing keys must lie in {dumps} + (case a: features, hot_runs, flag_columns as G-c7) + the recipe's
  keys {hidden, dropout, weight_decay, ema_decay} (the NNRREG trainer records the last two; S_g5's production trainer does not), and the
  recipe keys must hold hidden 1024, dropout 0.3, weight_decay 1e-4, ema_decay 0 (every other key - lr, epochs 24, queries_per_batch,
  quantile_sample, seed, table, weights, m1_run, model - equal to S_g5's); features = S_g5's (+ fwd48_* in case a); hot_runs = the
  hot views of the case; NM: dumps = this run's base tables, S_g5's = its RAM strings; NC: dumps = the C dumps (both) and the driver's
  logged command line carries "--table C", this run's base tables, the R3 trainer and its arguments; flag columns as G-c7 (case a) /
  equal (case b); fold j trained (history, fold_<j>.pt, oof_f<j>.npy).
  case a also against S_g7's networks (S_g7's model records, else its RAM run, when present): only dumps + the recipe keys differ.
smoke_allow: keys a smoke may change (epochs for a 1-epoch smoke); recorded, never used by the driver or the build.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402

S5_RAM_BASE = [f"/dev/shm/casmi_ffadd/inputs/base_f{j}/inputs.parquet" for j in range(5)]   # S_g5's driver's --base-dumps strings
S7_RAM_BASE = [str(Q.Q7.SHM7 / f"inputs/base_f{j}/inputs.parquet") for j in range(5)]        # S_g7's driver's --base-dumps strings
GROUP_RUNS = {"tree": [("hot_base", "base"), ("hot_C", "C")], "net": [("M2", "base"), ("C", "C")]}


def _diff(a, b):
    return sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x) and not x.startswith("git_"))


def _cfg(p):
    return Q.read_json(p) if Path(p).is_file() else None


def tree_check(ctx, run, folds, manifest):
    name = Path(run).name
    ref_run = Q.S5_RECORDS / "rankers" / name
    mine, ref = _cfg(Path(run) / "config.json"), _cfg(ref_run / "config.json")
    if mine is None or ref is None:
        return {"missing": [str(p) for p, c in ((Path(run) / "config.json", mine), (ref_run / "config.json", ref)) if c is None], "pass": False}
    diff = _diff(mine, ref)
    hc = name.startswith("hot_C")
    fits = _cfg(Path(run) / "fits.json") or {}
    rec = {"s5_reference": str(ref_run), "differing_keys_vs_s5": diff,
           "weights_identical_s5": bool((Path(run) / "weights.parquet").is_file() and (ref_run / "weights.parquet").is_file()
                                        and Q.sha256(Path(run) / "weights.parquet") == Q.sha256(ref_run / "weights.parquet")),
           "folds_trained": all(f"fold_{j}" in fits and (Path(run) / f"fold_{j}.txt").is_file() and (Path(run) / f"oof_f{j}.npy").is_file()
                                for j in folds),
           "flag_columns_ok": "flag_columns" not in mine and "flag_columns" not in ref}
    if ctx.case == "a":
        base = S7_RAM_BASE
        rec["features_ok"] = bool(mine.get("features") == list(ref.get("features", [])) + Q.Q7.FWD48 and len(mine["features"]) == 91)
        rec["hot_runs_ok"] = bool(mine.get("hot_runs") == Q.S7_HOT91 and ref.get("hot_runs") == Q.HOT85_RUNS)
        allowed = {"dumps", "features", "hot_runs"}
        m = (manifest or {}).get("runs", {}).get(name, {})
        mf = m.get("files", {})
        now = Q.tree_manifest(run)
        bad = [f for f in now if not (now[f] is not None and mf.get(f) == now[f])]
        rec["copy_manifest"] = {"files": len(now), "equal_manifest": len(now) - len(bad), "source": m.get("source"), "differing": bad}
        rec["copy_manifest"]["pass"] = bool(manifest and manifest.get("pass") is True and m.get("pass") is True and not bad)
    else:
        base = ctx.base_dumps()
        rec["features_ok"] = bool(mine.get("features") == ref.get("features") and len(mine.get("features", [])) == 85)
        rec["hot_runs_ok"] = bool(mine.get("hot_runs") == Q.HOT85_RUNS == ref.get("hot_runs"))
        allowed = {"dumps"}
        rec["copy_manifest"] = {"pass": True, "note": "case b: trees retrained (S_g5's fold models no longer exist)"}
    rec["dumps_ok"] = bool(mine.get("dumps") == {str(j): [base[j]] + ([Q.C_DUMPS[j]] if hc else []) for j in range(5)}
                           and ref.get("dumps") == {str(j): [S5_RAM_BASE[j]] + ([Q.C_DUMPS[j]] if hc else []) for j in range(5)})
    rec["pass"] = bool(set(diff) <= allowed and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"] and rec["weights_identical_s5"]
                       and rec["folds_trained"] and rec["flag_columns_ok"] and rec["copy_manifest"]["pass"])
    return rec


def net_check(ctx, run, folds, log_text, smoke_allow=()):
    name = Path(run).name
    ref_run = Q.S5_RECORDS / "nets" / name
    mine, ref = _cfg(Path(run) / "config.json"), _cfg(ref_run / "config.json")
    if mine is None or ref is None:
        return {"missing": [str(p) for p, c in ((Path(run) / "config.json", mine), (ref_run / "config.json", ref)) if c is None], "pass": False}
    diff = _diff(mine, ref)
    recipe = set(Q.RECIPE_WANT)
    rec = {"s5_reference": str(ref_run), "differing_keys_vs_s5": diff, "smoke_allow": sorted(smoke_allow),
           "recipe": {"name": Q.RECIPE, "want": Q.RECIPE_WANT, "got": {x: mine.get(x) for x in Q.RECIPE_WANT},
                      "values_ok": all(mine.get(x) == v for x, v in Q.RECIPE_WANT.items())},
           "s5_values_of_recipe_keys": {x: ref.get(x) for x in Q.RECIPE_WANT}}
    base = ctx.base_dumps()
    if ctx.case == "a":
        rec["features_ok"] = bool(mine.get("features") == list(ref.get("features", [])) + Q.Q7.FWD48 and len(mine["features"]) == 91)
        rec["hot_runs_ok"] = bool(mine.get("hot_runs") == Q.S7_HOT91 and ref.get("hot_runs") == Q.HOT85_RUNS)
        fl, fr = mine.get("flag_columns", []), ref.get("flag_columns", [])
        rec["flag_columns"] = [fl, fr]
        rec["flag_columns_ok"] = bool(set(fr) <= set(fl) and all(i >= 85 for i in set(fl) - set(fr)))
        allowed = {"dumps", "features", "hot_runs", "flag_columns"}
    else:
        rec["features_ok"] = bool(mine.get("features") == ref.get("features") and len(mine.get("features", [])) == 85)
        rec["hot_runs_ok"] = bool(mine.get("hot_runs") == Q.HOT85_RUNS == ref.get("hot_runs"))
        rec["flag_columns_ok"] = mine.get("flag_columns", []) == ref.get("flag_columns", [])
        allowed = {"dumps"}
    allowed |= recipe | set(smoke_allow)
    if name.startswith("M2"):
        rec["dumps_ok"] = bool(mine.get("dumps") == base and ref.get("dumps") == S5_RAM_BASE)
    else:
        rec["dumps_ok"] = bool(mine.get("dumps") == Q.C_DUMPS and ref.get("dumps") == Q.C_DUMPS)
    tbl = "C" if name.startswith("C_") else "M2"
    rec["command_line"] = {"table_and_base_dumps": f"--table {tbl}" in log_text and "--base-dumps " + ",".join(base) in log_text,
                           "trainer": str(Q.TRAINER) in log_text, "recipe_args": Q.RECIPE_ARGS in log_text}
    hist = _cfg(Path(run) / "history.json") or {}
    rec["folds_trained"] = all(str(j) in hist and (Path(run) / f"fold_{j}.pt").is_file() and (Path(run) / f"oof_f{j}.npy").is_file() for j in folds)
    s7 = None
    if ctx.case == "a":
        for d in (Q.S7_RECORDS / "nets" / name, Q.S7_RAM_NETS / name):
            if (d / "config.json").is_file():
                s7 = d
                break
        if s7 is not None:
            c7 = Q.read_json(s7 / "config.json")
            d7 = _diff(mine, c7)
            rec["vs_s7"] = {"reference": str(s7), "differing_keys": d7,
                            "pass": bool(set(d7) <= {"dumps"} | recipe | set(smoke_allow) and mine.get("flag_columns", []) == c7.get("flag_columns", [])
                                         and (c7.get("dumps") == S7_RAM_BASE if name.startswith("M2") else c7.get("dumps") == Q.C_DUMPS))}
        else:
            rec["vs_s7"] = {"reference": None, "pass": None, "note": "S_g7's networks not present yet (report; required by the build)"}
    rec["pass"] = bool(set(diff) <= allowed and rec["recipe"]["values_ok"] and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"]
                       and all(rec["command_line"].values()) and rec["folds_trained"] and rec["flag_columns_ok"]
                       and (ctx.case == "b" or (rec["vs_s7"]["pass"] is True) or bool(smoke_allow)))
    return rec


def gate_c8(ctx, k=None, smoke_allow=(), groups=None):
    """G-c8 over the twelve models (or `groups`: {"tree": [run dirs], "net": [run dirs]} for smokes). Fold k (or every fold) trained."""
    folds = [k] if k is not None else list(range(5))
    log_text = "".join(p.read_text() for p in sorted(ctx.logs.glob("train8*.log"))) if ctx.logs.is_dir() else ""
    manifest = Q.read_json(ctx.gates / "trees_copy.json") if (ctx.gates / "trees_copy.json").is_file() else None
    if groups is None:
        groups = {"tree": [ctx.rankers / r for r in Q.TREE_RUNS], "net": [ctx.nets / r for r in Q.NET_RUNS]}
    out, ok = {}, True
    for r in groups.get("tree", []):
        out[f"tree {Path(r).name}"] = v = tree_check(ctx, r, folds, manifest)
        ok = ok and v["pass"]
    for r in groups.get("net", []):
        out[f"net {Path(r).name}"] = v = net_check(ctx, r, folds, log_text, smoke_allow)
        ok = ok and v["pass"]
    return {"gate": "G-c8", "case": ctx.case, "tag": ctx.tag, "models": out, "folds": folds, "recipe": Q.nets_recipe_record(),
            "pass": bool(ok and len(out) == len(groups.get("tree", [])) + len(groups.get("net", [])) and len(out) > 0)}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    r = gate_c8(Q.Ctx8(a.tag), a.fold)
    print(json.dumps(r, indent=1, default=str))
    sys.exit(0 if r["pass"] else 1)
