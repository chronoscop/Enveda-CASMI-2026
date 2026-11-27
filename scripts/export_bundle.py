#!/usr/bin/env python
"""Write the private Kaggle bundle for the v3 submission.

    python scripts/export_bundle.py outputs/bundles/casmi-v3-m0
    python scripts/export_bundle.py outputs/bundles/casmi-v3-m1 --m1-run runs/m1_<UTC> --m1-tag top300
    python scripts/export_bundle.py outputs/bundles/casmi-v3-m1 --m1-run runs/m1_<UTC> --m1-tag m2 --m2-run runs/m2_<UTC> --list2-mode mix
    python scripts/export_bundle.py outputs/bundles/casmi-v3-m3 --m1-run runs/m1_<UTC> --m1-tag top300 --m2-run runs/m2_<UTC> --m3-run runs/m3_<UTC>
    .venv-kaggle-tools/bin/kaggle datasets create -p outputs/bundles/casmi-v3-m0          # first upload (private)
    .venv-kaggle-tools/bin/kaggle datasets version -p outputs/bundles/casmi-v3-m0 -m "…"  # later versions

Contents: pool.parquet (official key, submitted SMILES, exact mass; sorted by mass), label_keys.parquet
(training label SMILES -> official key, so the notebook rebuilds the library with the same keys) and
casmi_bundle.json (method, search parameters, asset keys, git commit). The spectral library itself is
rebuilt in the notebook from train.parquet with the CV's own code. With --m1-run, the method is "m1":
the bundle adds the pool's ECFP array and takes the analog parameters from the run's stage1.json and the
score parameters and final dispatch rule from its score_<tag>/report.json. With --m2-run, the bundle adds
the final M2 model (m2_final.pt) and the MACCS array, and list 2 orders its non-library structures by
--list2-mode ("m2" or "mix"), with that mode's final dispatch rule from the report. When the --m3-run
ranker was trained with PubChem candidates (train_m3.py --pubchem), the bundle records the PubChem channel
settings and the block index's key and SHA256; the index itself is its own dataset
(scripts/export_pubchem_dataset.py). With --c-model, the ranker groups named by --c-groups read model C's M2-family features
(submission.v3 "m2c" block): the bundle adds C's final weights (c_final.pt), its selected wide-fingerprint bits (c_selected.npy)
and the pool's canonical-tautomer SMILES (c_pool_taut.parquet, ~17 MB) from which the pool candidates' wide fingerprints are
computed at run time.
With --pool-dir (scripts/build_catalog_pool.py), the bundle's pool.parquet, fingerprint arrays and c_pool_taut.parquet come from a
pool asset that extends the config's pool (every structure of it unchanged, more structures added); the M1 / M2 / M3 / C runs were
made on the config's pool, and the checks that tie them to it compare with that pool.
With --source-shift (scripts/train_source_shift.py), a low branch also ships the adaptive offset of generated candidates
(casmi.ranker.source_shift; block source_shift): the five classifiers source_shift_fold<k>.txt, the temperature, the classifiers'
training prior, the nominal reference and the offset formula (--source-shift-formula, default G1).
With --tbx-em (scripts/build_tbx_keys.py) and --tbx-em-constants (scripts/check_tbx_em.py: pi0 and the dead zone from the CV), a
PubChem-path bundle also ships the exclusive-supplier prior shift (casmi.ranker.tbx_em; block tbx_em; registration
runs/probes/tbx_em/decisions.md): the key table tbx_keys.parquet and the frozen constants. scripts/derive_tbx_bundle.py adds the same
block to an existing bundle (hard links to its files, which stay byte-identical).
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd

import build_assets as B
from casmi import paths
from casmi.assets import asset_dir, is_complete, spec_key
from casmi.submission.v3 import BUNDLE_MARKER


def kaggle_username():
    user = os.environ.get("KAGGLE_USERNAME")
    for config in [Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json",
                   Path.home() / ".kaggle" / "credentials.json"]:
        if not user and config.is_file():
            user = json.loads(config.read_text()).get("username")
    return user or "<kaggle-username>"


def export_c_model(out, run, groups, pool_dir, rankers, features, unmarked=False, precision="bf16", base_pool_dir=None):
    """Copy model C's final weights and selected bits into the bundle, write the pool's canonical-tautomer SMILES, return the m2c block.
    rankers: {"main": [run dirs], "blend": [run dirs]}; the named groups' rankers must say arm C in their config.json (unless unmarked)."""
    import numpy as np
    from casmi.chem.pubchem_blocks import file_sha256
    from casmi.ranker.features import M2_FAMILY
    names = [g for g in groups.split(",") if g]
    if not names or set(names) - {"main", "blend"}:
        raise SystemExit(f"--c-groups: main and / or blend, got {groups!r}")
    if "blend" in names and not rankers["blend"]:
        raise SystemExit("--c-groups blend needs --m3-blend")
    if not set(M2_FAMILY) & set(features):
        raise SystemExit("the rankers use no M2-family feature: model C would change nothing")
    for name in names:
        for ranker in rankers[name]:
            arm = json.loads((ranker / "config.json").read_text(encoding="utf-8")).get("arm")
            if arm != "C" and not unmarked:
                raise SystemExit(f"{ranker}: config.json says arm {arm!r}, not a ranker trained on C's features (--c-unmarked for a smoke test)")
    c_config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    selected = np.load(run / "selected.npy")
    if c_config.get("arm") != "C" or int(c_config["n_bits"]) != len(selected) or not (run / "final.pt").is_file():
        raise SystemExit(f"{run}: not a finished C run with its selected bits")
    if Path(c_config["dirs"]["pool"]).resolve() != Path(base_pool_dir or pool_dir).resolve():
        raise SystemExit(f"{run} was trained on another pool asset than this bundle's")
    shutil.copyfile(run / "final.pt", out / "c_final.pt")
    shutil.copyfile(run / "selected.npy", out / "c_selected.npy")
    taut = pd.read_parquet(Path(pool_dir) / "pool.parquet", columns=["official_key", "taut_smiles"])
    if taut.taut_smiles.isna().any():
        raise SystemExit("pool structures without a canonical tautomer")
    taut.to_parquet(out / "c_pool_taut.parquet", index=False, compression="zstd")
    files = ("c_final.pt", "c_selected.npy", "c_pool_taut.parquet")
    return {"weights": "c_final.pt", "selected": "c_selected.npy", "pool_taut": "c_pool_taut.parquet", "n_bits": int(len(selected)),
            "groups": names, "precision": precision, "run": str(run), "selection": c_config.get("selection"), "steps": c_config.get("steps"),
            "rankers": {name: [str(r) for r in rankers[name]] for name in names}, "sha256": {name: file_sha256(out / name) for name in files}}



def export_nets(out, runs_m2, runs_c, features, weights):
    """Copy the final listwise networks (scripts/train_nn_rankers.py --final: final.pt) into the bundle and return the m3.nets block.
    runs_*: the networks' run folders (<table>_s<seed>) of the M2 and the C table; weights: every ranker group's weight (main, blend,
    then the network groups M2, C)."""
    import torch
    from casmi.chem.pubchem_blocks import file_sha256
    groups, sha = [], {}
    for name, table, runs in (("net_m2", "m2", runs_m2), ("net_c", "c", runs_c)):
        if not runs:
            continue
        files = []
        for k, run in enumerate(runs):
            cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if cfg.get("table", "").lower() != table or cfg.get("features") != features or not (run / "final.pt").is_file():
                raise SystemExit(f"{run}: not a final {table.upper()}-table network with the rankers' features")
            target = f"nn_{table}_s{k}.pt"
            shutil.copyfile(run / "final.pt", out / target)
            blob = torch.load(str(out / target), map_location="cpu", weights_only=True)
            if blob.get("features") != features:
                raise SystemExit(f"{run}/final.pt: other features than the rankers'")
            files.append(target)
            sha[target] = file_sha256(out / target)
        groups.append({"name": name, "table": table, "models": files, "runs": [str(r) for r in runs]})
    if len(weights) != 2 + len(groups):
        raise SystemExit(f"--group-weights: {len(weights)} weights for 2 tree groups + {len(groups)} network groups")
    return {"groups": groups, "weights": [float(w) for w in weights], "sha256": sha}


def export_source_shift(out, directory, formula, lam, hot_runs, blend_runs, blend_weight, posthoc_veto, batch_below=None, shift_T=None):
    """Copy a scripts/train_source_shift.py estimator (meta.json, clf_fold<k>.txt) into the bundle and return the source_shift block
    (casmi.ranker.source_shift: the adaptive offset of generated candidates). The estimator must have been trained on this bundle's
    construction: the same ranker runs in both groups and order, the same blend weight and the post-hoc veto at this threshold.
    batch_below: None (every molecule the branch ranks is the batch: the gated submission's low branch) or an s* threshold (a branch
    that ranks every molecule: only those below it enter the batch and are shifted)."""
    import numpy as np
    from casmi.chem.pubchem_blocks import file_sha256
    from casmi.ranker.source_shift import FEATURES, PC_CLIP, PC_DEAD_ZONE, PC_FLOOR, reference_log
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    cons = meta["construction"]
    resolved = lambda runs: [Path(r).resolve() for r in runs]   # noqa: E731
    if resolved(cons["hot_runs"]) != resolved(hot_runs) or resolved(cons["c_runs"]) != resolved(blend_runs):
        raise SystemExit(f"{directory} was trained on other rankers ({cons['hot_runs']} + {cons['c_runs']}) than this bundle's "
                         f"({[str(r) for r in hot_runs]} + {[str(r) for r in blend_runs]})")
    if float(cons["weight"]) != float(blend_weight):
        raise SystemExit(f"{directory}: blend weight {cons['weight']}, the bundle's {blend_weight}")
    veto_t = json.loads((Path(cons["veto"]) / "config.json").read_text(encoding="utf-8")).get("t")
    if not posthoc_veto or float(veto_t) != float(posthoc_veto):
        raise SystemExit(f"{directory}: CV veto threshold {veto_t}, the bundle's post-hoc veto {posthoc_veto}")
    if meta["features"] != FEATURES:
        raise SystemExit(f"{directory}: other features than casmi.ranker.source_shift's")
    names = []
    for k in range(5):
        names.append(f"source_shift_fold{k}.txt")
        shutil.copyfile(directory / f"clf_fold{k}.txt", out / names[-1])
    ref = np.asarray(meta["ref_all"], np.float64)
    block = {"classifiers": names, "sha256": {name: file_sha256(out / name) for name in names}, "T": meta["T_all"], "prior": meta["prior"],
             "reference": meta["ref_all"], "formula": formula, "reference_log": reference_log(ref, formula), "lambda": float(lam),
             "clip": meta["clip"], "em": meta["em"], "features": FEATURES, "gate": cons["gate"],
             "batch_s_star_below": None if batch_below is None else float(batch_below),
             "batch": ("every molecule the branch ranks, as one batch (the gated submission's low branch: s* < gate)" if batch_below is None
                       else f"the molecules with s* < {batch_below} (missing s* counts as below) among those the branch ranks, as one batch"),
             "estimator": str(directory), "construction": cons, "estimator_lineage": meta["lineage"]}
    if shift_T is not None:   # the bundle ranks by more groups than the estimator's score: it reads the two tree groups' blend, the offset
        block["estimate"] = {"groups": [0, 1], "weights": [float(blend_weight), 1.0 - float(blend_weight)]}   # goes onto the full score
        block["shift_temperature"] = float(shift_T[0])
        if shift_T[1] is not None:
            block["shift_temperature_run"] = shift_T[1]
    if formula == "two_level":   # the PubChem layer's constants and reference term
        block["pc_layer"] = {"floor": PC_FLOOR, "dead_zone": PC_DEAD_ZONE, "clip": list(PC_CLIP), "reference_log": float(np.log(ref[1] / ref[0]))}
    return block


def tbx_constants(value, dead_zone=None):
    """--tbx-em-constants: a scripts/check_tbx_em.py constants file or its folder (constants.json: pi0, dead_zone, what fixed them), or
    a number (pi0, for tests; the dead zone then defaults to casmi.ranker.tbx_em.DEAD_ZONE). An override dead_zone may only raise the
    constants' one (R9). Returns (pi0, dead zone, record with the file's SHA256)."""
    from casmi.ranker.tbx_em import DEAD_ZONE, file_sha256
    path = Path(value)
    if path.is_dir():
        path = path / "constants.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        base = float(record["dead_zone"])
        if dead_zone is not None and float(dead_zone) < base:
            raise SystemExit(f"--dead-zone {dead_zone} below the frozen {base}: only a higher dead zone may override it")
        dz = base if dead_zone is None else float(dead_zone)
        return float(record["pi0"]), dz, {"file": str(path), "sha256": file_sha256(path), "pi0": record["pi0"], "dead_zone": base}
    dz = float(DEAD_ZONE if dead_zone is None else dead_zone)
    return float(value), dz, {"value": float(value)}


def export_tbx_em(out, keys_dir, pi0, dead_zone, constants_record=None, registration=None):
    """Copy a scripts/build_tbx_keys.py key table (its tbx_keys.parquet) into the bundle and return the tbx_em block
    (casmi.ranker.tbx_em: the exclusive-supplier prior shift; registration runs/probes/tbx_em/decisions.md). The constants a, beta_max,
    s* threshold and the EM settings are the module's frozen ones; pi0 and the dead zone come from the CV (scripts/check_tbx_em.py)."""
    import pandas as pd
    from casmi.ranker.tbx_em import A, BETA_MAX, EM_ITERS, EM_TOL, MIN_MEMBERS, PI_CLIP, S_STAR_BELOW, TbxEm, file_sha256
    out, keys_dir = Path(out), Path(keys_dir)
    manifest = json.loads((keys_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or file_sha256(keys_dir / "tbx_keys.parquet") != manifest["files"]["tbx_keys.parquet"]:
        raise SystemExit(f"{keys_dir} is not a finished scripts/build_tbx_keys.py table (or its tbx_keys.parquet changed)")
    if not (0.0 < pi0 < 1.0) or dead_zone <= 0.0:
        raise SystemExit(f"tbx_em constants out of range: pi0 {pi0}, dead zone {dead_zone}")
    shutil.copyfile(keys_dir / "tbx_keys.parquet", out / "tbx_keys.parquet")
    n_keys = int(len(pd.read_parquet(out / "tbx_keys.parquet")))
    if n_keys != int(manifest["counts"]["tbx_keys"]):
        raise SystemExit(f"{keys_dir}: tbx_keys.parquet has {n_keys} keys, its manifest {manifest['counts']['tbx_keys']}")
    block = {"keys": "tbx_keys.parquet", "sha256": {"tbx_keys.parquet": file_sha256(out / "tbx_keys.parquet")}, "n_keys": n_keys,
             "a": A, "pi0": float(pi0), "dead_zone": float(dead_zone), "beta_max": BETA_MAX, "s_star_below": S_STAR_BELOW,
             "em": {"iters": EM_ITERS, "tol": EM_TOL, "clip": list(PI_CLIP)}, "min_members": MIN_MEMBERS,
             "population": "molecules with s* < s_star_below (missing counts as below), at least one live row and a known top-1 row",
             "rows": "live (not vetoed) pool and PubChem-only rows whose official key is in the table, of molecules with s* < s_star_below",
             "key_table": {"dir": str(keys_dir), "key": manifest["key"], "inputs": manifest["inputs"], "counts": manifest["counts"],
                           "script": manifest["script"], "git_commit": manifest["git_commit"], "git_dirty": manifest.get("git_dirty"),
                           "git_diff_sha256": manifest.get("git_diff_sha256")},
             "constants": constants_record or {}}
    if registration:
        block["registration"] = {"file": str(registration), "sha256": file_sha256(registration)}
    TbxEm.check_block(block)   # R9: the module's constants, dead zone >= the registered one
    return block


def target_temperature(value, hot_runs, blend_runs, weights):
    """--source-shift-target-temperature: a number, or a scripts/fit_target_temperature.py run (its T.json's T_all); the run's first two
    groups must be the bundle's tree groups (the estimator's score) and its group weights the bundle's. Returns (T', run or None)."""
    path = Path(value)
    if not path.is_dir():
        return float(value), None
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    same = lambda a, b: [str(Path(x).resolve()) for x in a] == [str(Path(x).resolve()) for x in b]
    if len(cfg["groups"]) < 2 or not (same(cfg["groups"][0], hot_runs) and same(cfg["groups"][1], blend_runs)):
        raise SystemExit(f"{path}: its first two groups are not the bundle's tree groups")
    if [float(w) for w in cfg["weights"]] != [float(w) for w in weights]:
        raise SystemExit(f"{path}: group weights {cfg['weights']} differ from the bundle's {weights}")
    return float(json.loads((path / "T.json").read_text(encoding="utf-8"))["T_all"]), str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle_dir")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--method", default="m0_library_search", help="recorded in casmi_bundle.json")
    parser.add_argument("--slug", help="Kaggle dataset slug (default: bundle folder name)")
    parser.add_argument("--m1-run", help="M1 CV run (runs/m1_<UTC>) whose parameters the bundle uses")
    parser.add_argument("--m1-tag", default="default", help="score_<tag> report inside --m1-run")
    parser.add_argument("--m2-run", help="M2 run (runs/m2_<UTC>) whose final model the bundle uses")
    parser.add_argument("--list2-mode", default="mix", choices=["m2", "mix"], help="with --m2-run")
    parser.add_argument("--m3-run", help="M3 run (runs/m3_<UTC>) whose final ranker the bundle uses (needs --m1-run, --m2-run)")
    parser.add_argument("--forward-final", help="forward model trained on all data (train_forward.py --fold -1) when the M3 run "
                                                "uses forward features (train_m3.py --forward)")
    parser.add_argument("--m3-blend", help="final rankers of a second configuration with the same features (comma separated): "
                        "the submission adds the two groups' within-query z-scored mean scores (2026-10-17 blend)")
    parser.add_argument("--m3-blend-weight", type=float, default=0.5, help="weight of the --m3-run group in the blend")
    parser.add_argument("--posthoc-veto", type=float, default=0.0, help="post-hoc veto threshold (ranker.features.posthoc_veto_mask; "
                        "0 = none): pool candidates whose same-family references all stay below it go below every other candidate")
    parser.add_argument("--ac-prior", help="beta_pool,beta_gen,tau of the AnalytiCon-collection prior (ranker.inference.analyticon_prior; "
                        "2026-10-24: 1,1,0.6): the hot-side bundle's low branch only")
    parser.add_argument("--ac-keys", default="artifacts/analyticon_keys/ca7619f085d3827d",
                        help="scripts/build_analyticon_keys.py asset (keys.parquet, manifest.json) shipped with --ac-prior")
    parser.add_argument("--m3-extra", help="more final rankers of the same configuration (other seeds), comma separated: the "
                        "submission averages the rankers' scores")
    parser.add_argument("--forward2-final", help="the second forward model's all-data run when the M3 run used two (gfwd_*)")
    parser.add_argument("--parent-final", help="a scripts/parent_lists.py --final run: the submission's parent ranker when the generation run's "
                        "parents are scripts/parent_cv.py lists (made by the fold models of that run's --prank over its --edit-set window, "
                        "which the bundle records); its fold models must be byte-identical to the --prank run's")
    parser.add_argument("--forward3-extra", help="more FragForward all-data runs (other seeds, comma separated): the submission averages "
                        "the models' (ll, matched) per candidate, as scripts/average_forward_scores.py does for the CV scores (final-fusion "
                        "candidate 'FragForward two-seed average', 2026-10-22)")
    parser.add_argument("--forward3-final", help="the fragment-level forward model's all-data run (train_fragforward.py --fold -1) "
                        "when the M3 run used a third forward family (ffwd_*)")
    parser.add_argument("--pool-dir", help="a pool asset that extends the config's pool (scripts/build_catalog_pool.py): the bundle's "
                        "pool.parquet, ecfp4_2048.npy, maccs167.npy and c_pool_taut.parquet come from it")
    parser.add_argument("--catalog-rule", choices=["1a", "1b"], help="with a --pool-dir that adds catalog structures (its catalog.parquet): "
                        "1a = they are pool structures for every channel (the generator drops them as known); 1b = a catalog structure the "
                        "generator yields stays a generated row. Either way they are never parents.")
    parser.add_argument("--c-model", help="model C's final run (scripts/train_c.py --final: final.pt, selected.npy, config.json): "
                        "the rankers of --c-groups read C's M2-family features instead of M2's (bundle block m2c; needs --m3-run)")
    parser.add_argument("--c-groups", default="blend", help="ranker groups that read C's M2 family: blend (the --m3-blend rankers), main "
                        "(--m3-run and --m3-extra) or main,blend")
    parser.add_argument("--c-precision", default="bf16", choices=["bf16", "fp32"], help="C's inference precision, the one its rankers' "
                        "C features were computed with (the CV's C dumps: bf16 autocast)")
    parser.add_argument("--c-unmarked", action="store_true", help="accept rankers whose config.json does not say arm C (rankers trained "
                        "on M2's features: only to smoke-test the code path, never for a submission)")
    parser.add_argument("--source-shift", help="a scripts/train_source_shift.py estimator folder (its estimator/): the adaptive offset of "
                        "generated candidates (casmi.ranker.source_shift), for a low branch with --m3-blend and --posthoc-veto; trained on "
                        "the out-of-fold scores of exactly this bundle's rankers")
    parser.add_argument("--source-shift-formula", default="G1", choices=["original", "G1", "G2", "two_level"],
                        help="the offset formula (casmi.ranker.source_shift.FORMULAS; G1 since 2026-11-19); no offset: leave --source-shift out")
    parser.add_argument("--source-shift-lambda", type=float, default=1.0)
    parser.add_argument("--nets-m2", help="final listwise networks on the M2 table (scripts/train_nn_rankers.py --final runs, comma separated): a ranker "
                        "group after the tree groups (m3.nets)")
    parser.add_argument("--nets-c", help="the same on model C's M2 family (needs --c-model)")
    parser.add_argument("--group-weights", help="with network groups: every group's blend weight (main, blend, net M2, net C), comma separated")
    parser.add_argument("--source-shift-target-temperature", help="with network groups: the temperature of the full ranking score (the "
                        "offset's unit there; the estimator keeps reading the tree groups' blend): a number or a scripts/fit_target_temperature.py run")
    parser.add_argument("--source-shift-batch-below", type=float, help="only the molecules with s* below this enter the batch and are shifted "
                        "(a low bundle that ranks every molecule, no gate); default: every molecule the branch ranks")
    parser.add_argument("--tbx-em", help="a scripts/build_tbx_keys.py key table (artifacts/tbx_keys/<key>): the exclusive-supplier prior "
                        "shift (casmi.ranker.tbx_em, block tbx_em; registration runs/probes/tbx_em/decisions.md), on the PubChem path")
    parser.add_argument("--tbx-em-constants", help="with --tbx-em: a scripts/check_tbx_em.py constants folder (pi0 and the dead zone from "
                        "the CV) or pi0 as a number")
    parser.add_argument("--tbx-em-dead-zone", type=float, help="with --tbx-em: override the constants' dead zone (default: theirs)")
    parser.add_argument("--tbx-em-registration", default=str(paths.runs_dir() / "probes" / "tbx_em" / "decisions.md"),
                        help="the registration whose SHA256 the block records (skipped when the file is not there)")
    args = parser.parse_args()
    if args.tbx_em and not args.tbx_em_constants:
        parser.error("--tbx-em needs --tbx-em-constants (pi0 from the CV)")
    if args.c_model and not args.m3_run:
        parser.error("--c-model needs --m3-run (model C feeds ranker groups)")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    s_spec = B.structures_spec(cfg)
    p_spec, l_spec = B.pool_spec(cfg, s_spec), B.library_spec(cfg, s_spec)
    v_spec = B.view_spec(cfg, l_spec)
    s_dir, p_dir = asset_dir("structures", s_spec), asset_dir("pool", p_spec)
    if not (is_complete(s_dir) and is_complete(p_dir)):
        raise SystemExit("Build the structures and pool first: python scripts/build_assets.py pool")
    base_p_dir, pool_key = p_dir, spec_key(p_spec)
    if args.pool_dir:   # an extended pool: every structure of the config's pool unchanged (identity and fingerprints), more added
        p_dir = Path(args.pool_dir)
        manifest = json.loads((p_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or manifest["spec"].get("base_pool") != spec_key(p_spec):
            raise SystemExit(f"{p_dir} is not a finished extension of the config's pool {spec_key(p_spec)}")
        from build_catalog_pool import check_superset
        from casmi.chem.pool import load_pool
        base_pool, base_ecfp, base_maccs = load_pool(base_p_dir)
        check_superset(base_pool, base_ecfp, base_maccs, *load_pool(p_dir))
        pool_key = manifest["key"]
        base_pool = base_ecfp = base_maccs = None
    out = Path(args.bundle_dir)
    if out.exists() and any(out.iterdir()):   # a bundle folder may hold hard links into another bundle: never write into one in place
        raise SystemExit(f"{out} is not empty: export into a new folder (remove the old one first)")
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(p_dir / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass", "formula", "heavy_atoms"])
    pool.to_parquet(out / "pool.parquet", index=False)
    catalog_block = {}
    if args.pool_dir and (p_dir / "catalog.parquet").is_file():   # the structures the extended pool added: the submission's catalog rule
        if args.catalog_rule is None:
            raise SystemExit("--pool-dir adds catalog structures: choose --catalog-rule 1a or 1b")
        from casmi.chem.pubchem_blocks import file_sha256
        added = pd.read_parquet(p_dir / "catalog.parquet", columns=["official_key"])
        if not added.official_key.isin(set(pool.official_key)).all():
            raise SystemExit(f"{p_dir}: catalog structures missing from its pool")
        added.to_parquet(out / "catalog_keys.parquet", index=False)
        sources = json.loads((p_dir / "manifest.json").read_text(encoding="utf-8")).get("sources", {})
        catalog_block = {"catalog": {"keys": "catalog_keys.parquet", "sha256": file_sha256(out / "catalog_keys.parquet"),
                                     "structures": int(len(added)), "rule": args.catalog_rule, "generated_wins": args.catalog_rule == "1b",
                                     "source": {k: sources.get(k) for k in ("url", "release")}}}
    elif args.catalog_rule:
        raise SystemExit("--catalog-rule needs a --pool-dir with catalog structures")
    labels = pd.read_parquet(s_dir / "structures.parquet", columns=["source", "input_smiles", "official_key"])
    labels = labels[labels.source.eq("train")].dropna(subset=["official_key"])
    labels.rename(columns={"input_smiles": "normalized_smiles"})[["normalized_smiles", "official_key"]].to_parquet(
        out / "label_keys.parquet", index=False)
    m1 = {}
    if args.m1_run:
        run_dir = Path(args.m1_run)
        stage1 = json.loads((run_dir / "stage1.json").read_text(encoding="utf-8"))
        rep = json.loads((run_dir / f"score_{args.m1_tag}" / "report.json").read_text(encoding="utf-8"))
        if Path(stage1["dirs"]["pool"]).resolve() != base_p_dir.resolve():
            raise SystemExit("The M1 run used a different pool asset than this config")
        shutil.copyfile(p_dir / "ecfp4_2048.npy", out / "ecfp4_2048.npy")
        m1 = {"method": "m1", "analog_params": stage1["analog_params"], "score_params": rep["score_params"],
              "dispatch_rule": rep["rules"]["final_rule"],
              "cv_reference": {"run": str(run_dir), "tag": args.m1_tag, "lb_hat": rep["m1"]["composite"]["lb_hat"],
                               "lb_hat_range": rep["m1"]["composite"]["range"], "rules_per_fold": rep["rules"]["m1"],
                               "stage1_git_commit": stage1.get("git_commit"), "stage1_git_dirty": stage1.get("git_dirty")}}
        if args.m2_run:
            m2_run = Path(args.m2_run)
            m2_config = json.loads((m2_run / "config.json").read_text(encoding="utf-8"))
            weights = m2_run / "final" / "best.pt"
            if not weights.is_file():
                raise SystemExit(f"No final M2 model at {weights} (train_m2.py --final)")
            rule = rep["rules"].get("final_rules", {}).get(f"m1_{args.list2_mode}")
            if rule is None and not args.m3_run:
                raise SystemExit(f"score_{args.m1_tag} has no final rule for m1_{args.list2_mode}; score with --m2 first")
            shutil.copyfile(weights, out / "m2_final.pt")
            shutil.copyfile(p_dir / "maccs167.npy", out / "maccs167.npy")
            m1.update({"list2_mode": args.list2_mode, "dispatch_rule": rule or m1["dispatch_rule"],
                       "m2": {"weights": "m2_final.pt", "train_params": m2_config["train_params"],
                              "feature_params": m2_config["feature_spec"]["params"], "run": str(m2_run),
                              "final_best": json.loads((m2_run / "final" / "done.json").read_text(encoding="utf-8"))["best"]}})
            if f"m1_{args.list2_mode}" in rep:
                m1["cv_reference"]["lb_hat"] = rep[f"m1_{args.list2_mode}"]["composite"]["lb_hat"]
        if args.m3_run:
            if not args.m2_run:
                raise SystemExit("--m3-run needs --m2-run (M2 scores are ranker features)")
            m3_run = Path(args.m3_run)
            m3_config = json.loads((m3_run / "config.json").read_text(encoding="utf-8"))
            m3_report = json.loads((m3_run / "report.json").read_text(encoding="utf-8"))
            if not (m3_run / "final.txt").is_file():
                raise SystemExit(f"No final ranker in {m3_run} (train_m3.py --final)")
            shutil.copyfile(m3_run / "final.txt", out / "m3_model.txt")
            models, extra_runs = ["m3_model.txt"], [Path(r) for r in (args.m3_extra or "").split(",") if r]
            for k, run in enumerate(extra_runs, 1):   # more seeds of the same configuration: the submission averages their scores
                other = json.loads((run / "config.json").read_text(encoding="utf-8"))
                if (other["features"] != m3_config["features"] or other.get("ref_mismatch", 0.0) != m3_config.get("ref_mismatch", 0.0)
                    or not (run / "final.txt").is_file()):
                    raise SystemExit(f"{run}: not a final ranker with the same features as {m3_run}")
                shutil.copyfile(run / "final.txt", out / f"m3_model_{k}.txt")
                models.append(f"m3_model_{k}.txt")
            blend = None
            if args.m3_blend:   # another configuration's final rankers (same features), blended by within-query z-scores
                blend = {"models": [], "runs": [], "weight": args.m3_blend_weight}
                for k, run in enumerate([Path(r) for r in args.m3_blend.split(",") if r]):
                    other = json.loads((run / "config.json").read_text(encoding="utf-8"))
                    if (other["features"] != m3_config["features"] or other.get("ref_mismatch", 0.0) != m3_config.get("ref_mismatch", 0.0)
                    or not (run / "final.txt").is_file()):
                        raise SystemExit(f"{run}: not a final ranker with the same features as {m3_run}")
                    shutil.copyfile(run / "final.txt", out / f"m3_blend_{k}.txt")
                    blend["models"].append(f"m3_blend_{k}.txt")
                    blend["runs"].append(str(run))
            nets = None
            if args.nets_m2 or args.nets_c:   # listwise network groups after the tree groups
                if not blend or not args.group_weights:
                    raise SystemExit("--nets-m2 / --nets-c need --m3-blend and --group-weights")
                if args.nets_c and not args.c_model:
                    raise SystemExit("--nets-c reads model C's M2 family: pass --c-model")
                nets = export_nets(out, [Path(r) for r in (args.nets_m2 or "").split(",") if r], [Path(r) for r in (args.nets_c or "").split(",") if r],
                                   m3_config["features"], [float(w) for w in args.group_weights.split(",")])
            if args.c_model:   # model C's M2 family for the rankers of --c-groups
                m1["m2c"] = export_c_model(out, Path(args.c_model), args.c_groups, p_dir,
                                           {"main": [m3_run] + extra_runs, "blend": [Path(r) for r in blend["runs"]] if blend else []},
                                           m3_config["features"], args.c_unmarked, args.c_precision, base_pool_dir=base_p_dir)
            m1.update({"method": "m3", "m3": {"model": "m3_model.txt", **({"models": models, "runs": [str(m3_run)] + [str(r) for r in extra_runs]} if extra_runs else {}),
                                             **({"blend": blend} if blend else {}), **({"nets": nets} if nets else {}),
                                             "features": m3_config["features"], "x3": bool(m3_config.get("x3", False)),
                                             "ref_mismatch": float(m3_config.get("ref_mismatch", 0.0)), "posthoc_veto": float(args.posthoc_veto),
                                             "run": str(m3_run),
                                             "best_iterations": m3_report.get("best_iterations")}})
            if args.source_shift:   # the adaptive offset of generated candidates (bundle block source_shift)
                if not blend or not m3_config.get("generated"):
                    raise SystemExit("--source-shift is defined for a blended low branch with generated candidates")
                if nets and args.source_shift_target_temperature is None:
                    raise SystemExit("with network groups the offset needs the full score's temperature: --source-shift-target-temperature")
                m1["source_shift"] = export_source_shift(out, args.source_shift, args.source_shift_formula, args.source_shift_lambda,
                                                         [m3_run] + extra_runs, [Path(r) for r in blend["runs"]], args.m3_blend_weight,
                                                         args.posthoc_veto, args.source_shift_batch_below,
                                                         target_temperature(args.source_shift_target_temperature, [m3_run] + extra_runs,
                                                                            [Path(r) for r in blend["runs"]], nets["weights"]) if nets else None)
            ac_features = any(f.startswith("ac_") for f in m3_config["features"])
            if args.ac_prior or ac_features:   # AnalytiCon-collection prior / features: COCONUT's collection keys ship along
                from casmi.chem.pubchem_blocks import file_sha256
                keys_dir = Path(m3_config["ac_features"]) if ac_features and m3_config.get("ac_features") else Path(args.ac_keys)
                shutil.copyfile(keys_dir / "keys.parquet", out / "analyticon_keys.parquet")
                keys_entry = {"keys": "analyticon_keys.parquet", "sha256": file_sha256(out / "analyticon_keys.parquet"),
                              "manifest": json.loads((keys_dir / "manifest.json").read_text(encoding="utf-8"))}
                if ac_features:
                    m1["m3"]["ac_features"] = keys_entry
                if args.ac_prior:
                    beta_pool, beta_gen, tau = (float(x) for x in args.ac_prior.split(","))
                    m1["m3"]["ac_prior"] = {"beta_pool": beta_pool, "beta_gen": beta_gen, "tau": tau, **keys_entry}
            if any(f.startswith("sp_") for f in m3_config["features"]):   # NP-likeness structure prior: the scorer's model ships along
                import gzip
                import rdkit
                from casmi.chem.pubchem_blocks import file_sha256
                with gzip.open(Path(rdkit.__file__).parent / "Contrib" / "NP_Score" / "publicnp.model.gz") as src:   # uncompressed:
                    (out / "np_model.pkl").write_bytes(src.read())                                                  # Kaggle unpacks .gz
                (out / "np_model.gz").unlink(missing_ok=True)
                m1["structure_prior"] = {"model": "np_model.pkl", "sha256": file_sha256(out / "np_model.pkl")}
            m1["cv_reference"].update({"m3_lb_hat": m3_report["m3"]["composite"]["lb_hat"],
                                       "m3_lb_hat_range": m3_report["m3"]["composite"]["range"],
                                       "m3_lb_hat_pc": m3_report["m3"]["composite"].get("lb_hat_pc")})
            if m3_config.get("pubchem"):   # the ranker was trained with PubChem candidates: the channel is part of the method
                pc = m3_config["pubchem"]
                pc_config = json.loads((Path(pc["run"]) / "config.json").read_text(encoding="utf-8"))
                index_dir = Path(pc_config["index_dir"])
                manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
                if pc["n_pool"] != (len(pool) if not args.pool_dir else int(json.loads((base_p_dir / "manifest.json").read_text(encoding="utf-8"))["stats"]["pool_size"])):
                    raise SystemExit("The M3 run's PubChem ids assume a different pool size")
                m1["pubchem"] = {"index_key": manifest["key"], "sha256": manifest["stats"]["sha256"],
                                 "compounds": manifest["stats"]["compounds"], "cv_run": pc["run"],
                                 "channel": {**pc_config["channel"], "k_m2": pc["k_m2"], "k_g": pc["k_g"], "k_f": pc.get("k_f", 0),
                                             "k_p": pc.get("k_p", 0)}}
                if pc.get("k_p", 0):   # pass-1 popularity picks: the per-row counts ship in the popularity dataset
                    from casmi.chem.pubchem_blocks import file_sha256 as _sha
                    source = Path(pc_config["index_popularity"])   # the counts file itself, or its directory
                    counts_path = source if source.suffix == ".npy" else source / "counts.npy"
                    m1["pubchem"]["index_popularity"] = {"file": "index_counts.npy", "sha256": _sha(counts_path)}
                if pc.get("k_f", 0) and not m3_config.get("forward"):
                    raise SystemExit("PubChem pass 1 with the forward model needs the M3 run's forward model (--forward-final)")
            if m3_config.get("popularity"):  # ... and with PubChem popularity features (a separate Kaggle dataset)
                from casmi.chem.pubchem_blocks import file_sha256
                pop_dir = Path(m3_config["popularity"])
                pop_manifest = json.loads((pop_dir / "manifest.json").read_text(encoding="utf-8"))
                m1["popularity"] = {"key": pop_manifest["key"], "structures": pop_manifest["stats"]["structures"],
                                    "sha256": {name: file_sha256(pop_dir / name) for name in ("keys.npy", "counts.npy")}}
                if m3_config.get("popularity_split"):   # depositors by kind (scripts/build_popularity_split.py): split/ of the dataset
                    split_dir = Path(m3_config["popularity_split"])
                    split_manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
                    m1["popularity_split"] = {"key": split_manifest["key"],
                                              "sha256": {name: file_sha256(split_dir / name) for name in ("counts.npy", "manifest.json")}}
            if m3_config.get("generated"):   # ... and with generated candidates (class 3)
                gen = m3_config["generated"]
                gen_run_config = json.loads((Path(gen["run"]) / "config.json").read_text(encoding="utf-8"))
                m1["generated"] = {"cv_run": gen["run"], "channel": gen_run_config["channel"]}
                if gen_run_config.get("parents"):   # learned parents (scripts/parent_lists.py --final; retrieval/parents.py)
                    from casmi.chem.pubchem_blocks import file_sha256
                    prank = Path(gen_run_config["parents"])
                    window = 1
                    lists_config = json.loads((prank / "config.json").read_text(encoding="utf-8"))
                    if lists_config.get("prank"):   # scripts/parent_cv.py lists (2026-10-21): a ranker's fold models over an --edit-set window
                        window = int(lists_config.get("edit_set") or 1)
                        cv_ranker = Path(lists_config["prank"])
                        if not args.parent_final:
                            raise SystemExit(f"{prank} holds {cv_ranker}'s fold-model lists: pass --parent-final (parent_lists.py --final, same settings)")
                        for k in range(5):
                            if (Path(args.parent_final) / f"fold_{k}.txt").read_bytes() != (cv_ranker / f"fold_{k}.txt").read_bytes():
                                raise SystemExit(f"{args.parent_final} fold {k} differs from {cv_ranker}'s: not the ranker the CV used")
                        prank = Path(args.parent_final)
                    if not (prank / "final.txt").is_file():
                        raise SystemExit(f"{prank} has no final parent ranker: rerun scripts/parent_lists.py with --final")
                    if not m3_config.get("forward", {}).get("run3"):
                        raise SystemExit("learned parents are scored with the FragForward model: the M3 run needs ffwd_* (--forward3-final)")
                    shutil.copyfile(prank / "final.txt", out / "parent_ranker.txt")
                    m1["generated"]["parents"] = {"model": "parent_ranker.txt", "top": int(gen_run_config["channel"]["top_parents"]),
                                                  "run": str(prank), "sha256": file_sha256(out / "parent_ranker.txt"),
                                                  "round": json.loads((prank / "config.json").read_text(encoding="utf-8")).get("round"),
                                                  **({"edit_set": window} if window != 1 else {})}
                if any(f.startswith("fam_") for f in m3_config["features"]):   # family consensus: count the known structures too
                    m1["generated"]["count_known"] = True
                if gen_run_config.get("pruned_from") or gen_run_config.get("prerank_run"):
                    # A1: learned pre-ranking before the forward scorers (scripts/prune_generated.py); a two-stage generation run
                    # (generation_cv.py --canon-top) pruned inside the generator with the final model of its --prerank-run
                    from casmi.chem.pubchem_blocks import file_sha256
                    source = Path(gen_run_config.get("prerank_run") or gen["run"])
                    shutil.copyfile(source / "prerank_final.txt", out / "prerank.txt")
                    m1["generated"]["prerank"] = {"model": "prerank.txt", "top": int(gen_run_config["top"]), "run": str(source),
                                                  "sha256": file_sha256(out / "prerank.txt")}
            if m3_config.get("forward"):     # ... and with forward-model scores of every candidate
                if not args.forward_final:
                    raise SystemExit("The M3 run uses forward features: pass --forward-final runs/fwd_<UTC> (train_forward.py --fold -1)")
                fwd = Path(args.forward_final)
                fwd_config = json.loads((fwd / "config.json").read_text(encoding="utf-8"))
                if int(fwd_config["fold"]) != -1:
                    raise SystemExit(f"{fwd} was trained for fold {fwd_config['fold']}, not on all data")
                for name in ("best.pt", "vocab.npz", "config.json"):   # flat: Kaggle dataset uploads skip subdirectories
                    shutil.copyfile(fwd / name, out / f"forward_{name}")
                m1["forward"] = {"weights": "forward_best.pt", "vocab": "forward_vocab.npz", "config": "forward_config.json",
                                 "run": str(fwd), "cv_run": m3_config["forward"]["run"], "scorer": {}}
                if m3_config["forward"].get("run2"):
                    if not args.forward2_final:
                        raise SystemExit("The M3 run uses a second forward model: pass --forward2-final runs/fwd_<UTC>")
                    fwd2 = Path(args.forward2_final)
                    if int(json.loads((fwd2 / "config.json").read_text(encoding="utf-8"))["fold"]) != -1:
                        raise SystemExit(f"{fwd2} was not trained on all data")
                    for name in ("best.pt", "vocab.npz", "config.json"):
                        shutil.copyfile(fwd2 / name, out / f"forward2_{name}")
                    m1["forward2"] = {"weights": "forward2_best.pt", "vocab": "forward2_vocab.npz", "config": "forward2_config.json",
                                      "run": str(fwd2), "cv_run": m3_config["forward"]["run2"], "scorer": {}}
                if m3_config["forward"].get("run3"):
                    if not args.forward3_final:
                        raise SystemExit("The M3 run uses the fragment-level forward model: pass --forward3-final runs/ffwd_<UTC>")
                    fwd3 = Path(args.forward3_final)
                    if int(json.loads((fwd3 / "config.json").read_text(encoding="utf-8"))["fold"]) != -1:
                        raise SystemExit(f"{fwd3} was not trained on all data")
                    for name in ("best.pt", "config.json"):
                        shutil.copyfile(fwd3 / name, out / f"forward3_{name}")
                    m1["forward3"] = {"weights": "forward3_best.pt", "config": "forward3_config.json", "kind": "fragfwd", "run": str(fwd3),
                                      "cv_run": m3_config["forward"]["run3"], "scorer": {}}
                    extra3 = []
                    for k, run in enumerate([Path(r) for r in (args.forward3_extra or "").split(",") if r], start=1):
                        if int(json.loads((run / "config.json").read_text(encoding="utf-8"))["fold"]) != -1:
                            raise SystemExit(f"{run} was not trained on all data")
                        for name in ("best.pt", "config.json"):
                            shutil.copyfile(run / name, out / f"forward3_{k}_{name}")
                        extra3.append({"weights": f"forward3_{k}_best.pt", "config": f"forward3_{k}_config.json", "kind": "fragfwd",
                                       "run": str(run), "scorer": {}})
                    if extra3:   # averaged with the first model (submission.v3)
                        m1["forward3"]["extra"] = extra3
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip())
    config = {"format": "casmi-v3", "method": args.method, "search_params": v_spec["params"],
              "window_ppm": float(cfg.get("library_window_ppm", 10.0)),
              "library_above_precursor_da": float(cfg.get("library_above_precursor_da", 2.0)),
              "assets": {"structures": spec_key(s_spec), "pool": pool_key, **({"pool_extends": spec_key(p_spec)} if args.pool_dir else {}), "library": spec_key(l_spec),
                         "search_view": spec_key(v_spec)},
              "pool_size": int(len(pool)), "label_strings": int(len(labels)),
              "git_commit": commit, "git_dirty": dirty, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    config.update(m1)
    config.update(catalog_block)
    if args.tbx_em:   # the exclusive-supplier prior shift (block tbx_em): defined on the PubChem / generation path of method m3
        if config.get("method") != "m3" or "pubchem" not in config:
            raise SystemExit("--tbx-em is defined for a method-m3 bundle with the PubChem channel")
        pi0, dead_zone, record = tbx_constants(args.tbx_em_constants, args.tbx_em_dead_zone)
        registration = Path(args.tbx_em_registration) if args.tbx_em_registration and Path(args.tbx_em_registration).is_file() else None
        config["tbx_em"] = export_tbx_em(out, args.tbx_em, pi0, dead_zone, record, registration)
    (out / BUNDLE_MARKER).write_text(json.dumps(config, indent=2), encoding="utf-8")
    slug = args.slug or out.name.replace("_", "-").lower()
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{kaggle_username()}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(json.dumps(config, indent=2))
    print(f"Bundle ready: {out} ({size:.1f} MiB). Upload (private): .venv-kaggle-tools/bin/kaggle datasets create -p {out}")
    if dirty:
        print("WARNING: the working tree has uncommitted changes; commit before uploading so the bundle is traceable.")


if __name__ == "__main__":
    main()
