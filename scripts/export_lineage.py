#!/usr/bin/env python
"""Provenance of submission bundles: every run and asset directory a bundle depends on, found by following the run / artifact
paths recorded in the bundle's casmi_bundle.json and, recursively, in each run's config.json / stage1.json. Copies those records to
docs/lineage/ and writes docs/lineage/README.md (one row per run: producing script, git commit, direct inputs).

    python scripts/export_lineage.py outputs/bundles/casmi-v3-v17v outputs/bundles/casmi-v3-s3t17 ... [--out docs/lineage]
        [--declared docs/lineage/declared.json]

A bundle directory without casmi_bundle.json falls back to its earlier copy in <out>/bundles/<name>.json; the keys of a "lineage" block
(per-file provenance) written into an earlier copy are kept (the bundle's own lineage keys win), and a copy with unchanged content is
left byte for byte. Runs and assets are read from the runs and artifacts directories
(casmi.paths: CASMI_RUNS_DIR, CASMI_ARTIFACTS_DIR); absolute paths in the copied records are written relative to the repository
(runs/..., artifacts/...). --declared adds inputs a run used through intermediate files that were not kept (JSON: {"run:<name>":
["run:<name>" | "artifact:<kind>/<key>", ...], "_notes": {title: text}}); they join the graph and the README like recorded ones,
marked *.
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from casmi import paths  # noqa: E402

RUN_RE = re.compile(r"runs/((?:probes/[A-Za-z0-9_]+/)?[A-Za-z0-9_]+)")
ART_RE = re.compile(r"artifacts/([A-Za-z0-9_]+/[0-9a-f]{16})")
RECORDS = ("config.json", "stage1.json", "selection.json", "constants.json", "fits.json")
# constants.json: the TBx-EM constants (runs/probes/tbx_em); fits.json: a LightGBM ranker's per-model training record (train_c_rankers.py)
SCRIPT = {"m1": "run_cv.py m1", "m2": "train_m2.py", "m3": "train_m3.py", "fwd": "train_forward.py", "ffwd": "train_fragforward.py",
          "fwdcv": "forward_cv.py", "fragcv": "fragment_cv.py", "gen": "generation_cv.py", "pcx": "pubchem_cv.py", "prank": "parent_lists.py",
          "refcv": "reference_cv.py", "c1twin": "class1_twins.py", "annot_full": "annotate_library.py",
          "m2armC": "train_c.py --fold 0", "m2armCf1": "train_c.py --fold 1", "m2armCf2": "train_c.py --fold 2", "m2armCf3": "train_c.py --fold 3",
          "m2armCf4": "train_c.py --fold 4", "m2armCfinal": "train_c.py --final", "probes/c_cold_prod/C": "train_c_rankers.py --arm C",
          "probes/m2rank/base": "c_features.py --keep-stored --fold 0", "probes/hot_c/hot_C": "train_c_rankers.py --config hot --arm C --final",
          "repro_x17c": "c_features.py, then train_m3.py --dump-ranker-inputs (per fold; reproduce.md section 9)",
          "widefp": "wide_fingerprints.py, then select_wide_bits.py", "source_shift": "train_source_shift.py",
          "probes/ref_mismatch_t06": "probes/ref_mismatch.py --t 0.6",
          "probes/hot_c/blend/low_C": "probes/group_blend.py --weights 0.5,0.5 --veto (CV pseudo run; train_source_shift.py checks its rebuild against it)",
          "probes/c_cold_prod/blend/x17_C": "probes/group_blend.py --weights 0.5,0.5 --veto (CV pseudo run; train_source_shift.py checks its rebuild against it)",
          "source_shift_B": "train_source_shift.py",
          "nn_rankers": "train_nn_rankers.py --final (one call per table, M2 and C; seeds 0-2; <table>_s<seed>/config.json)",
          "shift_target": "fit_target_temperature.py",
          "probes/nn_retest/nets/M2": "probes/nn_retest/train_nn.py --table M2 (fold models, out-of-fold scores; train_nn_rankers.py reproduces it)",
          "probes/nn_retest/nets/C": "probes/nn_retest/train_nn.py --table C (fold models, out-of-fold scores; train_nn_rankers.py reproduces it)",
          "probes/src_shift/estimator": "probes/src_shift/ (the estimator validated before deployment, untracked probe code; train_source_shift.py "
                                        "--compare: byte-identical)",
          "probes/tbx_em": "check_tbx_em.py constants (pi0 and the dead zone, once; registration runs/probes/tbx_em/decisions.md section 12)",
          "probes/hot_c/runs/C": "probes/hot_c (CV pseudo run: oof.parquet = probes/hot_c/hot_C_s<k>'s oof_f<k>.npy in template row order)",
          "probes/nn_retest/runs/net_M2": "probes/nn_retest (CV pseudo run: oof.parquet = probes/nn_retest/nets/M2_s<k>'s oof_f<k>.npy)",
          "probes/nn_retest/runs/net_C": "probes/nn_retest (CV pseudo run: oof.parquet = probes/nn_retest/nets/C_s<k>'s oof_f<k>.npy)",
          # S_g (bundle casmi-v3-s3t17c-nn-gl) and S_g5 (casmi-v3-s3t17c-nn-g5): the S arm's final ranker groups, made by probe drivers
          # that run the tracked trainers of main 5b45970 (docs/reproduce.md section 12)
          "probes/gnnlong/step2/finals/trees/hot_base": "train_c_rankers.py --config hot --arm base --final --folds \"\" --threads 27 "
                                                        "(driver probes/gnnlong_step2/finals.sh, branch gnnlong-step2)",
          "probes/gnnlong/step2/finals/trees/hot_C": "train_c_rankers.py --config hot --arm C --final --folds \"\" --threads 27 "
                                                     "(driver probes/gnnlong_step2/finals.sh, branch gnnlong-step2)",
          "probes/gnnlong/step2/finals/nets/M2": "train_nn_rankers.py --table M2 --final --folds \"\" --epochs 24 "
                                                 "(driver probes/gnnlong_step2/finals.sh, branch gnnlong-step2)",
          "probes/gnnlong/step2/finals/nets/C": "train_nn_rankers.py --table C --final --folds \"\" --epochs 24 "
                                                "(driver probes/gnnlong_step2/finals.sh, branch gnnlong-step2)",
          "probes/deploy5/finals5/trees/hot_base": "train_c_rankers.py --config hot --arm base --final --folds \"\" --threads 27 "
                                                   "(driver probes/deploy5/finals5.sh, branch deploy5)",
          "probes/deploy5/finals5/trees/hot_C": "train_c_rankers.py --config hot --arm C --final --folds \"\" --threads 27 "
                                                "(driver probes/deploy5/finals5.sh, branch deploy5)",
          "probes/deploy5/finals5/nets/M2": "train_nn_rankers.py --table M2 --final --folds \"\" --epochs 24 "
                                            "(driver probes/deploy5/finals5.sh, branch deploy5)",
          "probes/deploy5/finals5/nets/C": "train_nn_rankers.py --table C --final --folds \"\" --epochs 24 "
                                           "(driver probes/deploy5/finals5.sh, branch deploy5)",
          # S_g6' (casmi-v3-s3t17c-nn-g6p): the S arm's finals on S_g6''s input tables, and the ML48 forward model (MLP, 48 epochs)
          "probes/deploy5/finals6p/trees/hot_base": "train_c_rankers.py --config hot --arm base --final --folds \"\" --threads 27 "
                                                    "(driver probes/deploy5/finals5.sh with GL5_OUT=runs/probes/deploy5/finals6p, "
                                                    "run by probes/deploy5/s6p_step3.sh; branch deploy5)",
          "probes/deploy5/finals6p/trees/hot_C": "train_c_rankers.py --config hot --arm C --final --folds \"\" --threads 27 "
                                                 "(driver probes/deploy5/finals5.sh with GL5_OUT=runs/probes/deploy5/finals6p, "
                                                 "run by probes/deploy5/s6p_step3.sh; branch deploy5)",
          "probes/deploy5/finals6p/nets/M2": "train_nn_rankers.py --table M2 --final --folds \"\" --epochs 24 "
                                             "(driver probes/deploy5/finals5.sh with GL5_OUT=runs/probes/deploy5/finals6p, "
                                             "run by probes/deploy5/s6p_step3.sh; branch deploy5)",
          "probes/deploy5/finals6p/nets/C": "train_nn_rankers.py --table C --final --folds \"\" --epochs 24 "
                                            "(driver probes/deploy5/finals5.sh with GL5_OUT=runs/probes/deploy5/finals6p, "
                                            "run by probes/deploy5/s6p_step3.sh; branch deploy5)",
          "probes/tune1206/runs/fwd": "train_forward.py of branch tune1206w2 (SHA256 c9952053...; not main's: the record's git commit is "
                                      "the checkout the casmi package was imported from) (ML48 fold 0; driver probes/tune1206/tune_wave2.sh)",
          "probes/tune1206/final/ML48": "train_forward.py of branch tune1206w2 (SHA256 c9952053...) --fold 0 --epochs 48: the last-epoch "
                                        "weights of probes/tune1206/runs/fwd_20261207T085659Z (probes/tune1206/tune_ckpt.py; driver "
                                        "probes/tune1206/tune_wave2.sh, arm ML48)",
          "probes/tune1206/scores/ML48": "probes/regaudit/forward_cv_dev.py (SHA256 2532b836...; ML48's fold-0 CV scores; driver "
                                         "probes/tune1206/tune_wave2.sh, branch tune1206w2)",
          "probes/tune1206/folds/ML48/runs/fwd": "train_forward.py of branch tune1206folds (SHA256 c9952053..., = tune1206w2's) "
                                                 "(ML48 folds 1-4; driver probes/tune1206/tune_folds.sh)",
          "probes/tune1206/finals/ML48/runs/fwd": "train_forward.py of branch tune1206folds (SHA256 c9952053..., = tune1206w2's) "
                                                  "--fold -1 --all-structures (the ML48 final; driver probes/tune1206/tune_final.sh)",
          "probes/tune1206/finals/ML48/w/final": "train_forward.py of branch tune1206folds (SHA256 c9952053...) --fold -1 --all-structures "
                                                 "--epochs 48: the last epoch of probes/tune1206/finals/ML48/runs/fwd_20261208T090105Z "
                                                 "(best.pt hard-linked; final.json, provenance_final.json; driver "
                                                 "probes/tune1206/tune_final.sh --mlp ML48)",
          "probes/ffadd/s2/hot85/m3": "probes/ffadd/g5c.py make_hot85 (branch ffadd; a view of runs/m3_<UTC>: its config.json with the 85 "
                                      "S_g5 features, results.parquet a link to the original; the git commit is the original's)",
          "probes/gnnlong/assets/l24": "train_forward.py through probes/gnnlong_train/train_wrap.py (GNN-long fold-0 model, 24 epochs; "
                                       "branch gnnlong5f)",
          "probes/upstream_f0/gnnlong/models/l24": "train_forward.py through probes/gnnlong_train/train_wrap.py (= probes/gnnlong/assets/l24: "
                                                   "its config.json and best.pt are links to that run's)",
          "probes/upstream_f0/gnnlong/scores/l24": "probes/upstream_f0/fwd_score_f0.py with uf0_common.py (the GNN-long fold-0 CV scores; "
                                                   "git-ignored at the time, kept as a record since 2026-12-09)"}
SCRIPT.update({f"probes/tune1206/folds/ML48/w/f{k}": f"train_forward.py of branch tune1206folds (SHA256 c9952053...) --fold {k} --epochs 48: "
                                                     "the last-epoch weights of its run probes/tune1206/folds/ML48/runs/fwd_<UTC> "
                                                     "(probes/tune1206/tune_ckpt.py; driver probes/tune1206/tune_folds.sh --mlp ML48)"
               for k in range(1, 5)})
SCRIPT.update({f"probes/tune1206/folds/ML48/f{k}": f"probes/regaudit/forward_cv_dev.py --fold {k} (SHA256 2532b836...; ML48's fold-{k} CV "
                                                   "scores; driver probes/tune1206/tune_folds.sh, branch tune1206folds)"
               for k in range(1, 5)})


def relative(text, prefixes):
    """Absolute paths under the repository (or the runs / artifacts directories' parents) written relative to it."""
    for prefix in prefixes:
        text = text.replace(prefix, "")
    return text


def records(directory):
    return {name: (directory / name).read_text(encoding="utf-8") for name in RECORDS if (directory / name).is_file()}


def run_records(directory):
    """A run's records; a top-level run directory without its own records (train_nn_rankers.py writes one per model,
    <table>_s<seed>/config.json) gets its model folders' records, keyed <folder>/<record>. Probe groups keep records() only."""
    recs = records(directory)
    if recs or "probes" in directory.parts or not directory.is_dir():
        return recs
    return {f"{sub.name}/{name}": text for sub in sorted(p for p in directory.iterdir() if p.is_dir()) for name, text in records(sub).items()}


PROBE_PATH_RE = re.compile(r"runs/(probes(?![A-Za-z0-9_])(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*)")


def probe_reference(token):
    """The run a path under runs/probes names: the deepest prefix of the path that holds a run record (probe runs sit at any depth:
    runs/probes/<name>, e.g. a CV veto set; runs/probes/<group>/<subgroup>/<name>, e.g. a blend pseudo run;
    runs/probes/deploy5/finals5/trees/hot_base_s0 or runs/probes/deploy5/ff_final/runs/ffwd_<UTC>, a final model made by a probe
    driver), else a record-less folder that SCRIPT names (probe code with its own outputs, e.g. probes/src_shift/estimator). A path
    that exists without either (a registration, a group folder such as probes/deploy5/finals5) names no run: None. A path that does not
    exist (an intermediate that was not kept, e.g. a ranker input table) names the folder below its deepest existing ancestor, at least
    probes/<group>/<name>, which the README lists as not kept."""
    parts = token.split("..")[0].rstrip(".-").split("/")   # "hot_C_s0..2": a range written in a record
    for depth in range(len(parts), 1, -1):
        name = "/".join(parts[:depth])
        if records(paths.runs_dir() / name) or (stage_of(name) in SCRIPT and (paths.runs_dir() / name).is_dir()):
            return name
    if len(parts) < 3 or (paths.runs_dir() / "/".join(parts)).exists():
        return None
    depth = max(d for d in range(1, len(parts) + 1) if d == 1 or (paths.runs_dir() / "/".join(parts[:d - 1])).is_dir())
    return "/".join(parts[:max(depth, 3)])


def references(text):
    """Run and asset names in a record. Paths under runs/probes are resolved by probe_reference; a "runs/" inside such a path
    (runs/probes/<...>/runs/ffwd_<UTC>) is part of it, not a top-level run."""
    runs, spans = set(), []
    for match in PROBE_PATH_RE.finditer(text):
        spans.append((match.start(), match.end()))
        name = probe_reference(match.group(1))
        if name:
            runs.add(name)
    for match in RUN_RE.finditer(text):
        name = match.group(1)
        if name != "probes" and not name.startswith("probes/") and not any(s < match.start() < e for s, e in spans):
            runs.add(name)
    return runs, set(ART_RE.findall(text))


def stage_of(name):
    """The stage of a run directory name: <stage>_<UTC start time>[_k]; a probe group's run without its seed (C_s0 -> C)."""
    return re.sub(r"_s\d+$", "", re.sub(r"_\d{8}T\d{6}Z.*", "", name))


def producing_script(name, recs, prefixes):
    """The README's producing script: SCRIPT by stage; else the record's own "made_by" or "script" (score archives and per-fold scores
    made by probe code record it); else SCRIPT by the stage of the last path component (a run of a tracked script kept under a probe
    folder, e.g. probes/ffadd/runs/ffwd_<UTC>: train_fragforward.py)."""
    if stage_of(name) in SCRIPT:
        return "scripts/" + SCRIPT[stage_of(name)]
    for text in recs.values():
        try:
            record = json.loads(relative(text, prefixes))
        except ValueError:
            continue
        for key in ("made_by", "script"):
            if isinstance(record, dict) and isinstance(record.get(key), str):
                return record[key]
    base = stage_of(name.rsplit("/", 1)[-1])
    return "scripts/" + SCRIPT.get(base, "?")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundles", nargs="+")
    parser.add_argument("--out", default="docs/lineage")
    parser.add_argument("--declared", help="inputs not visible in the records (see above)")
    args = parser.parse_args()
    root = paths.repo_root()
    runs_root, art_root = paths.runs_dir(), paths.artifacts_dir()
    prefixes = sorted({str(p) + "/" for p in (root, runs_root.parent, art_root.parent, runs_root.resolve().parent, art_root.resolve().parent)},
                      key=len, reverse=True)
    out = root / args.out
    declared_path = None
    if args.declared:
        declared_path = Path(args.declared) if Path(args.declared).is_file() else root / args.declared   # relative to the repository too
    declared = json.loads(declared_path.read_text(encoding="utf-8")) if declared_path else {}
    notes = declared.pop("_notes", {})
    edges, todo, seen, documents = {}, [], set(), set()
    for b in args.bundles:
        bundle = Path(b)
        source = bundle / "casmi_bundle.json"
        if not source.is_file():
            source = out / "bundles" / f"{bundle.name}.json"
        text = relative(source.read_text(encoding="utf-8"), prefixes)
        target = out / "bundles" / f"{bundle.name}.json"
        if target.is_file() and source != target:   # a per-file provenance block written into the earlier copy is kept
            earlier, fresh = json.loads(target.read_text(encoding="utf-8")), json.loads(text)
            if "lineage" in earlier:   # its keys that the bundle's own block lacks too (the bundle's own win)
                merged = {**fresh, "lineage": {**earlier["lineage"], **fresh.get("lineage", {})}}
                text = json.dumps(merged, indent=2) if merged != fresh else text
                fresh = merged
            if fresh == earlier:   # same content: the earlier copy stays byte for byte
                text = target.read_text(encoding="utf-8")
        (out / "bundles").mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        runs, arts = references(text)
        documents |= {m.split("..")[0].rstrip(".-") for m in PROBE_PATH_RE.findall(text)
                      if (runs_root / m.split("..")[0].rstrip(".-")).is_file() and not probe_reference(m)}
        edges[f"bundle:{bundle.name}"] = sorted([f"run:{r}" for r in runs] + [f"artifact:{a}" for a in arts])
        todo += [("run", r) for r in runs] + [("artifact", a) for a in arts]
    while todo:
        kind, name = todo.pop()
        if (kind, name) in seen:
            continue
        seen.add((kind, name))
        directory = (runs_root if kind == "run" else art_root) / name
        if not directory.is_dir():
            continue
        recs = {k: relative(v, prefixes) for k, v in (run_records(directory) if kind == "run" else records(directory)).items()}
        if kind == "run" and recs:
            for fname, text in recs.items():
                (out / "runs" / name / fname).parent.mkdir(parents=True, exist_ok=True)
                (out / "runs" / name / fname).write_text(text, encoding="utf-8")
        runs, arts = references("\n".join(recs.values()))
        runs.discard(name)
        extra = declared.get(f"{kind}:{name}", [])
        runs |= {e.split(":", 1)[1] for e in extra if e.startswith("run:")}
        arts |= {e.split(":", 1)[1] for e in extra if e.startswith("artifact:")}
        edges[f"{kind}:{name}"] = sorted([f"run:{r}" for r in runs if (runs_root / r).is_dir()]
                                         + [f"artifact:{a}" for a in arts if (art_root / a).is_dir()])
        todo += [("run", r) for r in runs] + [("artifact", a) for a in arts]
    (out / "graph.json").write_text(json.dumps(edges, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    command = "python scripts/export_lineage.py " + " ".join(args.bundles) + (f" --declared {args.declared}" if args.declared else "")
    lines = ["# Lineage of the submission bundles", "",
             f"Generated by `{command}`. Every run and asset directory the bundles depend on,",
             "found from the paths recorded in the bundles' `casmi_bundle.json` and in each run's `config.json` / `stage1.json` /",
             "`selection.json` / `constants.json` / `fits.json` (copied to `runs/<run>/`); `graph.json` holds the edges. Run directories",
             "are named `<stage>_<UTC start time>`; probe runs `probes/<...>/<name>` (any depth: the deepest folder of a recorded path",
             "that holds a record). The producing script is the stage's tracked script, else the record's own `made_by` / `script`."]
    if declared:
        lines += [f"Inputs a run used through intermediate files that were not kept are declared in `{Path(args.declared).name}` and marked * below."]
    lines += ["", "| run | producing script | git commit | direct inputs |", "|---|---|---|---|"]
    files = {name for kind, name in seen if kind == "run" and any((runs_root / name).parent.glob((runs_root / name).name + ".*"))}   # a file, not a run
    missing = sorted(name for kind, name in seen if kind == "run" and not (runs_root / name).is_dir() and name not in files)
    for kind, name in sorted(n for n in seen if n[0] == "run" and (runs_root / n[1]).is_dir()):
        rec = run_records(runs_root / name)
        commit = ""
        for pattern, form in ((r'"git_commit": "([0-9a-f]{7})', "{}"), (r'"script_sha256": "([0-9a-f]{8})', "script sha256 {}...")):
            m = next((m for m in (re.search(pattern, relative(t, prefixes)) for t in rec.values()) if m), None)
            if m:
                commit = form.format(m.group(1))
                break
        marked = set(declared.get(f"run:{name}", []))
        inputs = ", ".join(e.split(":", 1)[1] + ("*" if e in marked else "") for e in edges.get(f"run:{name}", []))
        lines.append(f"| {name} | `{producing_script(name, rec, prefixes)}` | {commit} | {inputs or '—'} |")
    if missing:
        lines += ["", "Named in the records but not kept: " + ", ".join(f"`runs/{name}`" for name in missing) + "."]
    if documents:
        lines += ["", "Files under `runs/probes` named in the bundles' records (registrations and checks; not runs, not copied): "
                  + ", ".join(f"`runs/{name}`" for name in sorted(documents)) + "."]
    lines += ["", "Assets (`artifacts/<kind>/<content hash>`):", ""]
    lines += [f"- `{name}`" for kind, name in sorted(n for n in seen if n[0] == "artifact")]
    for title, text in notes.items():
        lines += ["", f"**{title}**: {text}"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{sum(1 for k, _ in seen if k == 'run')} runs, {sum(1 for k, _ in seen if k == 'artifact')} assets -> {out}")


if __name__ == "__main__":
    main()
