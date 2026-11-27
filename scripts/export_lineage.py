#!/usr/bin/env python
"""Provenance of submission bundles: every run and asset directory a bundle depends on, found by following the run / artifact
paths recorded in the bundle's casmi_bundle.json and, recursively, in each run's config.json / stage1.json. Copies those records to
docs/lineage/ and writes docs/lineage/README.md (one row per run: producing script, git commit, direct inputs).

    python scripts/export_lineage.py outputs/bundles/casmi-v3-v17v outputs/bundles/casmi-v3-s3t17 ... [--out docs/lineage]
        [--declared docs/lineage/declared.json]

A bundle directory without casmi_bundle.json falls back to its earlier copy in <out>/bundles/<name>.json, and a "lineage" block
(per-file provenance) written into an earlier copy is kept. Runs and assets are read from the runs and artifacts directories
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
RECORDS = ("config.json", "stage1.json", "selection.json", "constants.json")   # constants.json: the TBx-EM constants (runs/probes/tbx_em)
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
          "probes/nn_retest/runs/net_C": "probes/nn_retest (CV pseudo run: oof.parquet = probes/nn_retest/nets/C_s<k>'s oof_f<k>.npy)"}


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


PROBE_RE = re.compile(r"runs/(probes(?:/[A-Za-z0-9_]+){1,3})")


def references(text):
    """Run and asset names in a record. Probe runs at another depth than probes/<group>/<name> (runs/probes/<name>, e.g. a CV veto set;
    runs/probes/<group>/<subgroup>/<name>, e.g. a blend pseudo run) are the deepest prefix of the path that holds a run record; the
    record-less parents RUN_RE reads instead ("probes", "probes/<group>/<subgroup>") are left out."""
    runs = set(RUN_RE.findall(text))
    for match in PROBE_RE.findall(text):
        parts = match.split("/")
        for depth in range(len(parts), 1, -1):
            if records(paths.runs_dir() / "/".join(parts[:depth])):
                runs.add("/".join(parts[:depth]))
                break
    runs = {r for r in runs if r != "probes" and not (r.startswith("probes/") and not records(paths.runs_dir() / r)
                                                      and any(x.startswith(r + "/") for x in runs))}
    return runs, set(ART_RE.findall(text))


def stage_of(name):
    """The stage of a run directory name: <stage>_<UTC start time>[_k]; a probe group's run without its seed (C_s0 -> C)."""
    return re.sub(r"_s\d+$", "", re.sub(r"_\d{8}T\d{6}Z.*", "", name))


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
    edges, todo, seen = {}, [], set()
    for b in args.bundles:
        bundle = Path(b)
        source = bundle / "casmi_bundle.json"
        if not source.is_file():
            source = out / "bundles" / f"{bundle.name}.json"
        text = relative(source.read_text(encoding="utf-8"), prefixes)
        target = out / "bundles" / f"{bundle.name}.json"
        if target.is_file() and source != target:   # a per-file provenance block written into the earlier copy is kept
            earlier, fresh = json.loads(target.read_text(encoding="utf-8")), json.loads(text)
            if "lineage" in earlier and "lineage" not in fresh:
                text = json.dumps({**fresh, "lineage": earlier["lineage"]}, indent=2)
        (out / "bundles").mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        runs, arts = references(text)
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
             "`selection.json` / `constants.json` (copied to `runs/<run>/`); `graph.json` holds the edges. Run directories are named",
             "`<stage>_<UTC start time>`."]
    if declared:
        lines += [f"Inputs a run used through intermediate files that were not kept are declared in `{Path(args.declared).name}` and marked * below."]
    lines += ["", "| run | producing script | git commit | direct inputs |", "|---|---|---|---|"]
    files = {name for kind, name in seen if kind == "run" and any((runs_root / name).parent.glob((runs_root / name).name + ".*"))}   # a file, not a run
    missing = sorted(name for kind, name in seen if kind == "run" and not (runs_root / name).is_dir() and name not in files)
    for kind, name in sorted(n for n in seen if n[0] == "run" and (runs_root / n[1]).is_dir()):
        rec = run_records(runs_root / name)
        commit = ""
        for text in rec.values():
            m = re.search(r'"git_commit": "([0-9a-f]{7})', text)
            if m:
                commit = m.group(1)
                break
        marked = set(declared.get(f"run:{name}", []))
        inputs = ", ".join(e.split(":", 1)[1] + ("*" if e in marked else "") for e in edges.get(f"run:{name}", []))
        lines.append(f"| {name} | `scripts/{SCRIPT.get(stage_of(name), '?')}` | {commit} | {inputs or '—'} |")
    if missing:
        lines += ["", "Named in the records but not kept: " + ", ".join(f"`runs/{name}`" for name in missing) + "."]
    lines += ["", "Assets (`artifacts/<kind>/<content hash>`):", ""]
    lines += [f"- `{name}`" for kind, name in sorted(n for n in seen if n[0] == "artifact")]
    for title, text in notes.items():
        lines += ["", f"**{title}**: {text}"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{sum(1 for k, _ in seen if k == 'run')} runs, {sum(1 for k, _ in seen if k == 'artifact')} assets -> {out}")


if __name__ == "__main__":
    main()
