#!/usr/bin/env python
"""Generate the offline Kaggle submission notebook: the casmi package embedded + one run() call.

    python scripts/build_submission.py --bundle outputs/bundles/casmi-v3-m0
        -> build/kaggle_submission.ipynb + build/kernel-metadata.json

kernel-metadata.json attaches the competition data, the bundle dataset (its id is read from the
bundle's dataset-metadata.json), the hosts' rdkit 2026.3.3 wheel dataset and, for bundles with the PubChem
channel, the PubChem block index dataset (--pubchem-dataset), with Internet off, so
`kaggle kernels push -p build` runs it as is. --accelerator NvidiaTeslaT4 attaches a T4 (machine_shape; also pass
`--accelerator NvidiaTeslaT4` to `kaggle kernels push`): M2 and the forward models then run on it in float32
(submission/v3.compute_device falls back to the CPU if CUDA does not work); the M3 ranker always runs on the CPU.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def code_cell(source):
    source = textwrap.dedent(source).strip() + "\n"
    ast.parse(source)
    return {"cell_type": "code", "id": hashlib.sha256(source.encode()).hexdigest()[:12], "metadata": {},
            "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


def markdown_cell(source):
    source = textwrap.dedent(source).strip() + "\n"
    return {"cell_type": "markdown", "id": hashlib.sha256(source.encode()).hexdigest()[:12], "metadata": {},
            "source": source.splitlines(keepends=True)}


def _slug(bundle):
    """The Kaggle dataset slug of a bundle folder (its dataset-metadata.json id after the owner)."""
    return json.loads((Path(bundle) / "dataset-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "build" / "kaggle_submission.ipynb"))
    parser.add_argument("--bundle", help="bundle folder; its dataset-metadata.json id is attached to the kernel")
    parser.add_argument("--kernel-title", default="casmi26 v3 submission")
    parser.add_argument("--rdkit-dataset", default="metric/rdkit-2026-3-3-wheel")
    parser.add_argument("--competition", default="enveda-CASMI26-molecule-id-mass-spectra")
    parser.add_argument("--pubchem-dataset", help="Kaggle dataset with the PubChem block index (bundles with a pubchem block)")
    parser.add_argument("--popularity-dataset", help="Kaggle dataset with the PubChem popularity table (bundles with a popularity block)")
    parser.add_argument("--popularity-split-dataset", help="Kaggle dataset with the popularity split table (bundles with a "
                        "popularity_split block; export_popularity_dataset.py --split-table)")
    parser.add_argument("--popularity-alias-dataset", help="POPKEY (off by default): Kaggle dataset with the popularity alias table "
                        "(scripts/export_popularity_alias.py); the run then takes the max of each candidate's official-key and alias-key "
                        "counts (casmi.submission.v3.run(popularity_alias=...)). Needs --popularity-alias-dir")
    parser.add_argument("--popularity-alias-dir", help="the local folder of that dataset: its manifest key and the table's SHA256 go into "
                        "the notebook, which checks them")
    parser.add_argument("--accelerator", default="none", choices=["none", "NvidiaTeslaT4"],
                        help="Kaggle machine shape; T4 runs M2 and the forward models on the GPU")
    parser.add_argument("--probe", help="leaderboard probe (an experiment, never a final submission; "
                        'JSON passed to run(probe=...), e.g. {"statistic": "world", "threshold": 25}; '
                        "give the probe its own --kernel-title and --out")
    parser.add_argument("--gated-low", help="query-gated submission (casmi.submission.gated, 2026-10-19): this bundle ranks the "
                        "molecules whose M1 best library similarity is below --gate, --bundle the others; both are attached")
    parser.add_argument("--gate", type=float, default=0.8)
    parser.add_argument("--docker-image", help="pin the kernel's Docker image (kernel-metadata docker_image, e.g. "
                        "gcr.io/kaggle-private-byod/python@sha256:<digest>): a kernel version otherwise runs on whatever image the "
                        "server picks, which can be another version's pin (2026-11-07: versions 24-26 were pinned to a Python 3.12 image)")
    parser.add_argument("--xenc-dataset", help="XENC (TUNE registration R20 supplements 5 / 7; off by default): Kaggle dataset with the XENC "
                        "overlay (scripts/probes/xenc_deploy/derive_xenc_overlay.py); run(xenc=...) re-orders the S lists' top K before the "
                        "gate. Needs --xenc-dir")
    parser.add_argument("--xenc-dir", help="the local folder of that dataset: the SHA256 of its xenc_spec.json goes into the notebook, which "
                        "finds the attached overlay by it")
    parser.add_argument("--code-dataset", default=None,
                        help="load the casmi package from this Kaggle dataset (owner/slug; its casmi/ folder = this src/casmi) instead of embedding it; the notebook checks the same package SHA256 (Kaggle refuses notebook sources of 1 MB or more)")
    parser.add_argument("--smoke-gate-closed", action="store_true",
                        help="the smoke-only diagnostic switch (default off: the gate open): run(smoke_gate_closed=True) closes the class-1 "
                             "gate in smoke runs only (the Kaggle commit run on the placeholder test), so the smoke molecules take the S arm "
                             "(+ XENC); the scoring rerun (not a smoke) keeps the bundle's threshold")
    args = parser.parse_args()
    if args.gated_low and args.probe:
        parser.error("--gated-low and --probe are separate notebooks")
    if bool(args.xenc_dataset) != bool(args.xenc_dir):
        parser.error("--xenc-dataset and --xenc-dir go together")
    if (args.xenc_dataset or args.smoke_gate_closed) and args.gated_low:
        parser.error("XENC and the gate-closed switch are defined on the v3.run notebook only")
    xenc_arg = ""   # run()'s extra arguments for XENC and the gate-closed switch (none by default: the notebook as before)
    if args.xenc_dir:
        spec = Path(args.xenc_dir) / "xenc_spec.json"
        if json.loads(spec.read_text(encoding="utf-8")).get("standin"):
            parser.error(f"{spec}: a stand-in overlay (wiring smokes only) never goes into a notebook")
        xenc_arg += f", xenc={{'spec_sha256': {hashlib.sha256(spec.read_bytes()).hexdigest()!r}}}"
    if args.smoke_gate_closed:
        xenc_arg += ", smoke_gate_closed=True"
    alias = ""   # the run's extra argument (none without --popularity-alias-dataset: the notebook is the one built before POPKEY)
    if bool(args.popularity_alias_dataset) != bool(args.popularity_alias_dir):
        parser.error("--popularity-alias-dataset and --popularity-alias-dir go together")
    if args.popularity_alias_dir:
        manifest = json.loads((Path(args.popularity_alias_dir) / "manifest.json").read_text(encoding="utf-8"))
        table = Path(args.popularity_alias_dir) / manifest["file"]
        if manifest.get("kind") != "popularity_alias" or hashlib.sha256(table.read_bytes()).hexdigest() != manifest["sha256"]:
            parser.error(f"{args.popularity_alias_dir} is not a finished popularity alias folder (kind / SHA256)")
        alias = f", popularity_alias={{'key': {manifest['key']!r}, 'sha256': {manifest['sha256']!r}}}"
    package = ROOT / "src" / "casmi"
    sources = {str(p.relative_to(package)).replace("\\", "/"): p.read_text(encoding="utf-8")
               for p in sorted(package.rglob("*.py"))}
    for text in sources.values():
        ast.parse(text)
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    cells = [
        markdown_cell("""
        # CASMI 2026 submission (generated by scripts/build_submission.py)

        Inputs: competition data, the casmi bundle dataset, an `rdkit==2026.3.3` wheel dataset.
        Settings: Internet off. Run All, check the printed validation, then Submit.
        """),
        code_cell("""
        BUNDLE_DIR = None   # None = find casmi_bundle.json under /kaggle/input
        DATA_DIR = None     # None = find train.parquet + test.parquet under /kaggle/input
        """),
        code_cell("""
        import importlib.util, sys
        missing = [name for name in ("numba", "pyarrow", "pandas", "numpy", "torch", "lightgbm") if importlib.util.find_spec(name) is None]
        assert not missing, f"Missing packages in this image: {missing}"
        import lightgbm, numba, numpy, pandas, torch
        print(sys.version, "| numba", numba.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__,
              "| torch", torch.__version__, "| lightgbm", lightgbm.__version__)
        """),
        code_cell(f"""
        # The casmi package from the code dataset {args.code_dataset} (its casmi/ folder), checked against this notebook's fingerprint
        import hashlib, json, shutil, sys
        from pathlib import Path
        CODE = next(p for p in Path("/kaggle/input").rglob("{args.code_dataset.split('/')[1]}") if (p / "casmi" / "__init__.py").is_file()) / "casmi"
        PKG = Path("/kaggle/working/_casmi_pkg")
        shutil.copytree(CODE, PKG / "casmi", dirs_exist_ok=True)
        SOURCES = {{str(p.relative_to(PKG / "casmi")): p.read_text(encoding="utf-8") for p in sorted((PKG / "casmi").rglob("*.py"))}}
        assert hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() == {digest!r}, "the code dataset is not the verified casmi package"
        sys.path.insert(0, str(PKG))
        print(len(SOURCES), "casmi modules from", CODE)
        """) if args.code_dataset else code_cell(f"""
        import hashlib, json, sys
        from pathlib import Path
        SOURCES = {sources!r}
        assert hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() == {digest!r}
        PKG = Path("/kaggle/working/_casmi_pkg")
        for relative, text in SOURCES.items():
            path = PKG / "casmi" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        sys.path.insert(0, str(PKG))
        """),
        code_cell(f"""
        from casmi.submission.gated import run_gated
        SUMMARY = run_gated(high_slug={_slug(args.bundle)!r}, low_slug={_slug(args.gated_low)!r}, data_dir=DATA_DIR, threshold={args.gate!r}{alias})
        SUMMARY
        """) if args.gated_low else code_cell(f"""
        from casmi.submission.v3 import run
        SUMMARY = run(BUNDLE_DIR, DATA_DIR{", probe=" + repr(json.loads(args.probe)) if args.probe else ""}{alias}{xenc_arg})
        SUMMARY
        """),
    ]
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
        "kaggle": {"accelerator": "none" if args.accelerator == "none" else "nvidiaTeslaT4", "isInternetEnabled": False,
                   "language": "python", "sourceType": "notebook"},
        "casmi": {"package_sha256": digest, "modules": len(sources), "entry": "casmi.submission.v3.run"}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {out}: {len(sources)} embedded modules, package sha256 {digest[:12]}")
    if args.bundle:
        bundle_id = json.loads((Path(args.bundle) / "dataset-metadata.json").read_text(encoding="utf-8"))["id"]
        datasets = [bundle_id, args.rdkit_dataset]
        if args.gated_low:   # the second bundle (its PubChem / popularity datasets are the first one's: checked)
            low = json.loads((Path(args.gated_low) / "casmi_bundle.json").read_text(encoding="utf-8"))
            high = json.loads((Path(args.bundle) / "casmi_bundle.json").read_text(encoding="utf-8"))
            if {k for k in ("pubchem", "popularity", "popularity_split") if k in low} - {k for k in ("pubchem", "popularity", "popularity_split") if k in high}:
                raise SystemExit("--gated-low uses a PubChem / popularity block that --bundle does not")
            datasets.insert(1, json.loads((Path(args.gated_low) / "dataset-metadata.json").read_text(encoding="utf-8"))["id"])
        if "pubchem" in json.loads((Path(args.bundle) / "casmi_bundle.json").read_text(encoding="utf-8")):
            if not args.pubchem_dataset:
                raise SystemExit("The bundle uses the PubChem channel: pass --pubchem-dataset <owner>/<slug>")
            datasets.append(args.pubchem_dataset)
        if "popularity" in json.loads((Path(args.bundle) / "casmi_bundle.json").read_text(encoding="utf-8")):
            if not args.popularity_dataset:
                raise SystemExit("The bundle uses PubChem popularity: pass --popularity-dataset <owner>/<slug>")
            datasets.append(args.popularity_dataset)
        if "popularity_split" in json.loads((Path(args.bundle) / "casmi_bundle.json").read_text(encoding="utf-8")):
            if not args.popularity_split_dataset:
                raise SystemExit("The bundle uses the popularity split table: pass --popularity-split-dataset <owner>/<slug>")
            datasets.append(args.popularity_split_dataset)
        if args.popularity_alias_dataset:
            datasets.append(args.popularity_alias_dataset)
        if args.xenc_dataset:
            datasets.append(args.xenc_dataset)
        if args.code_dataset:
            datasets.append(args.code_dataset)
        owner = bundle_id.split("/")[0]
        slug = "-".join(args.kernel_title.lower().split())
        metadata = {"id": f"{owner}/{slug}", "title": args.kernel_title, "code_file": out.name, "language": "python",
                    "kernel_type": "notebook", "is_private": True, "enable_gpu": args.accelerator != "none", "enable_tpu": False,
                    "enable_internet": False, "dataset_sources": datasets,
                    "competition_sources": [args.competition], "kernel_sources": [], "model_sources": []}
        if args.accelerator != "none":
            metadata["machine_shape"] = args.accelerator
        if args.docker_image:
            metadata["docker_image"] = args.docker_image
        (out.parent / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out.parent / 'kernel-metadata.json'}: kernel {metadata['id']}, inputs {metadata['dataset_sources']}, "
              f"accelerator {args.accelerator}, image {args.docker_image or 'server default'}")


if __name__ == "__main__":
    main()
