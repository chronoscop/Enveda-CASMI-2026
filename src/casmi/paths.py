"""Filesystem layout: data, reusable artifacts and run outputs live under the repo root.

On RunPod the repo is cloned onto the network volume (/workspace/casmi26), so all of
these persist across pods. Override with CASMI_DATA_DIR, CASMI_ARTIFACTS_DIR or
CASMI_RUNS_DIR. Inside a Kaggle notebook competition files are found under /kaggle/input.
"""
from datetime import datetime, timezone
import os
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"


def repo_root():
    """src/casmi/paths.py -> parents[2] is the repository root."""
    return Path(__file__).resolve().parents[2]


def _env(name, default):
    return Path(os.environ.get(name, str(default))).expanduser()


def data_dir():
    """Raw competition files: train.parquet, test.parquet, sample_submission.csv."""
    return _env("CASMI_DATA_DIR", repo_root() / "data" / "raw")


def artifacts_dir():
    """Reusable derived assets: identity maps, catalogs, spectral libraries, caches."""
    return _env("CASMI_ARTIFACTS_DIR", repo_root() / "artifacts")


def runs_dir():
    """One folder per experiment run: config, checkpoints, OOF predictions, reports."""
    return _env("CASMI_RUNS_DIR", repo_root() / "runs")


def new_run_dir(prefix):
    """runs/<prefix>_<UTC second>, created atomically: runs started in the same second (two queues launched
    together on 2026-10-09 shared one directory) get the suffixes _2, _3, ..."""
    base = runs_dir() / f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    base.parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 1000):
        path = base if i == 1 else base.with_name(f"{base.name}_{i}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a new run directory next to {base}")


def competition_file(name, override_dir=None):
    """Locate a competition file: explicit dir, then data_dir(), then /kaggle/input."""
    if override_dir is not None:
        candidate = Path(override_dir) / name
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate
    candidate = data_dir() / name
    if candidate.is_file():
        return candidate
    if KAGGLE_INPUT.is_dir():
        hits = sorted(KAGGLE_INPUT.rglob(name))
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise RuntimeError(f"Several {name} under /kaggle/input; pass the directory explicitly: {hits}")
    raise FileNotFoundError(f"{name} not found in {data_dir()}; download the competition data there (see data/README.md)")
