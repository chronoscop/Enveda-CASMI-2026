"""Pinned RDKit environment and official-scorer contract checks.

configure_rdkit installs the scorer's exact RDKit version (attached wheel first, then
PyPI when internet is allowed). metric_self_check runs the official doctests plus
small contract cases; it is not a full-corpus equivalence certification.
"""
from __future__ import annotations

import contextlib
import doctest
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from . import official as official_metric


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _source_sha():
    return hashlib.sha256(Path(official_metric.__file__).read_bytes()).hexdigest()


def configure_rdkit(cfg):
    """Install the scoring version before importing RDKit; never hot-swap it.

    Prefer an attached matching wheel. With Internet enabled, pip may obtain the
    exact release. If another RDKit has already been imported, restart the kernel
    instead of mixing old shared libraries with the new Python package.
    """
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    expected = official_metric.EXPECTED_RDKIT_VERSION
    loaded = sys.modules.get("rdkit")
    if loaded is not None and getattr(loaded, "__version__", None) != expected:
        raise RuntimeError(
            f"RDKit {getattr(loaded, '__version__', 'unknown')} is already imported. "
            "Restart the Kaggle session and run this environment cell before any RDKit import."
        )
    try:
        installed = importlib.metadata.version("rdkit")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    source = "already_installed"
    if installed is None or Version(installed) != Version(expected):
        roots = []
        if cfg.get("rdkit_wheel_dir"):
            roots.append(Path(cfg["rdkit_wheel_dir"]))
        roots.extend([Path("/kaggle/input"), Path("/kaggle/working/wheels")])
        supported = set(sys_tags())
        wheels = []
        for directory in roots:
            if not directory.exists():
                continue
            choices = [directory] if directory.is_file() else directory.rglob("rdkit-*.whl")
            for wheel in choices:
                try:
                    name, version, _, tags = parse_wheel_filename(wheel.name)
                    if name == "rdkit" and version == Version(expected) and tags & supported:
                        wheels.append(wheel)
                except (ValueError, TypeError):
                    continue
        command = [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall"]
        if wheels:
            wheel = sorted(set(wheels), key=str)[0]
            command.extend(["--no-index", str(wheel)])
            source = str(wheel)
        elif cfg.get("allow_internet_install", True):
            command.append(official_metric.RDKIT_REQUIREMENT)
            source = "pypi_pinned_release"
        else:
            raise RuntimeError(
                "Attach a Python-compatible rdkit==2026.3.3 wheel dataset, or enable Internet "
                "and allow_internet_install for this training notebook."
            )
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError(
                "Pinned RDKit installation failed. Attach the correct wheel or enable Internet.\n"
                + result.stdout[-1500:] + "\n" + result.stderr[-2500:]
            )
        importlib.invalidate_caches()
    import rdkit

    if rdkit.__version__ != expected:
        raise RuntimeError(f"RDKit must be {expected}, got {rdkit.__version__}; restart the session.")
    official_metric.install_dependencies()
    return {
        "rdkit_version": rdkit.__version__,
        "rdkit_requirement": official_metric.RDKIT_REQUIREMENT,
        "installation_source": source,
        "official_source_sha256": _source_sha(),
        "python": sys.version,
    }


def metric_self_check(out_dir):
    """Run original doctests plus small contract cases, not corpus certification."""
    from rdkit import __version__ as rdkit_version

    if rdkit_version != official_metric.EXPECTED_RDKIT_VERSION:
        raise RuntimeError("Run configure_rdkit before metric_self_check.")
    report = {
        "scope": "Official v13 doctests and small contract cases; not full-corpus equivalence certification.",
        "rdkit_version": rdkit_version,
        "official_source_sha256": _source_sha(),
        "cases": [],
    }
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        result = doctest.testmod(official_metric, verbose=False)
    report["doctest"] = {"attempted": result.attempted, "failed": result.failed, "output": capture.getvalue()}

    def case(name, answers, guesses, expected=None, error=None, max_rank=25):
        solution = pd.DataFrame(answers, columns=["molecule_id", "smiles"])
        submission = pd.DataFrame(guesses, columns=["molecule_id", "smiles"])
        item = {"name": name, "expected": expected, "expected_error": error}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                actual = official_metric.score(solution, submission, "molecule_id", max_rank=max_rank)
            item.update(actual=float(actual), passed=error is None and bool(np.isclose(actual, expected)))
        except Exception as exc:
            item.update(error=type(exc).__name__, message=str(exc), passed=type(exc).__name__ == error)
        report["cases"].append(item)

    one = [("a", "CCO")]
    case("correct_first", one, [("a", "CCO;CCN")], 1.0)
    case("correct_second", one, [("a", "CCN;CCO")], 0.5)
    case("duplicate_wrong_occupies_rank", one, [("a", "CCN;CCN;CCO")], 1.0 / 3)
    case("invalid_occupies_rank", one, [("a", "not_a_smiles;CCO")], 0.5)
    case("empty_tokens_removed", one, [("a", "; ;CCO;; ")], 1.0)
    case("empty_list_rejected", one, [("a", "; ;")], error="ParticipantVisibleError")
    case("rank_25_included", one, [("a", ";".join(["CCN"] * 24 + ["CCO"]))], 1.0 / 25)
    case("rank_26_rejected", one, [("a", ";".join(["CCN"] * 25 + ["CCO"]))], error="ParticipantVisibleError")
    case("stereochemistry_ignored", [("a", "C[C@H](N)C(=O)O")], [("a", "CC(N)C(=O)O")], 1.0)
    case("tautomer_match", [("a", "CC(=O)C")], [("a", "C=C(O)C")], 1.0)
    case("missing_id_scores_zero", [("a", "CCO"), ("b", "CCN")], [("a", "CCO")], 0.5)
    case("duplicate_id_rejected", one, [("a", "CCO"), ("a", "CCO")], error="ParticipantVisibleError")
    case("unknown_id_does_not_add_denominator", one, [("a", "CCO"), ("extra", "CCN")], 1.0)
    report["passed"] = result.failed == 0 and all(item["passed"] for item in report["cases"])
    _json_write(Path(out_dir) / "metric_self_check.json", report)
    if not report["passed"]:
        raise AssertionError("Official metric contract checks failed; inspect metric_self_check.json.")
    print(f"Official scorer: {result.attempted} doctest steps and {len(report['cases'])} contract cases passed.")
    return report
