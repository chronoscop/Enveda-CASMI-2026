"""run_cv.git_state records code that ran without git tracking it, git-ignored files included."""
import importlib.util
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_cv  # noqa: E402


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                   capture_output=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def test_git_state_lists_ignored_code_that_ran(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "scripts").mkdir()
    (root / "scripts" / "tracked_mod.py").write_text("X = 1\n")
    (root / ".gitignore").write_text("/scripts/ignored_mod.py\n/.venv/\n__pycache__/\n")  # loading a module writes its .pyc
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    monkeypatch.setattr(run_cv.paths, "repo_root", lambda: root)
    _load("gs_tracked_mod", root / "scripts" / "tracked_mod.py")
    try:
        clean = run_cv.git_state()
        assert clean["git_dirty"] is False and clean["git_untracked_code"] is None

        (root / "scripts" / "ignored_mod.py").write_text("Y = 2\n")
        (root / ".venv").mkdir()
        (root / ".venv" / "third_party.py").write_text("Z = 3\n")
        _load("gs_ignored_mod", root / "scripts" / "ignored_mod.py")
        _load("gs_third_party", root / ".venv" / "third_party.py")
        state = run_cv.git_state()
        assert state["git_untracked_code"] == ["scripts/ignored_mod.py"]  # the venv is not code of the repository
        assert state["git_dirty"] is True and state["git_diff_sha256"]

        (root / "scripts" / "ignored_mod.py").write_text("Y = 3\n")  # another version of the code: another digest
        assert run_cv.git_state()["git_diff_sha256"] != state["git_diff_sha256"]
    finally:
        for name in ("gs_tracked_mod", "gs_ignored_mod", "gs_third_party"):
            sys.modules.pop(name, None)
