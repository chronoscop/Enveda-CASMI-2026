import numpy as np
import pandas as pd
import pytest

from casmi.submission.gated import find_bundle_by_slug, merge_gated


def _frames():
    high = pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["H1", "H2", "H3"]})
    low = pd.DataFrame({"molecule_id": ["c", "a", "b"], "smiles": ["L3", "L1", "L2"]})
    diag = pd.DataFrame({"molecule_id": ["a", "b", "c"], "top1_library_sim": [0.95, 0.8, np.nan]})
    return high, low, diag


def test_merge_takes_the_high_list_at_or_above_the_threshold():
    high, low, diag = _frames()
    merged, take_high = merge_gated(high, low, diag, diag.iloc[::-1], 0.8)
    assert merged.smiles.tolist() == ["H1", "H2", "L3"]          # 0.95 and 0.8 high; no library hit (NaN) low
    assert take_high.tolist() == [True, True, False]


def test_merge_refuses_branches_that_disagree_on_s_star():
    high, low, diag = _frames()
    other = diag.assign(top1_library_sim=[0.95, 0.79, np.nan])
    with pytest.raises(AssertionError):
        merge_gated(high, low, diag, other, 0.8)


def test_bundle_slug_is_matched_as_a_folder(tmp_path):
    for slug in ("casmi-v3-v17", "casmi-v3-v17v"):
        (tmp_path / slug).mkdir()
        (tmp_path / slug / "casmi_bundle.json").write_text("{}")
    assert find_bundle_by_slug("casmi-v3-v17v", tmp_path).name == "casmi-v3-v17v"
    assert find_bundle_by_slug("casmi-v3-v17", tmp_path).name == "casmi-v3-v17"


def test_branch_runs_in_its_own_process(tmp_path):
    """run_branch: the target runs in a child process that imports this casmi package; its manifest comes back."""
    from casmi.submission.gated import run_branch
    (tmp_path / "fake_runner.py").write_text(
        "import json, os\nfrom pathlib import Path\n"
        "def run(bundle, data_dir, out_dir, work_dir, **kwargs):\n"
        "    import casmi\n"
        "    Path(out_dir).mkdir(parents=True, exist_ok=True)\n"
        "    Path(out_dir, 'submission_manifest.json').write_text(json.dumps({'bundle': bundle, 'pid': os.getpid(), 'kwargs': kwargs,\n"
        "        'casmi': casmi.__file__}))\n")
    summary = run_branch("b1", None, tmp_path / "out", tmp_path / "work", {"top_k": 25, "threads": 2}, target="fake_runner:run",
                         extra_path=tmp_path)
    assert summary["bundle"] == "b1" and summary["kwargs"] == {"top_k": 25, "threads": 2}
    assert summary["pid"] != __import__("os").getpid()
    import casmi
    assert summary["casmi"] == casmi.__file__


def test_failed_branch_raises(tmp_path):
    from casmi.submission.gated import run_branch
    (tmp_path / "bad_runner.py").write_text("def run(*a, **k):\n    raise SystemExit(3)\n")
    with pytest.raises(RuntimeError):
        run_branch("b", None, tmp_path / "o", tmp_path / "w", {}, target="bad_runner:run", extra_path=tmp_path)


def test_split_merge_takes_each_branchs_own_molecules():
    from casmi.submission.gated import merge_split
    ids = ["a", "b", "c", "d"]
    high = pd.DataFrame({"molecule_id": ids, "smiles": ["H1", "C", "C", "C"]})
    low = pd.DataFrame({"molecule_id": ids, "smiles": ["C", "L2", "L3", "C"]})
    s_star = pd.DataFrame({"molecule_id": ids, "s_star": [0.95, 0.5, np.nan, 0.1]})
    hd = pd.DataFrame({"molecule_id": ids, "top1_library_sim": [0.95, np.nan, np.nan, np.nan]})
    ld = pd.DataFrame({"molecule_id": ids, "top1_library_sim": [np.nan, 0.5, np.nan, np.nan]})
    merged = merge_split(ids, high, low, ["a"], ["b", "c"], s_star, hd, ld)
    assert merged.smiles.tolist() == ["H1", "L2", "L3", "C"]      # d: ranked by neither branch -> fallback
    with pytest.raises(AssertionError):
        merge_split(ids, high, low, ["a"], ["b", "c"], s_star.assign(s_star=[0.9, 0.5, np.nan, 0.1]), hd, ld)
