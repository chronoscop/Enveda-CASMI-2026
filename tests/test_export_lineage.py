"""scripts/export_lineage.py: run references under runs/probes at any depth (S_g / S_g5 finals), nested runs/ folders, documents,
intermediates that were not kept, and the README / graph of a small bundle."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_lineage.py"


@pytest.fixture()
def lineage(tmp_path, monkeypatch):
    runs, arts = tmp_path / "runs", tmp_path / "artifacts"
    monkeypatch.setenv("CASMI_RUNS_DIR", str(runs))
    monkeypatch.setenv("CASMI_ARTIFACTS_DIR", str(arts))
    spec = importlib.util.spec_from_file_location("export_lineage_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(name, record):
        (runs / name).mkdir(parents=True, exist_ok=True)
        (runs / name / "config.json").write_text(json.dumps(record))
    run("m1_20261011T042236Z", {"git_commit": "aaaaaaa1"})
    run("fwd_20261203T182200Z", {"m1_run": "runs/m1_20261011T042236Z", "git_commit": "bbbbbbb2"})
    run("probes/deploy5/ff_final/runs/ffwd_20261207T192901Z", {"m1_run": "runs/m1_20261011T042236Z", "git_commit": "ccccccc3"})
    run("probes/deploy5/finals5/trees/hot_base_s0", {"m1_run": "runs/m1_20261011T042236Z", "git_commit": "ddddddd4",
                                                     "hot_runs": ["runs/probes/ffadd/s2/hot85/m3_20261025T063530Z"],
                                                     "dumps": {"0": ["runs/probes/gnnlong/5fold/s2/inputs/base_f0/inputs.parquet"]}})
    (runs / "probes/deploy5/finals5/trees/hot_base_s0/fits.json").write_text(json.dumps({"final": {"best_iteration": 1}}))
    run("probes/ffadd/s2/hot85/m3_20261025T063530Z", {"git_commit": "eeeeeee5"})
    run("probes/ffadd/s2/ffl24_cv", {"models": {"1": "runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z"},
                                     "made_by": "scripts/probes/ffadd/s2_ffl_cv.py --stage assemble", "git_commit": "fffffff6"})
    (runs / "probes/gnnlong/5fold/s2/inputs").mkdir(parents=True)
    (runs / "probes/ffadd/registration.md").write_text("registration")
    run("probes/hot_c/hot_C_s0", {"git_commit": "0000007a"})
    return module, runs, tmp_path


def test_references(lineage):
    module, runs, _ = lineage
    text = json.dumps({"a": "runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z/best.pt",
                       "b": "runs/probes/deploy5/finals5/trees/hot_base_s0/final.txt", "c": "runs/probes/deploy5/finals5",
                       "d": "runs/probes/ffadd/registration.md", "e": "runs/fwd_20261203T182200Z/best.pt",
                       "f": "runs/probes/gnnlong/5fold/s2/inputs/base_f0/inputs.parquet", "g": "runs/probes/hot_c/hot_C_s0..2",
                       "h": "artifacts/binned/394d5b4a3af8a385"})
    found, assets = module.references(text)
    assert found == {"probes/deploy5/ff_final/runs/ffwd_20261207T192901Z", "probes/deploy5/finals5/trees/hot_base_s0",
                     "fwd_20261203T182200Z", "probes/gnnlong/5fold/s2/inputs/base_f0", "probes/hot_c/hot_C_s0"}
    assert assets == {"binned/394d5b4a3af8a385"}
    # the nested "runs/" of a probe path is not a top-level run; a group folder or a document names no run
    assert "ffwd_20261207T192901Z" not in found and "probes/deploy5/finals5" not in found
    assert module.probe_reference("probes/ffadd/registration.md") is None
    # a not-kept intermediate at the legacy depth keeps the legacy name
    assert module.probe_reference("probes/m2_arms/C_f1/model.pt") == "probes/m2_arms/C_f1"


def test_export(lineage, monkeypatch):
    module, runs, tmp = lineage
    bundle = tmp / "bundles" / "casmi-v3-test-g5"
    bundle.mkdir(parents=True)
    (bundle / "casmi_bundle.json").write_text(json.dumps({"gnnlong": {
        "forwards": [{"run": str(runs / "fwd_20261203T182200Z")},
                     {"run": "runs/probes/deploy5/ff_final/runs/ffwd_20261207T192901Z"}],
        "m3": {"runs": ["runs/probes/deploy5/finals5/trees/hot_base_s0"]},
        "registration": {"r": {"file": str(runs / "probes/ffadd/registration.md")}}}}))
    declared = tmp / "declared.json"
    declared.write_text(json.dumps({"run:probes/deploy5/finals5/trees/hot_base_s0": ["run:probes/ffadd/s2/ffl24_cv"],
                                    "_notes": {"S_g5": "test note"}}))
    out = tmp / "lineage"
    monkeypatch.setattr("sys.argv", ["export_lineage.py", str(bundle), "--out", str(out), "--declared", str(declared)])
    module.main()
    graph = json.loads((out / "graph.json").read_text())
    final = "run:probes/deploy5/finals5/trees/hot_base_s0"
    assert set(graph["bundle:casmi-v3-test-g5"]) == {"run:fwd_20261203T182200Z", final,
                                                      "run:probes/deploy5/ff_final/runs/ffwd_20261207T192901Z"}
    assert set(graph[final]) == {"run:m1_20261011T042236Z", "run:probes/ffadd/s2/hot85/m3_20261025T063530Z",
                                 "run:probes/ffadd/s2/ffl24_cv"}
    assert graph["run:probes/ffadd/s2/ffl24_cv"] == ["run:probes/deploy5/ff_final/runs/ffwd_20261207T192901Z"]
    assert (out / "runs/probes/deploy5/finals5/trees/hot_base_s0/fits.json").is_file()
    assert not (out / "runs/probes/deploy5/finals5/trees/hot_base_s0/final.txt").exists()
    readme = (out / "README.md").read_text()
    rows = {line.split("|")[1].strip(): line for line in readme.splitlines() if line.startswith("| ") and not line.startswith("| run ")}
    assert "`scripts/train_fragforward.py` | ccccccc |" in rows["probes/deploy5/ff_final/runs/ffwd_20261207T192901Z"]
    assert "train_c_rankers.py --config hot --arm base" in rows["probes/deploy5/finals5/trees/hot_base_s0"]
    assert "probes/ffadd/s2/ffl24_cv*" in rows["probes/deploy5/finals5/trees/hot_base_s0"]
    assert "`scripts/probes/ffadd/s2_ffl_cv.py --stage assemble` | fffffff |" in rows["probes/ffadd/s2/ffl24_cv"]
    assert "`runs/probes/gnnlong/5fold/s2/inputs/base_f0`" in readme   # named, not kept
    assert "`runs/probes/ffadd/registration.md`" in readme             # a document named by the bundle
    assert "**S_g5**: test note" in readme
