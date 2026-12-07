"""deploy5 review fixes (runs/probes/deploy5/review.md items 1 and 2): the FF-L24 final's recipe / selection gate
(scripts/probes/deploy5/ff_final_check.py), its record as a gate of the external reading (ext_read_g5.py: ff_final_record, ffwdl_pin,
refusals) and as the ffwdl pin of the bundle check (bundle_check_g5.py: slot_pins), and the NNRREG ride-along keys of the finals check
(finals_check_g5.py). Synthetic files in tmp_path only; CPU."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

D5 = Path(__file__).resolve().parents[1] / "scripts" / "probes" / "deploy5"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"deploy5_{name}", D5 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FC = _load("ff_final_check")
ER = _load("ext_read_g5")
BC = _load("bundle_check_g5")
FN = _load("finals_check_g5")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


ARCH = {"encoder": "fragfwd", "support": "v1", "n_extra": 38, "dim": 8, "layers": 2, "frag_dim": 4, "hidden": 8, "dropout": 0.1,
        "null_prior": 0.45, "null_tau": 0.05, "context": 0, "inducing": 16, "weight_power": 1.0}
CONFIG = {"annot": "runs/annot", "fold": 0, "lr": 0.001, "epochs": 24, "support": "v1", "all_structures": False, "max_steps": 0,
          "seed": 1234, "git_commit": "5b4597055dfe31773ea4cfddfdc993d6347b980d", "git_dirty": True, "git_diff_sha256": "x"}


def _history(dev, untrained=0.45):
    h = [{"epoch": -1, "dev_nll": 6.0, "dev_null": 0.48, "dev_null_by_lib": {"gnps": 0.5}, "dev_mrr": untrained}]
    h += [{"epoch": e, "train_nll": 3.0 - 0.01 * e, "dev_nll": 3.2, "dev_null": 0.43, "dev_null_by_lib": {"gnps": 0.5}, "dev_mrr": v,
           "seconds": 280.0} for e, v in enumerate(dev)]
    return h


def _run(path, config, history, epoch, model=None, arch=None, last=True):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "history.json").write_text(json.dumps(history))
    model = model if model is not None else {"w": torch.ones(3), "b": torch.zeros(2)}
    torch.save({"model": model, "epoch": epoch, **(arch or ARCH)}, path / "best.pt")
    if last:
        best = max(e["dev_mrr"] for e in history if e["epoch"] >= 0)
        torch.save({"model": model, "history": history, "best": best, "step": 10, "epoch": history[-1]["epoch"]}, path / "last.pt")
    return path


@pytest.fixture
def recipe(tmp_path):
    dev = [0.78 + 0.002 * e for e in range(19)] + [0.80, 0.81, 0.80, 0.80, 0.80]
    return _run(tmp_path / "recipe", CONFIG, _history(dev), 20, model={"w": torch.zeros(3), "b": torch.zeros(2)}, last=False)


DEV24 = [0.78 + 0.002 * e for e in range(19)] + [0.80, 0.83, 0.82, 0.83, 0.81]   # first maximum: epoch 20 (a tie at 22)


def _final(tmp_path, **kw):
    cfg = dict(CONFIG, fold=-1, git_dirty=False, git_diff_sha256="y")
    cfg.update(kw.pop("config", {}))
    hist = kw.pop("history", _history(DEV24))
    return _run(tmp_path / "final", cfg, hist, kw.pop("epoch", 20), **kw)


def _stops(rec):
    return [s for s in rec["stop"] if s != FC.RECIPE_CHECK]


def test_ff_final_check_passes_a_conforming_final_except_the_registered_recipe(tmp_path, recipe):
    rec = FC.check(_final(tmp_path), smoke=False, recipe=recipe)
    assert rec["stop"] == [FC.RECIPE_CHECK]                        # a synthetic recipe never passes the registered-recipe check
    assert rec["first_max_dev_epoch"] == 20 and rec["best_pt_epoch"] == 20 and rec["max_dev_mrr"] == pytest.approx(0.83)
    assert rec["best_pt_sha256"] == _sha(tmp_path / "final" / "best.pt") and rec["kind"] == "ff_final_check"
    assert rec["config_differences_vs_recipe"] == {"fold": [0, -1]}


def test_ff_final_check_first_maximum_rule():
    assert FC.first_best_epoch(_history([0.5, 0.7, 0.7, 0.6])) == (1, 0.7)
    assert FC.first_best_epoch(_history([])) == (None, None)


@pytest.mark.parametrize("change, failing", [
    ({"config": {"fold": 0}}, "config: fold = -1"),
    ({"config": {"all_structures": True}}, "config: all_structures = false"),
    ({"config": {"lr": 0.002}}, "config: only fold (and the git fields) differ from the recipe"),
    ({"config": {"git_commit": "0" * 40}}, "config: git_commit = the recipe's (main 5b45970)"),
    ({"epoch": 22}, "best.pt: epoch = the first maximum of dev_mrr"),
    ({"history": _history(DEV24[:23])}, "history: the untrained record, then epochs 0..23 once and in order"),
    ({"history": _history(DEV24[:10] + [float("nan")] + DEV24[11:])}, "history: every number of every record finite"),
    ({"arch": dict(ARCH, support="v2")}, "best.pt: encoder fragfwd, support v1"),
    ({"arch": dict(ARCH, dim=16)}, "best.pt: architecture = the recipe's fold-0 model's"),
    ({"model": {"w": torch.tensor([1.0, math.inf, 0.0]), "b": torch.zeros(2)}},
     "best.pt: the recipe model's parameter names and shapes, every weight finite"),
])
def test_ff_final_check_stops(tmp_path, recipe, change, failing):
    rec = FC.check(_final(tmp_path, **change), smoke=False, recipe=recipe)
    assert failing in rec["stop"] and not rec["pass"]


def test_ff_final_check_last_pt_must_match(tmp_path, recipe):
    run = _final(tmp_path)
    st = torch.load(run / "last.pt", weights_only=False)
    st["history"] = st["history"][:-1]
    torch.save(st, run / "last.pt")
    assert "last.pt: history = history.json, best = the largest dev_mrr" in FC.check(run, smoke=False, recipe=recipe)["stop"]


def test_ff_final_check_smoke(tmp_path, recipe):
    run = _final(tmp_path, config={"max_steps": 40}, history=_history([0.6]), epoch=0)
    assert _stops(FC.check(run, smoke=True, recipe=recipe)) == []
    assert "config: only fold (and the git fields) differ from the recipe" in FC.check(run, smoke=False, recipe=recipe)["stop"]


def _record(tmp_path, **kw):
    run = tmp_path / "ffrun"
    run.mkdir(exist_ok=True)
    (run / "best.pt").write_bytes(b"final weights")
    rec = {"kind": "ff_final_check", "pass": True, "stop": [], "smoke": False, "checks": {"a": True, "b": True}, "run": str(run),
           "recipe_config_sha256": ER.FF_RECIPE_CONFIG_SHA, "recipe_best_pt_sha256": ER.FF_RECIPE_BEST_SHA,
           "best_pt_sha256": _sha(run / "best.pt"), "best_pt_epoch": 19}
    rec.update(kw)
    p = tmp_path / f"ff_check_{len(list(tmp_path.glob('ff_check_*')))}.json"
    p.write_text(json.dumps(rec))
    return p, rec["best_pt_sha256"]


@pytest.mark.parametrize("mod", [ER, BC])
def test_ff_final_record(tmp_path, mod):
    p, _ = _record(tmp_path)
    assert mod.ff_final_record(p)[0] == []
    assert mod.ff_final_record(_record(tmp_path, smoke=True)[0])[0] == ["not a smoke"]
    assert mod.ff_final_record(_record(tmp_path, checks={"a": True, "b": False})[0])[0] == ["every check true"]
    assert mod.ff_final_record(_record(tmp_path, recipe_best_pt_sha256="0" * 64)[0])[0] == ["the registered recipe"]
    assert mod.ff_final_record(_record(tmp_path, best_pt_sha256="1" * 64)[0])[0] == ["best.pt still the checked file"]
    assert "pass" in mod.ff_final_record(_record(tmp_path, **{"pass": False, "stop": ["x"]})[0])[0]


def _bundle(tmp_path, name, payload):
    b = tmp_path / name
    b.mkdir()
    (b / "gl_ffwdl_best.pt").write_bytes(payload)
    block = {"forwards": [{"prefix": "gfwd", "mode": "replace", "reference": "forward2", "weights": "gl_gfwd_best.pt"},
                          {"prefix": "ffwdl", "mode": "add", "reference": "forward3", "kind": "fragfwd", "weights": "gl_ffwdl_best.pt"}],
             "sha256": {"gl_ffwdl_best.pt": _sha(b / "gl_ffwdl_best.pt")}}
    (b / "casmi_bundle.json").write_text(json.dumps({"gnnlong": block}))
    return b


def _runs(tmp_path, bundle, name="G5T"):
    runs = tmp_path / "ext"
    runs.mkdir(exist_ok=True)
    for b in list(ER.BATCHES) + ["myco"]:
        (runs / f"run_{name}_{b}.json").write_text(json.dumps({"bundle": str(bundle)}))
    return runs


def _args(tmp_path, runs, gates, name="G5T"):
    go = tmp_path / "GO"
    go.write_text("go")
    reg = tmp_path / "registration.md"
    reg.write_text(f"appendix: ext_read_g5.py {_sha(ER.__file__)}\n")
    (tmp_path / "registration.sha256").write_text(f"{_sha(reg)}  registration.md\n")
    return SimpleNamespace(go=str(go), registration=str(reg), gates=",".join(str(g) for g in gates), runs=str(runs), name=name)


def test_ext_read_g5_refusals_need_the_ff_final_check_and_its_pin(tmp_path):
    rec, digest = _record(tmp_path)
    ok_gate = tmp_path / "finals_check.json"
    ok_gate.write_text(json.dumps({"pass": True}))
    good = _bundle(tmp_path, "bundle_good", b"final weights")
    pre = ER.refusals(_args(tmp_path, _runs(tmp_path, good), [ok_gate, rec]), [tmp_path / "absent.json"])
    assert pre["ff_final_check"]["best_pt_sha256"] == digest
    assert all(v["equal"] for v in pre["ffwdl_pin"].values()) and len(pre["ffwdl_pin"]) == 5
    with pytest.raises(SystemExit, match="FF-L24 final check"):           # no check record among the gates
        ER.refusals(_args(tmp_path, _runs(tmp_path, good), [ok_gate]), [])
    smoke, _ = _record(tmp_path, smoke=True)
    with pytest.raises(SystemExit, match="did not pass"):                  # a smoke record is no gate
        ER.refusals(_args(tmp_path, _runs(tmp_path, good), [ok_gate, smoke]), [])
    other = _bundle(tmp_path, "bundle_other", b"another model")
    with pytest.raises(SystemExit, match="not the checked FF-L24 final"):  # the runs' ffwdl slot is not the checked final
        ER.refusals(_args(tmp_path, _runs(tmp_path, other), [ok_gate, rec]), [])


def test_bundle_check_slot_pins(tmp_path):
    rec, digest = _record(tmp_path)
    slots = [{"prefix": "gfwd", "weights": "gl_gfwd_best.pt"}, {"prefix": "ffwdl", "kind": "fragfwd", "weights": "gl_ffwdl_best.pt"}]
    files = {"gl_gfwd_best.pt": {"sha256": "a" * 64}, "gl_ffwdl_best.pt": {"sha256": digest}}
    out, stop = BC.slot_pins(["gfwd=" + "a" * 64, f"ffwdl=@{rec}"], slots, files, None, False)
    assert stop == [] and out["ffwdl"]["best_pt_sha256"] == digest
    _, stop = BC.slot_pins(["gfwd=" + "a" * 64, f"ffwdl={digest}"], slots, files, None, False)
    assert len(stop) == 1 and "must be pinned by its check" in stop[0]          # a plain SHA256 is not enough for the FF final
    _, stop = BC.slot_pins([f"ffwdl={digest}"], slots, files, "path test only", True)
    assert stop == []                                                          # a stand-in may pin by SHA256
    smoke, _ = _record(tmp_path, smoke=True)
    _, stop = BC.slot_pins([f"ffwdl=@{smoke}"], slots, files, None, False)
    assert any("does not pin it" in s for s in stop) and any("must be pinned" in s for s in stop)
    files["gl_ffwdl_best.pt"]["sha256"] = "b" * 64
    _, stop = BC.slot_pins([f"ffwdl=@{rec}"], slots, files, None, False)
    assert stop == [f"slot ffwdl: weights are not the pinned {digest[:16]}..."]


def _net_dirs(tmp_path, final_extra, fold_extra):
    feats = [f"f{i}" for i in range(4)]
    base = {"table": "C", "seed": 0, "hidden": 256, "dropout": 0.1, "lr": 0.001, "epochs": 24, "features": feats, "hot_runs": ["h85"],
            "dumps": ["c0", "c1"], "git_commit": "x"}
    sg_cfg = dict(base, features=feats[:3], hot_runs=["h79"])
    recs = [{"epoch": e, "train_loss": 1.0, "dev_mrr": 0.5 + 0.001 * e} for e in range(24)]
    hist = {"final": {"records": recs, "best_epoch": 23, "best_dev": recs[-1]["dev_mrr"], "train_queries": 10, "dev_queries": 5}}
    blob = {"flag_columns": [1], "features": feats, "hidden": 256, "dropout": 0.1, "extra": {"best_epoch": 23}}
    for d, cfg, b in ((tmp_path / "finals/nets/C_s0", dict(base, **final_extra), blob), (tmp_path / "records/nets/C_s0", dict(base, **fold_extra), None),
                      (tmp_path / "sg/nets/C_s0", sg_cfg, dict(blob, features=feats[:3]))):
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg))
        if b is not None:
            (d / "history.json").write_text(json.dumps(hist))
            torch.save(b, d / "final.pt")
    return feats


# deploy5 recheck S6-2 (fix2): the ride-along keys come from the network recipe (S_g6's nets_recipe.json; R1 / R4 here) with the recipe's
# values, not from whatever keys the configs share; without a recipe (S_g5, R0) weight_decay / ema_decay stop like any other key
@pytest.mark.parametrize("final_extra, fold_extra, recipe, ok", [
    ({}, {}, None, True),
    ({"weight_decay": 1e-4, "ema_decay": 0.999}, {"weight_decay": 1e-4, "ema_decay": 0.999}, "R4", True),   # NNRREG ride-along
    ({"weight_decay": 0.01, "ema_decay": 0.0}, {"weight_decay": 0.01, "ema_decay": 0.0}, "R1", True),
    ({"weight_decay": 0.01, "ema_decay": 0.0}, {"weight_decay": 0.01, "ema_decay": 0.0}, None, False),      # no recipe given
    ({"weight_decay": 0.05, "ema_decay": 0.0}, {"weight_decay": 0.05, "ema_decay": 0.0}, "R1", False),      # not the recipe's value
    ({"weight_decay": 0.01, "ema_decay": 0.0}, {}, "R1", False),                                            # not in the fold record
    ({"weight_decay": 0.01, "ema_decay": 0.0}, {"weight_decay": 0.05, "ema_decay": 0.0}, "R1", False),      # differs from the fold record
    ({"lr": 0.002}, {"lr": 0.002}, "R1", False),                                                            # other keys still stop
])
def test_finals_check_ride_along_keys(tmp_path, monkeypatch, final_extra, fold_extra, recipe, ok):
    monkeypatch.setattr(FN, "SG_FINALS", tmp_path / "sg")
    feats = _net_dirs(tmp_path, final_extra, fold_extra)
    stop = []
    values = {} if recipe is None else {**FN.NNRREG_KEYS, **FN.NETS_RECIPES[recipe]}
    r = FN.check_net(tmp_path / "finals", tmp_path / "records", "C_s0", stop, feats, 24, False, {}, values)
    assert (stop == []) is ok, stop
    if ok:
        assert r["ride_along_keys_equal_fold_run"] == {k: v for k, v in final_extra.items() if k in values}
