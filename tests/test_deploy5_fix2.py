"""deploy5 recheck fixes for S_g6 (runs/probes/deploy5/recheck_fix1.md S6-1, S6-2, S6-3, N5; TUNE registration appendix R8 supplement 1):
ext_read_g6.py's A' stop statistic and noise floor (S6-1) and its FF-L24 final gate / ffwdl pin (S6-3), finals_check_g5.py's network
recipe ride-along (S6-2), world_g6.py's pure checks (N5, the reading / tables it reproduces, the refusals). Synthetic files in tmp_path
only; CPU."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

D5 = Path(__file__).resolve().parents[1] / "scripts" / "probes" / "deploy5"
SG6 = Path("/root/wt-sg6/scripts/probes/sg6")
TUNE_REG = Path("/root/Enveda-CASMI-2026/runs/probes/tune1206/registration.md")


def _load(name):
    env = dict(os.environ)
    spec = importlib.util.spec_from_file_location(f"deploy5_fix2_{name}", D5 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.environ.clear()
    os.environ.update(env)          # world_g6 sets the BLAS thread variables at import
    return mod


FN = _load("finals_check_g5")
E6 = _load("ext_read_g6")
W6 = _load("world_g6")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------
# S6-2: finals_check_g5.py, the network recipe that rides along
S6_RECIPES = {   # s6_train.sh's --nets-recipe table (sg6 c89db27): trainer, arguments
    "R0": ("scripts/train_nn_rankers.py", "--epochs 24"),
    "R1": ("/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py", "--epochs 24 --weight-decay 0.01"),
    "R2": ("/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py", "--epochs 24 --dropout 0.3"),
    "R3": ("/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py", "--epochs 24 --hidden 1024 --dropout 0.3"),
    "R4": ("/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py", "--epochs 24 --ema-decay 0.999"),
    "R5": ("/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py",
           "--epochs 36 --hidden 1024 --dropout 0.3 --weight-decay 0.01 --ema-decay 0.999")}
WANT = {"R0": {}, "R1": {"weight_decay": 0.01, "ema_decay": 0.0}, "R2": {"weight_decay": 1e-4, "ema_decay": 0.0, "dropout": 0.3},
        "R3": {"weight_decay": 1e-4, "ema_decay": 0.0, "hidden": 1024, "dropout": 0.3}, "R4": {"weight_decay": 1e-4, "ema_decay": 0.999},
        "R5": {"weight_decay": 0.01, "ema_decay": 0.999, "epochs": 36, "hidden": 1024, "dropout": 0.3}}


def _recipe_file(path, name, trainer=None, args=None):
    t, a = S6_RECIPES[name] if name in S6_RECIPES else ("x", "")
    path.write_text(json.dumps({"recipe": name, "trainer": trainer if trainer is not None else t, "args": args if args is not None else a}))
    return path


@pytest.mark.parametrize("name", sorted(S6_RECIPES))
def test_nets_recipe_records_as_s6_train_writes_them(tmp_path, name):
    rec, values = FN.nets_recipe(_recipe_file(tmp_path / "nets_recipe.json", name))
    assert values == WANT[name] and rec["recipe"] == name and rec["ride_along_values"] == WANT[name]


@pytest.mark.skipif(not (SG6 / "build_s6.py").is_file(), reason="needs the sg6 worktree")
def test_nets_recipe_table_is_build_s6s_and_s6_trains():
    tree = ast.parse((SG6 / "build_s6.py").read_text())
    table = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "NETS_RECIPES")
    assert table == FN.NETS_RECIPES
    sh = (SG6 / "s6_train.sh").read_text()
    for name, (trainer, args) in S6_RECIPES.items():
        m = re.search(rf"^\s*{name}\) NTRAINER=(\S+); NARGS=\"([^\"]*)\" ;;", sh, re.M)
        assert m, name
        assert m.group(1).replace("$HERE", str(SG6)) == trainer and m.group(2) == args


@pytest.mark.parametrize("name, trainer, args, msg", [
    ("R6", None, None, "is not one of"),
    ("R2", None, "--epochs 24 --dropout 0.5", "are not"),
    ("R5", None, "--epochs 24 --hidden 1024 --dropout 0.3 --weight-decay 0.01 --ema-decay 0.999", "are not"),
    ("R1", "scripts/train_nn_rankers.py", None, "does not go with"),
    ("R0", "/root/wt-sg6/scripts/probes/sg6/train_nn_rankers_reg.py", None, "does not go with"),
    ("R1", None, "--epochs 24 --lr 0.01", "not a recipe flag"),
    ("R1", None, "--epochs 24 --weight-decay 0.01 --weight-decay 0.01", "not a recipe flag"),
    ("R1", None, "--epochs 24 --weight-decay", "flag / value pairs"),
    ("R3", None, "--epochs 24 --hidden 1024.5 --dropout 0.3", "is not a int"),
])
def test_nets_recipe_refuses_an_inconsistent_record(tmp_path, name, trainer, args, msg):
    with pytest.raises(SystemExit, match=msg):
        FN.nets_recipe(_recipe_file(tmp_path / "nets_recipe.json", name, trainer, args))


def test_nets_recipe_refuses_an_unreadable_record(tmp_path):
    with pytest.raises(SystemExit, match="not a readable network recipe record"):
        FN.nets_recipe(tmp_path / "absent.json")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(SystemExit, match="not a readable network recipe record"):
        FN.nets_recipe(tmp_path / "bad.json")


def _nets(tmp_path, m="C_s0", final=None, fold=None, blob=None, epochs=24):
    """A network final, its fold run's record and S_g's final (S_g5-like defaults: production keys only, 24 epochs)."""
    feats = [f"f{i}" for i in range(4)]
    base = {"table": m[:-3], "seed": 0, "hidden": 512, "dropout": 0.1, "lr": 0.001, "epochs": 24, "features": feats, "hot_runs": ["h85"],
            "dumps": ["c0", "c1"], "git_commit": "x"}
    sg_cfg = dict(base, features=feats[:3], hot_runs=["h79"])
    recs = [{"epoch": e, "train_loss": 1.0, "dev_mrr": 0.5 + 0.001 * e} for e in range(epochs)]
    hist = {"final": {"records": recs, "best_epoch": epochs - 1, "best_dev": recs[-1]["dev_mrr"], "train_queries": 10, "dev_queries": 5}}
    sg_recs = [{"epoch": e, "train_loss": 1.0, "dev_mrr": 0.5 + 0.001 * e} for e in range(24)]
    sg_hist = {"final": {"records": sg_recs, "best_epoch": 23, "best_dev": sg_recs[-1]["dev_mrr"], "train_queries": 10, "dev_queries": 5}}
    b = {"flag_columns": [1], "features": feats, "hidden": 512, "dropout": 0.1, "extra": {"best_epoch": epochs - 1}}
    b.update(blob or {})
    for d, cfg, bl, h in ((tmp_path / "finals/nets" / m, dict(base, **(final or {})), b, hist), (tmp_path / "records/nets" / m, dict(base, **(fold or {})), None, None),
                          (tmp_path / "sg/nets" / m, sg_cfg, dict(b, features=feats[:3], hidden=512, dropout=0.1, extra={"best_epoch": 23}), sg_hist)):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
        if bl is not None:
            (d / "history.json").write_text(json.dumps(h))
            torch.save(bl, d / "final.pt")
    return feats


S5_NET_KEYS = ["config_differences_vs_fold_run (dumps compared by content)", "dumps_ok", "config_differences_vs_S_g_final",
               "ride_along_keys_equal_fold_run", "T1_finite", "epochs_recorded", "best_epoch", "best_dev", "s_g_final", "dev_delta_vs_s_g",
               "T2_regression", "queries", "final_pt", "minutes", "gpu_peak_gb", "peak_rss_gb"]


def test_check_net_s5_record_layout_unchanged(tmp_path, monkeypatch):
    """S_g5 (no recipe): the record's keys, their order and the verdict are fix1's (f136febc...)."""
    monkeypatch.setattr(FN, "SG_FINALS", tmp_path / "sg")
    feats = _nets(tmp_path)
    for epochs in (24, None):
        stop = []
        r = FN.check_net(tmp_path / "finals", tmp_path / "records", "C_s0", stop, feats, epochs, False, {})
        assert stop == [] and list(r) == S5_NET_KEYS and r["ride_along_keys_equal_fold_run"] == {}
        assert r["final_pt"]["structure"] == {"features": True, "hidden": True, "dropout": True, "flag_columns": True}


R3 = {"hidden": 1024, "dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0}
R5 = {"epochs": 36, "hidden": 1024, "dropout": 0.3, "weight_decay": 0.01, "ema_decay": 0.999}


@pytest.mark.parametrize("recipe, final, fold, blob, epochs, problem", [
    ("R2", {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0}, {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0},
     {"dropout": 0.3}, 24, None),
    ("R3", R3, R3, {"hidden": 1024, "dropout": 0.3}, 24, None),
    ("R5", R5, R5, {"hidden": 1024, "dropout": 0.3}, 36, None),
    ("R3", R3, R3, {"hidden": 512, "dropout": 0.3}, 24, "final.pt structure"),                    # hidden = S_g's, not the fold run's
    ("R5", R5, R5, {"hidden": 1024, "dropout": 0.3}, 24, "24 epoch records, expected 36"),         # epochs from the fold run's config
    ("R2", {"dropout": 0.1, "weight_decay": 1e-4, "ema_decay": 0.0}, {"dropout": 0.1, "weight_decay": 1e-4, "ema_decay": 0.0},
     {}, 24, "do not hold its values"),                                                            # the fold models are not the recipe's
    ("R2", {"dropout": 0.1, "weight_decay": 1e-4, "ema_decay": 0.0}, {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0},
     {}, 24, "config differs from the candidate's fold run's"),                                    # the final is not the fold recipe
    (None, {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0}, {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0},
     {"dropout": 0.3}, 24, "config differs from S_g's final"),                                    # no recipe: nothing rides along
])
def test_check_net_recipes(tmp_path, monkeypatch, recipe, final, fold, blob, epochs, problem):
    monkeypatch.setattr(FN, "SG_FINALS", tmp_path / "sg")
    feats = _nets(tmp_path, final=final, fold=fold, blob=blob, epochs=epochs)
    stop = []
    values = WANT[recipe] if recipe else {}
    r = FN.check_net(tmp_path / "finals", tmp_path / "records", "C_s0", stop, feats, None, False, {}, values)
    if problem is None:
        assert stop == [], stop
        assert set(r["ride_along_keys_equal_fold_run"]) == set(values) and r["nets_recipe_values"]["final = fold run = recipe"]
    else:
        assert any(problem in s for s in stop), stop


def _main_case(tmp_path, monkeypatch, recipe_name, cfg_extra, blob):
    """Six network finals (the trees are absent), fold records under <tmp>/s2/model_records, the hot view, small M2 dumps; main()."""
    monkeypatch.setattr(FN, "SG_FINALS", tmp_path / "sg")
    dumps = []
    for k in range(5):
        p = tmp_path / f"dump{k}.parquet"
        p.write_bytes(f"table {k}".encode())
        dumps.append(str(p))
    for m in FN.NETS:
        _nets(tmp_path, m=m, final=dict(cfg_extra), fold=dict(cfg_extra), blob=blob)
        if m.startswith("M2"):
            for d in (tmp_path / "finals/nets" / m, tmp_path / "records/nets" / m):
                c = json.loads((d / "config.json").read_text())
                c["dumps"] = dumps
                (d / "config.json").write_text(json.dumps(c))
    s2 = tmp_path / "s2"
    s2.mkdir(exist_ok=True)
    (tmp_path / "records").rename(s2 / "model_records")
    if recipe_name:
        _recipe_file(s2 / "nets_recipe.json", recipe_name)
    hot = tmp_path / "hot"
    hot.mkdir(exist_ok=True)
    (hot / "config.json").write_text(json.dumps({"features": [f"f{i}" for i in range(4)]}))
    return ["--finals", str(tmp_path / "finals"), "--fold-records", str(s2 / "model_records"), "--hot", str(hot), "--table-sha",
            ",".join(_sha(d) for d in dumps), "--out", str(tmp_path / "check.json")]


@pytest.mark.parametrize("recipe_name, given, net_stops", [("R2", False, 0), (None, False, 6), ("R2", True, 0)])
def test_finals_main_reads_the_recipe_next_to_the_fold_records(tmp_path, monkeypatch, recipe_name, given, net_stops):
    r2 = {"dropout": 0.3, "weight_decay": 1e-4, "ema_decay": 0.0}
    argv = _main_case(tmp_path, monkeypatch, recipe_name, r2, {"dropout": 0.3})
    if given:      # an explicit --nets-recipe elsewhere wins over the file next to the fold records (here: none next to them)
        (tmp_path / "s2" / "nets_recipe.json").rename(tmp_path / "elsewhere.json")
        argv += ["--nets-recipe", str(tmp_path / "elsewhere.json")]
    monkeypatch.setattr(sys, "argv", ["finals_check_g5.py"] + argv)
    with pytest.raises(SystemExit) as e:          # the trees are absent: stop
        FN.main()
    assert e.value.code == 1
    rec = json.loads((tmp_path / "check.json").read_text())
    assert len([s for s in rec["stop"] if s.startswith("net ")]) == net_stops, rec["stop"]
    assert len([s for s in rec["stop"] if s.startswith("tree ")]) == 6
    assert ("nets_recipe" in rec) is bool(recipe_name) and (not recipe_name or rec["nets_recipe"]["recipe"] == "R2")


# ---------------------------------------------------------------------------------------------------------------------------------
# S6-1: ext_read_g6.py, the A' stop statistic and the noise floor
@pytest.mark.parametrize("statistic, floor, threshold, stop", [
    (25, 11, 25, False), (26, 11, 25, True), (26, 13, 26, False), (27, 13, 26, True), (0, 0, 25, False), (60, 30, 60, False),
    (61, 30, 60, True), (500, None, None, False)])
def test_stop_rule(statistic, floor, threshold, stop):
    r = E6.stop_rule(statistic, floor, {"source": "parameter", "value": floor})
    assert r["stop"] is stop and r.get("threshold") == threshold and r["evaluated"] is (floor is not None)


def _dry_record(path, value=11, **kw):
    rec = {"mode": "dry", "runs": "runs/probes/deploy5/ext", "name": "G5", "reader_sha256": "r",
           "noise_floor": {"statistic": E6.STATISTIC, "a_answer_rank_differ": value}}
    rec.update(kw)
    path.write_text(json.dumps(rec))
    return path


def test_floor_given(tmp_path):
    ns = lambda **kw: SimpleNamespace(**{"noise_floor": None, "noise_floor_record": None, **kw})  # noqa: E731
    assert E6.floor_given(ns()) == (None, None)
    assert E6.floor_given(ns(noise_floor=7))[0] == 7
    good = _dry_record(tmp_path / "good.json")
    v, src = E6.floor_given(ns(noise_floor_record=str(good)))
    assert v == 11 and src["record_sha256"] == _sha(good) and src["source"] == "record"
    for bad in (_dry_record(tmp_path / "real.json", mode="real"), _dry_record(tmp_path / "neg.json", value=-1),
                _dry_record(tmp_path / "flt.json", value=11.0), _dry_record(tmp_path / "bool.json", value=True),
                _dry_record(tmp_path / "old.json", noise_floor=None), tmp_path / "absent.json"):
        with pytest.raises(SystemExit, match="not an ext_read_g6.py --dry record"):
            E6.floor_given(ns(noise_floor_record=str(bad)))
    with pytest.raises(SystemExit, match="once"):
        E6.floor_given(ns(noise_floor=3, noise_floor_record=str(good)))
    with pytest.raises(SystemExit, match=">= 0"):
        E6.floor_given(ns(noise_floor=-2))


def test_noise_floor_measure():
    acmp = {b: {"molecules": n, "a_answer_rank_differ": i, "a_lists_differ": 10 * i, "a_answer_rr_delta_sum": 0.5 * i,
                "a_answer_rr_abs_delta_sum": 1.0 * i} for i, (b, n) in enumerate(list(E6.BATCHES.items()) + [("myco", E6.MYCO_N)])}
    nf = E6.noise_floor_measure(acmp)
    assert nf["a_answer_rank_differ"] == 0 + 1 + 2 + 3 + 4 and nf["a_lists_differ (report)"] == 100 and nf["molecules"] == 1353
    assert nf["mean_delta_rr (this run's A' - archived A')"]["v2 / R2 (1,192)"] == pytest.approx(0.5 * 6 / 1192)
    assert nf["mean_abs_delta_rr"]["MycoMSBase (161)"] == pytest.approx(4.0 / 161)
    assert nf["statistic"] == E6.STATISTIC


def _a_run(d, ranks, lists, s_star):
    """A tiny run folder: the A' dump (answers 'K<i>' at the given ranks, 0 = absent), gl_gate.csv, gl_gate_arm_a_prime.csv."""
    dump = d / "candidate_dump_gl_off"
    dump.mkdir(parents=True)
    rows = []
    for i, r in enumerate(ranks):
        mid = f"m{i}"
        rows += [{"molecule_id": mid, "official_key": "X", "source": 0, "rank": 1}, {"molecule_id": mid, "official_key": "Y", "source": 0, "rank": 2}]
        if r:
            rows.append({"molecule_id": mid, "official_key": f"K{i}", "source": 1, "rank": r})
    pd.DataFrame(rows).to_parquet(dump / "candidates.parquet", index=False)
    pd.DataFrame({"molecule_id": [f"m{i}" for i in range(len(ranks))], "s_star": s_star}).to_parquet(dump / "queries.parquet", index=False)
    (dump / "dump.json").write_text(json.dumps({"source_shift": {"pi_hat": 0.1}}))
    pd.DataFrame({"molecule_id": [f"m{i}" for i in range(len(ranks))], "s_star": s_star,
                  "arm": ["a_prime" if s >= 0.8 else "s" for s in s_star]}).to_csv(d / "gl_gate.csv", index=False)
    pd.DataFrame({"molecule_id": [f"m{i}" for i in range(len(ranks))], "smiles": lists}).to_csv(d / "gl_gate_arm_a_prime.csv", index=False)


def test_compare_a_counts_answer_ranks_and_rr(tmp_path):
    lab = pd.Series({f"m{i}": f"K{i}" for i in range(4)})
    s = [0.5, 0.9, 0.3, 0.1]
    _a_run(tmp_path / "run6", [3, 1, 0, 40], ["a;b", "c", "d", "e"], s)
    _a_run(tmp_path / "arch", [3, 2, 5, 41], ["a;b", "c", "d;x", "e"], s)
    rec = E6.compare_a("e180", tmp_path / "run6", tmp_path / "arch", lab)[0]
    assert rec["a_answer_rank_differ"] == 3 and rec["a_lists_differ"] == 1 and rec["gate_differ"] == 0 and rec["s_star_differ"] == 0
    assert rec["a_answer_rr_delta_sum"] == pytest.approx((1 - 0.5) + (0 - 0.2) + 0.0)          # rank 40 / 41: both RR 0
    assert rec["a_answer_rr_abs_delta_sum"] == pytest.approx(0.5 + 0.2)


# ---------------------------------------------------------------------------------------------------------------------------------
# S6-3: ext_read_g6.py's FF-L24 final gate and ffwdl pin (ext_read_g5.py's, copied), with the noise floor of the real reading
def _ff_record(tmp_path, **kw):
    run = tmp_path / "ffrun"
    run.mkdir(exist_ok=True)
    (run / "best.pt").write_bytes(b"final weights")
    rec = {"kind": "ff_final_check", "pass": True, "stop": [], "smoke": False, "checks": {"a": True}, "run": str(run),
           "recipe_config_sha256": E6.FF_RECIPE_CONFIG_SHA, "recipe_best_pt_sha256": E6.FF_RECIPE_BEST_SHA, "best_pt_sha256": _sha(run / "best.pt")}
    rec.update(kw)
    p = tmp_path / f"ff_check_{len(list(tmp_path.glob('ff_check_*')))}.json"
    p.write_text(json.dumps(rec))
    return p


def _bundle(tmp_path, name, payload):
    b = tmp_path / name
    b.mkdir()
    (b / "gl_ffwdl_best.pt").write_bytes(payload)
    block = {"forwards": [{"prefix": "gfwd", "weights": "gl_gfwd_best.pt"}, {"prefix": "ffwdl", "kind": "fragfwd", "weights": "gl_ffwdl_best.pt"}],
             "sha256": {"gl_ffwdl_best.pt": _sha(b / "gl_ffwdl_best.pt")}}
    (b / "casmi_bundle.json").write_text(json.dumps({"gnnlong": block}))
    return b


def _runs(tmp_path, bundle, name="G6T"):
    runs = tmp_path / f"ext_{bundle.name}"
    runs.mkdir(exist_ok=True)
    for b in list(E6.BATCHES) + ["myco"]:
        (runs / f"run_{name}_{b}.json").write_text(json.dumps({"bundle": str(bundle)}))
    return runs


def _args(tmp_path, runs, gates, extra_lines=(), **kw):
    go = tmp_path / "GO"
    go.write_text("go")
    reg = tmp_path / "registration.md"
    reg.write_text("\n".join([f"appendix: ext_read_g6.py {_sha(E6.__file__)}", *extra_lines]) + "\n")
    (tmp_path / "registration.sha256").write_text(f"{_sha(reg)}  registration.md\n")
    a = {"go": str(go), "registration": str(reg), "gates": ",".join(str(g) for g in gates), "runs": str(runs), "name": "G6T",
         "noise_floor": None, "noise_floor_record": None}
    a.update(kw)
    return SimpleNamespace(**a)


def test_ext_read_g6_refusals(tmp_path):
    rec = _ff_record(tmp_path)
    ok_gate = tmp_path / "finals_check.json"
    ok_gate.write_text(json.dumps({"pass": True}))
    floor = _dry_record(tmp_path / "floor.json")
    good = _runs(tmp_path, _bundle(tmp_path, "bundle_good", b"final weights"))
    lines = [f"noise floor record {_sha(floor)}"]
    pre = E6.refusals(_args(tmp_path, good, [ok_gate, rec], lines, noise_floor_record=str(floor)), [tmp_path / "absent.json"])
    assert pre["ff_final_check"]["best_pt_sha256"] == _sha(tmp_path / "ffrun/best.pt") and len(pre["ffwdl_pin"]) == 5
    assert pre["noise_floor"]["value"] == 11 and pre["noise_floor"]["registered (record SHA256 in the registration)"]
    pre = E6.refusals(_args(tmp_path, good, [ok_gate, rec], noise_floor=11), [])
    assert pre["noise_floor"] == {"source": "parameter", "value": 11, "registered (record SHA256 in the registration)": False}
    with pytest.raises(SystemExit, match="FF-L24 final check"):
        E6.refusals(_args(tmp_path, good, [ok_gate], lines, noise_floor_record=str(floor)), [])
    with pytest.raises(SystemExit, match="did not pass"):
        E6.refusals(_args(tmp_path, good, [ok_gate, _ff_record(tmp_path, smoke=True)], lines, noise_floor_record=str(floor)), [])
    other = _runs(tmp_path, _bundle(tmp_path, "bundle_other", b"another model"))
    with pytest.raises(SystemExit, match="not the checked FF-L24 final"):
        E6.refusals(_args(tmp_path, other, [ok_gate, rec], lines, noise_floor_record=str(floor)), [])
    with pytest.raises(SystemExit, match="needs the registered noise floor"):
        E6.refusals(_args(tmp_path, good, [ok_gate, rec], lines), [])
    with pytest.raises(SystemExit, match="is not in"):
        E6.refusals(_args(tmp_path, good, [ok_gate, rec], noise_floor_record=str(floor)), [])
    with pytest.raises(SystemExit, match="runs once"):
        E6.refusals(_args(tmp_path, good, [ok_gate, rec], lines, noise_floor_record=str(floor)), [floor])


def test_ext_read_g6_ff_helpers_are_ext_read_g5s():
    g5 = (D5 / "ext_read_g5.py").read_text()
    g6 = (D5 / "ext_read_g6.py").read_text()
    for fn in ("ff_final_record", "run_bundle", "ffwdl_pin"):
        body = lambda s: re.sub(r'"""[^"]*"""', "", re.search(rf"^def {fn}\(.*?(?=^def )", s, re.S | re.M).group(0))  # noqa: E731
        assert body(g5) == body(g6), fn
    for c in ("FF_RECIPE_CONFIG_SHA", "FF_RECIPE_BEST_SHA", "FF_SLOT"):
        assert re.search(rf"^{c} = .*$", g5, re.M).group(0).split("#")[0] == re.search(rf"^{c} = .*$", g6, re.M).group(0).split("#")[0]


# ---------------------------------------------------------------------------------------------------------------------------------
# world_g6.py: N5, the reading and tables it reproduces, the refusals (the Monte Carlo itself runs in the dry runs)
def test_world_g6_import_does_not_load_the_reader():
    assert "read_s6" not in sys.modules and W6.S5_BUILD == Path("/root/Enveda-CASMI-2026/runs/probes/ffadd/s2/build")
    assert W6.LINE6 == "(S_g6, B') vs (S_g, B')" and W6.READ_S6_SHA.startswith("4cb8bd99")


def _sg_ext(tmp_path, monkeypatch, n=W6.N_EXT):
    ids = [f"m{i:04d}" for i in range(n)]
    rng = np.random.default_rng(0)
    sg = pd.DataFrame({"molecule_id": ids, "rr_A_pk": rng.random(n), "rr_N_pk": rng.random(n), "rr_B_pk": rng.random(n), "d": 0.0})
    p = tmp_path / "ext_rr_gl.parquet"
    sg.to_parquet(p, index=False)
    monkeypatch.setattr(W6, "SG_EXT_RR", p)
    monkeypatch.setattr(W6, "SG_EXT_RR_SHA", _sha(p))
    return sg


def _ext(tmp_path, sg, name, d6=None, **change):
    d6 = np.zeros(len(sg)) if d6 is None else d6
    t = pd.DataFrame({"molecule_id": sg.molecule_id, "rr_A_pk": sg.rr_N_pk, "rr_B_pk": sg.rr_B_pk, "d6": d6})
    t["rr_N_pk"] = np.clip(t.rr_A_pk + t.d6, 0, 1)
    for k, (i, v) in change.items():
        t.loc[i, k] = v
    p = tmp_path / f"{name}.parquet"
    t.sample(frac=1.0, random_state=1).to_parquet(p, index=False)      # another molecule order
    return p


def test_n5_check(tmp_path, monkeypatch):
    sg = _sg_ext(tmp_path, monkeypatch)
    assert W6.n5_check(_ext(tmp_path, sg, "good"))["pass"]
    assert not W6.n5_check(_ext(tmp_path, sg, "a_off", rr_A_pk=(5, 0.123)))["pass"]
    assert not W6.n5_check(_ext(tmp_path, sg, "b_off", rr_B_pk=(7, 0.5)))["pass"]
    short = pd.read_parquet(_ext(tmp_path, sg, "full")).iloc[1:]
    short.to_parquet(tmp_path / "short.parquet", index=False)
    assert not W6.n5_check(tmp_path / "short.parquet")["pass"]


def test_n_consistency(tmp_path, monkeypatch):
    sg = _sg_ext(tmp_path, monkeypatch)
    d6 = np.random.default_rng(2).normal(0, 0.3, len(sg))
    assert W6.n_consistency(W6.ext_table(_ext(tmp_path, sg, "c", d6=d6)))["pass"]
    assert W6.n_consistency(W6.ext_table(_ext(tmp_path, sg, "c2", d6=d6, rr_N_pk=(3, 0.123456)))) == {
        "d6_column": True, "molecules_differing": 1, "pass": False}
    nod6 = pd.read_parquet(_ext(tmp_path, sg, "c3")).drop(columns="d6")
    nod6.to_parquet(tmp_path / "nod6.parquet", index=False)
    assert W6.n_consistency(W6.ext_table(tmp_path / "nod6.parquet")) == {"d6_column": False, "pass": True}


def _reading(ranks, s5, **kw):
    w = {c: {W6.LINE6: {"d": 0.0}} for c in W6.COLDS}
    r = {"reader_sha256": W6.READ_S6_SHA, "ranks_dir": str(ranks), "s5_dir": str(s5), "world (line 6)": w, "dry": False,
         "decision": {"pass_all": True}}
    r.update(kw)
    return r


@pytest.mark.parametrize("change, real, problem", [
    ({}, True, None), ({"dry": True}, False, None), ({"dry": True}, True, "a real reading (dry false)"),
    ({"decision": {"pass_all": False}}, True, "S_g6 passed its lines (decision.pass_all)"),
    ({"reader_sha256": "0" * 64}, False, "read_s6.py's reading (reader_sha256)"),
    ({"ranks_dir": "/elsewhere"}, False, "made on these rank tables (ranks_dir)"),
    ({"s5_dir": "/elsewhere"}, False, "made with these S_g5 tables (s5_dir)"),
    ({"world (line 6)": {"cold": {W6.LINE6: {}}}}, False, "line 6 present (cold, dpm)")])
def test_reading_problems(tmp_path, change, real, problem):
    got = W6.reading_problems(_reading(tmp_path / "ranks", tmp_path / "s5", **change), tmp_path / "ranks", tmp_path / "s5", real)
    assert got == ([] if problem is None else [problem])


def test_tables_record(tmp_path):
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    files = {}
    for k in range(5):
        for part in ("main", "cs", "seen"):
            p = ranks / f"ranks_{part}_f{k}.parquet"
            p.write_bytes(f"{part}{k}".encode())
            files[p.name] = _sha(p)
    (ranks / "make_dry.json").write_text(json.dumps({"files": files}))
    assert W6.tables_record(ranks, real=False)["pass"]
    gates = tmp_path / "build_gates.json"
    folds = {str(k): {"tables_sha256": {f"ranks_{part}_f{k}.parquet": files[f"ranks_{part}_f{k}.parquet"] for part in ("main", "cs", "seen")}}
             for k in range(5)}
    gates.write_text(json.dumps({"pass": True, "build_dir": str(ranks), "folds": folds}))
    assert W6.tables_record(ranks, real=True, gates_file=gates)["pass"]          # real: the build records, never make_dry.json
    (ranks / "ranks_cs_f3.parquet").write_bytes(b"changed")
    assert not W6.tables_record(ranks, real=False)["pass"] and not W6.tables_record(ranks, real=True, gates_file=gates)["pass"]


def test_cv_inputs_ok_real_needs_the_registered_reading(tmp_path, monkeypatch):
    ranks = tmp_path / "build"
    ranks.mkdir()
    folds = {}
    for k in range(5):
        folds[str(k)] = {"tables_sha256": {}}
        for part in ("main", "cs", "seen"):
            p = ranks / f"ranks_{part}_f{k}.parquet"
            p.write_bytes(f"{part}{k}".encode())
            folds[str(k)]["tables_sha256"][p.name] = _sha(p)
    gates = tmp_path / "build_gates.json"
    gates.write_text(json.dumps({"pass": True, "build_dir": str(ranks), "folds": folds}))
    monkeypatch.setattr(W6, "S6_BUILD_GATES", gates)
    rf = tmp_path / "read.json"
    rf.write_text(json.dumps(_reading(ranks, tmp_path / "s5")))
    RS = SimpleNamespace(s5_source=lambda d: {"ok": True}, RS5=SimpleNamespace(archived_ok=lambda: {"pass": True}))
    rec, line6 = W6.cv_inputs_ok(RS, rf, ranks, tmp_path / "s5", real=True, reg_text=f"S_g6 reading {_sha(rf)}")
    assert rec["pass"] and rec["reading_problems"] == [] and set(line6) == set(W6.COLDS)
    rec, _ = W6.cv_inputs_ok(RS, rf, ranks, tmp_path / "s5", real=True, reg_text="nothing registered")
    assert not rec["pass"] and rec["reading_problems"] == ["the reading's SHA256 in the registration"]
    assert W6.cv_inputs_ok(RS, rf, ranks, tmp_path / "s5", real=False)[0]["pass"]          # dry runs: no registration needed
    with pytest.raises(SystemExit, match="does not exist"):
        W6.cv_inputs_ok(RS, tmp_path / "absent.json", ranks, tmp_path / "s5", real=False)


@pytest.mark.skipif(not TUNE_REG.is_file(), reason="needs the TUNE registration (its frozen prefix)")
def test_world_g6_refusals(tmp_path):
    runs = tmp_path / "ext6"
    runs.mkdir()
    ext = runs / "ext_rr_g6.parquet"
    ext.write_bytes(b"table")
    reader = "e" * 64
    reading = {"mode": "real", "preconditions": {"x": 1}, "reader_sha256": reader, "lines": {"passes": True}, "stop_rule": {"stop": False},
               "outputs_sha256": {"ext_rr_g6": _sha(ext)}}
    (runs / "ext_read_g6.json").write_text(json.dumps(reading))
    reg = tmp_path / "registration.md"

    def write_reg(*lines, prefix=None):
        reg.write_bytes((prefix if prefix is not None else TUNE_REG.read_bytes()[:W6.REG_PREFIX_BYTES]) + "\n".join(lines).encode() + b"\n")
        (tmp_path / "registration.sha256").write_text(f"{_sha(reg)}  registration.md\n")
    args = SimpleNamespace(go=str(tmp_path / "GO"), registration=str(reg))
    write_reg(f"world_g6.py {_sha(W6.__file__)}", f"ext_read_g6.py {reader}")
    with pytest.raises(SystemExit, match="missing"):
        W6.refusals(args, runs)
    (tmp_path / "GO").write_text("go")
    pre, got = W6.refusals(args, runs)
    assert got == ext and pre["reading_reader_sha256"] == reader
    write_reg(f"world_g6.py {_sha(W6.__file__)}", f"ext_read_g6.py {reader}", prefix=b"x" * W6.REG_PREFIX_BYTES)
    with pytest.raises(SystemExit, match="frozen prefix"):
        W6.refusals(args, runs)
    write_reg(f"ext_read_g6.py {reader}")
    with pytest.raises(SystemExit, match="this script's SHA256"):
        W6.refusals(args, runs)
    write_reg(f"world_g6.py {_sha(W6.__file__)}")
    with pytest.raises(SystemExit, match="registered ext_read_g6.py"):
        W6.refusals(args, runs)
    write_reg(f"world_g6.py {_sha(W6.__file__)}", f"ext_read_g6.py {reader}")
    (tmp_path / "registration.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(SystemExit, match="differs from"):
        W6.refusals(args, runs)
    write_reg(f"world_g6.py {_sha(W6.__file__)}", f"ext_read_g6.py {reader}")
    ext.write_bytes(b"another table")
    with pytest.raises(SystemExit, match="not the table that reading wrote"):
        W6.refusals(args, runs)
    ext.write_bytes(b"table")
    (runs / "ext_read_g6.json").write_text(json.dumps(dict(reading, mode="dry")))
    with pytest.raises(SystemExit, match="not a real reading"):
        W6.refusals(args, runs)
    (runs / "ext_read_g6.json").write_text(json.dumps(reading))
    (runs / "world_g6.started").write_text("pid 1")
    with pytest.raises(SystemExit, match="runs once"):
        W6.refusals(args, runs)
