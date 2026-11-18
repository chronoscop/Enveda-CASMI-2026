"""scripts/train_c_rankers.py's two configurations on small synthetic runs: cold (the r17 cold runs: LambdaRank, popularity-matched
class-2/3 weights; final B's x17c group) and hot (the r17 hot runs: rank_xendcg, the same weights without the popularity factor). The
weights tables, the run checks, the check of the weights against train_m3's own (the dumps' weight column), and whole fits of both
configurations (run directory, config.json, objective, out-of-fold scores, the hot resume guard)."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_c_rankers as TR  # noqa: E402
from casmi.evaluation.views import SELECT_F1, SELECT_F2  # noqa: E402
from casmi.ranker.features import M2_FAMILY  # noqa: E402

FEATURES = M2_FAMILY + ["g"]
PARAMS = {"metric": "map", "eval_at": [25], "learning_rate": 0.1, "num_leaves": 4, "min_data_in_leaf": 2, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambdarank_truncation_level": 30, "verbosity": -1, "deterministic": True,
          "force_row_wise": True, "lambda_l2": 20}
WEIGHTS = {"f1": SELECT_F1, "f2": SELECT_F2, "pi": 0.5, "density": False, "a_np_share": 0.5, "e_share": 0.3}


def write_run(directory, queries, objective, popularity, seed, features=FEATURES):
    directory.mkdir(parents=True)
    config = {"params": {"objective": objective, **PARAMS, "seed": seed}, "features": list(features),
              "weights": {**WEIGHTS, "popularity_weights": popularity}, "x3": True, "ax_share": 0.5, "generated": {"f3": 0.25}}
    (directory / "config.json").write_text(json.dumps(config))
    queries.to_parquet(directory / "results.parquet", index=False)
    return str(directory)


def make_runs(root, per_fold=24, candidates=6):
    """Cold and hot runs (seeds 0, 1) over one synthetic query table, an M1 run with popularity weights, five per-fold base dumps holding
    train_m3's per-fold weights without the popularity factor (as --dump-ranker-inputs writes them) and five C dumps."""
    rng = np.random.default_rng(0)
    n = 5 * per_fold
    i = np.arange(n)
    view = np.array(["A", "B", "B_pc", "C_gen"])[np.r_[np.arange(4), rng.integers(0, 4, n - 4)]]   # folds differ in their view mix
    queries = pd.DataFrame({"qidx": 100 + i, "qidx_base": 100 + i, "view": view, "pc_only": False, "is_np": rng.random(n) < 0.4,
                            "query_instrument": np.where(rng.random(n) < 0.1, "unknown", "qtof"), "fold": i // per_fold})
    m1 = root / "m1"
    m1.mkdir()
    pd.DataFrame({"qidx": queries.qidx, "w_pop": rng.uniform(0.2, 3.0, n)}).to_parquet(m1 / "answer_popularity.parquet", index=False)
    runs = {"cold": [write_run(root / f"cold_s{s}", queries, "lambdarank", True, s) for s in (0, 1)],
            "hot": [write_run(root / f"hot_s{s}", queries, "rank_xendcg", False, s) for s in (0, 1)]}
    hot_config = json.loads((Path(runs["hot"][0]) / "config.json").read_text())
    base, c = [], []
    for k in range(5):
        part = queries[queries.fold == k]
        w = TR.run_weights(part, hot_config, m1, False)
        q = np.repeat(part.qidx.to_numpy(), candidates)
        answer = (np.arange(len(q)) % candidates == 0) & (q % 7 != 3)                  # every 7th query: answer not among the candidates
        dump = pd.DataFrame({"qidx": q, "is_answer": answer, "fold": np.full(len(q), k, np.int64), "dev": q % 5 == 0,
                             "weight": w.reindex(q).to_numpy()})
        dump["has_answer"] = dump.groupby("qidx").is_answer.transform("any").to_numpy() & (dump.weight.to_numpy() > 0)
        for name in FEATURES:
            dump[name] = (rng.normal(size=len(q)) + 2.0 * answer).astype(np.float32)
        base.append(root / f"base_f{k}.parquet")
        dump.to_parquet(base[-1], index=False)
        c_dump = dump[["qidx", "is_answer"]].assign(**{name: (rng.normal(size=len(q)) + answer).astype(np.float32) for name in M2_FAMILY})
        c.append(root / f"c_f{k}.parquet")
        c_dump.to_parquet(c[-1], index=False)
    return {"queries": queries, "m1": str(m1), "cold": runs["cold"], "hot": runs["hot"], "base": [str(p) for p in base], "c": [str(p) for p in c]}


def test_weights_tables_of_both_configurations(tmp_path):
    r = make_runs(tmp_path)
    cold, hot = TR.weights_table(r["cold"][0], r["m1"]), TR.weights_table(r["hot"][0], r["m1"], "hot")
    pd.testing.assert_frame_equal(cold, TR.weights_table(r["cold"][0], r["m1"], "cold"))
    pd.testing.assert_frame_equal(cold, hot)                   # one query table, one set of class shares: the same two columns
    config = json.loads((Path(r["hot"][0]) / "config.json").read_text())
    assert np.array_equal(hot.w_hot.to_numpy(), TR.run_weights(r["queries"], config, r["m1"], False).to_numpy())
    view = r["queries"].set_index("qidx").view.reindex(hot.qidx).to_numpy()
    assert np.array_equal(hot.w_cold.to_numpy()[view == "A"], hot.w_hot.to_numpy()[view == "A"])   # the popularity factor: classes 2 and 3 only
    assert not np.allclose(hot.w_cold.to_numpy()[view == "B"], hot.w_hot.to_numpy()[view == "B"])
    with pytest.raises(SystemExit):
        TR.weights_table(r["hot"][0], r["m1"])                 # a hot run is not a cold one
    with pytest.raises(SystemExit):
        TR.weights_table(r["cold"][0], r["m1"], "hot")


def test_run_checks(tmp_path):
    r = make_runs(tmp_path)
    params = TR.shared_params(r["hot"], "rank_xendcg")
    assert params["objective"] == "rank_xendcg" and "seed" not in params and params["num_leaves"] == 4
    assert TR.shared_params(r["cold"], "lambdarank")["objective"] == "lambdarank"
    with pytest.raises(SystemExit):
        TR.shared_params(r["hot"], "lambdarank")
    other = write_run(tmp_path / "hot_lr", r["queries"], "rank_xendcg", False, 2)
    config = json.loads((Path(other) / "config.json").read_text())
    config["params"]["learning_rate"] = 0.03
    (Path(other) / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        TR.shared_params(r["hot"] + [other], "rank_xendcg")
    TR.check_hot_runs(r["hot"])
    with pytest.raises(SystemExit):
        TR.check_hot_runs(r["hot"][:1] + r["cold"][:1])        # popularity-weighted
    with pytest.raises(SystemExit):
        TR.check_hot_runs(r["hot"] + [write_run(tmp_path / "hot_f", r["queries"], "rank_xendcg", False, 2, FEATURES[::-1])])


def test_dump_weights_check(tmp_path):
    r = make_runs(tmp_path)
    lines = []
    TR.check_dump_weights(r["hot"][0], r["m1"], r["base"], lines.append)
    assert len(lines) == 5 and all("max |difference| 0" in line for line in lines)
    config = json.loads((Path(r["hot"][0]) / "config.json").read_text())
    for wrong in ("all folds", "popularity", "two values"):
        dump = pd.read_parquet(r["base"][2])
        if wrong == "all folds":      # normalised over every fold instead of the dump's
            dump["weight"] = TR.run_weights(r["queries"], config, r["m1"], False).reindex(dump.qidx).to_numpy()
        elif wrong == "popularity":   # a dump made with --popularity-weights
            part = r["queries"][r["queries"].fold == 2]
            dump["weight"] = TR.run_weights(part, config, r["m1"], True).reindex(dump.qidx).to_numpy()
        else:
            dump.loc[dump.index[1], "weight"] += 1.0
        path = tmp_path / f"wrong_{wrong.replace(' ', '_')}.parquet"
        dump.to_parquet(path, index=False)
        with pytest.raises(SystemExit):
            TR.check_dump_weights(r["hot"][0], r["m1"], r["base"][:2] + [str(path)] + r["base"][3:], lines.append)


def fit_args(r, config, out_root, rounds=5, folds="0,2"):
    return ["--arm", "C", "--config", config, "--seed", "1", "--folds", folds, "--final", "--threads", "1", f"--{config}-runs", ",".join(r[config]),
            "--m1-run", r["m1"], "--base-dumps", ",".join(r["base"]), "--c-dumps", ",".join(r["c"]), "--out-root", str(out_root),
            "--rounds", str(rounds)]


@pytest.mark.parametrize("config", ["cold", "hot"])
def test_fits_of_both_configurations(tmp_path, monkeypatch, config):
    r = make_runs(tmp_path)
    monkeypatch.setenv("CASMI_CPUS", "1")
    monkeypatch.setattr(TR, "ARGS", TR.build_parser().parse_args(fit_args(r, config, tmp_path / "out")))
    TR.main()
    out = tmp_path / "out" / ("hot_C_s1" if config == "hot" else "C_s1")
    record = json.loads((out / "config.json").read_text())
    keys = ["arm", "seed", "threads", "params", "features", "rounds", "weights", f"{config}_runs", "m1_run", "dumps"]
    assert [k for k in record if not k.startswith("git_")] == (keys[:1] + ["config"] + keys[1:] if config == "hot" else keys)
    objective, popularity, column = TR.CONFIGS[config]
    assert (record.get("config"), record["weights"]) == (("hot" if config == "hot" else None), f"weights.parquet ({column})")
    assert record["params"] == {"objective": objective, **PARAMS, "seed": 1} and record["features"] == FEATURES
    assert popularity == (config == "cold")
    pd.testing.assert_frame_equal(pd.read_parquet(out / "weights.parquet"), TR.weights_table(r[config][0], r["m1"], config))
    for k in (0, 2):
        assert f"[objective: {objective}]" in (out / f"fold_{k}.txt").read_text()
        assert len(np.load(out / f"oof_f{k}.npy")) == len(pd.read_parquet(r["base"][k], columns=["qidx"]))
    assert not (out / "oof_f1.npy").exists() and (out / "final.txt").is_file()
    assert set(json.loads((out / "fits.json").read_text())) == {"fold_0", "fold_2", "final"}
    if config == "hot":   # a resumed hot run keeps its settings; the same ones resume (nothing left to fit)
        monkeypatch.setattr(TR, "ARGS", TR.build_parser().parse_args(fit_args(r, config, tmp_path / "out", rounds=6)))
        with pytest.raises(SystemExit):
            TR.main()
        monkeypatch.setattr(TR, "ARGS", TR.build_parser().parse_args(fit_args(r, config, tmp_path / "out")))
        TR.main()


def test_configuration_needs_its_runs(tmp_path, monkeypatch):
    r = make_runs(tmp_path)
    args = fit_args(r, "hot", tmp_path / "out")
    args[args.index("--hot-runs")] = "--cold-runs"
    monkeypatch.setattr(TR, "ARGS", TR.build_parser().parse_args(args))
    with pytest.raises(SystemExit, match="needs --hot-runs"):
        TR.main()
