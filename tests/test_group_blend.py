"""scripts/probes/group_blend.py on ranker runs without oof.parquet (scripts/train_c_rankers.py / train_nn_rankers.py: oof_f<k>.npy in the
template's fold-k row order): the blend must equal the one built from pseudo runs that carry the same scores in an oof.parquet (the route
the stored constructions of final A took: runs/probes/hot_c/runs/C_s<k>, runs/probes/nn_retest/runs/net_*), file for file."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "probes"))
import group_blend as GB  # noqa: E402


def _template(tmp, rng, n_q=60):
    """A train_m3.py-like run: oof.parquet (rows grouped by query, folds by query), results.parquet, config.json."""
    sizes = rng.integers(1, 9, n_q)
    qidx = np.repeat(np.arange(n_q), sizes)
    fold = np.repeat(rng.integers(0, 5, n_q), sizes)
    fold[:5] = np.arange(5)                                   # every fold has rows
    qidx_base = qidx + 1000
    source = rng.integers(0, 3, len(qidx)).astype(np.int8)
    ids = rng.permutation(len(qidx)).astype(np.int64)
    is_answer = np.zeros(len(qidx), bool)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    has = rng.random(n_q) < 0.8
    is_answer[(starts + rng.integers(0, sizes))[has]] = True
    m3 = rng.normal(size=len(qidx)).astype(np.float32)
    run = tmp / "hot_s0"
    run.mkdir()
    pd.DataFrame({"qidx": qidx, "qidx_base": qidx_base, "source": source, "id": ids, "fold": fold.astype(np.int8),
                  "is_answer": is_answer, "m3": m3}).to_parquet(run / "oof.parquet", index=False)
    rank = np.where(has, 1, 0)
    pd.DataFrame({"qidx": np.arange(n_q), "rank_m3": rank, "s_star": rng.random(n_q)}).to_parquet(run / "results.parquet", index=False)
    (run / "config.json").write_text(json.dumps({"seed": 0}))
    return run, pd.read_parquet(run / "oof.parquet")


def _fold_run(tmp, name, frame, scores):
    """A train_c_rankers.py-like run: oof_f<k>.npy = fold k's scores in the template's fold-k row order."""
    run = tmp / name
    run.mkdir()
    for k in range(5):
        np.save(run / f"oof_f{k}.npy", scores[frame.fold.to_numpy() == k].astype(np.float32))
    return run


def _pseudo_run(tmp, name, template, frame, scores):
    """The pseudo-run route: the template's rows with m3 replaced (scripts/probes/hot_c/hot_read.py pseudo_run)."""
    run = tmp / name
    run.mkdir()
    frame.assign(m3=scores.astype(np.float32)).to_parquet(run / "oof.parquet", index=False)
    return run


def _blend(monkeypatch, groups, weights, veto, out):
    argv = ["group_blend.py", *groups, "--weights", weights, "--out", str(out)] + (["--veto", str(veto)] if veto else [])
    monkeypatch.setattr(sys, "argv", argv)
    GB.main()
    return (out / "results.parquet").read_bytes()


def test_fold_score_runs_equal_pseudo_runs(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    template, frame = _template(tmp_path, rng)
    other = _pseudo_run(tmp_path, "hot_s1", template, frame, rng.normal(size=len(frame)))
    scores = [rng.normal(size=len(frame)) * 3 for _ in range(4)]
    fold_runs = [_fold_run(tmp_path, f"c_s{i}", frame, s) for i, s in enumerate(scores)]
    pseudo_runs = [_pseudo_run(tmp_path, f"p_s{i}", template, frame, s) for i, s in enumerate(scores)]
    veto = tmp_path / "veto"
    veto.mkdir()
    pick = rng.random(len(frame)) < 0.1
    pd.DataFrame({"qidx": frame.qidx_base[pick], "source": frame.source[pick], "id": frame.id[pick],
                  "neg_penalty": np.float32(-0.3)}).to_parquet(veto / "scores.parquet", index=False)
    hot = f"{template},{other}"

    def groups_of(runs, n):   # final A's low branch (hot, hot-C) or its four groups (hot, hot-C, net M2, net C)
        return [hot, f"{runs[0]},{runs[1]}"] + ([str(runs[2]), str(runs[3])] if n == 4 else [])

    for n, weights in ((2, "0.5,0.5"), (4, "0.25,0.25,0.25,0.25")):
        for veto_run in (veto, None):
            a = _blend(monkeypatch, groups_of(fold_runs, n), weights, veto_run, tmp_path / f"a{n}_{veto_run is None}")
            b = _blend(monkeypatch, groups_of(pseudo_runs, n), weights, veto_run, tmp_path / f"b{n}_{veto_run is None}")
            assert a == b
    assert (tmp_path / "a4_False" / "config.json").read_text() == (template / "config.json").read_text()


def test_fold_scores_checks_lengths(tmp_path):
    rng = np.random.default_rng(3)
    _, frame = _template(tmp_path, rng)
    run = _fold_run(tmp_path, "c", frame, rng.normal(size=len(frame)))
    np.save(run / "oof_f2.npy", np.zeros(1, np.float32))
    try:
        GB.fold_scores(run, frame)
    except SystemExit as e:
        assert "oof_f2.npy" in str(e)
    else:
        raise AssertionError("a wrong fold length must stop")
