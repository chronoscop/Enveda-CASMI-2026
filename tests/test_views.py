import numpy as np
import pandas as pd

from casmi.evaluation import views


def test_calibration_constants_match_the_fit():
    x = np.array([p[:2] for p in views.CALIBRATION.values()])
    y = np.array([p[2] for p in views.CALIBRATION.values()])
    f = np.linalg.solve(x, y)
    assert np.allclose(f, [views.F1, views.F2], atol=5e-4)
    # Out of sample (docs/handoff.md §4): M3 with A_np 0.8758 and B_all_dm 0.5566 was predicted at 0.247.
    assert round(views.F1 * 0.8758 + views.F2 * 0.5566, 3) == 0.247
    f1s, f2s = zip(*views.F_CORNERS)
    assert len(views.F_CORNERS) == 4 and min(f1s) < views.F1 < max(f1s) and min(f2s) < views.F2 < max(f2s)


def _results():
    return pd.DataFrame({
        "qidx": [0, 1, 2, 3, 4], "view": ["A", "A", "B", "B", "B"], "is_np": [True, True, True, False, True],
        "query_lib": ["x"] * 5, "query_instrument": ["timstof", "timstof", "timstof", "orbitrap", "timstof"],
        "component_id": [10, 11, 12, 13, 14], "n_spectra": [1, 2, 3, 1, 1], "pool_covered": [True] * 5,
        "n_candidates": [5] * 5, "rank_new": [1, 2, 1, 4, 0], "rank_old": [1, 1, 2, 4, 1]})


def test_density_weights_and_both_composites(tmp_path):
    pd.DataFrame({"qidx": [2, 3, 4], "w_B_all": [2.0, 1.0, 1.0], "w_B_other": [0.0, 1.0, 0.0],
                  "w_B_tims_np": [1.0, 0.0, 1.0]}).to_parquet(tmp_path / "answer_density.parquet", index=False)
    plain = _results()
    assert views.attach_density(plain, tmp_path / "missing.parquet") is plain
    res = views.attach_density(plain, tmp_path / "answer_density.parquet")
    assert res.qidx.tolist() == plain.qidx.tolist()
    assert res.w_B_all.tolist() == [0.0, 0.0, 2.0, 1.0, 1.0]

    rep = views.report(res, ["new", "old"], reps=50)
    a_np, b_tims_np = (1 + 0.5) / 2, (1 + 0) / 2
    b_all_dm = (2 * 1 + 1 * 0.25 + 1 * 0) / 4
    c = rep["new"]["composite"]
    assert rep["new"]["B_all_dm"]["mrr"] == round(b_all_dm, 4)
    assert c["lb_hat"] == round(views.F1 * a_np + views.F2 * b_all_dm, 4)
    assert c["range"][0] <= c["lb_hat"] <= c["range"][1]
    assert c["old"]["lb_hat"] == round(views.OLD_F1 * a_np + views.OLD_F2RHO * b_tims_np, 4)
    assert views.report(plain, ["new"], reps=50)["new"]["composite"]["lb_hat"] is None

    diff = views.paired(res, "new", "old", reps=50)
    # A_np: new 0.75 vs old 1.0; B_all_dm: both 0.5625 (old ranks 2, 4, 1 under weights 2, 1, 1).
    assert np.isclose(diff["composite"]["diff"], views.F1 * -0.25, atol=1e-4)
    assert np.isclose(diff["composite_old"]["diff"], views.OLD_F1 * -0.25 + views.OLD_F2RHO * (0.5 - 0.75), atol=1e-4)
    assert "composite" not in views.paired(plain, "new", "old", reps=50)
    assert "| new − old |" in views.markdown_paired({("new", "old"): diff})
    assert "0.161·A_np" in views.markdown({m: rep[m] for m in ("new", "old")}, "t")
