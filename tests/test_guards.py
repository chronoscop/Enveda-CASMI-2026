"""Class-1 guards (casmi.evaluation.guards): verdicts on the readings and the hard constraint inside a selection loop.

The readings in the first test are ENSEMBLE-SURVEY's (2026-11-27): a Caruana selection on the honest main cell over the stored ranker
groups picked the closed R-ax0 trees (honest main cell +.0072), which the guards must reject (A_np -.326, A_x -.266)."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from casmi.evaluation.guards import GuardSpec, MeanConstraint, evaluate  # noqa: E402

AX_LIKE = {"A_np^seen": None, "A_np": (-0.3255, -0.3676, -0.2839), "A_x": (-0.2658, -0.2719, -0.2597)}
NEUTRAL = {"A_np^seen": (0.0043, -0.0033, 0.0130), "A_np": (0.0043, -0.0035, 0.0127), "A_x": (0.0108, 0.0089, 0.0128)}


def test_ax_like_construction_is_rejected_with_the_stored_row_fallback():
    g = evaluate(AX_LIKE)
    assert not g["ok"]
    assert not g["A_np^seen"]["ok"] and not g["A_x"]["ok"]
    assert g["A_np^seen"]["source"].startswith("A_np stored rows")      # A_np^seen not computable -> flagged fallback
    assert g["A_np^seen"]["value"] == pytest.approx(-0.3255)


def test_neutral_construction_passes_on_both_statistics():
    assert evaluate(NEUTRAL)["ok"]
    assert evaluate(NEUTRAL, GuardSpec(stat="lower"))["ok"]
    assert evaluate(NEUTRAL)["A_np^seen"]["source"] == "A_np^seen"


def test_point_and_lower_bound_differ_near_the_line():
    near = {"A_np^seen": (-0.0022, -0.0109, 0.0065), "A_x": (-0.0028, -0.0049, -0.0007)}
    assert evaluate(near)["ok"]                                          # point estimates >= -.005
    low = evaluate(near, GuardSpec(stat="lower"))
    assert not low["ok"] and not low["A_np^seen"]["ok"] and low["A_x"]["ok"]
    assert not evaluate(near, GuardSpec(ax_min=0.0))["ok"]                # thresholds are parameters


def test_a_guard_without_readings_fails():
    g = evaluate({"A_np^seen": None, "A_np": None, "A_x": (0.0, -0.001, 0.001)})
    assert not g["ok"] and g["A_np^seen"]["source"] == "missing"
    assert not evaluate({})["ok"]
    with pytest.raises(ValueError):
        GuardSpec(stat="median")


def test_mean_constraint_turns_a_greedy_selection_away_from_the_class1_trade():
    rng = np.random.default_rng(0)
    n = 4000
    masks = {"A_np": np.zeros(n, bool), "A_x": np.zeros(n, bool)}
    masks["A_np"][:250] = True
    masks["A_x"][250:1250] = True
    objective = np.zeros(n)
    objective[1250:] = 1.0 / (n - 1250)            # the yardstick sees classes 2-3 only (as the honest main cell sees no A_np / A_x)
    inc = rng.uniform(0.6, 1.0, n)
    cands = {"good": inc + np.where(np.arange(n) >= 1250, 0.002, 0.0),
             "ax": np.where(masks["A_np"] | masks["A_x"], inc - 0.3, inc + 0.007)}
    gain = {k: float(objective @ (v - inc)) for k, v in cands.items()}
    assert max(gain, key=gain.get) == "ax"                                 # unconstrained: the trade wins
    con = MeanConstraint.from_spec(masks, inc, GuardSpec())
    allowed = [k for k, v in cands.items() if con(v)]
    assert allowed == ["good"]
    rep = con.report(cands["ax"])
    assert rep["A_np^seen"] == pytest.approx(-0.3) and rep["A_x"] == pytest.approx(-0.3)
    seen_inc = inc.copy()                                                  # a separate seen-ruler RR for the A_np guard
    con2 = MeanConstraint.from_spec(masks, inc, GuardSpec(), rr_ref_seen=seen_inc)
    assert not con2({"A_np^seen": seen_inc - 0.01, "A_x": inc})
    assert con2({"A_np^seen": seen_inc, "A_x": inc})
