"""The class-1 guards wired into FINAL-REVIEW (scripts/probes/final_review/fr_common.py, add.py) on the stored CV readings.

Needs the local run artifacts (runs/m3_*, runs/probes/final_pair, runs/probes/m1/rank, and ENSEMBLE-SURVEY's AX construction);
skipped on a checkout without them. Reproduces: (1) the seen ruler gives M-1's / R-ax0's A_np^seen levels of the two finals; (2) the
construction ENSEMBLE-SURVEY's Caruana selection built on the honest main cell with the closed R-ax0 trees in the library (nested
selection, runs/probes/ensemble_survey/rk/A_p1_cold.parquet) gains +.0072 on the honest main cell against final A but the guards
reject it (A_np -.33 on the stored rows, its A_np^seen not computable; A_x -.27), and an automatic choice of switches skips it."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/root/Enveda-CASMI-2026")
AX_RANKS = DATA / "runs" / "probes" / "ensemble_survey" / "rk" / "A_p1_cold.parquet"
AX_SHA256 = "af15e784625b1f2ad71e5b39bc3dcc9f1e0eb79ca902b463226530e918683c26"
NEEDED = [DATA / "runs" / "m3_20261025T063530Z" / "results.parquet", DATA / "runs" / "probes" / "final_pair" / "cv_ranks.parquet",
          DATA / "runs" / "probes" / "final_pair" / "cstrict_rr.parquet", DATA / "runs" / "probes" / "m1" / "rank" / "low_f0.parquet"]

pytestmark = pytest.mark.skipif(not all(p.is_file() for p in NEEDED), reason="local FINAL-REVIEW / M-1 run artifacts not present")


@pytest.fixture(scope="module")
def fr():
    sys.path.insert(0, str(REPO / "scripts" / "probes" / "final_review"))
    import fr_common
    return fr_common


@pytest.fixture(scope="module")
def data(fr):
    return fr.Data(reps=200)


def test_seen_ruler_reproduces_the_stored_a_np_seen_levels(fr, data):
    sr = data.seen_ruler()
    assert sr is not None and len(sr.inst) == 250
    a = sr.rr(*fr.STORED_MIX["A"])
    b = sr.rr(*fr.STORED_MIX["B"])
    assert float(a.mean()) == pytest.approx(0.9415115881135062, abs=1e-9)      # runs/probes/r_ax0/seen.json, levels A (base)
    assert float(b.mean()) == pytest.approx(0.9470708437761071, abs=1e-9)      # levels B (base)
    assert set(a.index) == set(data.qidx[data.stick.masks["A_np"]])


@pytest.mark.skipif(not AX_RANKS.is_file(), reason="ENSEMBLE-SURVEY's AX construction not present")
def test_ax_construction_gains_on_the_honest_cell_but_the_guards_reject_it(fr, data):
    assert hashlib.sha256(AX_RANKS.read_bytes()).hexdigest() == AX_SHA256
    r = pd.read_parquet(AX_RANKS).set_index("qidx").rank_m3.reindex(data.qidx)
    assert not r.isna().any()
    if "AXcold" not in data.rr:
        data.add("AXcold", cv_rank=r.to_numpy(np.int64), ref="A")
    honest = fr.cv_cells(data, "AXcold", "A")["honest_main"]
    assert honest[0] == pytest.approx(0.0072, abs=0.0002) and honest[1] > 0          # passes the honest-cell part of the bar
    g = fr.guard_verdict(data, "AXcold", "A")
    assert not g["ok"]
    assert g["A_np^seen"]["source"].startswith("A_np stored rows") and g["A_np^seen"]["value"] == pytest.approx(-0.3255, abs=0.001)
    assert g["A_x"]["value"] == pytest.approx(-0.2658, abs=0.001) and not g["A_x"]["ok"]
    allowed = fr.switch_guards(data, cons=["AXcold", "Five"])
    assert allowed["AXcold+B"] is False and allowed["A+AXcold"] is False
    assert allowed["Five+B"] is True                                                     # a neutral switch stays allowed
    R = np.array([[0.004, 0.0052, 0.001], [0.003, 0.0049, 0.002]])                      # toy world draws: columns A, AXcold, Five
    pt = fr.pair_table(R, ["A", "AXcold", "Five"], allowed=allowed, boot=10)
    assert pt["best"] in ("A+AXcold", "AXcold+B")                                       # unconstrained: the trade wins
    assert pt["best_guarded"] in ("A+B", "A+Five") and set(pt["guard_rejected"]) == {"A+AXcold", "AXcold+B"}


def test_production_switch_with_seen_ruler_passes(fr, data):
    g = fr.guard_verdict(data, "Five", "A")
    assert g["A_np^seen"]["source"] == "A_np^seen" and g["ok"]
