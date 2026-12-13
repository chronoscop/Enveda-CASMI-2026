"""XENC-M's smoke comparison reading (scripts/probes/xenc_deploy/supp15_x.py; ruling D-M1 of TUNE R22 supplement 12, draft
runs/probes/xenc/m/deploy/supp_r22_12_draft.md): known answers on synthetic xenc_rows frames (s = abar a + e, X positions = the movable
rows in descending s over the movable W positions)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "probes" / "xenc_deploy"))
import supp15_x as S  # noqa: E402

ABAR = 2.5
N = 50
PINNED = (0, 7, 19)


def _finish(df, abar=ABAR):
    """s and X positions of every molecule (movable rows re-ordered by descending s, ties by W position; pinned rows stay)."""
    out = []
    for _, g in df.groupby("molecule_id", sort=False):
        g = g.sort_values("pos_w").copy()
        s = abar * g.a.to_numpy() + g.e.to_numpy()
        pos_w, pinned = g.pos_w.to_numpy(), g.pinned.to_numpy()
        pos_x = pos_w.copy()
        mv = np.flatnonzero(~pinned)
        pos_x[mv[np.lexsort((pos_w[mv], -s[mv]))]] = np.sort(pos_w[mv])
        g["s"], g["pos_x"] = s, pos_x
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _ref(n_mol=20):
    """Molecules with a = 2 .. -2 (adjacent s gaps .204), e = 0 except row 10 (e -.174: rows 10 and 11 .03 apart in s), 3 pinned rows."""
    rows = []
    for i in range(n_mol):
        e = np.zeros(N)
        e[10] = -0.174
        pinned = np.isin(np.arange(N), PINNED)
        rows.append(pd.DataFrame({"molecule_id": f"m{i:02d}", "official_key": [f"m{i:02d}_k{r:02d}" for r in range(N)],
                                  "pos_w": np.arange(1, N + 1), "pinned": pinned, "a": np.linspace(2.0, -2.0, N),
                                  "e": np.where(pinned, 0.0, e)}))
    return _finish(pd.concat(rows, ignore_index=True))


def _base(df):
    return df[["molecule_id", "official_key", "pos_w", "pinned", "a", "e"]].copy()


def _tail_swap(run, mid, at=N):
    """W noise: the molecule's last W row leaves and a new row enters at W position `at` (the rows from `at` on move down by one)."""
    g = _base(run[run.molecule_id == mid]).sort_values("pos_w")
    keep = g[g.pos_w < N].copy()
    keep.loc[keep.pos_w >= at, "pos_w"] += 1
    a_new = float(g.a[g.pos_w == at].iloc[0]) + 0.001
    new = pd.DataFrame({"molecule_id": [mid], "official_key": [f"{mid}_new"], "pos_w": [at], "pinned": [False], "a": [a_new], "e": [0.0]})
    return _finish(pd.concat([_base(run[run.molecule_id != mid]), keep, new], ignore_index=True))


def test_two_identical_runs_pass():
    ref = _ref()
    rep = S.judge(ref.copy(), ref)
    assert rep["verdict"] == "pass" and rep["n_differing"] == 0 and rep["order_flips_beyond_0_02"] == 0
    assert rep["order_flips_beyond_0_02_common_a"] == 0 and rep["alpha_bar_abs_diff_max"] < 1e-12 and rep["pass_supplement_15"]


def test_w_drift_flips_the_literal_line_only():
    ref = _ref()
    run = _base(ref)
    sel = (run.molecule_id == "m03") & (run.pos_w == 11)          # row 10 (0-based): .03 above row 11 in s; a drifts by -.02
    run.loc[sel, "a"] -= 0.02
    run = _finish(run)
    rep = S.judge(run, ref)
    assert rep["order_flips_beyond_0_02"] == 1 and not rep["pass_supplement_15"]      # the literal reading of supplement 15 fails
    assert rep["order_flips_beyond_0_02_common_a"] == 0 and rep["order_flips_by_molecule"] == {"m03": {"literal": 1, "common_a": 0}}
    assert rep["guards"] == {"coverage": True, "abar": True, "w_drift": True} and rep["verdict"] == "pass"


def test_an_order_change_of_xenc_m_itself_fails():
    ref = _ref()
    run = _base(ref)
    run.loc[(run.molecule_id == "m05") & (run.pos_w == 12), "e"] += 0.04    # e moves row 11 above row 10 (e |d| .04 <= .05)
    rep = S.judge(_finish(run), ref)
    assert rep["order_flips_beyond_0_02_common_a"] == 1 and rep["lines"]["order_drift_adjusted"] is False and rep["verdict"] == "fail"


def test_the_e_lines_and_pins_fail():
    ref = _ref()
    run = _base(ref)
    run.loc[(run.molecule_id == "m01") & (run.pos_w == 30), "e"] += 0.06
    assert S.judge(_finish(run), ref)["lines"]["e_lines"] is False
    run = _base(ref)
    run.loc[(run.molecule_id == "m02") & (run.pos_w == 40), "pinned"] = True
    rep = S.judge(_finish(run), ref)
    assert rep["lines"]["pins"] is False and rep["verdict"] == "fail"


def test_guards_ask_for_a_look_not_a_pass():
    ref = _ref()
    rep = S.judge(_finish(_base(ref), abar=ABAR + 0.02), ref)                # every list's abar moved by .02 > .01
    assert rep["lines"]["order_drift_adjusted"] and rep["guards"]["abar"] is False and rep["verdict"] == "investigate"
    run = _base(ref)
    run.loc[(run.molecule_id == "m04") & (run.pos_w == 45), "a"] += 0.06     # W drift .06 > .05
    rep = S.judge(_finish(run), ref)
    assert rep["guards"]["w_drift"] is False and rep["verdict"] == "investigate"


def test_more_than_two_differing_molecules_pass_only_as_w_noise_at_the_tail():
    ref = _ref()
    run = ref
    for mid, at in (("m00", N), ("m06", N - 1), ("m09", N - 2)):          # one row in, one out, inside the last 3 W positions
        run = _tail_swap(run, mid, at)
    rep = S.judge(run, ref)
    assert rep["n_differing"] == 3 and rep["differing_all_w_noise"] and rep["lines"]["row_set"] and rep["verdict"] == "pass"
    assert rep["differing_detail"]["m09"]["pos_w_only_run"] == [N - 2] and rep["differing_detail"]["m09"]["pos_w_only_ref"] == [N]
    deep = _tail_swap(run, "m11", 30)                                       # a row entering at W position 30: not the tail
    rep = S.judge(deep, ref)
    assert rep["differing_detail"]["m11"]["w_noise"] is False and rep["lines"]["row_set"] is False and rep["verdict"] == "fail"
    rep = S.judge(_tail_swap(ref, "m11", 30), ref)                         # two or fewer: supplement 15 as before
    assert rep["n_differing"] == 1 and rep["lines"]["row_set"] and rep["verdict"] == "pass"


def test_a_differing_molecule_with_other_pins_or_large_drift_is_not_w_noise():
    ref = _ref()
    run = ref
    for mid in ("m00", "m06", "m09"):
        run = _tail_swap(run, mid)
    bad = _base(run)
    bad.loc[(bad.molecule_id == "m06") & (bad.pos_w == 20), "a"] += 0.08
    rep = S.judge(_finish(bad), ref)
    assert rep["differing_detail"]["m06"]["w_noise"] is False and rep["verdict"] == "fail"
    bad = _base(run)
    bad.loc[(bad.molecule_id == "m09") & (bad.pos_w == 30), "pinned"] = True
    rep = S.judge(_finish(bad), ref)
    assert rep["differing_detail"]["m09"]["common_pins_equal"] is False and rep["verdict"] == "fail"


def test_too_few_molecules_with_the_same_rows_ask_for_a_look():
    ref = _ref()
    run = ref
    for i in range(7):
        run = _tail_swap(run, f"m{i:02d}")
    rep = S.judge(run, ref)
    assert rep["lines"]["row_set"] and rep["guards"]["coverage"] is False and rep["verdict"] == "investigate"


@pytest.mark.parametrize("manifest, code", [({"arch": "xenc_m", "s_star_missing": 0}, 0), ({"arch": "xenc_m", "s_star_missing": 1}, 1),
                                            ({"arch": "s0r", "s_star_missing": 0}, 1)])
def test_the_command_checks_the_reference_file_and_the_manifest(tmp_path, monkeypatch, manifest, code):
    ref = _ref()
    for d in ("run", "ref"):
        (tmp_path / d).mkdir()
        ref.to_parquet(tmp_path / d / "xenc_rows.parquet", index=False)
    (tmp_path / "run" / "submission_manifest.json").write_text(json.dumps({"xenc": manifest}))
    sha = hashlib.sha256((tmp_path / "ref" / "xenc_rows.parquet").read_bytes()).hexdigest()
    out = tmp_path / "out.json"
    base = ["supp15_x.py", "--run", str(tmp_path / "run"), "--ref", str(tmp_path / "ref"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", base + ["--expect-ref-sha", "0" * 64])
    with pytest.raises(SystemExit) as ex:
        S.main()
    assert ex.value.code == 2 and not out.exists()
    monkeypatch.setattr(sys, "argv", base + ["--expect-ref-sha", sha, "--xenc-m-manifest"])
    with pytest.raises(SystemExit) as ex:
        S.main()
    rep = json.loads(out.read_text())
    assert ex.value.code == code and rep["verdict"] == ("pass" if code == 0 else "fail") and rep["ref_rows_sha256"] == sha


def test_w_only_reports_w_alone_for_two_re_rankers(tmp_path, monkeypatch):
    ref = _ref()
    run = _base(_tail_swap(ref, "m02"))
    run["e"] = np.where(run.pinned, 0.0, 1.0 + np.arange(len(run)) % 7)      # another re-ranker's e on the same W
    run = _finish(run)
    for d, df in (("run", run), ("ref", ref)):
        (tmp_path / d).mkdir()
        df.to_parquet(tmp_path / d / "xenc_rows.parquet", index=False)
    out = tmp_path / "w.json"
    monkeypatch.setattr(sys, "argv", ["supp15_x.py", "--run", str(tmp_path / "run"), "--ref", str(tmp_path / "ref"), "--out", str(out), "--w-only"])
    with pytest.raises(SystemExit) as ex:
        S.main()
    rep = json.loads(out.read_text())
    assert ex.value.code == 0 and rep["mode"].startswith("w_only") and "verdict" not in rep and "e_median" not in rep
    assert rep["differing_molecules"] == ["m02"] and rep["differing_all_w_noise"] and "e_abs_diff_common" not in rep["differing_detail"]["m02"]
    assert rep["w_drift"]["a_abs_diff"]["max"] == 0.0
