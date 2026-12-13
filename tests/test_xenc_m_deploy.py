"""XENC-M in the submission (casmi.submission.xenc with an "arch": "xenc_m" overlay, casmi.submission.xenc_m; TUNE registration R22-h,
R22 supplement 10): the feature module is the research m_feats.py byte for byte; a zero stand-in keeps every list (X = W, shifted rows
included); pinned rows never move and their evidence never reaches a movable row's logit (pins are not keys); a / a_u are the pandas route
in the unshifted space; the inputs do not depend on how molecules are grouped into blocks; the overlay refuses other modules, matchers,
names and K_train; the non-strict guards on the XENC-M path (an injected molecule failure keeps only that molecule's S list, failures
beyond the budget keep every S list, an in-run ll mismatch keeps the molecule's S list, a scoring failure is retried list by list, strict
raises) and the CUDA chunk split. CPU, synthetic inputs."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from casmi.models.forward import ForwardScorer
from casmi.submission import xenc as X
from casmi.submission import xenc_m as XM


@pytest.fixture(autouse=True)
def _keep_torch_rng():
    """Model construction draws from torch's global generator; restore it so that these tests never change another test's draws."""
    state = torch.random.get_rng_state()
    yield
    torch.random.set_rng_state(state)


# ------------------------------------------------------------------------------------------------------------- synthetic molecules
class _Scorer:
    floor, max_peaks, eps = 0.01, 64, 1e-4
    device = torch.device("cpu")

    def _peaks(self, mz, intensity, precursor):
        return ForwardScorer._peaks(self, mz, intensity, precursor)


def _mols(n_mol=4, seed=0, rows=(9, 6, 7, 5, 8, 6, 7, 9, 5, 6), spectra=(2, 1, 3, 2, 1, 2, 3, 1, 2, 2)):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_mol):
        raw = []
        for _ in range(spectra[i % len(spectra)]):
            n = int(rng.integers(3, 14))
            mz = np.sort(rng.uniform(50, 300, n)).astype(np.float32)
            add = ("[M+H]+", "[M-H]-", "[M+Na]+")[int(rng.integers(0, 3))]
            raw.append((mz, rng.uniform(0.0, 1.0, n).astype(np.float32), 320.0, add, rng.normal(size=23).astype(np.float32)))
        k = rows[i % len(rows)]
        out.append({"i": i, "rows": np.arange(k) + 100 * i, "raw": raw, "formulas": ["C10H12O2"] * k})
    return out


def _evidence(lay, mol_index, bad_rate=0.05):
    """Per pair (molecule i, used spectrum j, row r) deterministic evidence, so a molecule's values do not depend on its block."""
    ev = X.empty_outputs(lay)
    for bi, i in enumerate(mol_index):
        n, nu = int(lay["n_cand"][bi]), int(lay["n_used"][bi])
        for j in range(nu):
            for r in range(n):
                p = int(lay["pair0"][bi]) + j * n + r
                rng = np.random.default_rng([int(i), j, r, 7])
                a, m = int(lay["pair_pk0"][p]), int(lay["pair_npk"][p])
                for f in X.FAMILIES:
                    e = ev[f]
                    e["bad"][p] = rng.random() < bad_rate
                    e["ll"][p] = -rng.random() * 3
                    if f in X.FWD_FAMILIES:
                        e["cos"][p], e["unm"][p] = rng.random(), rng.random()
                        e["miss_p"][p] = np.where(rng.random(8) < 0.6, rng.random(8), 0.0)
                        e["miss_mz"][p] = rng.uniform(40, 330, 8)
                        e["miss_loss"][p] = rng.random(8) < 0.3
                        e["q"][a:a + m] = rng.random(m) * 0.5
                    else:
                        e["pnull"][p], e["matched"][p] = rng.random(), rng.random()
                        e["logq"][a:a + m] = -rng.random(m) * 4
                        e["expl"][a:a + m] = rng.random(m)
                        e["hit"][a:a + m] = rng.random(m) < 0.5
    return ev


def _metas(mols, seed=1, shift=True, n_pin=2):
    rng = np.random.default_rng(seed)
    out = []
    for m in mols:
        n = len(m["rows"])
        u = np.sort(rng.normal(size=n))[::-1].copy()
        o = np.where(rng.random(n) < 0.3, -rng.random(n), 0.0) if shift else np.zeros(n)
        final = u + o
        order = np.argsort(-final, kind="stable")          # S order: final descending
        pinned = np.zeros(n, bool)
        pinned[rng.choice(n, min(n_pin, n - 2), replace=False)] = True
        out.append({"pinned": pinned, "u": u[order], "final": final[order], "s_star": float(rng.random()) if m["i"] % 3 else np.nan})
    return out


def _inputs(mols, metas):
    lay = X.layout(mols, _Scorer())
    return XM.block_inputs(lay, _evidence(lay, [m["i"] for m in mols]), metas), lay


def test_the_feature_module_is_the_research_file_byte_for_byte():
    h = hashlib.sha256(open(XM.F.__file__, "rb").read()).hexdigest()
    assert h == XM.RESEARCH_SHA256["m_feats.py"] == "1e8a5988eaad1594e4b60a5645acdf2f6c79bbb02120b5fc00018a1df2f48432"


def test_a_lin_and_a_u_are_the_pandas_route_in_the_unshifted_space():
    mols = _mols(4)
    metas = _metas(mols)
    inp, _ = _inputs(mols, metas)
    for j, m in enumerate(metas):
        r = inp.rows_of([j])
        z = np.zeros(len(r), np.int64)
        assert np.array_equal(inp.a_u[r], XM.F.z_by_list(m["u"], m["u"], z)[0])
        assert np.array_equal(inp.a_lin[r], XM.F.z_by_list(m["u"], m["final"], z)[0])
        sh = m["final"] != m["u"]
        assert np.array_equal(inp.a_u[r] != inp.a_lin[r], sh)          # a^u differs from a_lin exactly on the shifted rows
        sd = np.std(m["u"], ddof=1)
        assert np.allclose(inp.phi_raw[j, 0], np.log(max(sd, 1e-6)))
        mv = np.sort(m["u"][~m["pinned"]])[::-1]
        assert np.isclose(inp.phi_raw[j, 1], (mv[0] - mv[1]) / sd) and inp.phi_raw[j, 1] >= 0
        assert inp.phi_raw[j, 2] == (m["s_star"] if math.isfinite(m["s_star"]) else 0.0)


def test_inputs_do_not_depend_on_the_block():
    mols = _mols(5, seed=3)
    metas = _metas(mols, seed=4)
    together, _ = _inputs(mols, metas)
    alone = XM.MInputs.concat([_inputs([m], [t])[0] for m, t in zip(mols, metas)])
    for k in XM.MInputs.LIST + XM.MInputs.ROW + ("lp_cls", "peak38", "peak_y", "rel", "spec_cond", "ev9", "miss_p", "miss_valid", "miss_cons"):
        assert np.array_equal(getattr(together, k), getattr(alone, k), equal_nan=getattr(together, k).dtype.kind == "f"), k
    for li in range(5):
        a, b = XM.make_batch(together, [li]), XM.make_batch(alone, [li])
        for k in ("ev35", "peak38", "rel", "cls", "miss", "phi_raw", "a_lin"):
            assert np.array_equal(a[k], b[k]), k


def _matcher(tmp_path, kind, seed=0, name=None):
    return XM.MatcherM(XM.standin_file(tmp_path / (name or f"{kind}{seed}.pt"), kind, seed), torch.device("cpu"))


def test_a_zero_standin_keeps_every_list_and_a_random_one_moves_only_movable_rows(tmp_path):
    mols = _mols(6, seed=5)
    metas = _metas(mols, seed=6)
    inp, _ = _inputs(mols, metas)
    lists = np.arange(inp.n)
    (lo, e), = XM.predict([_matcher(tmp_path, "zero")], inp, lists, torch.device("cpu"))
    assert np.all(e == 0.0) and np.allclose(lo, inp.a_lin)
    rl = np.repeat(lists, inp.n_rows)
    assert np.array_equal(X.reorder_positions(lo, rl, inp.pos, inp.pinned), inp.pos)    # X = W, shifted rows included
    preds = XM.predict([_matcher(tmp_path, "random", s) for s in range(3)], inp, lists, torch.device("cpu"))
    s = np.mean([p[0] for p in preds], axis=0)
    new = X.reorder_positions(s, rl, inp.pos, inp.pinned)
    assert np.array_equal(new[inp.pinned], inp.pos[inp.pinned]) and not np.array_equal(new, inp.pos)
    assert all(np.all(p[1][inp.pinned] == 0.0) for p in preds)
    for li in lists:
        assert sorted(new[rl == li]) == sorted(inp.pos[rl == li])


def test_pinned_rows_are_not_keys(tmp_path):
    """KAT-Mpad on the submission path: any evidence on the pinned rows leaves every movable row's logit unchanged, bit for bit."""
    mols = _mols(4, seed=7)
    metas = _metas(mols, seed=8)
    lay = X.layout(mols, _Scorer())
    ev = _evidence(lay, [m["i"] for m in mols])
    m = [_matcher(tmp_path, "random", 11)]
    a = XM.predict(m, XM.block_inputs(lay, ev, metas), np.arange(4), torch.device("cpu"))[0][0]
    rng = np.random.default_rng(0)
    for bi, t in enumerate(metas):
        n = int(lay["n_cand"][bi])
        for j in range(int(lay["n_used"][bi])):
            for r in np.flatnonzero(t["pinned"]):
                p = int(lay["pair0"][bi]) + j * n + r
                pk = slice(int(lay["pair_pk0"][p]), int(lay["pair_pk0"][p] + lay["pair_npk"][p]))
                for f in X.FAMILIES:
                    ev[f]["ll"][p] = rng.normal() * 5
                    ev[f]["bad"][p] = not ev[f]["bad"][p]
                    if f in X.FWD_FAMILIES:
                        ev[f]["q"][pk] = rng.random(pk.stop - pk.start)
                        ev[f]["miss_p"][p] = rng.random(8)
                    else:
                        ev[f]["logq"][pk] = -rng.random(pk.stop - pk.start) * 9
    inp_b = XM.block_inputs(lay, ev, metas)
    b = XM.predict(m, inp_b, np.arange(4), torch.device("cpu"))[0][0]
    mv = ~inp_b.pinned
    assert np.array_equal(a[mv], b[mv])


def test_cuda_chunks_split_by_cells_and_keep_the_order():
    mols = _mols(10, seed=9)
    inp, _ = _inputs(mols, _metas(mols, seed=10))
    chunks, _ = XM.eval_chunks(inp, np.arange(10), 4)
    whole = np.concatenate(chunks)
    assert sorted(whole) == list(range(10)) and np.all(np.diff(inp.pmax[whole]) >= 0)
    for c in chunks:
        subs = XM.split_chunk(inp, c, XM.cells(inp, c[:1]) + 1)
        assert np.array_equal(np.concatenate(subs), c) and all(len(s) == 1 or XM.cells(inp, s) <= XM.cells(inp, c[:1]) + 1 for s in subs)


# ------------------------------------------------------------------------------------------------------------- the overlay
def _bundle(tmp_path):
    b = tmp_path / "bundle"
    b.mkdir()
    cfg = {"forward": {"weights": "mlp8.pt"}, "forward3": {"weights": "ffprod.pt", "kind": "fragfwd"}}
    slots = [{"prefix": "gfwd", "weights": "l24.pt"}, {"prefix": "gfwd768", "weights": "l768.pt"}, {"prefix": "ffwdl", "weights": "ffl24.pt", "kind": "fragfwd"}]
    fams = {}
    for f, w in (("mlp8", "mlp8.pt"), ("ffprod", "ffprod.pt"), ("l24", "l24.pt"), ("l768", "l768.pt"), ("ffl24", "ffl24.pt")):
        (b / w).write_bytes(f.encode())
        fams[f] = {"weights": w, "sha256": X.file_sha256(b / w)}
    return b, cfg, slots, fams


def _overlay(tmp_path, n=2, **change):
    b, cfg, slots, fams = _bundle(tmp_path)
    ov = tmp_path / "ov"
    ov.mkdir()
    mats = []
    for s in range(n):
        XM.standin_file(ov / f"m{s}.pt", "random", s)
        mats.append({"file": f"m{s}.pt", "sha256": X.file_sha256(ov / f"m{s}.pt")})
    keys = ["KA", "KB", "KC"]
    (ov / "k_train.txt").write_text("\n".join(keys) + "\n")
    sha, nk = X.key_table_sha256(keys)
    src = {m: X.file_sha256(getattr({"casmi/submission/xenc.py": X, "casmi/submission/xenc_m.py": XM,
                                     "casmi/submission/xenc_m_feats.py": XM.F}[m], "__file__")) for m in X.M_MODULES}
    spec = {"format": X.SPEC_FORMAT, "arch": "xenc_m", "standin": False, "k": X.K, "config": "M-noaux", "feature_version": XM.F.FEATURE_VERSION,
            "feature_names": XM.FEATURE_NAMES, "matchers": mats, "families": fams, "k_train": {"file": "k_train.txt", "n": nk, "sha256": sha},
            "block_molecules": 16, "fallback_budget": 0.1, "src_sha256": src}
    spec.update(change)
    (ov / X.SPEC_FILE).write_text(json.dumps(spec))
    return ov, b, cfg, slots, keys


def test_the_overlay_loads_an_xenc_m_spec_and_checks_k_train(tmp_path):
    ov, b, cfg, slots, keys = _overlay(tmp_path)
    o = X.XencOverlay(ov, b, cfg, slots, torch.device("cpu"))
    assert o.arch == "xenc_m" and len(o.matchers) == 2 and o.summary()["arch"] == "xenc_m"
    assert o.check_keys(keys + [None, ""]) == set(keys)
    with pytest.raises(X.XencError):
        o.check_keys(keys[:2])


@pytest.mark.parametrize("change", [{"feature_version": "xenc_m_v0"}, {"config": "M-full"}, {"k": 25},
                                    {"src_sha256": {"casmi/submission/xenc.py": "0" * 64}}, {"arch": "transformer"}])
def test_the_overlay_refuses_other_specs(tmp_path, change):
    ov, b, cfg, slots, _ = _overlay(tmp_path)
    spec = json.loads((ov / X.SPEC_FILE).read_text())
    if "src_sha256" in change:
        spec["src_sha256"] = dict(spec["src_sha256"], **change["src_sha256"])
    else:
        spec.update(change)
    (ov / X.SPEC_FILE).write_text(json.dumps(spec))
    with pytest.raises(X.XencError):
        X.XencOverlay(ov, b, cfg, slots, torch.device("cpu"))


def test_the_overlay_refuses_a_changed_matcher_file(tmp_path):
    ov, b, cfg, slots, _ = _overlay(tmp_path)
    XM.standin_file(ov / "m1.pt", "random", 99)
    with pytest.raises(X.XencError):
        X.XencOverlay(ov, b, cfg, slots, torch.device("cpu"))


# ------------------------------------------------------------------------------------------------------------- the guards (XENC-M path)
class _OverlayM:
    arch = "xenc_m"

    def __init__(self, matchers, block=3, budget=0.10):
        self.matchers, self.block, self.budget = matchers, block, budget
        self.family_config = {f: {} for f in X.FAMILIES}

    def summary(self):
        return {"block_molecules": self.block, "arch": self.arch}


def _xrun(tmp_path, n=6, kind="random", strict=False, block=3, budget=0.10, bad_ref=None, seed=12):
    """An XencRun (arch xenc_m) on n synthetic molecules, the evidence by evidence_hook (deterministic per pair), the run's own
    reference ll = the evidence's recomputed ll (bad_ref: that molecule's reference is shifted: its ll check fails)."""
    mols = _mols(n, seed=seed)
    metas = _metas(mols, seed=seed + 1)
    ids = [m["rows"] for m in mols]
    table = pd.DataFrame({"qidx": np.repeat(np.arange(n), [len(x) for x in ids]), "pool_id": np.concatenate(ids)})
    R = len(table)
    final = np.concatenate([t["final"] for t in metas])
    u = np.concatenate([t["u"] for t in metas])
    s_dump = {"veto": np.zeros(R, bool), "final": final, "unshifted": u}
    pinned_keys = {f"K{int(x)}" for m, t in zip(mols, metas) for x in m["rows"][t["pinned"]]}
    structures = {"keys": lambda x: [f"K{int(v)}" for v in x], "formulas": lambda x: ["C10H12O2"] * len(x), "smiles": lambda x: [f"S{v}" for v in x],
                  "graphs": lambda smiles, workers: {}, "bits": None}
    raw = {m["i"]: m["raw"] for m in mols}
    ref = {f: np.zeros(R) for f in X.FAMILIES}
    r0 = 0
    for m in mols:                     # the run's own scores = the recomputed ll of each molecule's evidence
        lay = X.layout([m], _Scorer())
        ev = _evidence(lay, [m["i"]])
        for f in X.FAMILIES:
            ref[f][r0:r0 + len(m["rows"])] = X.recomputed_ll(lay, ev, f) + (1.0 if m["i"] == bad_ref else 0.0)
        r0 += len(m["rows"])
    matchers = [_matcher(tmp_path, kind, s, name=f"g{kind}{s}.pt") for s in range(2)]
    r = X.XencRun(_OverlayM(matchers, block, budget), pinned_keys, strict, lambda cfg: _Scorer(), structures, lambda i: raw[i],
                  [f"m{i}" for i in range(n)], log=lambda *a, **k: None)
    r.references = {"forward": (ref["mlp8"], None), "forward3": (ref["ffprod"], None)}
    r.slots = [{"prefix": p} for p in ("gfwd", "gfwd768", "ffwdl")]
    r.s_star = np.asarray([t["s_star"] for t in metas])
    r.evidence_hook = lambda group, lay: _evidence(lay, [m["i"] for m in group])
    slot_scores = [(ref["l24"], None), (ref["l768"], None), (ref["ffl24"], None)]
    return r, ids, table, s_dump, slot_scores, pd.DataFrame({"qidx": np.arange(n)}), metas


def test_the_xenc_m_path_reorders_and_a_zero_standin_is_w(tmp_path):
    r, ids, table, s_dump, ss, q, metas = _xrun(tmp_path, kind="zero")
    out = r(ids, table, s_dump, ss, q)
    assert r.info["active"] and r.info["arch"] == "xenc_m" and r.info["failed"] == 0 and r.info["s_star_missing"] == 2
    assert all(np.array_equal(a, b) for a, b in zip(out, ids)) and r.info["lists_changed"] == 0
    rows = r.rows_frame()
    assert {"a", "a_u", "e", "s"} <= set(rows.columns) and (rows.e == 0).all()
    r, ids, table, s_dump, ss, q, metas = _xrun(tmp_path, kind="random")
    out = r(ids, table, s_dump, ss, q)
    assert r.info["active"] and r.info["lists_changed"] > 0
    for o, i, t in zip(out, ids, metas):
        assert np.array_equal(o[t["pinned"]], i[t["pinned"]]) and sorted(o) == sorted(i)


def test_an_injected_molecule_keeps_only_its_s_list(tmp_path, monkeypatch):
    monkeypatch.setenv(X.FAIL_ENV, "m4")
    r, ids, table, s_dump, ss, q, metas = _xrun(tmp_path, n=10, block=3)      # budget 10% of 10 molecules: one failure allowed
    monkeypatch.delenv(X.FAIL_ENV)
    out = r(ids, table, s_dump, ss, q)
    assert r.info["active"] and r.info["failed"] == 1 and r.info["failed_molecules"] == ["m4"] and r.info["processed"] == 9
    assert np.array_equal(out[4], ids[4]) and sum(not np.array_equal(o, i) for o, i in zip(out, ids)) >= 5


def test_failures_beyond_the_budget_keep_every_s_list(tmp_path, monkeypatch):
    monkeypatch.setenv(X.FAIL_ENV, "m1,m4")
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=10, block=3, budget=0.10)
    monkeypatch.delenv(X.FAIL_ENV)
    out = r(ids, table, s_dump, ss, q)
    assert not r.info["active"] and r.info["disabled"] == "fallback budget exceeded" and r.info["failed"] == 2
    assert all(np.array_equal(a, b) for a, b in zip(out, ids))


def test_an_ll_mismatch_keeps_the_molecules_s_list_and_strict_raises(tmp_path):
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3, budget=0.5, bad_ref=2)
    out = r(ids, table, s_dump, ss, q)
    assert r.info["active"] and r.info["failed_molecules"] == ["m2"] and np.array_equal(out[2], ids[2])
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3, strict=True, bad_ref=2)
    with pytest.raises(X.XencError):
        r(ids, table, s_dump, ss, q)


def test_a_scoring_failure_is_retried_list_by_list(tmp_path, monkeypatch):
    real = XM.predict
    calls = []

    def flaky(matchers, MD, lists, device, **kw):
        calls.append(len(lists))
        if len(lists) > 1 or int(lists[0]) == 3:
            raise RuntimeError("scoring broke")
        return real(matchers, MD, lists, device, **kw)
    monkeypatch.setattr(XM, "predict", flaky)
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3, budget=0.5)
    out = r(ids, table, s_dump, ss, q)
    assert r.info["active"] and r.info["failed_molecules"] == ["m3"] and np.array_equal(out[3], ids[3])
    assert calls[0] == 6 and calls[1:] == [1] * 6 and "retried_list_by_list" in r.info["matcher_chunks"]
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3, strict=True)
    with pytest.raises(RuntimeError):
        r(ids, table, s_dump, ss, q)


def test_the_block_grouping_does_not_change_the_scores(tmp_path):
    a, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=7, block=2)
    oa = a(ids, table, s_dump, ss, q)
    b, *_ = _xrun(tmp_path, n=7, block=7)
    ob = b(ids, table, s_dump, ss, q)
    assert all(np.array_equal(x, y) for x, y in zip(oa, ob))
    fa, fb = a.rows_frame(), b.rows_frame()
    assert np.array_equal(fa.s.to_numpy(), fb.s.to_numpy()) and np.array_equal(fa.a_u.to_numpy(), fb.a_u.to_numpy())


def test_an_xenc_m_failure_outside_strict_keeps_every_s_list_and_never_reaches_the_s_arm(tmp_path):
    """critique_p2 N5 (e) on the XENC-M path: an exception inside the XENC-M stages keeps every S list (X = W) and is never seen by the S
    arm's own guard (apply_gl_arm's fallback to A'); strict raises."""
    from test_xenc_deploy import _stage_x
    from test_gl_arm import _same_lists
    r, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3)

    def broken(*a, **k):
        raise RuntimeError("XENC-M broke inside")
    r._match_m = broken
    out = r(ids, table, s_dump, ss, q)
    assert not r.info["active"] and "XENC-M broke inside" in r.info["disabled"] and all(np.array_equal(a, b) for a, b in zip(out, ids))
    r2, *_ = _xrun(tmp_path, n=6, block=3)
    r2._apply = broken
    got, info, gate, _ = _stage_x(r2)
    ref, _, _, _ = _stage_x(None)
    assert info["active"] and "fallback" not in info and _same_lists(got[0], ref[0])
    r3, ids, table, s_dump, ss, q, _ = _xrun(tmp_path, n=6, block=3, strict=True)
    r3._match_m = broken
    with pytest.raises(RuntimeError):
        r3(ids, table, s_dump, ss, q)


def test_a_cuda_out_of_memory_moves_the_sub_chunk_to_the_cpu(tmp_path, monkeypatch):
    """The CUDA path of xenc_m.predict: a sub-chunk that runs out of GPU memory is scored on the CPU copies of the matchers (the GPU
    transfer is simulated to fail with torch.cuda.OutOfMemoryError; the CPU results equal a plain CPU run's within float32 noise)."""
    mols = _mols(6, seed=21)
    inp, _ = _inputs(mols, _metas(mols, seed=22))
    ms = [_matcher(tmp_path, "random", s, name=f"oom{s}.pt") for s in range(2)]
    ref = XM.predict(ms, inp, np.arange(6), torch.device("cpu"))
    real = XM.raw_tensors

    def fake(b, device):
        if getattr(device, "type", str(device)) == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(b, device)
    monkeypatch.setattr(XM, "raw_tensors", fake)
    rec = {}
    got = XM.predict(ms, inp, np.arange(6), torch.device("cuda"), cuda_cells=XM.cells(inp, [0]) + 1, record=rec)
    assert rec["sub_chunks"] >= 2 and rec["cpu_fallback_sub_chunks"] == rec["sub_chunks"]
    for (lo_a, e_a), (lo_b, e_b) in zip(ref, got):
        assert np.allclose(lo_a, lo_b, atol=1e-5) and np.allclose(e_a, e_b, atol=1e-5)
