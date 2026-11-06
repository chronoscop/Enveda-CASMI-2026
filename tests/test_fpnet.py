"""models/fpnet.py (model C at inference) against the CV's own reading of arm C (scripts/probes/m2_arms/arms.ArmC.merged_logits,
common.polarity_groups, arms.majority_adduct_row, common.score_rows), restated here line by line as the reference: same merged inputs,
same batches, same logits, same scores. scripts/check_c_equivalence.py does the same against the CV's stored logits and features."""
import numpy as np
import pandas as pd
import torch

from casmi.models import fpnet as N

ADDUCTS = ["[M+H]+", "[M+Na]+", "[M-H]-", "[M+Cl]-", "[2M+H]+"]


def _reference_logits(model, spectra, peak_lists, adduct_index, batch=128):
    """arms.ArmC.merged_logits + _forward + _mean_by, with the library's per-row arrays (spectra) and the model's adduct rows."""
    p = spectra

    def polarity_groups(row_ids, polarity):                       # common.polarity_groups
        out = []
        for sign in (1, -1):
            part = [int(r) for r in row_ids if polarity[r] == sign]
            if part:
                out.append(part)
        if not out:
            out.append([int(r) for r in row_ids])
        return out

    def majority_adduct_row(rows, adduct):                        # arms.majority_adduct_row
        values = [str(adduct[r]) for r in rows]
        best = sorted(set(values), key=lambda v: (-values.count(v), v))[0]
        return rows[values.index(best)]

    row_adduct = np.array([adduct_index[a] for a in p.adduct], np.int64)
    items_rows, precursor, adduct, energy, known, merged, mode, owner = [], [], [], [], [], [], [], []
    for q, (pr, kr) in enumerate(zip(peak_lists, peak_lists)):
        for part in polarity_groups(range(len(kr)), np.array([p.polarity[r] for r in kr])):
            rows = np.asarray([pr[i] for i in part], np.int64)
            keep = np.asarray([kr[i] for i in part], np.int64)
            items_rows.append(rows)
            precursor.append(float(np.median(p.precursor[keep])))
            adduct.append(row_adduct[majority_adduct_row(keep.tolist(), p.adduct)])
            e = p.energy[keep]
            has = np.isfinite(e)
            energy.append(float(e[has].mean()) if has.any() else 0.0)
            known.append(float(has.any()))
            merged.append(min(float(np.maximum(1.0, p.ce_count[keep]).sum()), 8.0))
            mode.append(float(p.polarity[keep[0]]))
            owner.append(q)
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in items_rows])])
    flat, precursor = np.concatenate(items_rows), np.asarray(precursor)
    adduct, energy, known, merged, mode = (np.asarray(x) for x in (adduct, energy, known, merged, mode))
    n_items = len(ptr) - 1
    out_mz, out_y, out_n = np.zeros((n_items, N.MAX_PEAKS), np.float32), np.zeros((n_items, N.MAX_PEAKS), np.float32), np.zeros(n_items, np.int64)
    N.fixed_items(ptr.astype(np.int64), flat.astype(np.int64), np.asarray(precursor, np.float64), p.mz, p.intensity, p.offsets, N.MERGE_TOL,
                  N.PEAK_FLOOR, N.MAX_PEAKS, out_mz, out_y, out_n)
    order = np.argsort(out_n, kind="stable")
    logits = torch.empty((n_items, model.n_bits))
    with torch.no_grad():
        for s in range(0, n_items, batch):
            pick = order[s:s + batch]
            args = N.model_args(torch.device("cpu"), out_mz[pick], out_y[pick], out_n[pick], precursor[pick], adduct[pick], energy[pick],
                                known[pick], merged[pick], mode[pick])
            with torch.autocast("cuda", dtype=torch.bfloat16):    # a no-op on CPU tensors, as in the probe's CPU timing
                z, _ = model.model(*args)
            logits[torch.as_tensor(pick)] = z.float()
    owner = torch.as_tensor(np.asarray(owner))
    total = torch.zeros((len(peak_lists), logits.shape[1])).index_add_(0, owner, logits)
    return (total / torch.bincount(owner, minlength=len(peak_lists)).clamp_min(1).unsqueeze(1).float()).numpy()


def _fixture(seed=0, n_rows=40):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(0, 30, n_rows)
    sizes[3] = 0                                                   # an empty spectrum
    sizes[5] = 200                                                 # more peaks than the input keeps
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    precursor = rng.uniform(150, 900, n_rows)
    precursor[7] = np.nan                                          # NaN precursor -> 0, as LibraryPeaks
    mz = np.concatenate([np.sort(rng.uniform(40, max(p if np.isfinite(p) else 300, 60) + 5, s)) for p, s in zip(precursor, sizes)]).astype(np.float32)
    for a, b in ((9, 10), (11, 12)):                                # exact and near (< 0.005 Da) m/z ties between spectra
        if sizes[a] and sizes[b]:
            mz[offsets[b]] = mz[offsets[a]] + (0.0 if a == 9 else 0.003)
    intensity = rng.uniform(0.0005, 1.0, offsets[-1]).astype(np.float32)
    adduct = rng.choice(ADDUCTS + ["[M+K]+"], n_rows)               # [M+K]+ never parses here: no charge sign below
    polarity = np.where(np.char.endswith(adduct.astype(str), "-"), -1, 1).astype(float)
    polarity[adduct == "[M+K]+"] = 0
    ce_low = rng.choice([20.0, 40.0, np.nan], n_rows)
    ce_high = np.where(np.isfinite(ce_low), ce_low + rng.choice([0.0, 20.0], n_rows), np.nan)
    ce_count = np.where(np.isfinite(ce_low), rng.integers(1, 4, n_rows), 0).astype(float)
    return N.Spectra(mz, intensity, offsets, precursor, adduct, polarity, ce_low, ce_high, ce_count)


def _queries(n_rows, seed=1):
    rng = np.random.default_rng(seed)
    rows = rng.permutation(n_rows).tolist()
    queries, at = [], 0
    while at < n_rows:
        k = int(rng.integers(1, 6))
        queries.append(rows[at:at + k])
        at += k
    return queries


def _model(n_bits=48, seed=0):
    torch.manual_seed(seed)
    net = N.build_model(n_bits, len(ADDUCTS), d=32, layers=2, heads=4).eval()
    return N.FPNetC(net, ADDUCTS, n_bits, torch.device("cpu"))


def test_merged_inputs_follow_the_cv_reading():
    spectra = _fixture()
    queries = [[0, 1, 2], [3], [4, 5]]
    spectra.polarity[[0, 1, 2]] = [1, -1, 0]                       # mixed: an unsigned spectrum joins no group
    spectra.adduct[[0, 1, 2]] = ["[M+H]+", "[M-H]-", "[M+K]+"]
    spectra.polarity[[4, 5]] = [0, 0]                              # no sign at all: one group of both
    index = {a: i for i, a in enumerate(ADDUCTS)}
    ptr, flat, precursor, adduct, energy, known, merged, mode, owner = N.merged_items(spectra, queries, index, fallback={1: 0, -1: 2, 0: 0})
    assert owner.tolist() == [0, 0, 1, 2] and np.diff(ptr).tolist() == [1, 1, 1, 2]
    assert flat.tolist() == [0, 1, 3, 4, 5] and mode.tolist() == [1.0, -1.0, float(spectra.polarity[3]), 0.0]
    assert precursor[3] == np.median(spectra.precursor[[4, 5]])
    assert merged.max() <= 8.0 and set(known.tolist()) <= {0.0, 1.0}


def test_majority_adduct_ties_alphabetical():
    assert N.majority_adduct(["[M+Na]+", "[M+H]+"]) == "[M+H]+"
    assert N.majority_adduct(["[M+Na]+", "[M+Na]+", "[M+H]+"]) == "[M+Na]+"


def test_query_logits_equal_the_cv_reading():
    spectra = _fixture()
    spectra.adduct[spectra.adduct == "[M+K]+"] = "[M+H]+"        # the reference maps every row's adduct
    queries = _queries(len(spectra.precursor))
    c = _model()
    ours = N.query_logits(c, spectra, queries, batch=7, precision="fp32")
    reference = _reference_logits(c, spectra, queries, c.adduct_index, batch=7)
    assert ours.shape == (len(queries), c.n_bits) and ours.dtype == np.float32
    assert np.array_equal(ours, reference)


def test_unknown_adduct_falls_back_by_sign():
    spectra = _fixture()
    queries = _queries(len(spectra.precursor))
    c = _model()
    try:
        N.query_logits(c, spectra, queries, precision="fp32")
        raise AssertionError("an adduct outside the vocabulary must raise without the fallback")
    except KeyError:
        pass
    out = N.query_logits(c, spectra, queries, precision="fp32", fallback_adducts=True)
    assert np.isfinite(out).all()


def test_full_size_model_loads(tmp_path):
    torch.manual_seed(1)
    net = N.build_model(16, 3)
    torch.save({"model": net.state_dict(), "step": 25000, "n_bits": 16, "adducts": ["a", "b", "c"]}, tmp_path / "final.pt")
    c = N.load_fpnet(tmp_path / "final.pt", torch.device("cpu"))
    assert c.n_bits == 16 and c.adducts == ["a", "b", "c"] and not c.model.training
    assert N.inference_precision(c) == "fp32"


def test_spectra_from_a_test_table_match_the_library_metadata():
    from casmi.data.library import curate_lists, spectrum_metadata
    table = pd.DataFrame({"adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"], "precursor_mz": [300.1, 299.1, np.nan],
                          "collision_energy_ev": [[20.0, 40.0], [], None], "ms2_mzs": [[100.0, 150.0, 400.0], [90.0], [50.0, 50.0]],
                          "ms2_normalized_intensities": [[1.0, 0.5, 0.2], [1.0], [0.3, 0.4]], "instrument_type": ["timsTOF"] * 3})
    curated = curate_lists(table.ms2_mzs.tolist(), table.ms2_normalized_intensities.tolist(), table.precursor_mz.to_numpy(float))[:3]
    s = N.Spectra.from_table(table, (*curated, table.precursor_mz.to_numpy(float)))
    meta = spectrum_metadata(table, {})
    assert s.polarity.tolist() == [1.0, -1.0, 1.0] and s.precursor.tolist() == [300.1, 299.1, 0.0]
    assert s.ce_count.tolist() == [2.0, 0.0, 0.0] and s.energy[0] == 30.0 and np.isnan(s.energy[1:]).all()
    assert np.diff(s.offsets).tolist() == [2, 1, 1]                 # 400 > precursor + 2 dropped; equal m/z merged
    assert s.adduct.tolist() == meta.adduct.astype(str).tolist()
