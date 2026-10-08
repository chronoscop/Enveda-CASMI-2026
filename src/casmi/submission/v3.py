"""v3 submission entry point: the CV's own ranking code applied to test.parquet.

Runs unchanged in the offline Kaggle notebook (scripts/build_submission.py) and on the pod as a dry run
(scripts/predict.py). Inputs: the competition files and a small bundle (scripts/export_bundle.py) with
the candidate pool and the training-label -> official-key map. The spectral library is rebuilt here from
train.parquet with the same functions the CV used, so nothing derived from it has to be uploaded. It is
written under /tmp, because everything under /kaggle/working is saved as notebook output.

Sanity check: test spectra whose curated peaks and precursor equal a training spectrum are matched to
that structure. The released placeholder test is made of training copies, so its MRR against those
matches must be ~1; the hidden test should have no matches.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..assets import available_cpus
from ..data.library import Library, build_library, curate_lists
from ..metric.checks import configure_rdkit, metric_self_check
from ..retrieval.entropy import SearchParams, search_view
from ..retrieval.rank import Ranker, neutral_mass

BUNDLE_MARKER = "casmi_bundle.json"
FALLBACK_SMILES = "C"


def find_competition_dir(data_dir=None):
    if data_dir:
        return Path(data_dir)
    hits = sorted({p.parent for p in Path("/kaggle/input").rglob("test.parquet") if (p.parent / "train.parquet").is_file()})
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one competition dir with train.parquet + test.parquet, got {hits}")
    return hits[0]


def find_bundle(bundle_dir=None):
    if bundle_dir:
        return Path(bundle_dir)
    hits = sorted(p.parent for p in Path("/kaggle/input").rglob(BUNDLE_MARKER))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one attached casmi bundle ({BUNDLE_MARKER}), got {hits}")
    return hits[0]


def _test_bundles(test, params):
    """Curate test spectra exactly like the library, then build each molecule's search-view bundle."""
    precursor = pd.to_numeric(test.precursor_mz, errors="coerce").to_numpy(dtype=np.float64)
    mz32, in32, offsets, removed, hashes = curate_lists(test.ms2_mzs.tolist(), test.ms2_normalized_intensities.tolist(), precursor)
    v_mz, v_in, v_off, _ = search_view(mz32, in32, offsets, precursor, params)
    spectra = []
    for i in range(len(test)):
        mass, sign = neutral_mass(precursor[i], str(test.adduct.iat[i]))
        spectra.append((mass, sign, v_mz[v_off[i]:v_off[i + 1]], v_in[v_off[i]:v_off[i + 1]]))
    return spectra, hashes, int(removed.sum())


def placeholder_check(test, hashes, library, ranked_keys):
    """MRR against training spectra identical to test spectra (expected ~1 on the placeholder test)."""
    meta = library.meta
    precursor = pd.to_numeric(test.precursor_mz, errors="coerce").round(4).to_numpy()
    lookup = pd.DataFrame({"peak_hash": meta.peak_hash.to_numpy(), "precursor": meta.precursor_mz.round(4).to_numpy(),
                           "official_key": meta.official_key.to_numpy()}).drop_duplicates(["peak_hash", "precursor"])
    found = pd.DataFrame({"molecule_id": test.molecule_id.astype(str).to_numpy(), "peak_hash": hashes,
                          "precursor": precursor}).merge(lookup, on=["peak_hash", "precursor"], how="inner")
    if found.empty:
        return {"matched_spectra": 0, "note": "no test spectrum equals a training spectrum (expected for the hidden test)"}
    answers = found.groupby("molecule_id").official_key.agg(lambda s: s.value_counts().index[0])
    rr = []
    for molecule_id, key in answers.items():
        keys = ranked_keys.get(molecule_id, [])
        rr.append(1.0 / (keys.index(key) + 1) if key in keys else 0.0)
    return {"matched_spectra": int(len(found)), "matched_molecules": int(len(answers)), "mrr_vs_matches": round(float(np.mean(rr)), 4)}


def validate_submission(submission, test, top_k=25):
    expected = set(test.molecule_id.astype(str))
    ids = submission.molecule_id.astype(str)
    if ids.duplicated().any() or set(ids) != expected:
        raise AssertionError("Submission must contain every test molecule_id exactly once")
    counts = submission.smiles.str.split(";").map(len)
    if submission.smiles.isna().any() or (counts < 1).any() or (counts > top_k).any():
        raise AssertionError(f"Each molecule needs 1..{top_k} SMILES")
    return {"rows": int(len(submission)), "mean_guesses": round(float(counts.mean()), 2)}


def run(bundle_dir=None, data_dir=None, out_dir="/kaggle/working", work_dir="/tmp/casmi_work", top_k=25,
        threads=None):
    import numba
    timings, started = {}, time.monotonic()
    out_dir, work = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rdkit = configure_rdkit({"rdkit_wheel_dir": None, "allow_internet_install": False})
    metric_self_check(work)
    numba.set_num_threads(max(1, min(int(threads or available_cpus()), numba.config.NUMBA_NUM_THREADS)))
    bundle, data = find_bundle(bundle_dir), find_competition_dir(data_dir)
    config = json.loads((bundle / BUNDLE_MARKER).read_text(encoding="utf-8"))
    params = SearchParams(**config["search_params"])
    print(f"Bundle {bundle} ({config['method']}); data {data}; numba threads {numba.get_num_threads()}", flush=True)

    t = time.monotonic()
    labels = pd.read_parquet(bundle / "label_keys.parquet")
    build_library(data / "train.parquet", dict(zip(labels.normalized_smiles, labels.official_key)), work / "library",
                  above_da=float(config["library_above_precursor_da"]))
    library = Library(work / "library")
    view_mz, view_in, view_off, _ = search_view(np.load(work / "library" / "mz.npy"), np.load(work / "library" / "intensity.npy"),
                                                np.load(work / "library" / "offsets.npy"), library.meta.precursor_mz.to_numpy(), params)
    timings["library_seconds"] = round(time.monotonic() - t, 1)

    t = time.monotonic()
    pool = pd.read_parquet(bundle / "pool.parquet")
    ranker = Ranker(pool, library, {"mz": view_mz, "intensity": view_in, "offsets": view_off}, params.tolerance_da,
                    window_ppm=float(config["window_ppm"]))
    test = pd.read_parquet(data / "test.parquet")
    spectra, hashes, removed = _test_bundles(test, params)
    rows_by_molecule = test.reset_index(drop=True).groupby(test.molecule_id.astype(str).to_numpy()).indices
    smiles = pool.output_smiles.to_numpy()
    keys = pool.official_key.to_numpy()
    records, ranked_keys = [], {}
    for molecule_id, rows in rows_by_molecule.items():
        ranked = ranker.rank([spectra[i] for i in rows], "library")
        top = ranked.pool_ids[:top_k]
        ranked_keys[molecule_id] = keys[top].tolist()
        records.append({"molecule_id": molecule_id, "smiles": ";".join(smiles[top]) if len(top) else FALLBACK_SMILES,
                        "n_spectra": int(len(rows)), "n_candidates": ranked.n_candidates, "window": ranked.window,
                        "top1_library_sim": float(ranked.library_sim[0]) if len(top) else 0.0})
    timings["ranking_seconds"] = round(time.monotonic() - t, 1)
    ranked = pd.DataFrame(records)
    submission = ranked[["molecule_id", "smiles"]]
    report = validate_submission(submission, test, top_k)
    submission.to_csv(out_dir / "submission.csv", index=False)
    ranked.drop(columns=["smiles"]).to_csv(out_dir / "submission_diagnostics.csv", index=False)
    summary = {"method": config["method"], "bundle": config, "rdkit": rdkit, "validation": report,
               "test_spectra": int(len(test)), "test_molecules": int(len(rows_by_molecule)),
               "test_peaks_removed_above_precursor_plus_2da": removed,
               "windows": ranked.window.value_counts().to_dict(), "candidates_median": float(ranked.n_candidates.median()),
               "top1_library_sim_quantiles": ranked.top1_library_sim.quantile([0.1, 0.5, 0.9]).round(3).tolist(),
               "placeholder_check": placeholder_check(test, hashes, library, ranked_keys),
               "timings": {**timings, "total_seconds": round(time.monotonic() - started, 1)}}
    (out_dir / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("submission.csv validated:", json.dumps({k: summary[k] for k in ("validation", "placeholder_check", "timings")}), flush=True)
    return summary
