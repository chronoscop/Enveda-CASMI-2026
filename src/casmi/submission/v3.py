"""v3 submission entry point: the CV's own ranking code applied to test.parquet.

Runs unchanged in the offline Kaggle notebook (scripts/build_submission.py) and locally as a dry run
(scripts/predict.py). Inputs: the competition files and a small bundle (scripts/export_bundle.py) with
the candidate pool and the training-label -> official-key map. The spectral library is rebuilt here from
train.parquet with the same functions the CV used, so nothing derived from it has to be uploaded. It is
written under /tmp, because everything under /kaggle/working is saved as notebook output.

Methods (casmi_bundle.json "method"): "m0_library_search" ranks by library similarity then mass;
"m1" adds the analog search, the two specialists and the dispatcher (retrieval/m1.py), with the analog,
score and dispatch parameters chosen on the CV and written into the bundle; it also needs the pool's
ECFP array (ecfp4_2048.npy). "m3" ranks the window candidates with the learned ranker (ranker/inference.py:
the CV's feature builder on live candidates, analog lists and M2 scores; LightGBM model m3_model.txt).
With a "pubchem" block in the bundle config, each molecule's PubChem candidates (retrieval/pubchem_channel.py,
worker processes) join its pool candidates before M3 ranks them; the block index (chem/pubchem_blocks.py,
about 2 GB) is a separate Kaggle dataset, checked against the key and SHA256 the bundle records.

Model C (bundle block "m2c", scripts/export_bundle.py --c-model; 2026-11-06): the ranker groups it names ("main" = m3.models, "blend" =
m3.blend.models) read the M2-family features (ranker.features.M2_FAMILY) of a second fingerprint model, our FPNet rewrite
(models/fpnet.py: query logits from the merged spectra) scored against wide fingerprints of each candidate's canonical tautomer
(chem/wide_fp.py: the pool's from c_pool_taut.parquet, PubChem and generated ones from their records), every other feature and
every candidate set unchanged (retrieval stays on M2). Without the block nothing of this runs.

Sanity check: test spectra whose curated peaks and precursor equal a training spectrum are matched to
that structure. The released placeholder test is made of training copies, so its MRR against those
matches must be ~1; the hidden test should have no matches. Dry runs only: mask_test_structures=True
hides those matched structures from the reference library (a class-2-like run of the placeholder), and
mask_test_pool=True also from the candidate pool, so they can only come back through PubChem.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import paths
from ..assets import available_cpus
from ..data.library import Library, build_library, curate_lists, instrument_family
from ..metric.checks import configure_rdkit, metric_self_check
from ..retrieval.analog import AnalogParams
from ..retrieval.entropy import SearchParams, search_view
from ..retrieval.fusion import Dispatch, ScoreParams
from ..retrieval.m1 import M1Ranker
from ..retrieval.rank import Ranker, neutral_mass
from .gl_arm import GATE_PREFIX, GL_BLOCK, GLArm, GLGate, apply_gl_arm, gate_threshold, gl_switch, threshold_record

BUNDLE_MARKER = "casmi_bundle.json"
FALLBACK_SMILES = "C"
# The competition's test.parquet before the scoring rerun: 1,213 copies of enveda-180 training spectra (400 molecules). A Kaggle
# commit run on it only smoke-tests every stage on SMOKE_MOLECULES molecules (2026-10-19: the full pipeline is
# dry-run locally; the GPU quota goes to the scoring rerun, which replaces the file with the hidden test and runs in full).
PLACEHOLDER_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
SMOKE_MOLECULES = 20
_DEVICE = None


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
    """Curate test spectra exactly like the library, then build each molecule's search-view bundle.
    Also returns the curated peaks (mz, intensity, offsets, precursor) for the M2 features."""
    precursor = pd.to_numeric(test.precursor_mz, errors="coerce").to_numpy(dtype=np.float64)
    mz32, in32, offsets, removed, hashes = curate_lists(test.ms2_mzs.tolist(), test.ms2_normalized_intensities.tolist(), precursor)
    v_mz, v_in, v_off, _ = search_view(mz32, in32, offsets, precursor, params)
    spectra = []
    for i in range(len(test)):
        mass, sign = neutral_mass(precursor[i], str(test.adduct.iat[i]))
        spectra.append((mass, sign, v_mz[v_off[i]:v_off[i + 1]], v_in[v_off[i]:v_off[i + 1]]))
    return spectra, hashes, int(removed.sum()), (mz32, in32, offsets, precursor)


def find_pubchem_index(pubchem_config, pubchem_dir=None):
    """The PubChem block index the bundle was built with: pubchem_dir, else an attached Kaggle dataset, else
    the local asset directory (local dry runs). Its manifest key and every file's SHA256 must match the bundle."""
    from ..chem.pubchem_blocks import FILES, file_sha256
    key = pubchem_config["index_key"]
    if pubchem_dir:
        candidates = [Path(pubchem_dir)]
    else:
        kaggle = Path("/kaggle/input")
        candidates = sorted({p.parent for p in kaggle.rglob("block_offsets.npy")}) if kaggle.is_dir() else []
        candidates.append(paths.artifacts_dir() / "pubchem_blocks" / key)
    for directory in candidates:
        manifest = directory / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("key") != key:
            continue
        bad = [name for name in FILES if file_sha256(directory / name) != pubchem_config["sha256"][name]]
        if bad:
            raise AssertionError(f"PubChem index {directory}: files differ from the bundle's record: {bad}")
        return directory
    raise FileNotFoundError(f"No PubChem block index with key {key} (looked in {[str(c) for c in candidates]})")


def compute_device():
    """CUDA when present and usable, else the CPU. A tiny matmul must run: an image's torch build may lack kernels
    for the attached GPU, and the notebook has to finish either way. Inference is float32 on both (no autocast)."""
    import torch
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                x = torch.ones((8, 8), device="cuda")
                float((x @ x).sum())
                _DEVICE = torch.device("cuda")
            except Exception as error:   # noqa: BLE001 - any CUDA failure means: stay on the CPU
                print(f"CUDA present but unusable ({error!r}); running on the CPU", flush=True)
    return _DEVICE


def find_popularity(popularity_config, popularity_dir=None):
    """The PubChem popularity table (scripts/build_popularity.py) the bundle was built with: popularity_dir, else an
    attached Kaggle dataset, else the local artifact directory. Its manifest key and file SHA256s must match the bundle."""
    from ..chem.pubchem_blocks import file_sha256
    key = popularity_config["key"]
    if popularity_dir:
        candidates = [Path(popularity_dir)]
    else:
        kaggle = Path("/kaggle/input")
        candidates = sorted({p.parent for p in kaggle.rglob("counts.npy")}) if kaggle.is_dir() else []
        candidates.append(paths.artifacts_dir() / "pubchem_popularity" / key)
    for directory in candidates:
        manifest = directory / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("key") != key:
            continue
        bad = [name for name, digest in popularity_config["sha256"].items() if file_sha256(directory / name) != digest]
        if bad:
            raise AssertionError(f"Popularity table {directory}: files differ from the bundle's record: {bad}")
        return directory
    raise FileNotFoundError(f"No popularity table with key {key} (looked in {[str(c) for c in candidates]})")


def find_popularity_split(split_config, popularity_directory):
    """The split table (scripts/build_popularity_split.py) the bundle was built with: an attached Kaggle dataset (counts.npy and
    manifest.json; export_popularity_dataset.py --split-table), split/ next to the popularity table, else the local artifact.
    Its manifest key and file SHA256s must match the bundle."""
    from ..chem.pubchem_blocks import file_sha256
    key = split_config["key"]
    kaggle = Path("/kaggle/input")
    candidates = sorted({p.parent for p in kaggle.rglob("manifest.json")}) if kaggle.is_dir() else []
    candidates += [Path(popularity_directory) / "split", paths.artifacts_dir() / "pubchem_popularity_split" / key]
    for directory in candidates:
        manifest = directory / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("key") != key:
            continue
        bad = [name for name, digest in split_config["sha256"].items() if file_sha256(directory / name) != digest]
        if bad:
            raise AssertionError(f"Popularity split table {directory}: files differ from the bundle's record: {bad}")
        return directory
    raise FileNotFoundError(f"No popularity split table with key {key} (looked in {[str(c) for c in candidates]})")


def _popularity_counts(config, popularity_dir, candidates, keys, alias=None, with_official=False):
    """[len(candidates), 3] PubChem counts of each candidate row's structure (keys: official key per extended pool id), with
    the split table's counts appended ([len(candidates), 11]) when the bundle uses POPULARITY_SPLIT_FEATURES. alias (POPKEY, off
    by default): one alias key per extended pool id (popularity_alias_keys); the counts are then the element-wise max of the
    official key's and the alias key's (casmi.chem.popularity.lookup_with_alias; an alias '' or equal to the official key adds
    nothing). with_official (with alias): also return the official-key counts, from the same table load: (counts, official)."""
    from ..chem.popularity import Popularity
    directory = find_popularity(config["popularity"], popularity_dir)
    split = find_popularity_split(config["popularity_split"], directory) if "popularity_split" in config else None
    table = Popularity(directory, split)
    ids, inverse = np.unique(candidates.pool_id.to_numpy(np.int64), return_inverse=True)
    if alias is None:
        return table.lookup(np.asarray(keys, dtype=object)[ids])[inverse]
    from ..chem.popularity import lookup_with_alias
    counts = lookup_with_alias(table, np.asarray(keys, dtype=object)[ids], np.asarray(alias, dtype=object)[ids])[inverse]
    if not with_official:
        return counts
    return counts, table.lookup(np.asarray(keys, dtype=object)[ids])[inverse]


POPULARITY_ALIAS_KIND = "popularity_alias"


def find_popularity_alias(spec):
    """The popularity alias table a run asks for (scripts/export_popularity_alias.py; POPKEY, 2026-11-28): spec = its folder, or
    {"key": manifest key, "sha256": the table's SHA256, "dir": optional folder} (the notebook's record; without "dir" the attached
    Kaggle dataset whose manifest has the key). The table's SHA256 must equal its manifest's and, when given, the spec's.
    Returns (folder, manifest)."""
    from ..chem.pubchem_blocks import file_sha256
    from ..chem.popularity import ALIAS_FILE
    spec = {"dir": str(spec)} if isinstance(spec, (str, Path)) else dict(spec)
    if spec.get("dir"):
        candidates = [Path(spec["dir"])]
    else:
        kaggle = Path("/kaggle/input")
        candidates = sorted({p.parent for p in kaggle.rglob(ALIAS_FILE)}) if kaggle.is_dir() else []
    for directory in candidates:
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file() or not (directory / ALIAS_FILE).is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("kind") != POPULARITY_ALIAS_KIND or (spec.get("key") is not None and manifest.get("key") != spec["key"]):
            continue
        digest = file_sha256(directory / ALIAS_FILE)
        if digest != manifest.get("sha256") or (spec.get("sha256") and digest != spec["sha256"]):
            raise AssertionError(f"{directory / ALIAS_FILE}: SHA256 {digest} differs from the record "
                                 f"(manifest {manifest.get('sha256')}, run {spec.get('sha256')})")
        return directory, manifest
    raise FileNotFoundError(f"No popularity alias table {spec} (looked in {[str(c) for c in candidates]})")


def load_popularity_alias(alias_dir, manifest, pool):
    """The pool part of the alias keys, checked at load time (hard assertions; a Kaggle smoke exposes them): the table has the
    manifest's row count, unique official keys and no alias equal to its key; it is joined to the bundle's pool by official key (never
    by pool id: final B's pool has 208 more rows, inserted in mass order) and every key of the table must be in this pool, so the hit
    count equals the manifest's. Returns (alias key per pool row, '' = none; record)."""
    from ..chem.popularity import ALIAS_FILE
    table = pd.read_parquet(Path(alias_dir) / ALIAS_FILE, columns=["official_key", "alias_key"])
    if len(table) != int(manifest["rows"]) or table.official_key.duplicated().any():
        raise AssertionError(f"popularity alias table: {len(table):,} rows (manifest {manifest['rows']:,}) or duplicate keys")
    if (table.alias_key.fillna("") == "").any() or (table.alias_key == table.official_key).any():
        raise AssertionError("popularity alias table: empty aliases or aliases equal to their official key")
    pool_keys = pool.official_key.to_numpy(dtype=object)
    alias = table.set_index("official_key").alias_key.reindex(pool_keys).fillna("").to_numpy(dtype=object)
    hits = int((alias != "").sum())
    if hits != len(table):
        raise AssertionError(f"popularity alias table: {len(table) - hits:,} of its {len(table):,} keys are not in the bundle's pool")
    return alias, {"pool_aliases": hits}


def popularity_alias_keys(pool_alias, pool, extra, candidates, workers=1):
    """One alias key per extended pool id (the pool, then each table of extra: the PubChem structures, the generated structures):
    pool structures from the loaded alias table (load_popularity_alias), the PubChem structures the RDKit standard InChIKey14 of their
    output_smiles, computed here for the structures the candidate rows use (POPKEY: equal to PubChem's own InChIKey14 for 99.9995% of
    the CV's PubChem structures; '' when RDKit fails = no alias), generated structures none. Returns (alias keys, record: the PubChem
    structures and candidate rows whose alias differs from their official key)."""
    from ..chem.popularity import standard_keys
    parts = [np.asarray(pool_alias, dtype=object)]
    record = {}
    starts = np.cumsum([0, len(pool)] + [len(e) for e in extra])
    rows = candidates.pool_id.to_numpy(np.int64)
    ids = np.unique(rows)
    for j, e in enumerate(extra):
        alias = np.full(len(e), "", dtype=object)
        if j == 0:   # the PubChem channel's structures (add_pubchem: extra = [PubChem structures, generated structures])
            local = ids[(ids >= starts[1]) & (ids < starts[2])] - starts[1]
            t = time.monotonic()
            alias[local] = np.asarray(standard_keys(e.output_smiles.to_numpy(dtype=object)[local].tolist(), workers), dtype=object)
            differs = (alias != "") & (alias != e.official_key.to_numpy(dtype=object))
            in_pc = (rows >= starts[1]) & (rows < starts[2])
            record.update(pubchem_structures=int(len(local)), pubchem_key_seconds=round(time.monotonic() - t, 1),
                          pubchem_structures_alias_differs=int(differs[local].sum()),
                          pubchem_rows_alias_differs=int(differs[rows[in_pc] - starts[1]].sum()))
        parts.append(alias)
    alias = np.concatenate(parts)
    record["pool_rows_with_alias"] = int((alias[rows[rows < starts[1]]] != "").sum())
    return alias, record


ALIAS_ACTIVITY = ("pool_rows_with_alias", "pubchem_rows_alias_differs", "rows_raised")   # the smoke assertion (registration 6.8 M1)


def feature_columns(n_columns):
    """The count columns the popularity features read (casmi.ranker.features.add_popularity_features): with the split table n_syn, n_pmid
    and the kept depositor kinds (SPLIT_KEPT), without it n_sid, n_syn, n_pmid."""
    from ..chem.popularity import SPLIT_COLUMNS, SPLIT_KEPT
    return [1, 2] + [3 + SPLIT_COLUMNS.index(k) for k in SPLIT_KEPT] if n_columns > 3 else [0, 1, 2]


def _alias_counts(config, popularity_dir, candidates, ext_keys, pool_alias, pool, extra, workers, info, strict, with_rows):
    """POPKEY's popularity stage: (counts with the alias, official-key counts, per-row columns for the candidate dump or None). The
    batch part (the PubChem structures' RDKit keys and the lookups) falls back to the official-key counts on any error, printed and
    recorded in info, so a scoring rerun never fails on it; with strict (a smoke run) the error is raised instead, and the three
    activity numbers (ALIAS_ACTIVITY: the batch's pool candidate rows with an alias, its PubChem rows whose alias differs from their
    official key, candidate rows whose counts the alias raised) must all be > 0 (pool_aliases, the table's hits in the pool, is printed)."""
    try:
        alias, record = popularity_alias_keys(pool_alias, pool, extra, candidates, workers)
        counts, official = _popularity_counts(config, popularity_dir, candidates, ext_keys, alias=alias, with_official=True)
        raised = (counts != official).any(axis=1)
        raised_features = (counts[:, feature_columns(counts.shape[1])] != official[:, feature_columns(official.shape[1])]).any(axis=1)
        ids = candidates.pool_id.to_numpy(np.int64)
        starts = np.cumsum([0, len(pool)] + [len(e) for e in extra])
        source = np.searchsorted(starts, ids, side="right") - 1     # 0 = pool, 1 = PubChem, 2 = generated
        info.update(record, rows_raised=int(raised.sum()), rows_raised_features=int(raised_features.sum()),
                    rows_raised_pool=int(raised[source == 0].sum()), rows_raised_pubchem=int(raised[source == 1].sum()), rows=int(len(candidates)))
        print("Popularity alias: " + json.dumps({k: info.get(k) for k in ALIAS_ACTIVITY + (
            "pool_aliases", "rows_raised_features", "rows_raised_pool", "rows_raised_pubchem", "pubchem_structures", "pubchem_key_seconds", "rows")}),
            flush=True)
        if strict:   # (a run without the PubChem channel has no PubChem rows to count)
            zero = [k for k in ALIAS_ACTIVITY if not info.get(k) and (extra or k != "pubchem_rows_alias_differs")]
            if zero:
                raise AssertionError(f"smoke run: the popularity alias is not active ({zero} = 0)")
        rows = None
        if with_rows:
            from ..chem.popularity import COLUMNS, SPLIT_COLUMNS
            names = list(COLUMNS) + list(SPLIT_COLUMNS)
            rows = {"alias_key": alias[candidates.pool_id.to_numpy(np.int64)]}
            rows.update({f"popularity_{n}": counts[:, j] for j, n in enumerate(names[:counts.shape[1]])})
            rows.update({f"official_{n}": official[:, j] for j, n in enumerate(names[:official.shape[1]])})
        return counts, official, rows
    except Exception as error:   # the batch part only: the load-time checks ran before (load_popularity_alias)
        if strict:
            raise
        print(f"Popularity alias: {error!r}; this run falls back to the official-key counts", flush=True)
        info["error"] = repr(error)
        return _popularity_counts(config, popularity_dir, candidates, ext_keys), None, None


def alias_scoring(score_lists, popularity, popularity_official, shift, dump, arms, info=None, strict=False):
    """POPKEY scoring (registration 6.9 (b)). score_lists(popularity, dump, shift, popularity_official=None, dump_official=None)
    -> (lists, feature table) is one m3_orders call over the batch's candidate rows. With the official-key counts
    (popularity_official) and the bundle's source shift (or the research arms), that call scores one feature table twice, first with
    its popularity columns from the official-key counts: the source shift's estimate (pi-hat, o_gen) reads that score alone and the
    alias table gets the same offsets (m3_orders, SourceShift.fixed); the alias reaches the popularity features only. Deployment and
    the research arms take this same path; the arms also keep the official-key table's dump. Without a source shift and without the
    arms, or without the official-key counts (the option off, or the counts' own fallback), it is one pass, as before. Any error in
    the two-table pass falls back to the official-key counts in one pass (the production path), printed and recorded in
    info["scoring_error"]; with strict (a smoke run) or the arms (research) the error is raised.
    Returns (lists, feature table, (feature table, dump) of the official-key table for the arms, or None)."""
    if popularity_official is None or (shift is None and not arms):
        lists, features = score_lists(popularity, dump, shift)
        return lists, features, None
    dump_official = {} if arms else None
    try:
        lists, features = score_lists(popularity, dump, shift, popularity_official, dump_official)
    except Exception as error:
        if strict or arms:
            raise
        print(f"Popularity alias: the two-table pass failed ({error!r}); this run falls back to the official-key counts in one pass",
              flush=True)
        if info is not None:
            info["scoring_error"] = repr(error)
        if shift is not None:
            shift.fixed = shift.info = None
        if dump is not None:
            dump.clear()
        lists, features = score_lists(popularity_official, dump, shift)
        return lists, features, None
    return lists, features, ((features, dump_official) if arms else None)


def m2_logits(bundle, m2_config, test, curated):
    """Per-spectrum M2 logits of the test spectra (compute_device, float32): binned features + MLP
    (models/features.py), or peak tokens + transformer (models/transformer.py, M5) with the run's peak cap and floor."""
    import torch
    from ..data.library import spectrum_metadata
    from ..models.features import FeatureParams, binned_csr, condition_vector
    from ..models.fingerprint import GpuCSR, TrainParams, load_model, predict_batch, predict_logits
    params = FeatureParams(**m2_config["feature_params"])
    train_params = TrainParams(**m2_config["train_params"])
    mz, intensity, offsets, precursor = curated
    cond = torch.as_tensor(condition_vector(spectrum_metadata(test.reset_index(drop=True), {})))
    device = compute_device()
    if train_params.arch == "transformer":
        from ..models.transformer import PeakInputs, peak_arrays
        floor = train_params.peak_floor if train_params.peak_floor >= 0 else params.floor
        inputs = PeakInputs(*peak_arrays(mz, intensity, offsets, train_params.max_peaks, floor), precursor, cond, device)
    else:
        indptr, indices, values = binned_csr(mz, intensity, offsets, precursor, params)
        inputs = GpuCSR(indptr, indices, values, params.n_bins, device)
    model = load_model(bundle / m2_config["weights"], params.n_bins, cond.shape[1], train_params, device)
    return predict_logits(model, inputs, cond, np.arange(len(test)), batch_size=predict_batch(train_params)).cpu().numpy()


def _forward_scorer(bundle, forward_config):
    """ForwardScorer of the bundle's final forward model on compute_device() (FragForwardScorer for the fragment-level model)."""
    from ..models.forward import ForwardScorer, load_forward
    device = compute_device()
    if forward_config.get("kind") == "fragfwd":
        from ..models.fragforward import FragForwardScorer, load_fragforward
        return FragForwardScorer(load_fragforward(bundle, device, forward_config["weights"]), device, **forward_config.get("scorer", {}))
    if "weights" in forward_config:   # flat bundle files (Kaggle dataset uploads skip subdirectories)
        model, vocab = load_forward(bundle, device, forward_config["weights"], forward_config["vocab"])
    else:
        model, vocab = load_forward(bundle / forward_config["dir"], device)
    return ForwardScorer(model, vocab, device, **forward_config.get("scorer", {}))


def _verify_file(bundle, name, digest):
    from ..chem.pubchem_blocks import file_sha256
    if file_sha256(bundle / name) != digest:
        raise AssertionError(f"{name} differs from the bundle's record")


def c_groups(c_config, m3_config):
    """Ranker group indices (0 = main, 1 = blend) that read model C's M2 family."""
    names = list(c_config["groups"])
    if not names or set(names) - {"main", "blend"}:
        raise ValueError(f"m2c groups must be 'main' and / or 'blend', got {names}")
    if "blend" in names and not m3_config.get("blend"):
        raise ValueError("m2c names the blend group, the bundle has no m3 blend")
    return tuple(0 if name == "main" else 1 for name in names)


def c_model_logits(bundle, c_config, test, curated, molecule_rows):
    """Model C's logits of every test molecule ([n_molecules, n_bits] float32; models/fpnet.query_logits on compute_device()), the
    precision used and the model's selected bit positions. Precision: the bundle's (the one its rankers' C features were computed
    with); "bf16" = bfloat16 autocast on a GPU that runs it, else float32 (logged), "fp32" = float32 everywhere."""
    import torch
    from ..models.fpnet import Spectra, inference_precision, load_fpnet, query_logits
    for key in ("weights", "selected", "pool_taut"):
        _verify_file(bundle, c_config[key], c_config["sha256"][c_config[key]])
    selected = np.load(bundle / c_config["selected"])
    model = load_fpnet(bundle / c_config["weights"], compute_device())
    if model.n_bits != len(selected) or model.n_bits != int(c_config["n_bits"]):
        raise AssertionError(f"C model predicts {model.n_bits} bits; selection {len(selected)}, bundle {c_config['n_bits']}")
    wanted = c_config.get("precision", "bf16")
    if wanted not in ("bf16", "fp32"):
        raise ValueError(f"m2c precision {wanted!r}")
    precision = inference_precision(model) if wanted == "bf16" else "fp32"
    spectra = Spectra.from_table(test, curated)
    try:
        logits = query_logits(model, spectra, molecule_rows, precision=precision, fallback_adducts=True)
    except RuntimeError as error:   # a GPU whose bfloat16 kernels fail on some batch shape: the whole step in float32
        if precision == "fp32":
            raise
        print(f"C model: bfloat16 inference failed ({error!r}); float32", flush=True)
        precision = "fp32"
        logits = query_logits(model, spectra, molecule_rows, precision=precision, fallback_adducts=True)
    if precision != wanted:
        print(f"C model: the rankers' features were computed in {wanted}, this device ran {precision}", flush=True)
    del model
    if compute_device().type == "cuda":
        torch.cuda.empty_cache()
    return logits, precision, selected


def c_pool_taut(bundle, c_config, pool):
    """The pool's canonical-tautomer SMILES (c_pool_taut.parquet), checked row by row against pool.parquet's official keys."""
    table = pd.read_parquet(bundle / c_config["pool_taut"])
    if len(table) != len(pool) or not (table.official_key.to_numpy() == pool.official_key.to_numpy()).all():
        raise AssertionError(f"{c_config['pool_taut']} is not aligned with pool.parquet")
    return table.taut_smiles.to_numpy(dtype=object)


def _device_summary():
    """Device the models ran on, with the GPU name and peak memory when it was CUDA."""
    if _DEVICE is None or _DEVICE.type != "cuda":
        return {"type": "cpu" if _DEVICE is None else _DEVICE.type}
    import torch
    return {"type": "cuda", "name": torch.cuda.get_device_name(0),
            "max_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def _forward_inputs(test):
    """(adducts, condition vectors) of the test spectra, as the M2 inputs use them."""
    from ..data.library import spectrum_metadata
    from ..models.features import condition_vector
    test = test.reset_index(drop=True)
    return test.adduct.astype(str).to_numpy(), condition_vector(spectrum_metadata(test, {}))


def matched_training_keys(test, hashes, library):
    """Official keys of training spectra identical (curated peaks + precursor) to test spectra."""
    meta = library.meta
    lookup = pd.DataFrame({"peak_hash": meta.peak_hash.to_numpy(), "precursor": meta.precursor_mz.round(4).to_numpy(),
                           "official_key": meta.official_key.to_numpy()})
    found = pd.DataFrame({"peak_hash": hashes, "precursor": pd.to_numeric(test.precursor_mz, errors="coerce").round(4).to_numpy()})
    return set(found.merge(lookup, on=["peak_hash", "precursor"], how="inner").official_key.dropna())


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


def batch_s_star(queries):
    """s* of every molecule of a method-m3 batch in its order: the M1 library best similarity (m3_tables' s_star). The query-gated
    submission's quantity (the pre-pass s_star.csv of gated.run_gated; the diagnostics' top1_library_sim) and the S_g gate's
    (gl_arm.GLGate)."""
    return queries.s_star.to_numpy(np.float64)


def list_text(final, smiles, top_k):
    """A molecule's submission cell: the SMILES of its first top_k candidates joined by ';' (FALLBACK_SMILES for an empty list)."""
    top = np.asarray(final[:top_k], dtype=np.int64)
    return ";".join(smiles[top]) if len(top) else FALLBACK_SMILES


def write_gate_files(out_dir, submission, gate, smiles, top_k, prefix=GATE_PREFIX):
    """A strict run's records of the S_g gate (gl_arm.GLGate, applied): out_dir/<prefix>.csv (molecule_id, s_star, arm) and each arm's
    lists in the submission's format, <prefix>_arm_<arm>.csv: the submission's rows and order, each ranked molecule's cell from that
    arm's list (list_text, as the submission's), the other rows (smoke fallbacks) as in the submission. Returns the file names."""
    out_dir = Path(out_dir)
    names = [f"{prefix}.csv"]
    gate.frame().to_csv(out_dir / names[0], index=False)
    for arm, lists in gate.arms.items():
        cells = {m: list_text(final, smiles, top_k) for m, final in zip(gate.molecule_ids, lists)}
        names.append(f"{prefix}_arm_{arm}.csv")
        submission.assign(smiles=[cells.get(m, s) for m, s in zip(submission.molecule_id, submission.smiles)]) \
            .to_csv(out_dir / names[-1], index=False)
    return names


def probe_value(probe, ranked, ranked_keys, config, popularity_dir=None, tbx_info=None):
    """The aggregate statistic of a leaderboard probe over the whole test (2026-10-17; an
    experiment, never a final submission): "class1_share" = share of molecules whose best library
    similarity is >= probe["sim"] (default 0.8); "world" = median PubChem deposit count of the top-1 candidate over molecules
    with best library similarity < probe["sim"] (default 0.7) and a non-generated top-1; "gen_share" = share of molecules whose
    top-1 candidate is a generated structure (the class-3 probe, 2026-10-17); "pc_share" =
    share of molecules whose top-1 candidate comes from PubChem (the PubChem-only class-2 probe, 2026-10-18 00:25 UTC row);
    "ac_share" = share of the molecules with best library similarity < probe["sim"] (default 0.8) whose top-1 official key is in
    probe["keys"] (COCONUT's 'AnalytiCon Discovery NPs' collection; the AnalytiCon probe, 2026-10-24 04:50 UTC row);
    "tbx_em_beta" = the TBx step's unclipped beta-hat over the whole batch (tbx_info: its record, ranker/tbx_em.py, run in
    estimate-only mode; registration runs/probes/tbx_em/decisions.md section 4, read with normal_if "at_or_above" at the dead zone)."""
    if probe["statistic"] == "tbx_em_beta":
        if tbx_info is None:
            raise ValueError("the tbx_em_beta probe needs the TBx step's record (a method-m3 bundle with a tbx_em block)")
        return float(tbx_info["beta_hat"])
    s = ranked.top1_library_sim.to_numpy(np.float64)
    if probe["statistic"] == "class1_share":
        return float(np.mean(s >= probe.get("sim", 0.8)))
    if probe["statistic"] == "gen_share":
        return float(np.mean(ranked.top1_generated.to_numpy(bool))) if "top1_generated" in ranked else 0.0
    if probe["statistic"] == "pc_share":
        return float(np.mean(ranked.top1_pubchem.to_numpy(bool))) if "top1_pubchem" in ranked else 0.0
    if probe["statistic"] == "ac_share":
        keys = set(probe["keys"])
        top1 = [ranked_keys[m][0] if ranked_keys[m] else "" for m in ranked.molecule_id]
        keep = s < probe.get("sim", 0.8)
        return float(np.mean([k in keys for k, k_in in zip(top1, keep) if k_in])) if keep.any() else 0.0
    if probe["statistic"] == "world":
        from ..chem.popularity import Popularity
        table = Popularity(find_popularity(config["popularity"], popularity_dir))
        top1 = np.asarray([ranked_keys[m][0] if ranked_keys[m] else "" for m in ranked.molecule_id], dtype=object)
        n_sid = table.lookup(top1)[:, 0].astype(np.float64)
        generated = ranked.top1_generated.to_numpy(bool) if "top1_generated" in ranked else np.zeros(len(ranked), bool)
        keep = (s < probe.get("sim", 0.7)) & ~generated
        return float(np.median(n_sid[keep])) if keep.any() else 0.0
    raise ValueError(f"unknown probe statistic {probe['statistic']!r}")


CANDIDATE_DUMP = "candidate_dump"   # out_dir subfolder of run(dump_candidates=True)


def write_candidate_dump(folder, features, dump, keys, smiles, molecule_ids, queries, config, bundle, pc_diagnostics=None, extra_columns=None):
    """The candidate dump of a method-m3 run (run(dump_candidates=True); research only, the submission never reads it): folder/
    candidates.parquet, one row per candidate row the rankers scored (m3_orders' feature table: qidx = query position, pool_id =
    extended id), with molecule_id, source (0 = pool, 1 = PubChem, 2 = generated: the table's pubchem / generated flags), official_key
    and smiles (keys / smiles per extended id: the strings the submission writes), mass_ppm (the order's tie-break), raw_g<group>_s<seed>
    (every ranker's own score), fused (the seed mean or the groups' within-query z blend), prior (when the bundle has one), veto (the
    post-hoc veto moved it below every other candidate), final (the score the order uses) and rank (1-based position in the molecule's
    list; the submission keeps ranks 1..top_k); folder/queries.parquet, one row per ranked molecule: the M3 query table (s_star,
    top_analog_sim, n_candidates = the pool window count, n_spectra, mass = mean neutral mass of its spectra, query_instrument, window),
    the candidate rows per source (n_rows, n_pool, n_pc, n_gen) and, with the PubChem channel, pc_window / pc_listed; folder/dump.json:
    the ranker groups (model files, blend weights, which groups read model C's M2 family), the veto threshold and the row counts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    qidx = features.qidx.to_numpy(np.int64)
    pool_id = features.pool_id.to_numpy(np.int64)
    source = np.where(features.generated.to_numpy() == 1, 2, np.where(features.pubchem.to_numpy() == 1, 1, 0)).astype(np.int8)
    order = np.asarray(dump["order"], np.int64)
    rank = np.empty(len(order), np.int32)
    q_sorted = qidx[order]
    rank[order] = (pd.Series(q_sorted).groupby(q_sorted, sort=False).cumcount().to_numpy() + 1).astype(np.int32)
    ids = np.asarray(molecule_ids, dtype=object)
    frame = pd.DataFrame({"molecule_id": ids[qidx], "qidx": qidx.astype(np.int32), "pool_id": pool_id, "source": source,
                          "official_key": np.asarray(keys, dtype=object)[pool_id], "smiles": np.asarray(smiles, dtype=object)[pool_id],
                          "mass_ppm": features.mass_ppm.to_numpy()})
    for group, seed, scores in dump["raw"]:
        frame[f"raw_g{group}_s{seed}"] = np.asarray(scores, np.float64)
    frame["fused"] = np.asarray(dump["fused"], np.float64)
    if dump.get("prior") is not None:
        frame["prior"] = np.asarray(dump["prior"], np.float64)
    frame["veto"] = np.asarray(dump["veto"], bool)
    if dump.get("unshifted") is not None:   # the bundle's source shift moved the generated rows: final = unshifted + o_gen * T there
        frame["unshifted"] = np.asarray(dump["unshifted"], np.float64)
    if dump.get("pre_tbx") is not None:     # the bundle's TBx step ran: final = pre_tbx + beta on the rows it moved (beta 0: equal)
        frame["pre_tbx"] = np.asarray(dump["pre_tbx"], np.float64)
    frame["final"] = np.asarray(dump["final"], np.float64)
    frame["rank"] = rank
    for name, values in (extra_columns or {}).items():   # POPKEY: each row's alias key and counts (aligned with the feature table)
        frame[name] = np.asarray(values)
    frame.to_parquet(folder / "candidates.parquet", index=False)
    q = queries.sort_values("qidx").reset_index(drop=True)
    counts = pd.crosstab(pd.Series(qidx, name="qidx"), pd.Series(source, name="source")).reindex(index=q.qidx, columns=[0, 1, 2], fill_value=0)
    q.insert(0, "molecule_id", ids[q.qidx.to_numpy(np.int64)])
    q["n_rows"] = counts.sum(axis=1).to_numpy(np.int64)
    q["n_pool"], q["n_pc"], q["n_gen"] = (counts[c].to_numpy(np.int64) for c in (0, 1, 2))
    if pc_diagnostics is not None:
        q["pc_window"] = [pc_diagnostics[m]["window"] for m in q.molecule_id]
        q["pc_listed"] = [pc_diagnostics[m]["listed"] for m in q.molecule_id]
    q.to_parquet(folder / "queries.parquet", index=False)
    m3 = config["m3"]
    groups = [m3.get("models", [m3.get("model")])] + ([m3["blend"]["models"]] if m3.get("blend") else [])
    c_named = set((config.get("m2c") or {}).get("groups", []))
    names = ["main", "blend"][:len(groups)]
    tables = ["model C" if name in c_named else "M2" for name in names]
    for g in (m3.get("nets") or {}).get("groups", []):
        groups.append(g["models"])
        names.append(g.get("name", "net"))
        tables.append("model C" if g["table"] == "c" else "M2")
    info = {"format": "casmi-candidate-dump-1", "bundle": str(bundle), "rows": int(len(frame)), "molecules": int(len(q)),
            "groups": [{"group": g, "name": names[g], "models": list(models),
                        "weight": None if dump.get("weights") is None else float(dump["weights"][g]),
                        "m2_family": tables[g]} for g, models in enumerate(groups)],
            "raw_columns": [f"raw_g{g}_s{s}" for g, s, _ in dump["raw"]], "posthoc_veto": m3.get("posthoc_veto", 0.0),
            "rows_by_source": {name: int((source == s).sum()) for s, name in enumerate(("pool", "pubchem", "generated"))}}
    if dump.get("source_shift") is not None:
        info["source_shift"] = dump["source_shift"]
    if dump.get("tbx_em") is not None:
        info["tbx_em"] = dump["tbx_em"]
    (folder / "dump.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def extra_library(bundle, config):
    """The bundle's extra reference spectra (block "casmi22": scripts/export_casmi22_bundle.py, casmi.data.casmi22): rows with
    train.parquet's columns that the library appends after the training rows, checked against the recorded SHA256. A bundle
    without the block: none (the library is the training rows only)."""
    block = config.get("casmi22")
    if not block:
        return []
    from ..chem.pubchem_blocks import file_sha256
    path = Path(bundle) / block["library"]
    if file_sha256(path) != block["sha256"]:
        raise AssertionError(f"{path} differs from the SHA256 recorded in the bundle")
    print(f"Extra reference spectra: {block['rows']:,} rows of {path.name} ({block.get('source', 'casmi22')})", flush=True)
    return [path]


def training_library_keys(library_meta, extra_paths):
    """XENC's K_train source (TUNE R42 supplement 1, ruling (A)): the official keys of the training library, i.e. the library rows before
    the extra reference spectra that build_library appends after the training rows (extra_paths = extra_library(...)), in library order.
    This is the overlay's own definition of K_train (xenc_spec.json: "unique official keys of the training library"): an extra row's key
    is pinned only when a training row has it too. Without extra rows: library_meta.official_key.tolist(), the same list as before."""
    import pyarrow.parquet as pq
    n_extra = sum(int(pq.ParquetFile(path).metadata.num_rows) for path in extra_paths)
    if not n_extra:
        return library_meta.official_key.tolist()
    n_train = len(library_meta) - n_extra
    if n_train < 1:
        raise AssertionError(f"the library has {len(library_meta):,} rows and its extra files {n_extra:,}")
    return library_meta.official_key.iloc[:n_train].tolist()


def run(bundle_dir=None, data_dir=None, out_dir="/kaggle/working", work_dir="/tmp/casmi_work", top_k=25,
        threads=None, mask_test_structures=False, mask_test_pool=False, pubchem_dir=None, popularity_dir=None, probe=None, smoke=None,
        molecules=None, s_star_only=False, dump_candidates=False, source_shift=True, popularity_alias=None, popularity_arms=False,
        gl_arms=False, xenc=None, smoke_gate_closed=False, xenc_allow_standin=False):
    """smoke: rank only the first N molecules (sorted ids), the others get FALLBACK_SMILES; None = SMOKE_MOLECULES when this is a
    Kaggle run on the placeholder test (sha256), else 0 (local dry runs always run in full unless asked). molecules: rank only
    these molecule ids (the query-gated submission's branches, casmi.submission.gated; overrides smoke). s_star_only: stop after
    the M1 tables and write s_star.csv (molecule_id, s_star) to out_dir (the gate's pre-pass; method m3). dump_candidates (research
    only, off by default): method m3 also writes every candidate row's ranker scores to out_dir/candidate_dump (write_candidate_dump);
    the submission files are the same either way. source_shift: with a bundle that has a "source_shift" block (the adaptive offset of
    generated candidates, ranker/source_shift.py), apply it to the molecules this run ranks, all of them as one batch (in the gated
    submission: the low branch's molecules); False ignores the block (checks only). popularity_alias (POPKEY, 2026-11-28; None, the
    default, changes nothing): a popularity alias table (find_popularity_alias: its folder or the notebook's {"key", "sha256"} record;
    "assert_active": true asks for the smoke assertion below in a run that does not know it is a smoke, a gated branch); every
    candidate's PubChem counts become the element-wise max of its official key's and its alias key's. Load-time checks are hard
    (SHA256, rows, every key in the bundle's pool: load_popularity_alias); the batch's alias computation falls back to the official-key
    counts on any error (printed), except in a smoke run, which also asserts that the pool rows with an alias, the batch's PubChem
    rows whose alias differs from their official key and the candidate rows whose counts the alias raised are all > 0. With the
    bundle's source shift, the batch's estimate (pi-hat, o_gen) comes from the official-key counts (registration 6.9 (b),
    alias_scoring): the same feature table is scored once more with its popularity columns from those counts for the estimate, and
    the alias table gets the same offsets, so the alias reaches the popularity features only (an error there falls back to the
    official-key counts in one pass, printed; a smoke run raises it). A bundle without a source shift scores once. With
    dump_candidates the dump gets each row's alias key and counts. popularity_arms (research only, needs popularity_alias and
    dump_candidates): the official-key table of the same candidate rows is written to out_dir/candidate_dump_alias_off; the
    submission files are the alias run's.
    GNN-long step 2, S_g (bundle block "gnnlong", casmi.submission.gl_arm; a bundle without the block, or with "enabled": false, runs
    exactly as before): after the A path ranked the batch, the S arm scores every candidate row with the block's forward slot (the
    GNN-long final), replaces the six gfwd_* columns of a copy of the A path's feature table with them and ranks with the four S ranker
    groups (.25 x their within-query z-scores, model C's M2 family in the same groups, the same veto, prior and order); the source
    shift's record of the A path is applied unchanged (SourceShift.fixed), never re-estimated. Then the class-1 gate (the block's key
    gl_arm.GL_GATE_KEY = t, required): each molecule's whole list is the A' arm's (the A path's) when its s* >= t, else the S arm's (s*
    missing included); s* = batch_s_star (the diagnostics' top1_library_sim). Any exception in the S arm or the gate keeps the A path's
    lists for the whole batch (printed, recorded in the manifest's "gnnlong"), except in a strict run (a smoke run, gl_arms), which
    raises. A strict run also asserts the S arm active (it is computed even when every molecule is gated) and writes out_dir/gl_gate.csv
    (molecule_id, s_star, arm) and each arm's lists in the submission's format (gl_gate_arm_a_prime.csv, gl_gate_arm_s.csv). gl_arms
    (research only, needs the switched-on block and dump_candidates): candidate_dump is the S arm's dump (each row's GNN-long ll and
    cosine in gfwdl_ll / gfwdl_cos), candidate_dump_gl_off the A path's dump of the same candidate rows; the submission files are the
    gated lists.
    S_g5 / S_g6 (2026-12-07, runs/probes/deploy5/design.md): the block's "forwards" list holds several forward slots (each replaces or
    adds one forward-feature block; gl_arm.forward_slots), scored one after the other on the same candidate rows and checked against
    the A path's scores of their reference family (forward / forward2 / forward3); the dump's raw columns are gfwdl_ll / gfwdl_cos for
    the gfwd slot and <prefix>l_ll / <prefix>l_cos for the others. With gl_arms and a research "ref" block, the reference groups rank
    the same S table: gl_gate_arm_ref.csv and candidate_dump_gl_ref.
    XENC (TUNE registration R20 supplements 5 / 7; casmi.submission.xenc; None, the default, changes nothing): xenc = the overlay dataset
    (a folder, or the notebook's {"spec_sha256": ...} record found under /kaggle/input). Loaded and checked with the S arm (its matchers,
    the bundle's five final forward models and K_train against the overlay's SHA256; K_train = the keys of this run's training library,
    the rows before the bundle's extra reference spectra: training_library_keys, TUNE R42 supplement 1); after the S arm
    ranked the batch, XENC re-orders the top K of every molecule's S list before the gate (apply_gl_arm(xenc=...)). A strict run raises
    on any XENC failure and asserts XENC active; otherwise a failure keeps the S lists (X = W), recorded in the manifest's "xenc" block.
    Strict runs (and candidate-dump runs) write out_dir/xenc_rows.parquet (each molecule's K rows: W and X positions, pinned, a, e, s).
    xenc_allow_standin: wiring smokes only (an overlay whose spec says "standin").
    smoke_gate_closed (the smoke-only diagnostic switch; default False = the gate open): in a smoke run only (smoke > 0: the Kaggle commit
    run on the placeholder test, or an explicit local smoke), the class-1 gate's threshold becomes +inf (gl_arm.gate_threshold), so every
    smoke molecule takes the S arm's (XENC-re-ordered) list; a run that is not a smoke (the scoring rerun) keeps the bundle's threshold."""
    import numba
    if popularity_arms and not (popularity_alias and dump_candidates):
        raise ValueError("popularity_arms needs popularity_alias and dump_candidates")
    if gl_arms and not dump_candidates:
        raise ValueError("gl_arms needs dump_candidates")
    timings, started = {}, time.monotonic()
    out_dir, work = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rdkit = configure_rdkit({"rdkit_wheel_dir": None, "allow_internet_install": False})
    metric_self_check(work)
    numba.set_num_threads(max(1, min(int(threads or available_cpus()), numba.config.NUMBA_NUM_THREADS)))
    bundle, data = find_bundle(bundle_dir), find_competition_dir(data_dir)
    config = json.loads((bundle / BUNDLE_MARKER).read_text(encoding="utf-8"))
    method = config["method"]
    if method not in ("m0_library_search", "m1", "m3"):
        raise ValueError(f"Unknown method {method}")
    params = SearchParams(**config["search_params"])
    print(f"Bundle {bundle} ({method}); data {data}; numba threads {numba.get_num_threads()}", flush=True)
    alias_dir = alias_info = pool_alias = None
    alias_assert = False
    if popularity_alias:   # POPKEY: found and checked before anything heavy runs
        if "popularity" not in config:
            raise ValueError("popularity_alias needs a bundle with PubChem popularity features")
        alias_dir, alias_manifest = find_popularity_alias(popularity_alias)
        alias_assert = isinstance(popularity_alias, dict) and bool(popularity_alias.get("assert_active"))
        alias_info = {"key": alias_manifest.get("key"), "sha256": alias_manifest.get("sha256"), "dir": str(alias_dir),
                      "arms": bool(popularity_arms)}
        print(f"Popularity alias table {alias_dir} (key {alias_info['key']}, sha256 {str(alias_info['sha256'])[:12]}...)", flush=True)

    t = time.monotonic()
    labels = pd.read_parquet(bundle / "label_keys.parquet")
    extra_paths = extra_library(bundle, config)
    build_library(data / "train.parquet", dict(zip(labels.normalized_smiles, labels.official_key)), work / "library",
                  above_da=float(config["library_above_precursor_da"]), extra_paths=extra_paths)
    library = Library(work / "library")
    view_mz, view_in, view_off, _ = search_view(np.load(work / "library" / "mz.npy"), np.load(work / "library" / "intensity.npy"),
                                                np.load(work / "library" / "offsets.npy"), library.meta.precursor_mz.to_numpy(), params)
    view = {"mz": view_mz, "intensity": view_in, "offsets": view_off}
    timings["library_seconds"] = round(time.monotonic() - t, 1)

    t = time.monotonic()
    pool = pd.read_parquet(bundle / "pool.parquet")
    if alias_dir is not None:   # POPKEY load-time checks (hard): the table's rows and keys, every key in this bundle's pool
        pool_alias, record = load_popularity_alias(alias_dir, alias_manifest, pool)
        alias_info.update(record)
        print(f"Popularity alias: {record['pool_aliases']:,} pool structures with an alias (joined by official key)", flush=True)
    ranker = Ranker(pool, library, view, params.tolerance_da, window_ppm=float(config["window_ppm"]))
    test = pd.read_parquet(data / "test.parquet")
    all_ids = sorted(set(test.molecule_id.astype(str)))
    if molecules is not None:   # an explicit subset (a gated branch): no smoke detection of its own
        smoke = 0
        test = test[test.molecule_id.astype(str).isin(set(map(str, molecules)))].reset_index(drop=True)
        print(f"Molecule subset: {test.molecule_id.nunique()} of {len(all_ids)} molecules, the others get the fallback", flush=True)
    if smoke is None:
        from ..chem.pubchem_blocks import file_sha256 as test_sha256   # (run() imports file_sha256 itself further down)
        smoke = SMOKE_MOLECULES if Path("/kaggle/input").is_dir() and test_sha256(data / "test.parquet") == PLACEHOLDER_SHA256 else 0
    if smoke:
        test = test[test.molecule_id.astype(str).isin(set(all_ids[:smoke]))].reset_index(drop=True)
        print(f"Smoke run: {test.molecule_id.nunique()} of {len(all_ids)} molecules through every stage, the others get the fallback",
              flush=True)
    alias_assert = alias_assert or bool(smoke)   # POPKEY: a smoke run asserts that the alias is active (see the popularity stage)
    spectra, hashes, removed, curated = _test_bundles(test, params)
    keep, masked, hidden = None, 0, set()
    if mask_test_structures or mask_test_pool:  # dry runs only: hide the placeholder's own structures
        hidden = matched_training_keys(test, hashes, library)
        keep = ~library.meta.official_key.isin(hidden).to_numpy()
        masked = len(hidden)
        ranker.set_keep(keep)
        print(f"Masked {masked} test structures ({int((~keep).sum()):,} library rows)", flush=True)
        if mask_test_pool:     # ... and from the pool: they can only come back through PubChem
            ranker.set_pool_keep(~pool.official_key.isin(hidden).to_numpy())
            print(f"Masked them in the pool too ({int(pool.official_key.isin(hidden).sum())} entries)", flush=True)
    m1 = None
    if method in ("m1", "m3"):
        t_index = time.monotonic()
        fingerprints = {"ecfp": np.load(bundle / "ecfp4_2048.npy")}
        if "m2" in config:
            fingerprints["maccs"] = np.load(bundle / "maccs167.npy")
        if any(len(v) != len(pool) for v in fingerprints.values()):
            raise AssertionError("Fingerprint arrays are not aligned with pool.parquet")
        m1 = M1Ranker(ranker, library.meta, view, fingerprints, AnalogParams(**config["analog_params"]),
                      ScoreParams(**config["score_params"]), Dispatch(**config["dispatch_rule"]),
                      list2_mode=config.get("list2_mode", "G"))
        if keep is not None:
            m1.set_keep(keep)
        timings["analog_index_seconds"] = round(time.monotonic() - t_index, 1)
        t_search = time.monotonic()
        analog_rows, analog_sims = m1.search(spectra, pd.to_numeric(test.precursor_mz, errors="coerce").to_numpy(dtype=np.float64))
        timings["analog_search_seconds"] = round(time.monotonic() - t_search, 1)
    spectrum_logits = None
    if m1 is not None and "m2" in config:
        t_m2 = time.monotonic()
        spectrum_logits = m2_logits(bundle, config["m2"], test, curated)
        timings["m2_seconds"] = round(time.monotonic() - t_m2, 1)
    rows_by_molecule = test.reset_index(drop=True).groupby(test.molecule_id.astype(str).to_numpy()).indices
    smiles = pool.output_smiles.to_numpy()
    keys = pool.official_key.to_numpy()
    records, ranked_keys = [], {}
    m3_lists, pc_diagnostics, gen_count = None, None, None
    c_info = None   # model C's summary (m2c bundles)
    shift_info = None   # the source shift's record of the batch (bundles with a source_shift block)
    tbx_info = None     # the TBx step's record of the batch (bundles with a tbx_em block)
    gl_info = None      # the S arm's record (m3 bundles; set in the m3 block)
    gl_gate = None      # the S_g class-1 gate of the batch (a switched-on gnnlong block)
    xenc_info, xenc_run = None, None   # XENC's record and its run object (xenc=...)
    if method == "m3":
        import lightgbm as lgb
        from ..ranker.inference import (add_pubchem, bundle_spectra, forward_candidate_scores, m3_orders, m3_tables, pubchem_inputs,
                                        reference_candidate_evidence)
        t_m3 = time.monotonic()
        molecule_rows = list(rows_by_molecule.values())
        family = np.array([instrument_family(v) for v in test.instrument_type.reset_index(drop=True)], dtype=object) \
            if "instrument_type" in test else np.full(len(test), "unknown", dtype=object)
        molecule_bundles = [[spectra[i] for i in rows] for rows in molecule_rows]
        molecule_logits = [spectrum_logits[rows].mean(axis=0) for rows in molecule_rows]
        use_reference = any(f.startswith("ref_") for f in config["m3"]["features"])   # reference-spectrum evidence (REFERENCE_FEATURES)
        tables = m3_tables(m1, molecule_bundles, [analog_rows[rows] for rows in molecule_rows],
                           [analog_sims[rows] for rows in molecule_rows], molecule_logits, [family[rows[0]] for rows in molecule_rows],
                           reference=use_reference)
        if s_star_only:   # the gate's pre-pass: the M1 library best similarity of every molecule, nothing heavier
            s_star = pd.DataFrame({"molecule_id": list(rows_by_molecule.keys()), "s_star": tables[0].s_star.to_numpy(np.float64)})
            s_star.to_csv(out_dir / "s_star.csv", index=False)
            summary = {"s_star_only": True, "molecules": int(len(s_star)),
                       "timings": {**timings, "total_seconds": round(time.monotonic() - started, 1)}}
            (out_dir / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            print(f"s* of {len(s_star)} molecules written ({summary['timings']['total_seconds']} s)", flush=True)
            return summary
        c_config, c_logits = config.get("m2c"), None
        if c_config is not None:   # model C's logits (the ranker groups in c_config["groups"] read its M2 family)
            t_c = time.monotonic()
            alt_groups = c_groups(c_config, config["m3"])
            c_logits, c_precision, c_selected = c_model_logits(bundle, c_config, test, curated, molecule_rows)
            c_info = {"groups": list(c_config["groups"]), "precision": c_precision}
            timings["c_logits_seconds"] = round(time.monotonic() - t_c, 1)
        dump = {} if dump_candidates else None   # the candidate dump (write_candidate_dump): m3_orders fills it
        arm_off = None   # popularity_arms: (feature table, dump) of the official-key arm
        shift, shift_block = None, config.get("source_shift")
        if shift_block and shift_block.get("formula") == "none":
            print("Source shift: the bundle's formula is none (no offset)", flush=True)
        elif shift_block and source_shift:   # the adaptive offset of generated candidates (ranker/source_shift.py)
            if "generated" not in config or "pubchem" not in config:
                raise ValueError("the source shift is defined on the PubChem / generation path only")
            from ..ranker.source_shift import SourceShift
            shift = SourceShift.from_bundle(bundle, shift_block)
            if smoke and shift.s_star_below is not None:   # the placeholder's molecules are training copies (s* = 1): none would enter
                print(f"Source shift: smoke run, every smoke molecule enters the batch (the filter s* < {shift.s_star_below} applies to "
                      "full runs)", flush=True)
                shift.s_star_below = None
        elif shift_block:
            print("Source shift: the bundle has one, this run leaves it out (source_shift=False)", flush=True)
        tbx, tbx_block = None, config.get("tbx_em")
        tbx_probe = bool(probe) and probe.get("statistic") == "tbx_em_beta"
        if tbx_block:   # the exclusive-supplier prior shift (ranker/tbx_em.py; registration runs/probes/tbx_em/decisions.md)
            if "pubchem" not in config:
                raise ValueError("the TBx step is defined on the PubChem / generation path only")
            from ..ranker.tbx_em import TbxEm
            tbx = TbxEm.from_bundle(bundle, tbx_block, estimate_only=tbx_probe)   # the probe reads beta-hat and changes no score
            if tbx_probe and float(probe["threshold"]) != tbx.dead_zone:
                raise ValueError(f"the tbx_em_beta probe's threshold {probe['threshold']} is not the bundle's dead zone {tbx.dead_zone}")
            if smoke and tbx.s_star_below is not None:   # as the source shift: the placeholder's molecules have s* = 1
                print(f"TBx-EM: smoke run, every smoke molecule is in scope (the filter s* < {tbx.s_star_below} applies to full runs)",
                      flush=True)
                tbx.s_star_below = None
        elif tbx_probe:
            raise ValueError("the tbx_em_beta probe needs a bundle with a tbx_em block")
        # several rankers (seeds of one configuration) average their scores (checked on OOF scores)
        booster = [lgb.Booster(model_file=str(bundle / name)) for name in config["m3"].get("models", [config["m3"]["model"]])]
        if config["m3"].get("blend"):   # a second configuration's rankers, blended by within-query z-scores (ranker.inference.ranker_scores)
            blend = config["m3"]["blend"]
            booster = {"groups": [booster, [lgb.Booster(model_file=str(bundle / name)) for name in blend["models"]]],
                       "weights": [blend["weight"], 1.0 - blend["weight"]]}
        nets = config["m3"].get("nets")
        if nets:   # listwise network groups (ranker.nn) after the tree groups; the weights cover every group (2026-11-19, final A)
            from ..ranker.nn import NetRanker
            for name, digest in nets["sha256"].items():
                _verify_file(bundle, name, digest)
            trees = booster["groups"] if isinstance(booster, dict) else [booster]
            groups = trees + [[NetRanker(bundle / name, compute_device()) for name in g["models"]] for g in nets["groups"]]
            if len(nets["weights"]) != len(groups):
                raise ValueError(f"m3.nets has {len(nets['weights'])} weights for {len(groups)} ranker groups")
            booster = {"groups": groups, "weights": [float(w) for w in nets["weights"]]}
            c_nets = tuple(len(trees) + i for i, g in enumerate(nets["groups"]) if g["table"] == "c")
            if c_nets and c_config is None:
                raise ValueError("a network group reads model C's M2 family, the bundle has no m2c block")
            if c_config is not None:
                alt_groups = tuple(alt_groups) + c_nets
            print(f"Ranker groups: {len(trees)} tree + {len(nets['groups'])} network, weights {booster['weights']}"
                  + (f", model C's M2 family in groups {list(alt_groups)}" if c_config is not None else ""), flush=True)
        gl_arm, gl_strict, gl_dump_spec = None, bool(smoke) or gl_arms, None
        if gl_switch(config):   # GNN-long step 2, S_g (casmi.submission.gl_arm): loaded and checked before the heavy stages
            gl_info = {"enabled": True, "active": False, "strict": gl_strict, "arms": bool(gl_arms)}
            try:
                t_gl = time.monotonic()
                gl_arm = GLArm(bundle, config, compute_device(), alt_groups if c_config is not None else (), load_ref=bool(gl_arms))
                timings["gl_load_seconds"] = round(time.monotonic() - t_gl, 1)
                gl_info.update(gl_arm.summary())
                print("gnnlong S arm: " + json.dumps(gl_arm.summary()), flush=True)
            except Exception as error:
                if gl_strict:
                    raise
                print(f"gnnlong S arm: loading failed ({error!r}); this run keeps the A path (A')", flush=True)
                gl_info["fallback"] = repr(error)
                gl_arm = None
        elif gl_arms:
            raise ValueError("gl_arms needs a bundle whose gnnlong block is switched on")
        elif config.get(GL_BLOCK) is not None:
            print("gnnlong S arm: the bundle's block is switched off; the A path", flush=True)
            gl_info = {"enabled": False}
        xenc_overlay = xenc_keys = None
        if xenc is not None:   # XENC (casmi.submission.xenc): the overlay loaded and checked before the heavy stages
            xenc_info = {"enabled": True, "active": False, "strict": gl_strict}
            try:
                if gl_arm is None:
                    raise ValueError("XENC re-orders the S arm's lists: the bundle's gnnlong block is off or failed to load")
                from .xenc import XencOverlay, find_overlay
                t_x = time.monotonic()
                xenc_overlay = XencOverlay(find_overlay(xenc), bundle, config, gl_arm.slots, compute_device(), allow_standin=xenc_allow_standin)
                xenc_keys = xenc_overlay.check_keys(training_library_keys(library.meta, extra_paths))   # K_train: the training rows' keys
                xenc_info.update(xenc_overlay.summary())
                timings["xenc_load_seconds"] = round(time.monotonic() - t_x, 1)
                print("XENC: " + json.dumps(xenc_overlay.summary()), flush=True)
            except Exception as error:
                if gl_strict:
                    raise
                print(f"XENC: loading failed ({error!r}); the S lists stay W's", flush=True)
                xenc_info["fallback"] = repr(error)
                xenc_overlay = None
        if "pubchem" in config:
            from ..retrieval.pubchem_channel import run_bundles
            t_pc = time.monotonic()
            pc_config = config["pubchem"]
            index_dir = find_pubchem_index(pc_config, pubchem_dir)
            timings["pubchem_index_check_seconds"] = round(time.monotonic() - t_pc, 1)
            channel, forward_files = dict(pc_config["channel"]), None
            pc_inputs = pubchem_inputs(tables, molecule_bundles, molecule_logits)
            if channel.get("k_f", 0) > 0:   # pass 1 also ranks by the bundle's (MLP) forward model, in every worker
                if compute_device().type == "cuda":
                    forward_files = {"dir": str(bundle), "weights": config["forward"]["weights"], "vocab": config["forward"]["vocab"],
                                     "device": "cuda"}
                    pc_inputs = [(*item, spectra) for item, spectra in
                                 zip(pc_inputs, bundle_spectra(molecule_rows, curated, *_forward_inputs(test)))]
                else:   # whole windows on the CPU would take hours: lists without the forward picks (unlike the CV)
                    print("No usable GPU: PubChem pass 1 without the forward model", flush=True)
                    channel["k_f"] = 0
            popularity_counts = None
            if channel.get("k_p", 0) > 0:   # pass-1 popularity picks: per-row counts from the popularity dataset
                from ..chem.pubchem_blocks import file_sha256
                record = pc_config["index_popularity"]
                popularity_counts = find_popularity(config["popularity"], popularity_dir) / record["file"]
                if file_sha256(popularity_counts) != record["sha256"]:
                    raise AssertionError(f"{popularity_counts} differs from the bundle's record")
            lists = run_bundles(index_dir, bundle / "pool.parquet", bundle / "ecfp4_2048.npy", channel, pc_inputs,
                                threads or available_cpus(), allowed=hidden if mask_test_pool else (), forward_files=forward_files,
                                popularity_counts=str(popularity_counts) if popularity_counts else None)
            pc_diagnostics = [d for _, d in lists]
            timings["pubchem_seconds"] = round(time.monotonic() - t_pc, 1)
            gen_lists, generated_runs = None, None
            catalog, catalog_keys, catalog_ids = config.get("catalog"), frozenset(), np.empty(0, np.int64)
            if catalog is not None:   # catalog structures in the pool (scripts/build_catalog_pool.py): candidates only, never parents
                from ..chem.pubchem_blocks import file_sha256 as _sha
                if _sha(bundle / catalog["keys"]) != catalog["sha256"]:
                    raise AssertionError(f"{catalog['keys']} differs from the bundle's record")
                catalog_keys = frozenset(pd.read_parquet(bundle / catalog["keys"]).official_key)
                catalog_ids = np.flatnonzero(pool.official_key.isin(catalog_keys).to_numpy())
                if len(catalog_ids) != int(catalog["structures"]):
                    raise AssertionError(f"the pool holds {len(catalog_ids)} of the bundle's {catalog['structures']} catalog structures")
            if "generated" in config:   # class-3 candidates: edits of each molecule's analog structures
                from ..retrieval.generation import run_bundles as run_generation
                gen_config = config["generated"]
                gen_inputs = pubchem_inputs(tables, molecule_bundles, molecule_logits)
                learned = None
                if "parents" in gen_config:   # the learned parent ranker's parents (retrieval/parents.py) instead of M2 + G
                    from ..retrieval.parents import learned_parents
                    t_par = time.monotonic()
                    record = gen_config["parents"]
                    ranker = lgb.Booster(model_file=str(bundle / record["model"]))
                    spectra_p = bundle_spectra(molecule_rows, curated, *_forward_inputs(test))
                    ranked, _ = learned_parents([(*item[:4], s) for item, s in zip(gen_inputs, spectra_p)], pool, fingerprints["ecfp"],
                                                fingerprints["maccs"], _forward_scorer(bundle, config["forward3"]), ranker, int(record["top"]),
                                                workers=threads or available_cpus(), digits=record.get("round"),
                                                edit_set=int(record.get("edit_set", 1)),   # the window's edit set (scripts/parent_cv.py --edit-set)
                                                hidden=[catalog_ids] * len(gen_inputs) if len(catalog_ids) else None)
                    by_q = {q: (g.pool_id.to_numpy(np.int64), g.g.to_numpy(np.float64)) for q, g in ranked.groupby("qidx", sort=False)}
                    learned = [by_q.get(i, (np.empty(0, np.int64), np.empty(0))) for i in range(len(gen_inputs))]
                    timings["parents_seconds"] = round(time.monotonic() - t_par, 1)
                t_gen = time.monotonic()
                two_stage = bool(gen_config["channel"].get("canon_top"))   # the generator prunes with the pre-ranker itself
                if "prerank" in gen_config and file_sha256(bundle / gen_config["prerank"]["model"]) != gen_config["prerank"]["sha256"]:
                    raise AssertionError(f"{gen_config['prerank']['model']} differs from the bundle's record")
                if two_stage and "prerank" not in gen_config:
                    raise AssertionError("a two-stage generation channel needs the bundle's pre-ranker")
                # rule 1b: catalog structures are not excluded from the products (a generated catalog structure keeps its generated row)
                allowed_gen = set(hidden if mask_test_pool else ()) | (set(catalog_keys) if catalog and catalog.get("generated_wins") else set())
                generated_runs = run_generation(bundle / "pool.parquet", gen_config["channel"], gen_inputs, threads or available_cpus(),
                                                allowed=tuple(sorted(allowed_gen)), parents=learned,
                                                count_known=bool(gen_config.get("count_known", False)),
                                                prerank_models=(bundle / gen_config["prerank"]["model"],) if two_stage else (),
                                                hidden_parents=tuple(sorted(catalog_keys)))
                gen_lists = [r for r, _ in generated_runs]
                if "prerank" in gen_config and not two_stage:   # A1: learned pre-ranking (retrieval/prerank.py); family counts keep the full lists
                    from ..retrieval.prerank import prune_lists
                    gen_lists = prune_lists(gen_lists, lgb.Booster(model_file=str(bundle / gen_config["prerank"]["model"])),
                                            int(gen_config["prerank"]["top"]))
                timings["generation_seconds"] = round(time.monotonic() - t_gen, 1)
            if catalog is not None and catalog.get("generated_wins") and gen_lists is not None:
                from ..ranker.inference import drop_generated_catalog
                n_before = len(tables[1])
                tables = drop_generated_catalog(tables, gen_lists, keys, catalog_ids)
                timings["catalog_rows_kept_generated"] = int(n_before - len(tables[1]))
            queries_t, merged, analogs_t, m2_t, ext_pool, ext_ecfp, structures, generated = add_pubchem(
                tables, [r for r, _ in lists], pool, fingerprints["ecfp"], gen_lists)
            extra = [structures] + ([generated] if generated is not None else [])
            forward = forward2 = None
            if "forward" in config:   # forward-model scores of every candidate (pool, PubChem, generated)
                t_fwd = time.monotonic()
                forward = forward_candidate_scores(_forward_scorer(bundle, config["forward"]), merged, molecule_rows, curated,
                                                   *_forward_inputs(test), pool, extra, fingerprints)
                timings["forward_seconds"] = round(time.monotonic() - t_fwd, 1)
            if "forward2" in config:  # the second forward model (graph encoder): gfwd_* features
                t_fwd = time.monotonic()
                forward2 = forward_candidate_scores(_forward_scorer(bundle, config["forward2"]), merged, molecule_rows, curated,
                                                    *_forward_inputs(test), pool, extra, fingerprints, workers=threads or available_cpus())
                timings["forward2_seconds"] = round(time.monotonic() - t_fwd, 1)
            forward3 = None
            if "forward3" in config:  # the fragment-level forward model (FragForward): ffwd_* features
                t_fwd = time.monotonic()
                outs = [forward_candidate_scores(_forward_scorer(bundle, c), merged, molecule_rows, curated, *_forward_inputs(test), pool,
                                                 extra, fingerprints, workers=threads or available_cpus())
                        for c in [config["forward3"]] + config["forward3"].get("extra", [])]
                # several FragForward seeds: the mean (ll, matched) per candidate, as scripts/average_forward_scores.py for the CV
                forward3 = outs[0] if len(outs) == 1 else tuple(np.mean([o[k] for o in outs], axis=0).astype(np.float32) for k in range(2))
                timings["forward3_seconds"] = round(time.monotonic() - t_fwd, 1)
            popularity = popularity_off = None
            alias_rows = None   # POPKEY with a candidate dump: each row's alias key and counts
            if "popularity" in config:   # PubChem popularity of every candidate (POPULARITY_FEATURES)
                t_pop = time.monotonic()
                ext_keys = np.concatenate([pool.official_key.to_numpy(dtype=object)] + [e.official_key.to_numpy(dtype=object) for e in extra])
                if alias_dir is None:
                    popularity = _popularity_counts(config, popularity_dir, merged, ext_keys)
                else:   # POPKEY: the max of the official key's and the alias key's counts (and the official-key counts alone)
                    popularity, popularity_off, alias_rows = _alias_counts(config, popularity_dir, merged, ext_keys, pool_alias, pool, extra,
                                                                           threads or available_cpus(), alias_info, alias_assert, dump is not None)
                    if not (popularity_arms or shift is not None):   # kept for the research arm and for the batch's source shift (6.9 (b))
                        popularity_off = None
                timings["popularity_seconds"] = round(time.monotonic() - t_pop, 1)
            fragments = None
            if any(f.startswith("msf_") for f in config["m3"]["features"]):   # substructure explainability (FRAGMENT_FEATURES)
                from ..ranker.inference import fragment_candidate_scores
                t_frag = time.monotonic()
                fragments = fragment_candidate_scores(merged, molecule_rows, curated, test.adduct.reset_index(drop=True).to_numpy(),
                                                      np.concatenate([pool.output_smiles.to_numpy(dtype=object)]
                                                                     + [e.output_smiles.to_numpy(dtype=object) for e in extra]))
                timings["fragments_seconds"] = round(time.monotonic() - t_frag, 1)
            family = None
            if any(f.startswith("fam_") for f in config["m3"]["features"]):   # family consensus (FAMILY_FEATURES)
                from ..ranker.inference import family_counts
                family = family_counts(merged, np.concatenate([pool.official_key.to_numpy(dtype=object)]
                                                              + [e.official_key.to_numpy(dtype=object) for e in extra]), generated_runs)
            structure_prior = None
            if any(f.startswith("sp_") for f in config["m3"]["features"]):   # NP-likeness structure prior (STRUCTURE_PRIOR_FEATURES)
                from ..chem.np_likeness import np_scores_parallel
                t_sp = time.monotonic()
                ext_smiles = np.concatenate([pool.output_smiles.to_numpy(dtype=object)] + [e.output_smiles.to_numpy(dtype=object) for e in extra])
                uniq, inverse = np.unique(merged.pool_id.to_numpy(np.int64), return_inverse=True)
                model_file = config.get("structure_prior", {}).get("model")
                structure_prior = np_scores_parallel(ext_smiles[uniq].tolist(), bundle / model_file if model_file else None,
                                                     workers=threads or available_cpus())[inverse]
                timings["structure_prior_seconds"] = round(time.monotonic() - t_sp, 1)
            analyticon = None
            if config["m3"].get("ac_features"):   # ANALYTICON_FEATURES of a ranker trained with train_m3.py --ac-features
                from ..ranker.inference import analyticon_arrays
                analyticon = analyticon_arrays(pool.official_key.to_numpy(dtype=object), ext_pool, ext_ecfp,
                                               pd.read_parquet(bundle / config["m3"]["ac_features"]["keys"]).key.tolist())
            prior = None
            if config["m3"].get("ac_prior"):   # AnalytiCon-collection prior (2026-10-24)
                from ..ranker.inference import analyticon_prior
                ac = config["m3"]["ac_prior"]
                prior = analyticon_prior(pool.official_key.to_numpy(dtype=object), ext_pool, ext_ecfp,
                                         pd.read_parquet(bundle / ac["keys"]).key.tolist(), ac["beta_pool"], ac["beta_gen"], ac["tau"])
            c_scores = None
            if c_logits is not None:   # model C's score of every candidate row (pool, PubChem, generated)
                from ..ranker.inference import c_candidate_scores
                t_c = time.monotonic()
                c_scores, c_report = c_candidate_scores(c_logits, merged, c_pool_taut(bundle, c_config, pool), extra, c_selected,
                                                        workers=threads or available_cpus(), device=compute_device())
                c_info.update(c_report)
                timings["c_scores_seconds"] = round(time.monotonic() - t_c, 1)
            if tbx is not None:   # TBx flag of every extended id (pool, PubChem, generated), from the bundle's key table
                tbx.set_keys(np.concatenate([pool.official_key.to_numpy(dtype=object)] + [e.official_key.to_numpy(dtype=object) for e in extra]))
            reference = reference_candidate_evidence(tables[1], merged) if use_reference else None

            def score_lists(popularity_, dump_, shift_, popularity_official=None, dump_official=None):
                return m3_orders(booster, config["m3"]["features"], queries_t, merged, analogs_t, m2_t, ext_pool, ext_ecfp,
                                 forward, forward2, popularity_, fragments, reference,
                                 x3=config["m3"].get("x3", False), forward3=forward3, family=family,
                                 structure_prior=structure_prior, workers=threads or available_cpus(),
                                 ref_mismatch=config["m3"].get("ref_mismatch", 0.0),
                                 veto=config["m3"].get("posthoc_veto", 0.0), prior=prior, analyticon=analyticon, dump=dump_,
                                 **({"m2_alt": c_scores, "alt_groups": alt_groups} if c_scores is not None else {}),
                                 **({"source_shift": shift_} if shift_ is not None else {}),
                                 **({"tbx_em": tbx} if tbx is not None else {}),
                                 **({"popularity_official": popularity_official, "dump_official": dump_official}
                                    if popularity_official is not None else {}))
            if popularity_off is not None and popularity_arms and tbx is not None:
                raise ValueError("popularity_arms with a TBx-EM bundle is not supported")
            # POPKEY (6.9 (b)): with the alias and the bundle's source shift (or the research arms) the source shift is estimated on the
            # official-key counts of the same feature table and added to the alias table's scores; otherwise one pass, as before
            orders, m3_features, arm_off = alias_scoring(score_lists, popularity, popularity_off, shift, dump, popularity_arms,
                                                         alias_info, alias_assert)
            popularity_off = None
            if tbx is not None:   # the batch's TBx estimate (the run output and the manifest record it)
                tbx_info = tbx.info
                print("TBx-EM: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in tbx_info.items()}), flush=True)
            if shift is not None:   # the batch's estimate and offset (the run output and the manifest record them)
                shift_info = shift.info
                pi_hat = shift_info.get("pi_hat") or {}
                print("Source shift: " + json.dumps({"queries": shift_info["queries"], "pi_hat": {k: round(v, 4) for k, v in pi_hat.items()},
                                                     "o_gen_raw": shift_info.get("o_gen_raw"), "o_gen": shift_info["o_gen"],
                                                     **({"o_pc": shift_info["o_pc"], "r_pc": shift_info.get("r_pc")} if "o_pc" in shift_info else {}),
                                                     "formula": shift_info["formula"], "lambda": shift_info["lambda"],
                                                     "em_steps": shift_info.get("em_steps"),
                                                     **({"estimated_on": "official-key counts (popularity alias)"} if shift_info.get("fixed") else {}),
                                                     **({"batch_s_star_below": shift_info["batch_s_star_below"],
                                                         "queries_left_out": shift_info["queries_left_out"]}
                                                        if "batch_s_star_below" in shift_info else {})}), flush=True)
            if gl_arm is not None:   # S_g: the S arm on the A path's table, with the A path's source-shift record fixed, then the gate
                a_table, a_dump = m3_features, dump
                threshold = gate_threshold(gl_arm.gate_threshold, smoke_gate_closed, smoke)
                if smoke_gate_closed:
                    gl_info["smoke_gate_closed"] = bool(smoke)
                    gl_info["gate_threshold_bundle"] = threshold_record(gl_arm.gate_threshold)
                    print(f"gnnlong gate: smoke_gate_closed set; {'smoke run: the gate is closed (threshold ' + str(threshold) + ')' if smoke else 'not a smoke run: the gate stays open'}",
                          flush=True)
                gl_gate = GLGate(threshold, batch_s_star(tables[0]), list(rows_by_molecule.keys()))
                if xenc_overlay is not None:   # XENC on the S lists, before the gate
                    from .xenc import XencRun, spectra_accessor, structure_accessors
                    xenc_run = XencRun(xenc_overlay, xenc_keys, gl_strict, lambda cfg: _forward_scorer(bundle, cfg),
                                       structure_accessors(pool, extra, fingerprints), spectra_accessor(molecule_rows, curated, *_forward_inputs(test)),
                                       list(rows_by_molecule.keys()), workers=threads or available_cpus())
                    xenc_run.references = {"forward": forward, "forward2": forward2, "forward3": forward3}
                    xenc_run.slots = gl_arm.slots
                    xenc_run.s_star = gl_gate.s_star   # XENC-M's phi reads each molecule's s* (the gate's; NaN = missing)
                gl_ref_out = {}   # research (gl_arms with a reference block): the reference arm's lists and dump
                orders, m3_features, dump, gl_scores = apply_gl_arm(
                    gl_arm, gl_strict, orders, m3_features, dump, shift, queries_t, reference, prior, c_scores,
                    lambda slot: forward_candidate_scores(_forward_scorer(bundle, slot), merged, molecule_rows, curated,
                                                          *_forward_inputs(test), pool, extra, fingerprints,
                                                          workers=threads or available_cpus()),
                    {"forward": forward, "forward2": forward2, "forward3": forward3}, gl_info, timings, gl_gate, ref_out=gl_ref_out,
                    xenc=xenc_run)
                if xenc_run is not None:
                    xenc_info.update(xenc_run.info)
                    if gl_strict and not xenc_run.info.get("active"):
                        raise AssertionError(f"strict run: XENC is not active ({xenc_run.info.get('disabled')})")
                if gl_scores is None:
                    gl_gate = None
                if gl_strict and not (gl_info.get("active") and gl_scores is not None):   # computed even when every molecule is gated
                    raise AssertionError("strict run: the gnnlong S arm is not active")
                if gl_scores is not None:   # the candidate dump: the S arm's (with each row's slot scores), and with gl_arms the A path's
                    slot_raw = {}       # each slot's raw (ll, cos): gfwdl_ll / gfwdl_cos for gfwd (S_g's names), <prefix>l_ll / _cos
                    for slot, pair in zip(gl_arm.slots, gl_scores):
                        name = "gfwdl" if slot["prefix"] == "gfwd" else f"{slot['prefix']}l"
                        slot_raw[f"{name}_ll"] = np.asarray(pair[0], np.float64)
                        slot_raw[f"{name}_cos"] = np.asarray(pair[1], np.float64)
                    gl_dump_spec = {"config": {**config, "m3": gl_arm.m3_for_dump},
                                    "extra": {**(alias_rows or {}), **slot_raw},
                                    "off": (a_table, a_dump) if gl_arms else None,
                                    "ref": ((m3_features, gl_ref_out["dump"], {**config, "m3": gl_arm.ref["m3_for_dump"]})
                                            if gl_arms and gl_ref_out.get("dump") is not None else None)}
                del a_table, a_dump, gl_ref_out
            gen_count = len(generated) if generated is not None else None
            smiles = np.concatenate([smiles] + [e.output_smiles.to_numpy() for e in extra])
            keys = np.concatenate([keys] + [e.official_key.to_numpy() for e in extra])
        else:
            if config["m3"].get("ac_prior") or config["m3"].get("ac_features"):
                raise ValueError("the AnalytiCon prior and features are defined on the PubChem / generation path only")
            forward = None
            if "forward" in config:
                t_fwd = time.monotonic()
                forward = forward_candidate_scores(_forward_scorer(bundle, config["forward"]), tables[1], molecule_rows, curated,
                                                   *_forward_inputs(test), pool, [], fingerprints)
                timings["forward_seconds"] = round(time.monotonic() - t_fwd, 1)
            if popularity_arms:
                raise ValueError("popularity_arms is defined on the PubChem / generation path only")
            popularity = (_popularity_counts(config, popularity_dir, tables[1], pool.official_key.to_numpy(dtype=object))
                          if "popularity" in config and alias_dir is None else None)
            alias_rows = None
            if "popularity" in config and alias_dir is not None:   # POPKEY: pool rows only on this path
                popularity, _, alias_rows = _alias_counts(config, popularity_dir, tables[1], pool.official_key.to_numpy(dtype=object), pool_alias,
                                                          pool, [], threads or available_cpus(), alias_info, alias_assert, dump is not None)
            c_scores = None
            if c_logits is not None:
                from ..ranker.inference import c_candidate_scores
                t_c = time.monotonic()
                c_scores, c_report = c_candidate_scores(c_logits, tables[1], c_pool_taut(bundle, c_config, pool), [], c_selected,
                                                        workers=threads or available_cpus(), device=compute_device())
                c_info.update(c_report)
                timings["c_scores_seconds"] = round(time.monotonic() - t_c, 1)
            orders, m3_features = m3_orders(booster, config["m3"]["features"], *tables, pool, fingerprints["ecfp"], forward, None,
                                            popularity, reference=reference_candidate_evidence(tables[1], tables[1]) if use_reference else None,
                                            x3=config["m3"].get("x3", False), workers=threads or available_cpus(),
                                            ref_mismatch=config["m3"].get("ref_mismatch", 0.0), veto=config["m3"].get("posthoc_veto", 0.0),
                                            dump=dump, **({"m2_alt": c_scores, "alt_groups": alt_groups} if c_scores is not None else {}))
        m3_lists = dict(zip(rows_by_molecule.keys(), zip(orders, tables[0].to_dict("records"))))
        if pc_diagnostics is not None:
            pc_diagnostics = dict(zip(rows_by_molecule.keys(), pc_diagnostics))
        if dump is not None:   # research only: every candidate row's ranker scores (write_candidate_dump)
            t_dump = time.monotonic()
            dump_info = write_candidate_dump(out_dir / CANDIDATE_DUMP, m3_features, dump, keys, smiles, list(rows_by_molecule.keys()),
                                             tables[0], config if gl_dump_spec is None else gl_dump_spec["config"], bundle, pc_diagnostics,
                                             extra_columns=alias_rows if gl_dump_spec is None else gl_dump_spec["extra"])
            timings["candidate_dump_seconds"] = round(time.monotonic() - t_dump, 1)
            print(f"candidate dump: {dump_info['rows']:,} rows of {dump_info['molecules']} molecules -> {out_dir / CANDIDATE_DUMP}", flush=True)
            if gl_dump_spec is not None and gl_dump_spec["off"] is not None:   # gl_arms: the A path's dump of the same candidate rows
                folder = out_dir / f"{CANDIDATE_DUMP}_gl_off"
                info_gl_off = write_candidate_dump(folder, gl_dump_spec["off"][0], gl_dump_spec["off"][1], keys, smiles,
                                                   list(rows_by_molecule.keys()), tables[0], config, bundle, pc_diagnostics,
                                                   extra_columns=alias_rows)
                print(f"candidate dump (gnnlong off, the A path): {info_gl_off['rows']:,} rows -> {folder}", flush=True)
            if gl_dump_spec is not None and gl_dump_spec.get("ref") is not None:   # gl_arms + a reference block: its dump
                folder = out_dir / f"{CANDIDATE_DUMP}_gl_ref"
                ref_table, ref_dump, ref_config = gl_dump_spec["ref"]
                info_gl_ref = write_candidate_dump(folder, ref_table, ref_dump, keys, smiles, list(rows_by_molecule.keys()), tables[0],
                                                   ref_config, bundle, pc_diagnostics, extra_columns=alias_rows)
                print(f"candidate dump (gnnlong reference arm): {info_gl_ref['rows']:,} rows -> {folder}", flush=True)
            gl_dump_spec = None
            if arm_off is not None:   # popularity_arms: the official-key arm's dump next to it
                folder = out_dir / f"{CANDIDATE_DUMP}_alias_off"
                off_rows = None if alias_rows is None else {k: (alias_rows[k.replace("popularity_", "official_", 1)] if k.startswith("popularity_") else v)
                                                            for k, v in alias_rows.items()}
                info_off = write_candidate_dump(folder, arm_off[0], arm_off[1], keys, smiles, list(rows_by_molecule.keys()), tables[0], config,
                                                bundle, pc_diagnostics, extra_columns=off_rows)
                print(f"candidate dump (alias off): {info_off['rows']:,} rows -> {folder}", flush=True)
                arm_off = None
        timings["m3_seconds"] = round(time.monotonic() - t_m3, 1)
    for molecule_id, rows in rows_by_molecule.items():
        bundle_spectra = [spectra[i] for i in rows]
        if m3_lists is not None:
            final, query = m3_lists[molecule_id]
            s_star, n_candidates, window, route = query["s_star"], query["n_candidates"], query["window"], "m3"
        elif m1 is not None:
            bundle_logits = spectrum_logits[rows].mean(axis=0) if spectrum_logits is not None else None
            final, _, _, s_star, n_candidates, window = m1.rank_bundle(bundle_spectra, analog_rows[rows], analog_sims[rows],
                                                                       bundle_logits)
            route = "library_first" if s_star >= m1.rule.hi else ("analog_only" if s_star < m1.rule.lo else "interleaved")
        else:
            ranked = ranker.rank(bundle_spectra, "library")
            final, n_candidates, window = ranked.pool_ids, ranked.n_candidates, ranked.window
            s_star = float(ranked.library_sim[0]) if len(final) else 0.0
            route = "library"
        top = np.asarray(final[:top_k], dtype=np.int64)
        ranked_keys[molecule_id] = keys[top].tolist()
        record = {"molecule_id": molecule_id, "smiles": list_text(final, smiles, top_k),
                  "n_spectra": int(len(rows)), "n_candidates": n_candidates, "window": window,
                  "top1_library_sim": s_star, "route": route}
        if pc_diagnostics is not None:
            d = pc_diagnostics[molecule_id]
            n_pc = len(smiles) - len(pool) - (0 if gen_count is None else gen_count)
            record.update(pc_window=d["window"], pc_listed=d["listed"],
                          pc_in_top25=int(((top >= len(pool)) & (top < len(pool) + n_pc)).sum()),
                          top1_pubchem=bool(len(top) and len(pool) <= top[0] < len(pool) + n_pc))
            if gen_count is not None:
                record.update(gen_in_top25=int((top >= len(pool) + n_pc).sum()), top1_generated=bool(len(top) and top[0] >= len(pool) + n_pc))
        records.append(record)
    timings["ranking_seconds"] = round(time.monotonic() - t, 1)
    ranked = pd.DataFrame(records)
    if probe:   # leaderboard probe (experiment only): the normal lists when the statistic is on the "normal" side, else reversed
        value = probe_value(probe, ranked, ranked_keys, config, popularity_dir, tbx_info=tbx_info)
        rule = probe.get("normal_if", "above")
        normal = (value > probe["threshold"] if rule == "above" else value >= probe["threshold"] if rule == "at_or_above"
                  else value <= probe["threshold"])
        if not normal:
            ranked["smiles"] = [";".join(s.split(";")[::-1]) for s in ranked.smiles]
        print(f"probe {probe['statistic']}: value {value:.4f}, threshold {probe['threshold']}, normal output {normal}", flush=True)
    if smoke or molecules is not None:   # molecules left out (smoke run or gated branch): fallback rows
        missing = [m for m in all_ids if m not in set(ranked.molecule_id)]
        ranked = pd.concat([ranked, pd.DataFrame({"molecule_id": missing, "smiles": FALLBACK_SMILES, "route": "smoke_fallback"})],
                           ignore_index=True)
    submission = ranked[["molecule_id", "smiles"]]
    report = validate_submission(submission, pd.DataFrame({"molecule_id": all_ids}), top_k)
    submission.to_csv(out_dir / "submission.csv", index=False)
    ranked.drop(columns=["smiles"]).to_csv(out_dir / "submission_diagnostics.csv", index=False)
    if gl_gate is not None and gl_gate.take_a is not None and gl_info.get("strict"):   # S_g records (strict runs): s*, arm, both arms' lists
        gl_info["gate_files"] = write_gate_files(out_dir, submission, gl_gate, smiles, top_k)
    if xenc_run is not None and ((gl_info or {}).get("strict") or dump_candidates or xenc_run.info.get("fail_injected") is not None):
        # XENC's rows: smoke checks, equivalence runs and the local non-strict check with an injected failure
        frame = xenc_run.rows_frame()
        if gl_gate is not None and gl_gate.take_a is not None:
            arm = dict(zip(gl_gate.molecule_ids, np.where(gl_gate.take_a, "a_prime", "s")))
            frame["arm"] = frame.molecule_id.map(arm)
        frame.to_parquet(out_dir / "xenc_rows.parquet", index=False)
        xenc_info["rows_file"] = {"file": "xenc_rows.parquet", "rows": int(len(frame))}
    summary = {"method": method, "bundle": config, "rdkit": rdkit, "validation": report, "smoke": int(smoke),
               "test_spectra": int(len(test)), "test_molecules": int(len(rows_by_molecule)),
               "test_peaks_removed_above_precursor_plus_2da": removed,
               "windows": ranked.window.value_counts().to_dict(), "routes": ranked.route.value_counts().to_dict(),
               "candidates_median": float(ranked.n_candidates.median()),
               "top1_library_sim_quantiles": ranked.top1_library_sim.quantile([0.1, 0.5, 0.9]).round(3).tolist(),
               "masked_test_structures": masked, "masked_in_pool": bool(mask_test_pool),
               "pubchem": ({"top1_share": round(float(ranked.top1_pubchem.mean()), 4),
                            "in_top25_mean": round(float(ranked.pc_in_top25.mean()), 2),
                            "listed_median": float(ranked.pc_listed.median()), "window_median": float(ranked.pc_window.median())}
                           if pc_diagnostics is not None else None),
               "generated": ({"top1_share": round(float(ranked.top1_generated.mean()), 4),
                              "in_top25_mean": round(float(ranked.gen_in_top25.mean()), 2), "structures": gen_count}
                             if gen_count is not None else None),
               **({"m2c": c_info} if c_info is not None else {}),
               **({"source_shift": shift_info} if shift_info is not None else {}),
               **({"tbx_em": tbx_info} if tbx_info is not None else {}),
               **({"popularity_alias": alias_info} if alias_info is not None else {}),
               **({"gnnlong": gl_info} if gl_info is not None else {}),
               **({"xenc": xenc_info} if xenc_info is not None else {}),
               "placeholder_check": placeholder_check(test, hashes, library, ranked_keys),
               "device": _device_summary(),
               "timings": {**timings, "total_seconds": round(time.monotonic() - started, 1)}}
    (out_dir / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("submission.csv validated:", json.dumps({k: summary[k] for k in ("validation", "routes", "placeholder_check", "device", "timings")}),
          flush=True)
    return summary
