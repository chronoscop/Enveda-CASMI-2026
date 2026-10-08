"""Offline submission inference: fold checkpoints -> test spectra -> 25 SMILES per molecule.

Fold ensemble = mean of per-fold candidate scores. Output dedup by catalog key and,
optionally, by the current official metric identity.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from ..chem.adducts import parse_adduct
from ..data.conditions import encode_context
from ..data.spectra import sanitize_peaks
from ..retrieval.scoring import normalized_mass_penalty, combine_candidate_scores
from ..utils import clean_text, to_float


OBS_COLUMNS = ["row_id", "molecule_id", "precursor_mz", "adduct", "ionization_mode",
               "spectrum_hash", "usable_signal"]


def check_parser(adducts):
    """Every observed adduct string with its (n, z, delta) or None if unparseable."""
    return [{"adduct": adduct, "parsed": parse_adduct(adduct)}
            for adduct in sorted(set(map(clean_text, adducts)))]


class OfficialKeys:
    """Cached official-metric identity for output SMILES (None = scorer cannot parse)."""

    def __init__(self):
        from ..metric import official as official_metric
        official_metric.install_dependencies()
        self.function = official_metric.canonicalize_smiles_to_ik14
        self.cache = {}

    def __call__(self, smiles):
        if smiles not in self.cache:
            self.cache[smiles] = self.function(smiles)
        return self.cache[smiles]


def find_competition_dir(data_dir=None):
    if data_dir:
        return Path(data_dir)
    hits = [p.parent for p in Path("/kaggle/input").rglob("test.parquet")
            if (p.parent / "sample_submission.csv").is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one competition dir with test.parquet + sample_submission.csv, got {hits}")
    return hits[0]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_fivefold_run(run_dir=None):
    """Locate a complete five-fold run attached as Notebook Output input."""
    roots = [Path(run_dir)] if run_dir else [p.parent for p in Path("/kaggle/input").rglob("fivefold_manifest.json")]
    valid = []
    for root in roots:
        folds = [root / "folds" / f"fold_{k}" for k in range(5)]
        if all((f / "complete.json").is_file() and (f / "final_model.pt").is_file() for f in folds) \
                and (root / "assets" / "candidate_catalog.parquet").is_file():
            signature = json.loads((folds[0] / "complete.json").read_text(encoding="utf-8")).get("experiment_signature")
            valid.append((signature, root))
    signatures = {s for s, _ in valid}
    if not valid:
        raise FileNotFoundError("No complete five-fold run found. Add the 05b Notebook Output as input, "
                                "or set RUN_DIR to the folder containing fivefold_manifest.json.")
    if len(signatures) > 1:
        raise ValueError(f"Several different complete runs attached: {[str(r) for _, r in valid]}; set RUN_DIR.")
    return sorted(valid, key=lambda item: str(item[1]))[0][1]


def verify_run(root):
    """Same experiment signature in all folds; weights match complete.json digests."""
    records = []
    for k in range(5):
        folder = Path(root) / "folds" / f"fold_{k}"
        complete = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        digest = _sha256(folder / "final_model.pt")
        if int(complete["fold"]) != k or complete.get("model_sha256") != digest:
            raise AssertionError(f"fold {k}: final_model.pt does not match complete.json")
        records.append({"fold": k, "experiment_signature": complete["experiment_signature"],
                        "fixed_epochs": complete["fixed_epochs"], "model_sha256": digest,
                        "oof_mrr_at_25": complete["model_metrics"]["mrr_at_25"]})
    if len({r["experiment_signature"] for r in records}) != 1:
        raise AssertionError("Fold checkpoints come from different experiments")
    return records


def build_test_cache(test, out_dir):
    """Observation-only cache in the PeakCache layout; every test row is kept."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    offsets, contexts, rows, mzs, intensities = [0], [], [], [], []
    for position, record in enumerate(test.to_dict("records")):
        usable, reason = True, ""
        try:
            mz, intensity, _ = sanitize_peaks(record.get("ms2_mzs"), record.get("ms2_normalized_intensities"))
        except (TypeError, ValueError, OverflowError) as error:
            mz, intensity = np.empty(0, np.float64), np.empty(0, np.float64)
            usable, reason = False, str(error)
        anchor = (repr(to_float(record.get("precursor_mz"))) + "|" + clean_text(record.get("adduct"))).encode()
        digest = (hashlib.sha256(anchor + b"|" + mz.astype("<f8").tobytes() + intensity.astype("<f8").tobytes()).hexdigest()
                  if usable else f"invalid:{position}")
        observation = {"precursor_mz": record.get("precursor_mz"), "adduct": record.get("adduct"),
                       "ionization_mode": record.get("ionization_mode"),
                       "instrument_type": record.get("instrument_type"),
                       "collision_energy_ev": record.get("collision_energy_ev")}
        contexts.append(encode_context(observation))
        rows.append({"row_id": position, "molecule_id": str(record["molecule_id"]),
                     "spectrum_id": str(record.get("spectrum_id")),
                     "precursor_mz": to_float(record.get("precursor_mz")),
                     "adduct": clean_text(record.get("adduct")),
                     "ionization_mode": clean_text(record.get("ionization_mode")),
                     "spectrum_hash": digest, "usable_signal": usable,
                     "peak_count": len(mz), "problem": reason})
        mzs.append(mz.astype(np.float64))
        intensities.append(intensity.astype(np.float32))
        offsets.append(offsets[-1] + len(mz))
    np.save(out / "mz.npy", np.concatenate(mzs) if mzs else np.empty(0, np.float64))
    np.save(out / "intensity.npy", np.concatenate(intensities) if intensities else np.empty(0, np.float32))
    np.save(out / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(out / "context.npy", np.stack(contexts).astype(np.float32))
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "rows.parquet", index=False)
    return frame


def rank_test(rows, fold_predictions, fold_betas, index, cfg, top_k=25, official_keys=None):
    """Mean of fold scores per candidate; identity dedup; mass-only if no usable signal.

    official_keys=None reproduces OOF output exactly (catalog-key dedup only).
    With an OfficialKeys instance, candidates the scorer cannot parse or that share an
    official identity with a higher-ranked output are skipped, so no slot is wasted.
    """
    if any(len(p) != len(rows) for p in fold_predictions):
        raise ValueError("Fold predictions are not aligned with test rows")
    temperature = float(cfg.get("rank_temperature", 0.1))
    beta = float(np.mean(fold_betas))
    table = rows.reset_index(drop=True)
    records = []
    for molecule_id, group in table.groupby("molecule_id", sort=True):
        group = group.drop_duplicates("spectrum_hash")
        ids, residual, fallback, masses = index.pool(group[OBS_COLUMNS])
        evidence = group[group.usable_signal.astype(bool)]
        if len(evidence):
            vectors = []
            for prediction in fold_predictions:
                v = np.asarray(prediction[evidence.index.to_numpy()], dtype=np.float32)
                v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8)
                vectors.append(v.mean(axis=0))
            cosine = index.fingerprint_scores(ids, np.mean(vectors, axis=0))
            penalty = normalized_mass_penalty(index.mass[ids], masses, cfg)
            scores = combine_candidate_scores(cosine, penalty, temperature, beta)
            order = np.lexsort((ids, -scores))
            fold_top1 = []
            for v in vectors:
                s = combine_candidate_scores(index.fingerprint_scores(ids, v), penalty, temperature, beta)
                fold_top1.append(str(index.keys[ids[int(np.lexsort((ids, -s))[0])]]))
        else:
            scores, order, fold_top1 = -residual, np.lexsort((ids, residual)), []
            fallback = "empty_signal_mass_only" if fallback == "none" else fallback
        seen, seen_official, smiles, keys = set(), set(), [], []
        merged = invalid = 0
        for pos in order:
            key = str(index.keys[ids[pos]])
            if key in seen:
                continue
            seen.add(key)
            candidate = str(index.smiles[ids[pos]])
            if official_keys is not None:
                official = official_keys(candidate)
                if official is None:
                    invalid += 1
                    continue
                if official in seen_official:
                    merged += 1
                    continue
                seen_official.add(official)
            keys.append(key)
            smiles.append(candidate)
            if len(smiles) >= top_k:
                break
        if not smiles and len(order):
            # Never leave a molecule without a line; the scorer rejects empty lists.
            keys.append(str(index.keys[ids[order[0]]]))
            smiles.append(str(index.smiles[ids[order[0]]]))
        records.append({"molecule_id": str(molecule_id), "smiles": ";".join(smiles),
                        "n_candidates": int(len(np.unique(index.keys[ids]))), "fallback": fallback,
                        "n_spectra": int(len(evidence)), "n_mass_hypotheses": len(masses),
                        "top1_key": keys[0] if keys else None, "ranked_keys": keys,
                        "official_merged_skipped": merged, "official_invalid_skipped": invalid,
                        "fold_top1_agreement": (float(np.mean([k == keys[0] for k in fold_top1]))
                                                if fold_top1 and keys else None)})
    return pd.DataFrame(records)


def validate_submission(submission, test, top_k=25):
    expected = set(test.molecule_id.astype(str))
    ids = submission.molecule_id.astype(str)
    if ids.duplicated().any() or set(ids) != expected:
        raise AssertionError("Submission must contain every test molecule_id exactly once")
    for value in submission.smiles:
        guesses = [s.strip() for s in str(value).split(";") if s.strip()]
        if not 1 <= len(guesses) <= top_k:
            raise AssertionError(f"Each molecule needs 1..{top_k} candidates")
    return {"rows": len(submission), "molecules_expected": len(expected),
            "mean_candidates_output": float(submission.smiles.str.count(";").add(1).mean())}
