"""Ragged, lossless peak cache (mz.npy / intensity.npy / offsets.npy / context.npy / rows.parquet).

extract_selected builds it from train.parquet; PeakCache reads it via mmap.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .conditions import CONTEXT_NAMES, encode_context
from .spectra import sanitize_peaks
from ..config import resolve_config
from ..utils import clean_text, to_float, write_json


def extract_selected(train_path, selected_meta, cfg, out_dir):
    """Build ragged arrays; exact selected-spectrum cross-identity leakage is fatal.

    Caller may pass full split manifest or already-selected rows. Every retained
    row has cache_idx indexing offsets/context; all original row IDs stay intact.
    This checks selected observations, not unselected full-library near copies.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen = selected_meta.loc[selected_meta.selected].copy() if "selected" in selected_meta else selected_meta.copy()
    chosen = chosen.sort_values("row_id", kind="stable").reset_index(drop=True)
    if chosen.empty or chosen.row_id.duplicated().any():
        raise ValueError("Selected rows empty or duplicate row IDs")
    expected_queries = chosen.loc[chosen.split.isin(["cv", "dev", "np_probe"])].drop_duplicates("molecule_id")
    expected_queries.to_parquet(out / "expected_queries.parquet", index=False)
    selected_counts = chosen.groupby("split", observed=True).agg(rows=("row_id", "size"), identities=("official_key", "nunique"), queries=("molecule_id", "nunique")).reset_index()
    selected_counts.to_csv(out / "selection_counts.csv", index=False)
    lookup = {int(row_id): i for i, row_id in enumerate(chosen.row_id)}
    offsets = [0]
    accepted = []
    contexts = []
    problems = []
    signatures = {}
    duplicates = []
    conflicts = []
    raw_mz, raw_int = out / "mz.f64.tmp", out / "intensity.f32.tmp"
    pf = pq.ParquetFile(train_path)
    offset = 0
    with raw_mz.open("wb") as fmz, raw_int.open("wb") as fint:
        for batch in pf.iter_batches(batch_size=int(cfg.get("peak_batch_size", 4096)), columns=["ms2_mzs", "ms2_normalized_intensities"]):
            relevant = [(row_id, lookup[row_id]) for row_id in range(offset, offset + batch.num_rows) if row_id in lookup]
            if relevant:
                mz_col = batch.column(0)
                int_col = batch.column(1)
                for row_id, idx in relevant:
                    record = chosen.iloc[idx].to_dict()
                    usable = True
                    try:
                        mz, intensity, discarded = sanitize_peaks(mz_col[row_id - offset].as_py(), int_col[row_id - offset].as_py())
                    except (TypeError, ValueError, OverflowError) as error:
                        problems.append({"row_id": row_id, "reason": str(error), "split": str(record["split"])})
                        if record["split"] == "fit":
                            continue
                        # Keep evaluation identities in the original denominator.
                        # Mixed groups ignore these observations during fusion;
                        # all-empty groups take the explicit fallback route.
                        mz, intensity = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
                        discarded, usable = 0, False
                    # Anchor exact-spectrum matches to precursor/adduct. A single
                    # shared fragment at intensity 1 is not a duplicate spectrum
                    # of every different-mass molecule producing that fragment.
                    # CE/instrument/source are intentionally not part of the hash.
                    anchor = (repr(to_float(record.get("precursor_mz"))) + "|" + clean_text(record.get("adduct"))).encode()
                    digest = (hashlib.sha256(anchor + b"|" + mz.astype("<f8").tobytes() + intensity.astype("<f8").tobytes()).hexdigest()
                              if usable else "invalid:" + str(row_id))
                    previous = signatures.get(digest)
                    if previous is not None:
                        if (previous["official_key"] != record["official_key"] or previous["component_id"] != record["component_id"]
                                or previous["split"] != record["split"] or previous.get("fold") != record.get("fold")):
                            conflicts.append({"row_id_a": previous["row_id"], "row_id_b": row_id,
                                              "official_key_a": previous["official_key"], "official_key_b": record["official_key"],
                                              "split_a": previous["split"], "split_b": record["split"], "spectrum_hash": digest})
                        else:
                            duplicates.append({"row_id": row_id, "kept_row_id": previous["row_id"], "reason": "same_identity_selected_exact_duplicate"})
                            continue
                    else:
                        signatures[digest] = record
                    record.update(cache_idx=len(accepted), peak_count=len(mz), discarded_peak_pairs=discarded, spectrum_hash=digest, usable_signal=usable)
                    accepted.append(record)
                    contexts.append(encode_context(record))
                    mz.astype("<f8").tofile(fmz)
                    intensity.astype("<f4").tofile(fint)
                    offsets.append(offsets[-1] + len(mz))
            offset += batch.num_rows
            if offset % (int(cfg.get("peak_batch_size", 4096)) * 100) == 0:
                print(f"Peak scan: {offset:,}/{pf.metadata.num_rows:,}; cached {len(accepted):,}", flush=True)
    pd.DataFrame(problems, columns=["row_id", "reason", "split"]).to_csv(out / "peak_exclusions.csv", index=False)
    pd.DataFrame(duplicates, columns=["row_id", "kept_row_id", "reason"]).to_csv(out / "selected_duplicate_exclusions.csv", index=False)
    pd.DataFrame(conflicts).to_csv(out / "selected_exact_conflicts.csv", index=False)
    if conflicts:
        raise RuntimeError(f"Found {len(conflicts)} selected exact-spectrum cross-identity/component conflicts. Saved ledger; stop before training, link/quarantine components and rerun. No optimistic score emitted.")
    if not accepted:
        raise RuntimeError("No usable selected spectra")
    # Convert streaming binary files to portable .npy without loading all peaks.
    for temporary, filename, dtype in ((raw_mz, "mz.npy", "<f8"), (raw_int, "intensity.npy", "<f4")):
        if temporary.stat().st_size == 0:
            np.save(out / filename, np.empty(0, dtype=dtype))
            temporary.unlink()
            continue
        source = np.memmap(temporary, mode="r", dtype=dtype)
        dest = np.lib.format.open_memmap(out / filename, mode="w+", dtype=dtype, shape=(len(source),))
        for start in range(0, len(source), 4_000_000):
            dest[start:start + 4_000_000] = source[start:start + 4_000_000]
        dest.flush()
        del source, dest
        temporary.unlink()
    np.save(out / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(out / "context.npy", np.stack(contexts).astype(np.float32))
    rows = pd.DataFrame(accepted)
    rows.to_parquet(out / "rows.parquet", index=False)
    write_json(out / "context_names.json", CONTEXT_NAMES)
    paths = {name: str(out / name) for name in ("mz.npy", "intensity.npy", "offsets.npy", "context.npy", "rows.parquet")}
    write_json(out / "cache_manifest.json", {"rows": len(rows), "peaks": int(offsets[-1]), "context_dim": len(CONTEXT_NAMES),
          "peak_processing": "finite paired positive peaks; exact m/z sum; base-peak normalization; no threshold/truncation",
          "storage": "float64 m/z and float32 intensity; original parquet and original row IDs retained",
          "exact_duplicate_scope": "selected spectra only; precursor/adduct anchored normalized float64 pairs; not full-library near-copy certification",
          "peak_problem_rows": len(problems), "empty_eval_rows_preserved": int((~rows.usable_signal & rows.split.ne("fit")).sum()),
          "expected_evaluation_queries": int(len(expected_queries)),
          "same_identity_exact_duplicates_removed": len(duplicates), "cross_identity_conflicts": 0,
          "paths": paths})
    return {"paths": paths, "rows": rows, "context_names": CONTEXT_NAMES, "cache_dir": str(out)}


class PeakCache:
    """Read-only mmap cache; rows order is the offsets/context array order."""

    def __init__(self, cache_dir, cfg=None):
        self.path = Path(cache_dir)
        self.config = resolve_config(cfg)
        self.threshold = float(self.config["weak_peak_threshold"])
        self.transform = self.config["intensity_transform"]
        if not 0 <= self.threshold <= 1:
            raise ValueError("weak_peak_threshold is relative to the base peak and must be in [0,1]")
        if self.transform not in ("raw", "sqrt", "log1p100"):
            raise ValueError("intensity_transform must be raw, sqrt, or log1p100")
        self.rows = pd.read_parquet(self.path / "rows.parquet").reset_index(drop=True)
        self.mz = np.load(self.path / "mz.npy", mmap_mode="r")
        self.intensity = np.load(self.path / "intensity.npy", mmap_mode="r")
        self.offsets = np.load(self.path / "offsets.npy", mmap_mode="r")
        self.context = np.load(self.path / "context.npy", mmap_mode="r")
        n = len(self.rows)
        if self.offsets.shape != (n + 1,) or self.context.shape[0] != n:
            raise ValueError("Cache rows, offsets, and context are misaligned")
        if self.context.ndim != 2:
            raise ValueError("context.npy must have shape [rows, context_features]")
        if int(self.offsets[0]) != 0 or int(self.offsets[-1]) != len(self.mz):
            raise ValueError("Offsets do not span mz.npy")
        if len(self.mz) != len(self.intensity):
            raise ValueError("m/z and intensity lengths differ")
        if np.any(np.diff(self.offsets) < 0):
            raise ValueError("Offsets must be nondecreasing")
        self.lengths = np.diff(self.offsets)

    def make_batch(self, indices, device):
        indices = np.asarray(indices, dtype=np.int64)
        pieces_mz, pieces_i, owners = [], [], []
        for owner, idx in enumerate(indices):
            lo, hi = int(self.offsets[idx]), int(self.offsets[idx + 1])
            mz_view = np.asarray(self.mz[lo:hi], dtype=np.float32)
            i_view = np.asarray(self.intensity[lo:hi], dtype=np.float32)
            # Cache is immutable linear base-peak intensity. Ablation views are
            # formed at read time; threshold acts before nonlinear transformation.
            if self.threshold > 0:
                keep = i_view >= self.threshold
                mz_view, i_view = mz_view[keep], i_view[keep]
            if self.transform == "sqrt":
                i_view = np.sqrt(i_view)
            elif self.transform == "log1p100":
                i_view = np.log1p(100.0 * i_view) / np.log1p(100.0)
            pieces_mz.append(mz_view)
            pieces_i.append(i_view)
            owners.append(np.full(len(mz_view), owner, dtype=np.int64))
        mz = np.concatenate(pieces_mz) if pieces_mz else np.empty(0, np.float32)
        intensity = np.concatenate(pieces_i) if pieces_i else np.empty(0, np.float32)
        owner = np.concatenate(owners) if owners else np.empty(0, np.int64)
        context = np.array(self.context[indices], dtype=np.float32, copy=True)
        if not (np.isfinite(mz).all() and np.isfinite(intensity).all()
                and np.isfinite(context).all()):
            raise ValueError("Nonfinite model inputs in cache; preprocessing must resolve them")
        return (torch.from_numpy(mz).to(device),
                torch.from_numpy(intensity).to(device),
                torch.from_numpy(owner).to(device),
                torch.from_numpy(context).to(device))


def peak_batches(indices, lengths, peak_budget, max_rows=128):
    """Pack full spectra. A spectrum longer than budget is emitted intact."""
    batch, count = [], 0
    for raw_idx in indices:
        idx = int(raw_idx)
        length = int(lengths[idx])
        if batch and (count + length > peak_budget or len(batch) >= max_rows):
            yield np.asarray(batch, dtype=np.int64)
            batch, count = [], 0
        batch.append(idx)
        count += length
        if count >= peak_budget:
            yield np.asarray(batch, dtype=np.int64)
            batch, count = [], 0
    if batch:
        yield np.asarray(batch, dtype=np.int64)
