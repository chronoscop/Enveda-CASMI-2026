"""Peak-array sanitation: positive finite pairs, sorted, exact-m/z merge, base-peak normalized.
"""
import numpy as np


def sanitize_peaks(mzs, intensities):
    """Keep all positive finite paired peaks, sort and coalesce exact m/z only."""
    if mzs is None or intensities is None:
        raise ValueError("null_peak_array")
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.ndim != 1 or intensity.ndim != 1 or len(mz) != len(intensity):
        raise ValueError("peak_shape_or_length_mismatch")
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    discarded = int(len(mz) - valid.sum())
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        raise ValueError("empty_positive_signal")
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order]
    unique, start = np.unique(mz, return_index=True)
    intensity = np.add.reduceat(intensity / intensity.max(), start)
    intensity /= intensity.max()
    return unique, intensity, discarded
