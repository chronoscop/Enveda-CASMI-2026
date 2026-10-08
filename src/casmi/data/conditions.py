"""Deployment-available measurement conditions -> fixed context vector.

The whitelist never reads label mass, formula, source library or source ppm.
"""
import math

import numpy as np

from ..chem.adducts import parse_adduct, polarity
from ..utils import clean_text, to_float


ADDUCTS = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H]-",
           "[M+Cl]-", "[M+H-H2O]+", "[M+H-2H2O]+", "[M+FA-H]-",
           "[M+HCOO]-", "[M+CH3COO]-", "[2M+H]+", "[2M-H]-", "UNK")


INSTRUMENTS = ("orbitrap", "qtof", "tof", "iontrap", "triplequad", "UNK")


CONTEXT_NAMES = ["precursor_mz_over_1000", "precursor_missing", "neutral_mass_over_1000",
                 "neutral_mass_missing", "adduct_charge_over_3", "adduct_multiplier_over_3",
                 "polarity_positive", "polarity_negative", "polarity_unknown",
                 "adduct_polarity_conflict", "ce_mean_over_100", "ce_min_over_100",
                 "ce_max_over_100", "ce_count_over_10", "ce_missing", "ce_merged"]


CONTEXT_NAMES += ["adduct_" + value for value in ADDUCTS]


CONTEXT_NAMES += ["instrument_" + value for value in INSTRUMENTS]


def energy_summary(values):
    try:
        arr = np.asarray([] if values is None else values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("CE must be a list")
        arr = arr[np.isfinite(arr)]
    except (ValueError, TypeError):
        arr = np.empty(0)
    return {"ce_mean": float(arr.mean()) if arr.size else np.nan,
            "ce_min": float(arr.min()) if arr.size else np.nan,
            "ce_max": float(arr.max()) if arr.size else np.nan,
            "ce_count": int(arr.size), "ce_missing": not bool(arr.size),
            "ce_merged": bool(arr.size > 1)}


def instrument_family(value):
    value = clean_text(value).lower().replace("-", "").replace(" ", "")
    if any(x in value for x in ("orbitrap", "qexactive", "exploris")):
        return "orbitrap"
    if "qtof" in value or "quadrupoletof" in value:
        return "qtof"
    if "tof" in value:
        return "tof"
    if "iontrap" in value or "itms" in value or "lineartrap" in value:
        return "iontrap"
    if "triple" in value or "qqq" in value:
        return "triplequad"
    return "UNK"


def encode_context(row):
    """Fixed deployment-available whitelist; never reads label mass/formula/source."""
    precursor = to_float(row.get("precursor_mz"))
    precursor_ok = precursor is not None and precursor > 0
    adduct = clean_text(row.get("adduct"))
    parsed = parse_adduct(adduct)
    pol = polarity(row.get("ionization_mode"))
    neutral = None
    if parsed is not None and precursor_ok:
        n, z, delta = parsed
        value = (abs(z) * precursor - delta) / n
        if value > 0 and math.isfinite(value):
            neutral = value
    else:
        n, z = 0, 0
    if parsed is not None:
        n, z, _ = parsed
    conflict = bool(pol and z and pol * z < 0)
    if conflict:
        neutral = None
    ce = ({key: row.get(key) for key in ("ce_mean", "ce_min", "ce_max", "ce_count", "ce_missing", "ce_merged")}
          if "ce_mean" in row else energy_summary(row.get("collision_energy_ev")))
    vals = [np.clip(precursor / 1000, 0, 10) if precursor_ok else 0, not precursor_ok,
            np.clip(neutral / 1000, 0, 10) if neutral is not None else 0, neutral is None,
            np.clip(z / 3, -3, 3), np.clip(n / 3, 0, 3), pol == 1, pol == -1, pol == 0,
            conflict]
    vals += [np.clip((to_float(ce.get(key)) or 0) / 100, -5, 10) for key in ("ce_mean", "ce_min", "ce_max")]
    vals += [min((to_float(ce.get("ce_count")) or 0) / 10, 5), bool(ce.get("ce_missing", True)), bool(ce.get("ce_merged", False))]
    adduct_token = adduct if adduct in ADDUCTS else "UNK"
    vals += [adduct_token == value for value in ADDUCTS]
    family = instrument_family(row.get("instrument_type"))
    vals += [family == value for value in INSTRUMENTS]
    result = np.asarray(vals, dtype=np.float32)
    if result.shape != (len(CONTEXT_NAMES),) or not np.isfinite(result).all():
        raise ValueError("Invalid context vector")
    return result
