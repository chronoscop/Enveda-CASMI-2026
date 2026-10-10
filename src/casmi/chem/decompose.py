"""Mass decomposition of fragment peaks into sub-formulas of the precursor ion (peak formula annotation).

A fragment ion of a precursor ion with formula P is a sub-formula f <= P (element-wise); its m/z is the mass
of f minus (plus) the electron mass for a cation (anion). Given a peak's m/z, a precursor ion formula and a
tolerance, decompose_peaks enumerates every f <= P whose mass lies within the tolerance and whose ring-and-
double-bond equivalent is >= -0.5 (SIRIUS's fragment rule). The neutral loss of the peak is P - f. This is the
annotation step of GrAFF-MS (Murphy et al., ICML 2023) and of MIST's formula-annotated peaks (Goldman et al.,
2023): training peaks get formula labels from the known precursor formula; at inference a candidate's formula
plays the role of P.

Formulas are int64 count vectors over ELEMENTS and pack into one int64 code (pack / unpack) for counting.
"""
from __future__ import annotations

import re

import numpy as np
from numba import njit

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Na", "K", "Si", "B", "Se")
INDEX = {e: i for i, e in enumerate(ELEMENTS)}
MASSES = np.array([12.0, 1.00782503207, 14.0030740048, 15.99491461956, 30.97376163, 31.97207100, 18.99840322,
                   34.96885268, 78.9183371, 126.904473, 22.9897692809, 38.96370668, 27.9769265325, 11.0093054, 79.9165213])
VALENCE = np.array([4, 1, 3, 2, 3, 2, 1, 1, 1, 1, 1, 1, 4, 3, 2], dtype=np.int64)
WIDTHS = np.array([8, 9, 6, 7, 3, 4, 5, 4, 3, 3, 2, 2, 3, 2, 2], dtype=np.int64)   # bits per element in a code (63 in all)
SHIFTS = np.concatenate(([0], np.cumsum(WIDTHS)[:-1])).astype(np.int64)
LIMITS = (np.int64(1) << WIDTHS) - 1
ELECTRON = 0.00054857990946


def parse_formula(text):
    """Element counts of a neutral formula such as 'C8H10N4O2', or None (unknown element, charge, isotope, '.')."""
    if not isinstance(text, str) or not text or any(ch in text for ch in "+-.[]()"):
        return None
    out = np.zeros(len(ELEMENTS), np.int64)
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", text):
        if element not in INDEX:
            return None
        out[INDEX[element]] += int(count or 1)
    if "".join(e + c for e, c in re.findall(r"([A-Z][a-z]?)(\d*)", text)) != text:
        return None
    return out


def adduct_composition(adduct):
    """(n, z, element delta) of an adduct such as '[M+H]+', '[M-H2O+H]+', '[2M+Na]+', '[M+CH2O2-H]-', or None."""
    if not isinstance(adduct, str):
        return None
    m = re.fullmatch(r"\[(\d*)M((?:[+-]\d*[A-Z][A-Za-z0-9]*)*)\](\d*)([+-])", adduct.replace(" ", ""))
    if not m:
        return None
    n, z = int(m.group(1) or 1), int(m.group(3) or 1) * (1 if m.group(4) == "+" else -1)
    delta = np.zeros(len(ELEMENTS), np.int64)
    for sign, k, formula in re.findall(r"([+-])(\d*)([A-Z][A-Za-z0-9]*)", m.group(2)):
        counts = parse_formula(formula)
        if counts is None:
            return None
        delta += (1 if sign == "+" else -1) * int(k or 1) * counts
    return n, z, delta


def precursor_ion(formula, adduct):
    """(ion formula counts, charge) of a neutral formula under an adduct, or None if unparseable or negative."""
    counts = parse_formula(formula) if isinstance(formula, str) else formula
    parsed = adduct_composition(adduct)
    if counts is None or parsed is None:
        return None
    n, z, delta = parsed
    ion = n * counts + delta
    if (ion < 0).any():
        return None
    return ion, z


def pack(counts):
    """int64 code(s) of formula count vector(s) [..., len(ELEMENTS)]; -1 where a count does not fit."""
    counts = np.asarray(counts, np.int64)
    ok = ((counts >= 0) & (counts <= LIMITS)).all(axis=-1)
    code = (counts << SHIFTS).sum(axis=-1)
    return np.where(ok, code, -1)


def unpack(codes):
    codes = np.asarray(codes, np.int64)
    return (codes[..., None] >> SHIFTS) & LIMITS


def formula_string(counts):
    """Hill-like string (C, H first, then the other elements in ELEMENTS order)."""
    return "".join(f"{e}{'' if c == 1 else c}" for e, c in zip(ELEMENTS, np.asarray(counts).tolist()) if c > 0)


def formula_mass(counts):
    return float(np.asarray(counts, np.float64) @ MASSES)


@njit(cache=True)
def _decompose_mass(target, tol, bounds, order, masses, valence, hits, errors, max_hits):
    """Sub-formulas f <= bounds with |mass(f) - target| <= tol and RDBE >= -0.5. Hydrogen is solved last; the
    other elements (order) run as an odometer pruned by mass. Writes up to max_hits rows; returns the count."""
    n = order.shape[0]
    cur = np.zeros(n, np.int64)
    mass = 0.0
    n_hits = 0
    m_h = masses[1]
    h_bound = bounds[1]
    while True:
        rem = target - mass
        if rem >= -tol:
            h = int(np.floor(rem / m_h + 0.5))
            if h < 0:
                h = 0
            err = rem - h * m_h
            if h <= h_bound and abs(err) <= tol:
                rdbe2 = 2 - h                       # 2 * RDBE = 2 + sum n_i (v_i - 2); hydrogen has v = 1
                for k in range(n):
                    rdbe2 += cur[k] * (valence[order[k]] - 2)
                if rdbe2 >= -1:
                    if n_hits < max_hits:
                        for e in range(hits.shape[1]):
                            hits[n_hits, e] = 0
                        for k in range(n):
                            hits[n_hits, order[k]] = cur[k]
                        hits[n_hits, 1] = h
                        errors[n_hits] = -err       # mass(f) - target
                    n_hits += 1
        pos = n - 1
        while pos >= 0:
            j = order[pos]
            if cur[pos] < bounds[j] and mass + masses[j] <= target + tol:
                cur[pos] += 1
                mass += masses[j]
                break
            mass -= cur[pos] * masses[j]
            cur[pos] = 0
            pos -= 1
        if pos < 0:
            break
    return n_hits


@njit(cache=True)
def _decompose_peaks(mz, ion, z, tol_ppm, tol_abs, masses, valence, max_hits):
    n_el = ion.shape[0]
    heavy = np.empty(n_el, np.int64)
    n = 0
    for e in np.argsort(-masses):                 # heavy elements outermost
        if e != 1 and ion[e] > 0:
            heavy[n] = e
            n += 1
    order = heavy[:n].copy()
    electron = 0.00054857990946
    out_peak = np.empty(len(mz) * max_hits, np.int64)
    out_counts = np.empty((len(mz) * max_hits, n_el), np.int64)
    out_err = np.empty(len(mz) * max_hits, np.float64)
    n_hits = np.zeros(len(mz), np.int64)
    hits = np.zeros((max_hits, n_el), np.int64)
    errors = np.zeros(max_hits, np.float64)
    k = 0
    sign = 1.0 if z > 0 else -1.0
    for i in range(len(mz)):
        target = mz[i] + sign * electron          # neutral mass of the fragment composition (singly charged)
        tol = max(mz[i] * tol_ppm * 1e-6, tol_abs)
        found = _decompose_mass(target, tol, ion, order, masses, valence, hits, errors, max_hits)
        n_hits[i] = found
        for h in range(min(found, max_hits)):
            out_peak[k] = i
            out_counts[k] = hits[h]
            out_err[k] = errors[h]
            k += 1
    return out_peak[:k], out_counts[:k], out_err[:k], n_hits


def decompose_peaks(mz, ion, z, tol_ppm=10.0, tol_abs=0.002, max_hits=16):
    """Formula annotations of the peaks of one spectrum. mz: peak m/z values; ion, z: precursor ion counts and
    charge (precursor_ion). Returns (peak index, sub-formula counts [k, len(ELEMENTS)], mass error in Da
    (formula - observed, singly charged), number of solutions per peak (may exceed max_hits))."""
    return _decompose_peaks(np.asarray(mz, np.float64), np.asarray(ion, np.int64), int(z), float(tol_ppm), float(tol_abs),
                            MASSES, VALENCE, int(max_hits))
