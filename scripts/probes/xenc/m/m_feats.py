"""XENC-M feature functions (R22-b / R22-c, R22 supplement 1 item 2): pure numpy (+ pandas for the within-list z, to reproduce names.a bit
for bit), no torch, no model; written so that the submission side can copy the module unchanged (design_m.md 3.8; KAT-SRC / KAT-Mshift).

Inputs are observation columns and the P2 export's per-peak / per-pair evidence only (R22-b white list): curated peaks (m/z, normalised
intensity, sum 1 per spectrum), precursor m/z, adduct, the condition vector without instrument family and collision energy
(src/casmi/models/features.py condition_vector columns 0-11 and 22 = adduct one-hot 10 + other, polarity, precursor / 1000), W's
fused / unshifted scores of the list rows, s*, the pin mask. Never: source flags, structures, vocabulary ids, priors, label columns.

Feature blocks (float64 arithmetic, stored / returned float32):
  PEAK (38 per observed peak; list independent): y, log10(y + 1e-4), intensity rank / n peaks (1 = strongest; ties by m/z order),
        m/z / precursor, (precursor - m/z) / precursor, log1p(max(precursor - m/z, 0)), precursor / 1000 (the S0r peak block),
        mass defect m - round(m), loss mass defect (p - m) - round(p - m), Fourier sin / cos(2 pi f x), x = ln(m/z) / ln 2000,
        f in 1, 2, 4, 8, 16, 32 (12), precursor-loss flags (17: p - m within max(20 ppm * p, .004 Da) of LOSSES[r]).
  REL   (per ordered pair of observed peaks of one spectrum, a uint32 bit set; bit 0 isotope, bits 1-17 LOSSES, bit 18 complement):
        isotope |dm - 1.00336| <= max(10 ppm * heavier m/z, .002 Da) (R22-c item 3 / S8); loss r |dm - LOSSES[r]| <= max(20 ppm * heavier
        m/z, .004 Da); complement |m_i + m_j - (p + delta)| <= max(20 ppm * heavier m/z, .004 Da), delta = +1.00728 for [M+H]+, -1.00728
        for [M-H]-, no bit for other adducts; symmetric, diagonal 0. Direction (lighter / heavier query peak) is the model's business.
  EV9   (per pair-peak, from the export): log10(q + 1e-4) of MLP8, L24, L768; per FragForward family (production, FF-L24):
        log10(explained + 1e-4), log_q / ln 10, hit; rows whose ion cannot be formed (bad) -> -4 on every log column, hit 0 (= P1's
        FoldInputs token columns 30-38, float32 here instead of float16).
  EV35  (per (unit, movable row, peak) cell; list dependent, built per batch): EV9 | for each family's main evidence (MLP8 / L24 / L768
        log q, FF log explained): minus the mean over the movable rows (5), minus the max over the movable rows (5), minus the max over the
        OTHER movable rows (5; S3), minus W's movable leader's value (5; S3; leader = the movable row with the largest unshifted score,
        ties: the smallest W position) | cross-family over the five main values: mean, min, max, SD (ddof 0), number > -3 / 5,
        mix = log10(mean_f(10 ** v_f)) = log10(mean_f q~_f + 1e-4) (6).
  MISS19 (per valid missed-peak slot; the three vocabulary families' top-8 entries within tolerance of no observed peak, P2's export):
        log10(p + 1e-4), m/z / precursor, (precursor - m/z) / precursor, log1p(max(precursor - m/z, 0)), loss-entry flag, Fourier (12),
        mass defect, consensus / 2 (consensus = number of the other two vocabulary families with a valid slot within max(20 ppm * the
        larger m/z, .004 Da)); a slot is valid when p > 0 and the family's ion can be formed (else masked, never a token; S5).
  CLS22 (per (list row, used spectrum)): a^u, the five families' ll z within the movable rows of the list on that spectrum (non-bad
        movable rows; sample SD; bad rows -4; 0 when undefined), cos x3, unmatched mass x3, p_null x2, matched x2, bad x5, n peaks / 64.
  COND13 (per spectrum): condition vector columns 0-11 and 22 (R22 supplement 1 item 2: no instrument family, no collision energy).
  PHI4  (per list; R22-b item 2): ln max(sigma_K, 1e-6), (max - second max of u over the movable rows) / sigma_K, s* (missing -> 0, counted),
        mean n peaks / 64 over the used spectra; sigma_K = sample SD of u over the K rows (0 when undefined).
"""
import math

import numpy as np

LN10 = math.log(10.0)
FLOOR = -4.0
EPS = 1e-4
ISOTOPE = 1.00336
PROTON = 1.00728
LOSSES = (("H2O", 18.01056), ("NH3", 17.02655), ("CO", 27.99491), ("C2H4", 28.03130), ("CH2O", 30.01056), ("CH3", 15.02348),
          ("CH3OH", 32.02621), ("CO2", 43.98983), ("HCOOH", 46.00548), ("C2H2O", 42.01057), ("C3H6", 42.04695), ("C4H8", 56.06260),
          ("HCN", 27.01090), ("deoxyhexose", 146.05791), ("pentose", 132.04226), ("hexose", 162.05282), ("glucuronic", 176.03209))
LOSS_MASS = np.array([m for _, m in LOSSES], np.float64)
N_LOSS = len(LOSSES)                         # 17
N_REL = 1 + N_LOSS + 1                       # 19: isotope, 17 losses, complement
BIT_ISO, BIT_COMP = 0, N_REL - 1
FREQS = (1, 2, 4, 8, 16, 32)
LN2000 = math.log(2000.0)
FAMILIES = ("mlp8", "l24", "l768", "ffprod", "ffl24")
VOCAB = ("mlp8", "l24", "l768")
FFAM = ("ffprod", "ffl24")
MAIN_EV = (0, 1, 2, 3, 6)                    # EV9 columns of the five families' main evidence
N_MISS = 8
COND_KEEP = tuple(range(12)) + (22,)         # adduct one-hot 10 + other, polarity, precursor / 1000
N_PEAK, N_EV9, N_EV, N_MISSF, N_CLS, N_COND, N_PHI = 38, 9, 35, 19, 22, 13, 4
FEATURE_VERSION = "xenc_m_v1"

PEAK_NAMES = (["y", "log10_y", "int_rank_frac", "mz_over_prec", "loss_over_prec", "log1p_loss", "prec_over_1000", "mass_defect",
               "loss_mass_defect"] + [f"{t}_f{f}" for f in FREQS for t in ("sin", "cos")] + [f"precloss_{n}" for n, _ in LOSSES])
EV_NAMES = (["mlp8_logq", "l24_logq", "l768_logq", "ffprod_logexpl", "ffprod_logq", "ffprod_hit", "ffl24_logexpl", "ffl24_logq", "ffl24_hit"]
            + [f"{f}_{s}" for s in ("minus_mean", "minus_max", "minus_max_other", "minus_leader") for f in FAMILIES]
            + ["x_mean", "x_min", "x_max", "x_std", "x_n_above_m3", "x_mix"])
MISS_NAMES = (["log10_p", "mz_over_prec", "loss_over_prec", "log1p_loss", "is_loss_entry"] + [f"{t}_f{f}" for f in FREQS for t in ("sin", "cos")]
              + ["mass_defect", "consensus_half"])
CLS_NAMES = (["a_u"] + [f"llz_{f}" for f in FAMILIES] + [f"cos_{f}" for f in VOCAB] + [f"unm_{f}" for f in VOCAB]
             + [f"pnull_{f}" for f in FFAM] + [f"matched_{f}" for f in FFAM] + [f"bad_{f}" for f in FAMILIES] + ["npk_over_64"])
COND_NAMES = tuple(f"cond{j}" for j in COND_KEEP)
PHI_NAMES = ("ln_sigma_K", "lead_gap_over_sigma", "s_star", "mean_npk_over_64")
assert (len(PEAK_NAMES), len(EV_NAMES), len(MISS_NAMES), len(CLS_NAMES), len(COND_NAMES), len(PHI_NAMES)) == \
    (N_PEAK, N_EV, N_MISSF, N_CLS, N_COND, N_PHI)
PEAK_LOSS_COLS = tuple(range(N_PEAK - N_LOSS, N_PEAK))


def complement_delta(adduct):
    """+1.00728 for [M+H]+, -1.00728 for [M-H]-, None otherwise (no complement bit)."""
    return PROTON if adduct == "[M+H]+" else (-PROTON if adduct == "[M-H]-" else None)


def fourier(mz):
    """[n, 12] sin / cos(2 pi f x), x = ln(m/z) / ln 2000, f in FREQS (sin, cos per f); float64. f = 1 by sin / cos, every higher f by
    the double-angle recursion (sin 2t = 2 sin t cos t, cos 2t = cos^2 t - sin^2 t): |error| < 1e-13, one sin and one cos per value."""
    x = np.log(np.maximum(np.asarray(mz, np.float64), 1e-6)) / LN2000
    out = np.empty((len(x), 2 * len(FREQS)))
    th = 2.0 * math.pi * x
    s, c = np.sin(th), np.cos(th)
    out[:, 0], out[:, 1] = s, c
    for j in range(1, len(FREQS)):
        s, c = 2.0 * s * c, c * c - s * s
        out[:, 2 * j], out[:, 2 * j + 1] = s, c
    return out


def precursor_loss_bits(mz, prec):
    """[n, 17] float64 0 / 1: precursor - m/z within max(20 ppm * precursor, .004 Da) of each loss."""
    loss = float(prec) - np.asarray(mz, np.float64)
    tol = max(20e-6 * float(prec), 0.004)
    return (np.abs(loss[:, None] - LOSS_MASS[None, :]) <= tol).astype(np.float64)


def peak_block(mz, y, prec):
    """PEAK (38) of one spectrum's curated peaks (m/z order), float64 [n, 38]."""
    mz = np.asarray(mz, np.float64)
    y = np.asarray(y, np.float64)
    prec = float(prec)
    n = len(mz)
    out = np.zeros((n, N_PEAK))
    if n == 0:
        return out
    order = np.lexsort((np.arange(n), -y))            # strongest first, ties by m/z order (P1's FoldInputs rule)
    rank = np.empty(n)
    rank[order] = np.arange(1, n + 1)
    loss = prec - mz
    out[:, 0] = y
    out[:, 1] = np.log10(y + 1e-4)
    out[:, 2] = rank / n
    out[:, 3] = mz / prec
    out[:, 4] = loss / prec
    out[:, 5] = np.log1p(np.maximum(loss, 0.0))
    out[:, 6] = prec / 1000.0
    out[:, 7] = mz - np.round(mz)
    out[:, 8] = loss - np.round(loss)
    out[:, 9:21] = fourier(mz)
    out[:, 21:38] = precursor_loss_bits(mz, prec)
    return out


def relation_bits(mz, prec, adduct):
    """REL of one spectrum: uint32 [n, n] bit sets (vectorised)."""
    mz = np.asarray(mz, np.float64)
    n = len(mz)
    out = np.zeros((n, n), np.uint32)
    if n < 2:
        return out
    mi, mj = mz[:, None], mz[None, :]
    dm = np.abs(mj - mi)
    heavy = np.maximum(mi, mj)
    tol = np.maximum(20e-6 * heavy, 0.004)
    tol_iso = np.maximum(10e-6 * heavy, 0.002)
    out |= (np.abs(dm - ISOTOPE) <= tol_iso).astype(np.uint32) << np.uint32(BIT_ISO)
    for r in range(N_LOSS):
        out |= (np.abs(dm - LOSS_MASS[r]) <= tol).astype(np.uint32) << np.uint32(1 + r)
    delta = complement_delta(adduct)
    if delta is not None:
        out |= (np.abs(mi + mj - (float(prec) + delta)) <= tol).astype(np.uint32) << np.uint32(BIT_COMP)
    out[np.arange(n), np.arange(n)] = 0
    return out


def relation_bits_reference(mz, prec, adduct):
    """REL by an independent double loop over scalar floats (KAT-Mrel's reference)."""
    mz = [float(v) for v in mz]
    n = len(mz)
    out = np.zeros((n, n), np.uint32)
    delta = complement_delta(adduct)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = mz[i], mz[j]
            heavy = a if a > b else b
            d = abs(b - a)
            bits = 0
            if abs(d - ISOTOPE) <= max(10e-6 * heavy, 0.002):
                bits |= 1 << BIT_ISO
            for r, (_, m) in enumerate(LOSSES):
                if abs(d - m) <= max(20e-6 * heavy, 0.004):
                    bits |= 1 << (1 + r)
            if delta is not None and abs(a + b - (float(prec) + delta)) <= max(20e-6 * heavy, 0.004):
                bits |= 1 << BIT_COMP
            out[i, j] = bits
    return out


def ev9_block(q3, expl2, logq2, hit2, bad5):
    """EV9 from raw export arrays of the same pair-peaks: q3 [N, 3] (MLP8, L24, L768 q, float32), expl2 / logq2 / hit2 [N, 2]
    (FragForward production, FF-L24), bad5 [N, 5] (the pair's bad flag of each family, repeated over its peaks). float32 [N, 9]."""
    n = len(q3)
    out = np.empty((n, N_EV9), np.float32)
    for j in range(3):
        v = np.log10(q3[:, j].astype(np.float64) + EPS)
        out[:, j] = np.where(bad5[:, j], FLOOR, v)
    for j in range(2):
        e = np.log10(expl2[:, j].astype(np.float64) + EPS)
        lq = logq2[:, j].astype(np.float64) / LN10
        b = bad5[:, 3 + j]
        out[:, 3 + 3 * j] = np.where(b, FLOOR, e)
        out[:, 4 + 3 * j] = np.where(b, FLOOR, lq)
        out[:, 5 + 3 * j] = (hit2[:, j].astype(bool) & ~b).astype(np.float64)
    return out


def miss_consensus(mz, valid):
    """mz, valid: [N, 3, 8] (vocabulary families x slots). uint8 [N, 3, 8]: for each valid slot, the number of the other two families
    with a valid slot within max(20 ppm * the larger m/z, .004 Da); 0 on invalid slots."""
    mz = np.asarray(mz, np.float64)
    valid = np.asarray(valid, bool)
    out = np.zeros(mz.shape, np.uint8)
    for f in range(3):
        for g in range(3):
            if g == f:
                continue
            a, b = mz[:, f, :, None], mz[:, g, None, :]
            tol = np.maximum(20e-6 * np.maximum(a, b), 0.004)
            near = (np.abs(a - b) <= tol) & valid[:, g, None, :]
            out[:, f, :] += near.any(axis=2).astype(np.uint8)
    out[~valid] = 0
    return out


def miss_block(p, mz, is_loss, cons, prec):
    """MISS19 of missed-peak slots: p, mz, is_loss, cons broadcastable arrays [...], prec broadcast to them. float64 [..., 19]."""
    p = np.asarray(p, np.float64)
    mz = np.asarray(mz, np.float64)
    prec = np.broadcast_to(np.asarray(prec, np.float64), mz.shape)
    shape = mz.shape
    out = np.zeros(shape + (N_MISSF,))
    loss = prec - mz
    safe = np.where(prec > 0, prec, 1.0)
    out[..., 0] = np.log10(p + 1e-4)
    out[..., 1] = mz / safe
    out[..., 2] = loss / safe
    out[..., 3] = np.log1p(np.maximum(loss, 0.0))
    out[..., 4] = np.asarray(is_loss, np.float64)
    fr = fourier(mz.reshape(-1)).reshape(shape + (2 * len(FREQS),))
    out[..., 5:17] = fr
    out[..., 17] = mz - np.round(mz)
    out[..., 18] = np.asarray(cons, np.float64) / 2.0
    return out


def masked_mean_seq(v, m):
    """Mean of v [U, K, ...] over axis 1 where m [U, K] (sequential in K: padding never changes the bits); 0 where no valid row."""
    s = np.zeros(v.shape[:1] + v.shape[2:])
    c = np.zeros(v.shape[:1])
    for r in range(v.shape[1]):
        mr = m[:, r]
        s += np.where(mr.reshape((-1,) + (1,) * (v.ndim - 2)), v[:, r], 0.0)
        c += mr
    return s / np.maximum(c, 1).reshape((-1,) + (1,) * (v.ndim - 2))


def ev35_block(ev9, row_valid, leader):
    """EV35 of a batch grid. ev9 float32 [U, K, P, 9] (any values at invalid cells), row_valid bool [U, K] (the unit's movable rows),
    leader int [U] (index of W's movable leader in K). Returns float32 [U, K, P, 35]; invalid rows give finite junk (masked later).
    max-based differences in float32 (one correctly rounded subtraction = the float64 result rounded), means / SD / mix in float64."""
    U, K, P, _ = ev9.shape
    mrow = np.asarray(row_valid, bool)
    m4 = mrow[:, :, None, None]
    v = np.where(m4, ev9[..., MAIN_EV], np.float32(0.0))                          # [U, K, P, 5] float32
    neg = np.where(m4, v, np.float32(-np.inf))
    mx = neg.max(axis=1)                                                           # [U, P, 5]
    is_max = neg == mx[:, None]
    single = is_max.sum(axis=1) == 1                                               # [U, P, 5]
    mx2 = np.where(is_max, np.float32(-np.inf), neg).max(axis=1)                   # max over the rows below the max
    other = np.where(is_max & single[:, None], mx2[:, None], mx[:, None])          # max over the OTHER movable rows
    other = np.where(np.isfinite(other), other, v)
    mxf = np.where(np.isfinite(mx), mx, np.float32(0.0))
    lead = v[np.arange(U), np.asarray(leader, np.int64)]                           # [U, P, 5]
    mean = masked_mean_seq(v.astype(np.float64), mrow)                             # [U, P, 5]
    out = np.empty((U, K, P, N_EV), np.float32)
    out[..., :9] = ev9
    out[..., 9:14] = v - mean[:, None]
    out[..., 14:19] = v - mxf[:, None]
    out[..., 19:24] = v - other
    out[..., 24:29] = v - lead[:, None]
    v64 = v.astype(np.float64)
    m5 = v64.mean(axis=3)
    out[..., 29] = m5
    out[..., 30] = v.min(axis=3)
    out[..., 31] = v.max(axis=3)
    out[..., 32] = np.sqrt(((v64 - m5[..., None]) ** 2).mean(axis=3))
    out[..., 33] = (v > -3.0).sum(axis=3) / 5.0
    out[..., 34] = np.log10(np.power(10.0, v64).mean(axis=3))
    return out


def z_by_list(stat_values, center_values, list_id):
    """(center - mean_K(stat)) / sd_K(stat) per row, mean / sample SD of stat over the rows of the same list, 0 when the SD is 0 or
    undefined: the pandas groupby route of xenc_base.top_lists / x2_ext_export.lists_of (names.a), bit for bit. Also returns sd_K."""
    import pandas as pd
    d = pd.DataFrame({"l": np.asarray(list_id), "s": np.asarray(stat_values, np.float64)})
    g = d.groupby("l", sort=False).s
    mu, sd = g.transform("mean").to_numpy(), g.transform("std").to_numpy()
    ok = np.isfinite(sd) & (sd > 0)
    z = np.where(ok, (np.asarray(center_values, np.float64) - mu) / np.where(ok, sd, 1.0), 0.0)
    return z, np.where(np.isfinite(sd), sd, 0.0)


def z_within(v, groups, valid):
    """z of v within groups over the valid entries (sample SD; 0 when fewer than 2 valid entries or SD 0); invalid entries 0. float64."""
    v = np.asarray(v, np.float64)
    g = np.asarray(groups, np.int64)
    valid = np.asarray(valid, bool)
    n = int(g.max()) + 1 if len(g) else 0
    cnt = np.bincount(g, weights=valid.astype(np.float64), minlength=n)
    s = np.bincount(g, weights=np.where(valid, v, 0.0), minlength=n)
    mu = s / np.maximum(cnt, 1)
    dv = np.where(valid, v - mu[g], 0.0)
    ss = np.bincount(g, weights=dv * dv, minlength=n)
    sd = np.sqrt(ss / np.maximum(cnt - 1, 1))
    ok = (cnt[g] >= 2) & (sd[g] > 0)
    return np.where(valid & ok, dv / np.where(ok, sd[g], 1.0), 0.0)
