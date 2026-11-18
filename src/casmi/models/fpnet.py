"""Model C: our rewrite of FPNet, a peak-token transformer from a query's spectra to wide fingerprint logits (inference side).

Trained by scripts/train_c.py (CV fold models and the final model), which builds its network and inputs from this module; this module
holds what the submission needs: the network, the loader, the input builder and the query-bundle merge. scripts/c_features.py computes
the CV's C logits with query_logits, so the CV's logits and the submission's come from the same code; tests/test_fpnet.py (against the
reading the CV first used, restated line by line) and scripts/check_c_equivalence.py (against the stored CV logits) check that.

Tokens: one global token (precursor and collision-energy sinusoids, known-energy flag, merged share, polarity, log precursor,
adduct embedding) and one per peak (m/z and neutral-loss sinusoids, intensity and its square). Pre-norm blocks, 4x feed-forward;
read-out = global token + masked mean of the peak tokens. Peaks: <= 160, relative intensity >= 1e-3, sqrt intensity, m/z
ascending, <= precursor + 2 Da.

Query reading (fixed before C's first CV reading): a query bundle's spectra are merged per polarity (positive
first; a spectrum without a charge sign joins only when no spectrum has one). A merged input: every member's peaks relative to its
own base peak, sorted by m/z, peaks closer than 0.005 Da to the last kept one collapse to the more intense; precursor = the
members' median, adduct = the most frequent (alphabetical tie-break), energy = mean of the members' (min + max) / 2 where known,
merged count = sum of max(1, member's energy count) capped at 8. Logits of the polarity inputs are averaged.

Precision: the CV ran bfloat16 autocast on CUDA, items sorted by peak count in batches of 128. Under bfloat16 an item's logits depend
on the shape of its batch (rows, padded length; not on the other items' contents) by one bfloat16 unit, so a test molecule's logits
differ from what the CV computed for it in the same way (scripts/check_c_equivalence.py); in float32 the batch shape moves them by
< 4e-6. precision="fp32" (the CPU always) runs without autocast.
"""
from __future__ import annotations

import math
from pathlib import Path

import numba
import numpy as np

N_ELEMENTS = 10
MAX_PEAKS = 160
PEAK_FLOOR = 1e-3
MERGE_TOL = 0.005
MERGED_CAP = 8.0
BATCH = 128


def _torch_modules():
    """The network classes (built on first use: importing this module does not import torch)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Sinusoid(nn.Module):
        """Sine and cosine at dim // 2 wavelengths, geometric from 10**lo to 10**hi."""

        def __init__(self, dim, lo=-2.0, hi=3.3):
            super().__init__()
            n = dim // 2
            wavelength = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
            self.register_buffer("rate", 2.0 * math.pi / wavelength)

        def forward(self, x):
            angle = x.unsqueeze(-1) * self.rate
            return torch.cat([angle.sin(), angle.cos()], dim=-1)

    class EncoderBlock(nn.Module):
        def __init__(self, d, heads, dropout):
            super().__init__()
            self.heads = heads
            self.norm_attn = nn.LayerNorm(d)
            self.to_qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.norm_ff = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
            self.dropout = nn.Dropout(dropout)

        def forward(self, tokens, padding):
            batch, length, width = tokens.shape
            q, k, v = self.to_qkv(self.norm_attn(tokens)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=(~padding)[:, None, None, :])
            tokens = tokens + self.dropout(self.proj(attended.transpose(1, 2).reshape(batch, length, width)))
            return tokens + self.dropout(self.ff(self.norm_ff(tokens)))

    class FPNetRewrite(nn.Module):
        def __init__(self, n_bits, n_adducts, d=512, layers=8, heads=8, dropout=0.1, n_elements=N_ELEMENTS):
            super().__init__()
            self.mz_code = Sinusoid(d)
            self.loss_code = Sinusoid(d)
            self.intensity_code = nn.Linear(2, d)
            self.peak_in = nn.Linear(3 * d, d)
            self.precursor_code = Sinusoid(d)
            self.adduct_embedding = nn.Embedding(n_adducts, d)
            self.energy_code = Sinusoid(d // 4, lo=0.0, hi=2.2)
            self.global_in = nn.Linear(d + d // 4 + 4, d)
            self.blocks = nn.ModuleList(EncoderBlock(d, heads, dropout) for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, n_bits))
            self.element_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, n_elements))

        def forward(self, mz, intensity, padding, precursor, adduct, energy, energy_known, merged, mode):
            """mz, intensity, padding [B, N] (padding True = padded); the rest [B]; returns (logits [B, n_bits], element counts)."""
            loss = (precursor[:, None] - mz).clamp(min=0.0)
            peaks = self.peak_in(torch.cat([self.mz_code(mz), self.loss_code(loss),
                                            self.intensity_code(torch.stack([intensity, intensity * intensity], dim=-1))], dim=-1))
            scalars = torch.stack([energy_known, merged, mode, torch.log1p(precursor) / 10.0], dim=-1)
            first = self.global_in(torch.cat([self.precursor_code(precursor), self.energy_code(energy / 10.0 + 1.0), scalars], dim=-1)) \
                + self.adduct_embedding(adduct)
            tokens = torch.cat([first.unsqueeze(1), peaks], dim=1)
            mask = torch.cat([torch.zeros(len(mz), 1, dtype=torch.bool, device=mz.device), padding], dim=1)
            for block in self.blocks:
                tokens = block(tokens, mask)
            tokens = self.norm(tokens)
            present = (~mask[:, 1:]).float().unsqueeze(-1)
            mean = (tokens[:, 1:] * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)
            read = torch.cat([tokens[:, 0], mean], dim=-1)
            return self.head(read), self.element_head(read)

    return FPNetRewrite


def build_model(n_bits, n_adducts, **dims):
    """An untrained network; dims (d, layers, heads, dropout) default to the C layout (d 512, 8 layers, 8 heads)."""
    return _torch_modules()(n_bits, n_adducts, **dims)


class FPNetC:
    """A trained C model: the network in eval mode, its adduct vocabulary and its target width."""

    def __init__(self, model, adducts, n_bits, device):
        self.model, self.adducts, self.n_bits, self.device = model, list(adducts), int(n_bits), device
        self.adduct_index = {a: i for i, a in enumerate(self.adducts)}


def load_fpnet(path, device, adducts=None):
    """final.pt of a C run ({"model", "n_bits", "adducts", ...}) -> FPNetC on device. adducts: the vocabulary when the file lacks it
    (the run's config.json "adducts")."""
    import torch
    state = torch.load(Path(path), map_location=device, weights_only=True)
    adducts = list(state.get("adducts") or adducts or [])
    if not adducts:
        raise ValueError(f"{path}: no adduct vocabulary")
    weights = state["model"]
    n_bits = int(state.get("n_bits") or weights["head.3.weight"].shape[0])
    model = build_model(n_bits, len(adducts)).to(device)
    model.load_state_dict(weights)
    model.eval()
    return FPNetC(model, adducts, n_bits, device)


# ---------------------------------------------------------------- input peak lists (numba; fpnet_rewrite.py's inference functions)
@numba.njit(cache=True)
def _prep(m, y, precursor, floor, k):
    """The input peak list of one spectrum: <= precursor + 2 Da, positive m/z, relative to the largest, floor, top k by intensity, m/z
    ascending; intensities still linear."""
    keep = (m <= precursor + 2.0) & (m > 0.0)
    m, y = m[keep], y[keep]
    if m.shape[0] == 0:
        return m, y
    top = y.max()
    if top <= 0.0:
        return m[:0], y[:0]
    y = y / top
    keep = y >= floor
    m, y = m[keep], y[keep]
    if m.shape[0] > k:
        order = np.argsort(-y, kind="mergesort")[:k]
        m, y = m[order], y[order]
    order = np.argsort(m, kind="mergesort")
    return m[order], y[order]


@numba.njit(cache=True)
def _collapse(m, y, tol):
    """Members' peaks (each relative to its own base) sorted by m/z, near-duplicates collapsed to the more intense (ties: the later)."""
    order = np.argsort(m, kind="mergesort")
    m, y = m[order], y[order]
    n = m.shape[0]
    keep = np.ones(n, np.bool_)
    last = 0
    for j in range(1, n):
        if m[j] - m[last] < tol:
            if y[j] >= y[last]:
                keep[last] = False
                last = j
            else:
                keep[j] = False
        else:
            last = j
    return m[keep], y[keep]


@numba.njit(cache=True)
def _members_peaks(mz, intensity, offsets, members):
    total = 0
    for r in members:
        total += offsets[r + 1] - offsets[r]
    m = np.empty(total, np.float64)
    y = np.empty(total, np.float64)
    n = 0
    for r in members:
        a, b = offsets[r], offsets[r + 1]
        if b <= a:
            continue
        base = 0.0
        for j in range(a, b):
            if intensity[j] > base:
                base = intensity[j]
        if base <= 0.0:
            continue
        for j in range(a, b):
            m[n] = mz[j]
            y[n] = intensity[j] / base
            n += 1
    return m[:n], y[:n]


@numba.njit(cache=True, parallel=True)
def fixed_items(ptr, rows, keep_precursor, mz, intensity, offsets, tol, floor, k, out_mz, out_y, out_n):
    """Item t merges rows[ptr[t]:ptr[t + 1]] (a single row is taken as it is), precursor keep_precursor[t]; sqrt intensities."""
    for t in numba.prange(ptr.shape[0] - 1):
        members = rows[ptr[t]:ptr[t + 1]]
        m, y = _members_peaks(mz, intensity, offsets, members)
        if members.shape[0] > 1:
            m, y = _collapse(m, y, tol)
        pm, py = _prep(m, y, keep_precursor[t], floor, k)
        n = pm.shape[0]
        for s in range(n):
            out_mz[t, s] = pm[s]
            out_y[t, s] = np.sqrt(py[s])
        out_n[t] = n


def model_args(device, out_mz, out_y, out_n, precursor, adduct, energy, known, merged, mode):
    """Tensors for FPNetRewrite.forward; an empty spectrum keeps one zero token unmasked (train_c.to_model_args)."""
    import torch
    length = max(int(out_n.max()), 1)
    padding = np.arange(length)[None, :] >= out_n[:, None]
    padding[out_n == 0, 0] = False
    T = lambda a, kind: torch.as_tensor(np.asarray(a, kind), device=device)  # noqa: E731
    return (T(out_mz[:, :length], np.float32), T(out_y[:, :length], np.float32), torch.as_tensor(padding, device=device), T(precursor, np.float32),
            T(adduct, np.int64), T(energy, np.float32), T(known, np.float32), T(np.asarray(merged, np.float32) / 4.0, np.float32), T(mode, np.float32))


# ---------------------------------------------------------------- query bundles
class Spectra:
    """The observation columns C reads, per spectrum: curated peaks (float32 m/z and intensity, offsets; the library's curation),
    precursor m/z (NaN -> 0), adduct string, charge sign of the adduct (0 when it does not parse), collision energies (min, max, count).
    from_table builds it from a test-like table with the library's own metadata function."""

    def __init__(self, mz, intensity, offsets, precursor, adduct, polarity, ce_low, ce_high, ce_count):
        self.mz, self.intensity = np.ascontiguousarray(mz), np.ascontiguousarray(intensity)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        self.precursor = np.nan_to_num(np.asarray(precursor, np.float64))
        self.adduct = np.asarray(adduct, dtype=object).astype(str)
        self.polarity = np.nan_to_num(np.sign(np.asarray(polarity, np.float64)))
        self.ce_low, self.ce_high = np.asarray(ce_low, np.float64), np.asarray(ce_high, np.float64)
        self.ce_count = np.nan_to_num(np.asarray(ce_count, np.float64))
        known = np.isfinite(self.ce_low) & np.isfinite(self.ce_high)
        self.energy = np.where(known, (self.ce_low + self.ce_high) / 2.0, np.nan)

    @classmethod
    def from_table(cls, table, curated):
        """table: test-like rows (adduct, precursor_mz, collision_energy_ev); curated: (mz, intensity, offsets, precursor) of the same rows
        (data.library.curate_lists, as submission.v3 builds it)."""
        from ..data.library import spectrum_metadata
        meta = spectrum_metadata(table.reset_index(drop=True), {})
        mz, intensity, offsets, _ = curated
        return cls(mz, intensity, offsets, meta.precursor_mz.to_numpy(np.float64), meta.adduct.astype(str).to_numpy(),
                   meta.adduct_z.to_numpy(np.float64), meta.ce_min.to_numpy(np.float64), meta.ce_max.to_numpy(np.float64),
                   meta.ce_count.to_numpy(np.float64))


def polarity_groups(row_ids, polarity):
    """Rows of one query per polarity, positive first; a row without a charge sign keeps its query alive only when no row has one."""
    out = []
    for sign in (1, -1):
        part = [int(r) for r in row_ids if polarity[r] == sign]
        if part:
            out.append(part)
    if not out:
        out.append([int(r) for r in row_ids])
    return out


def majority_adduct(adducts):
    """The most frequent adduct string (ties: alphabetical)."""
    values = [str(a) for a in adducts]
    return sorted(set(values), key=lambda v: (-values.count(v), v))[0]


def merged_items(spectra, query_rows, adduct_index, fallback=None):
    """The merged inputs of query bundles: (ptr, member rows, precursor, adduct id, energy, known, merged count, mode, owner query).
    query_rows: per query, its spectra's rows in `spectra`; adduct_index: adduct -> embedding row; fallback: sign -> adduct id for an
    adduct the model never saw (None: such an adduct raises)."""
    p = spectra
    rows, sizes, precursor, adduct, energy, known, merged, mode, owner = [], [], [], [], [], [], [], [], []
    for q, query in enumerate(query_rows):
        query = [int(r) for r in query]
        for part in polarity_groups(range(len(query)), np.array([p.polarity[r] for r in query])):
            keep = np.asarray([query[i] for i in part], np.int64)
            rows.append(keep)
            sizes.append(len(keep))
            precursor.append(float(np.median(p.precursor[keep])))
            name = majority_adduct(p.adduct[keep])
            if name not in adduct_index:
                if fallback is None:
                    raise KeyError(f"adduct {name!r} is not in the C model's vocabulary")
                adduct.append(fallback[int(p.polarity[keep[0]])])
            else:
                adduct.append(adduct_index[name])
            e = p.energy[keep]
            has = np.isfinite(e)
            energy.append(float(e[has].mean()) if has.any() else 0.0)
            known.append(float(has.any()))
            merged.append(min(float(np.maximum(1.0, p.ce_count[keep]).sum()), MERGED_CAP))
            mode.append(float(p.polarity[keep[0]]))
            owner.append(q)
    ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    flat = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    return (ptr, flat, np.asarray(precursor, np.float64), np.asarray(adduct, np.int64), np.asarray(energy, np.float64), np.asarray(known, np.float64),
            np.asarray(merged, np.float64), np.asarray(mode, np.float64), np.asarray(owner, np.int64))


def _autocast(device, precision):
    import contextlib
    import torch
    if precision == "bf16" and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def item_logits(c, spectra, items, batch=BATCH, precision="bf16"):
    """Logits [n_items, n_bits] (float32 torch tensor on c.device) of merged items (merged_items' first eight arrays): the peak
    lists built in numba, items sorted by peak count (stable) and run in batches of `batch` (the CV's order: ArmC._forward)."""
    import torch
    ptr, flat, precursor, adduct, energy, known, merged, mode = items[:8]
    n_items = len(ptr) - 1
    out_mz, out_y, out_n = np.zeros((n_items, MAX_PEAKS), np.float32), np.zeros((n_items, MAX_PEAKS), np.float32), np.zeros(n_items, np.int64)
    if n_items:
        fixed_items(ptr, flat, precursor, spectra.mz, spectra.intensity, spectra.offsets, MERGE_TOL, PEAK_FLOOR, MAX_PEAKS, out_mz, out_y, out_n)
    order = np.argsort(out_n, kind="stable")
    logits = torch.empty((n_items, c.n_bits), device=c.device)
    with torch.no_grad():
        for s in range(0, n_items, batch):
            pick = order[s:s + batch]
            args = model_args(c.device, out_mz[pick], out_y[pick], out_n[pick], precursor[pick], adduct[pick], energy[pick], known[pick],
                              merged[pick], mode[pick])
            with _autocast(c.device, precision):
                z, _ = c.model(*args)
            logits[torch.as_tensor(pick, device=c.device)] = z.float()
    return logits


def query_logits(c, spectra, query_rows, batch=BATCH, precision="bf16", fallback_adducts=False):
    """Logits [len(query_rows), n_bits] (float32 numpy) of query bundles under arm C's reading: one merged input per polarity, mean over
    the polarities. fallback_adducts: an adduct outside the model's vocabulary takes [M+H]+ / [M-H]- by its charge sign (the hidden
    test's adducts are all in it; the CV never needed this)."""
    import torch
    fallback = None
    if fallback_adducts:
        fallback = {s: c.adduct_index.get(a, 0) for s, a in ((1, "[M+H]+"), (-1, "[M-H]-"), (0, "[M+H]+"))}
    items = merged_items(spectra, query_rows, c.adduct_index, fallback)
    logits = item_logits(c, spectra, items, batch, precision)
    owner = torch.as_tensor(items[8], device=c.device)
    n = len(query_rows)
    total = torch.zeros((n, c.n_bits), device=c.device, dtype=torch.float32).index_add_(0, owner, logits)
    return (total / torch.bincount(owner, minlength=n).clamp_min(1).unsqueeze(1).float()).cpu().numpy()


def inference_precision(c):
    """"bf16" (the CV's precision) when bfloat16 autocast runs the model on c's CUDA device (a two-item forward), else "fp32" (the CPU, or
    a GPU whose kernels refuse bfloat16)."""
    import torch
    if c.device.type != "cuda":
        return "fp32"
    try:
        args = model_args(c.device, np.full((2, 3), 100.0, np.float32), np.ones((2, 3), np.float32), np.array([3, 1]), np.array([300.0, 200.0]),
                          np.zeros(2, np.int64), np.zeros(2), np.zeros(2), np.ones(2), np.ones(2))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = c.model(*args)
        return "bf16" if bool(torch.isfinite(z.float()).all()) else "fp32"
    except Exception as error:   # noqa: BLE001 - any failure: float32
        print(f"C model: bfloat16 autocast failed on {c.device} ({error!r}); float32", flush=True)
        return "fp32"
