"""Fragment-level forward model (FragForward; external review rounds 9-13): a spectrum as a distribution over the
candidate's own fragments.

The GrAFF-style models (models/forward.py) score a fixed vocabulary of product-ion and neutral-loss formulas, which is
shared by isomers. Here the support is the structure itself: every connected piece left by one or two bond cleavages
(chem/fragments.fragment_sets), as an ion with -2..+2 hydrogens around the charge carrier, plus one null entry for the
intensity no piece explains (FraGNNet, Young et al. 2024; the scoring stage of ICEBERG, Goldman et al. 2024). A piece is
represented by the graph states of its atoms (mean inside, mean outside, relative size, element counts), the spectrum
side by the pooled graph, the precursor ion's formula and the measurement conditions; the probabilities are a softmax
over the structure's entries. A peak's probability is the mass of the entries within the m/z tolerance plus the null's
share for that peak, which falls with the peak's intensity (the null explains small peaks cheaply and strong ones
dearly, so it cannot absorb the spectrum); the loss is the intensity-weighted negative log-likelihood. Isomers differ
in their pieces, so the support itself separates them: on timsTOF natural products the answer's pieces explain 0.54 of
the intensity against 0.28 for the pool's isomers before any training (scripts/probes/frag_support.py).
One carrier per adduct (carrier_offsets): sodium and potassium adducts are matched as sodiated / potassiated pieces
only, every other adduct as protonated or deprotonated pieces.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ..chem.decompose import ELECTRON, INDEX, MASSES
from .forward import N_SHIFT, FragEmb, ion_features
from .graph import GraphEncoder

H_MASS, NA_MASS, K_MASS = (float(MASSES[INDEX[e]]) for e in ("H", "Na", "K"))
KEY_STEP = 4096.0   # m/z keys of row r live in [r * KEY_STEP, (r + 1) * KEY_STEP)


def carrier_offsets(adducts, z):
    """float64 per spectrum: m/z of a piece's ion minus the piece's mass, before the hydrogen shift. The carrier is a
    proton gained (positive mode) or lost (negative mode), the sodium or potassium ion of those adducts, or nothing but the
    electron for [M]+ / [M]-."""
    adducts, sign = np.asarray(adducts, dtype=object).astype(str), np.sign(np.asarray(z, np.float64))
    out = sign * (H_MASS - ELECTRON)
    out[np.char.find(adducts, "Na") >= 0] = NA_MASS - ELECTRON
    out[np.char.find(adducts, "K") >= 0] = K_MASS - ELECTRON
    bare = np.isin(adducts, ("[M]+", "[M]-"))
    out[bare] = -sign[bare] * ELECTRON
    return out


def ragged(starts, counts):
    """Flat indices of the ranges [start, start + count) and the position of the range each comes from."""
    owner = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    offsets = torch.cumsum(counts, 0) - counts
    return starts[owner] + (torch.arange(int(counts.sum()), device=counts.device) - offsets[owner]), owner


class MAB(nn.Module):
    """Multihead attention block of the Set Transformer (Lee et al. 2019): queries attend to a set, then a feed-forward layer."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))

    def forward(self, q, kv, pad=None):
        h = self.ln1(q + self.attn(q, kv, kv, key_padding_mask=pad, need_weights=False)[0])
        return self.ln2(h + self.ff(h))


class ISAB(nn.Module):
    """Induced set attention block (Set Transformer): a structure's pieces exchange information through `inducing` learned
    summaries, at a cost linear in the number of pieces (ICEBERG predicts intensities with a set transformer over the
    fragments: a piece's share depends on the others)."""

    def __init__(self, dim, inducing=16, heads=4, dropout=0.1):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, inducing, dim) * dim ** -0.5)
        self.summarize, self.broadcast = MAB(dim, heads, dropout), MAB(dim, heads, dropout)

    def forward(self, x, pad):
        """x [structures, pieces, dim] padded; pad [structures, pieces] True where padding."""
        return self.broadcast(x, self.summarize(self.inducing.expand(len(x), -1, -1).to(x.dtype), x, pad))


class FragForward(nn.Module):
    encoder_kind = "fragfwd"

    def __init__(self, n_extra, dim=512, layers=8, frag_dim=128, hidden=512, dropout=0.1, null_prior=0.45, ppm=10.0,
                 tol_abs=0.002, null_tau=0.05, context=0, inducing=16, weight_power=1.0):
        super().__init__()
        # piece context (2026-10-19): ISAB blocks over each structure's pieces before scoring (0 = the original model)
        self.piece_context = nn.ModuleList(ISAB(frag_dim, inducing, 4, dropout) for _ in range(context))
        self.encoder = GraphEncoder(dim, layers, dropout)
        self.node_proj = nn.Linear(dim, frag_dim)
        self.frag_mlp = nn.Sequential(nn.Linear(2 * frag_dim + 1 + len(MASSES), hidden), nn.SiLU(), nn.Linear(hidden, frag_dim))
        self.spec_mlp = nn.Sequential(nn.Linear(dim + n_extra, hidden), nn.SiLU(), nn.Linear(hidden, frag_dim))
        self.score = nn.Sequential(nn.Linear(3 * frag_dim, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, N_SHIFT))
        self.null = nn.Sequential(nn.Linear(frag_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.null_logit = math.log(null_prior / (1 - null_prior))   # the null starts with this share whatever the support's size
        self.ppm, self.tol_abs, self.null_tau = float(ppm), float(tol_abs), float(null_tau)
        # a peak's weight in the log-likelihood: its intensity share ** weight_power, renormalized within the row (1.0 = the
        # share itself, the base peak dominating; 0.5 = square root, mid and small peaks count more; 2026-10-22, ICEBERG 2.0's
        # largest single gain was an intensity-flattened spectral loss). The null's per-peak distribution keeps the raw share.
        self.weight_power = float(weight_power)
        self.register_buffer("masses", torch.as_tensor(np.asarray(MASSES, np.float64)), persistent=False)

    def embed(self, gstore, fstore, ids):
        """FragEmb of structures ids (positions in the stores; many rows may share a structure)."""
        unique, inverse = torch.unique(torch.as_tensor(ids, device=gstore.device), return_inverse=True)
        atoms, edge_index, bonds, owner, n = gstore.batch(unique)
        x, pooled = self.encoder.encode(atoms, edge_index, bonds, owner, n)
        x = self.node_proj(x).float()
        n_nodes = torch.bincount(owner, minlength=n)
        frag, f_owner, pair_atom, pair_frag = fstore.batch(unique)
        node = (torch.cumsum(n_nodes, 0) - n_nodes)[f_owner[pair_frag]] + pair_atom
        size = torch.bincount(pair_frag, minlength=len(frag)).clamp_min(1).float()
        member = torch.sparse_coo_tensor(torch.stack([pair_frag, node]), torch.ones(len(node), device=x.device),
                                         (len(frag), len(x)), check_invariants=False)
        with torch.autocast(x.device.type, enabled=False):   # no bf16 sparse matmul on CUDA
            inside = torch.sparse.mm(member, x.float())
        total = torch.zeros((n, x.shape[1]), device=x.device).index_add_(0, owner, x)
        whole = n_nodes[f_owner].float().clamp_min(1.0)
        counts = fstore.counts[frag].long()
        feats = torch.cat([inside / size[:, None], (total[f_owner] - inside) / (whole - size).clamp_min(1.0)[:, None],
                           torch.log(size / whole)[:, None], torch.log1p(counts.float())], dim=1)
        n_frag = torch.bincount(f_owner, minlength=n)
        phi = self.frag_mlp(feats)
        if len(self.piece_context):
            phi = self._piece_context(phi, n_frag)
        return FragEmb(pooled[inverse], inverse, torch.cumsum(n_frag, 0) - n_frag, n_frag, phi, counts)

    def _piece_context(self, phi, n_frag):
        """phi [pieces, frag_dim] (structure by structure, as FragmentStore.batch) after the ISAB blocks, each structure padded
        to the longest; structures without pieces contribute no rows."""
        counts = n_frag[n_frag > 0]
        if not len(counts):
            return phi
        owner = torch.repeat_interleave(torch.arange(len(counts), device=phi.device), counts)
        pos = torch.arange(len(phi), device=phi.device) - (torch.cumsum(counts, 0) - counts)[owner]
        x = phi.new_zeros((len(counts), int(counts.max()), phi.shape[1]))
        x[owner, pos] = phi
        pad = torch.arange(x.shape[1], device=phi.device)[None, :] >= counts[:, None]
        for block in self.piece_context:
            x = block(x, pad)
        return x[owner, pos]

    def log_probs(self, emb, ion, cond):
        """(row of each (row, piece) pair [M], its piece (index into emb.phi) [M], log p [M, N_SHIFT], log p of the null [R])."""
        psi = self.spec_mlp(torch.cat([emb.pooled, ion_features(ion), cond], dim=1))
        n = emb.n_frag[emb.row_struct]
        piece, row = ragged(emb.frag_start[emb.row_struct], n)
        phi, p = emb.phi[piece], psi[row]
        s = self.score(torch.cat([phi * p, phi, p], dim=1)).float()
        null = self.null(psi).squeeze(1).float() + self.null_logit + torch.log((n * N_SHIFT).clamp_min(1).float())
        top = torch.full((len(psi),), float("-inf"), device=s.device).scatter_reduce(0, row, s.max(dim=1).values, reduce="amax")
        top = torch.maximum(top, null)
        total = torch.exp(null - top).index_add(0, row, torch.exp(s - top[row][:, None]).sum(dim=1))
        lse = top + torch.log(total)
        return row, piece, s - lse[row][:, None], null - lse

    def log_likelihood(self, emb, ion, cond, carrier, peak_row, peak_mz, peak_weight, detail=False):
        """([R] sum over a row's peaks of weight x log probability, [R] the null's share, [R] the pieces' probability
        within the tolerance of an observed peak). carrier [R] float64: the m/z of a piece's ion minus the piece's mass,
        before the hydrogen shift (carrier_offsets); the peaks' weights sum to 1 within a row; a row without pieces is
        explained by the null alone. detail: also, per peak, its log probability, the pieces' probability within its
        tolerance and the number of piece entries there."""
        rows = len(emb)
        row, piece, logp, log_null = self.log_probs(emb, ion, cond)
        with torch.autocast(logp.device.type, enabled=False):
            mass = emb.counts[piece].double() @ self.masses.double()   # (model.float() narrows the buffer)
            shift = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
            mz = mass[:, None] + carrier.double()[row][:, None] + shift[None, :] * H_MASS
            key = (row.double()[:, None] * KEY_STEP + mz.clamp(0.0, KEY_STEP - 1.0)).reshape(-1)
            order = torch.argsort(key)
            cumulative = torch.cat([torch.zeros(1, dtype=torch.float64, device=key.device),
                                    torch.cumsum(torch.exp(logp).double().reshape(-1)[order], 0)])
            key = key[order]
            peak_mz = peak_mz.double()
            tolerance = (peak_mz * self.ppm * 1e-6).clamp_min(self.tol_abs)
            base = peak_row.double() * KEY_STEP + peak_mz
            hi, lo = torch.searchsorted(key, base + tolerance, right=True), torch.searchsorted(key, base - tolerance)
            explained = (cumulative[hi] - cumulative[lo]).float()
            # the null's distribution over the row's peaks: softmax of -intensity / tau
            score = -peak_weight.float() / self.null_tau
            top = torch.full((rows,), float("-inf"), device=score.device).scatter_reduce(0, peak_row, score, reduce="amax")
            share = torch.exp(score - top[peak_row])
            share = share / torch.zeros(rows, device=score.device).index_add_(0, peak_row, share)[peak_row]
            p_null = torch.exp(log_null)
            explained = explained.clamp_min(0.0)
            q = explained + p_null[peak_row] * share
            log_q = torch.log(q.clamp_min(1e-12))
            w = peak_weight.float()
            if self.weight_power != 1.0:
                w = w.clamp_min(0.0) ** self.weight_power
                w = w / torch.zeros(rows, device=w.device).index_add_(0, peak_row, w)[peak_row].clamp_min(1e-12)
            ll = torch.zeros(rows, device=q.device).index_add_(0, peak_row, w * log_q)
            matched = torch.zeros(rows, device=q.device).index_add_(0, peak_row, explained)
        if detail:
            return ll, p_null, matched, log_q, explained, hi - lo
        return ll, p_null, matched


class FragForwardScorer:
    """FragForward scores of candidate structures against query bundles, with the interface of models.forward.ForwardScorer
    (CV and submission share it): every spectrum of a bundle is curated as there (peaks at >= floor of the base peak and
    below precursor m/z - 0.5, the max_peaks most intense, normalized) and every candidate scored under the spectrum's
    adduct and condition vector; ll and the pieces' probability on the observed peaks are averaged over the bundle's
    spectra. A candidate whose ion formula cannot be formed under some spectrum's adduct gets -inf / 0."""

    def __init__(self, model, device, floor=0.01, max_peaks=64, batch_rows=2048, batch_pieces=400_000, bf16=False,
                 max_call_pieces=3_000_000):
        self.model, self.device = model.eval(), device
        self.bf16 = bool(bf16) and device.type == "cuda"   # float32 by default, as ForwardScorer (the submission may score on the CPU)
        self.floor, self.max_peaks, self.batch_rows, self.batch_pieces = floor, int(max_peaks), int(batch_rows), int(batch_pieces)
        # score_many embeds every structure of a call at once and keeps the embeddings on the device: calls hold at most about
        # this many pieces (2026-10-16 stress test: 16 molecules above 950 Da asked for 21 GB on the GPU; a T4 has 16)
        self.max_call_pieces = int(max_call_pieces)
        self._ions = {}

    def _slices(self, pieces):
        """Consecutive (start, end) ranges of at most batch_rows items and about batch_pieces pieces (memory follows the pieces)."""
        out, start, total = [], 0, 0
        for i, n in enumerate(pieces):
            if i > start and (i - start >= self.batch_rows or total + n > self.batch_pieces):
                out.append((start, i))
                start, total = i, 0
            total += int(n)
        return out + ([(start, len(pieces))] if len(pieces) > start else [])

    def _ion(self, formula, adduct):
        from ..chem.decompose import precursor_ion
        key = (formula, adduct)
        if key not in self._ions:
            if len(self._ions) > 500000:
                self._ions.clear()
            self._ions[key] = precursor_ion(formula, adduct) if isinstance(formula, str) else None
        return self._ions[key]

    def _peaks(self, mz, intensity, precursor):
        mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
        if not len(mz) or intensity.max() <= 0:
            return None
        keep = (intensity >= self.floor * intensity.max()) & (mz < precursor - 0.5)
        if not keep.any():
            return None
        mz, y = mz[keep], intensity[keep]
        if len(mz) > self.max_peaks:
            sel = np.sort(np.argsort(-y, kind="stable")[:self.max_peaks])
            mz, y = mz[sel], y[sel]
        return mz, y / y.sum()

    def _rows(self, items):
        """Every structure of items embedded once, whatever its spectra, and the rows to score: (embeddings, rows (item,
        candidate, peaks index, parsed ion, adduct, cond), curated peaks, the structure of each row, usable spectra per
        item, pieces per structure)."""
        from .graph import FragmentStore, GraphStore
        structs = [pair for it in items for pair in it[0]]
        gstore, fstore = GraphStore([g for g, _ in structs], self.device), FragmentStore([f for _, f in structs], self.device)
        offsets = np.concatenate(([0], np.cumsum([len(it[1]) for it in items])))
        n_pieces = fstore.n_frag.cpu().numpy()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            all_emb = FragEmb.cat([self.model.embed(gstore, fstore, torch.arange(a, b, device=self.device))
                                   for a, b in self._slices(n_pieces)]) if structs else None
        rows, peaks, used = [], [], []
        for k, (_, formulas, spectra) in enumerate(items):
            used.append(0)
            for mz, intensity, precursor, adduct, cond in spectra:
                pk = self._peaks(mz, intensity, precursor)
                if pk is None:
                    continue
                peaks.append(pk)
                used[k] += 1
                cond = np.asarray(cond, np.float32)
                rows += [(k, i, len(peaks) - 1, self._ion(f, adduct), adduct, cond) for i, f in enumerate(formulas)]
        struct = np.asarray([offsets[r[0]] + r[1] for r in rows], np.int64)
        return all_emb, rows, peaks, struct, used, n_pieces

    def _evaluate(self, prepared, detail=False):
        """(rows, whether their ion formula could be formed, FragForward.log_likelihood outputs as numpy) per chunk of _rows."""
        all_emb, rows, peaks, struct, _, n_pieces = prepared
        for a, b in self._slices(n_pieces[struct] if rows else []):
            chunk = rows[a:b]
            ok = np.array([r[3] is not None for r in chunk])
            ion = torch.as_tensor(np.stack([r[3][0] if r[3] is not None else np.zeros(len(MASSES), np.int64) for r in chunk]),
                                  device=self.device)
            z = np.array([r[3][1] if r[3] is not None else 1 for r in chunk])
            carrier = torch.as_tensor(carrier_offsets([r[4] for r in chunk], z), device=self.device)
            cond = torch.as_tensor(np.stack([r[5] for r in chunk]), device=self.device)
            count = [len(peaks[r[2]][0]) for r in chunk]
            peak_row = torch.as_tensor(np.repeat(np.arange(len(chunk)), count), device=self.device)
            peak_mz = torch.as_tensor(np.concatenate([peaks[r[2]][0] for r in chunk]), device=self.device)
            peak_y = torch.as_tensor(np.concatenate([peaks[r[2]][1] for r in chunk]), device=self.device).float()
            emb = all_emb[torch.as_tensor(struct[a:b], device=self.device)]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                out = self.model.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_y, detail=detail)
            yield chunk, ok, [x.cpu().numpy() for x in out]

    def _calls(self, items):
        """score_many's work in calls of at most about max_call_pieces pieces: each call a list of (item, first candidate,
        end candidate); an item is split only between candidates, a structure never."""
        calls, current, total = [], [], 0
        for k, (structs, _, _) in enumerate(items):
            start = 0
            for i, (_, f) in enumerate(structs):
                n = len(f[1]) - 1
                if total + n > self.max_call_pieces and (current or i > start):
                    if i > start:
                        current.append((k, start, i))
                        start = i
                    calls.append(current)
                    current, total = [], 0
                total += n
            current.append((k, start, len(structs)))
        return calls + ([current] if current else [])

    @torch.no_grad()
    def score_many(self, items):
        """items: list of (structures: list of (featurized graph, fragment set) pairs, n formulas, spectra: list of
        (mz, intensity, precursor_mz, adduct, cond vector)). Returns a list of (ll, matched probability) numpy arrays.
        Large requests run in calls of at most max_call_pieces pieces (_calls); every candidate's values are the same."""
        parts = [([], []) for _ in items]
        for call in self._calls(items):
            sub = [(items[k][0][a:b], items[k][1][a:b], items[k][2]) for k, a, b in call]
            for (k, _, _), (ll, matched) in zip(call, self._score_call(sub)):
                parts[k][0].append(ll)
                parts[k][1].append(matched)
        return [(np.concatenate(ll), np.concatenate(m)) for ll, m in parts]

    def _score_call(self, items):
        """score_many for one call (every structure embedded at once)."""
        prepared = self._rows(items)
        results = [[np.zeros(len(it[1])), np.zeros(len(it[1])), np.zeros(len(it[1]), bool)] for it in items]
        for chunk, ok, (ll, _, matched) in self._evaluate(prepared):
            for j, r in enumerate(chunk):
                res = results[r[0]]
                res[0][r[1]] += ll[j]
                res[1][r[1]] += matched[j]
                res[2][r[1]] |= not ok[j]
        out = []
        for (ll_sum, matched_sum, bad), used in zip(results, prepared[4]):
            if not used:
                out.append((np.zeros(len(ll_sum)), np.zeros(len(ll_sum))))   # no usable spectrum: as ForwardScorer
                continue
            out.append((np.where(bad, -np.inf, ll_sum / used), np.where(bad, 0.0, matched_sum / used)))
        return out

    @torch.no_grad()
    def detail_many(self, items):
        """The per-peak evidence behind score_many (the second stage's diagnostic peaks): per item, one record per usable
        spectrum, in order: (peak weights [P], log probability of each peak [n, P], the pieces' probability within its
        tolerance [n, P], whether a piece entry lies within its tolerance [n, P], candidates whose ion formula cannot be
        formed under the spectrum's adduct [n]). A record's ll of a candidate is weights . log probabilities."""
        prepared = self._rows(items)
        peaks = prepared[2]
        out = [{} for _ in items]
        for chunk, ok, (_, _, _, log_q, explained, support) in self._evaluate(prepared, detail=True):
            start = 0
            for j, (k, i, p, *_rest) in enumerate(chunk):
                n_peaks = len(peaks[p][0])
                if p not in out[k]:
                    m = len(items[k][1])
                    out[k][p] = (peaks[p][1].astype(np.float32), np.zeros((m, n_peaks), np.float32), np.zeros((m, n_peaks), np.float32),
                                 np.zeros((m, n_peaks), bool), np.zeros(m, bool))
                rec = out[k][p]
                rec[1][i], rec[2][i] = log_q[start:start + n_peaks], explained[start:start + n_peaks]
                rec[3][i], rec[4][i] = support[start:start + n_peaks] > 0, not ok[j]
                start += n_peaks
        return [[spectra[p] for p in sorted(spectra)] for spectra in out]


def load_fragforward(run_dir, device, weights="best.pt"):
    """The model of a train_fragforward.py run (or of a bundle's flat copy)."""
    from pathlib import Path
    ckpt = torch.load(Path(run_dir) / weights, map_location=device, weights_only=False)
    model = FragForward(ckpt["n_extra"], ckpt["dim"], ckpt["layers"], ckpt["frag_dim"], ckpt["hidden"], ckpt["dropout"],
                        ckpt["null_prior"], null_tau=ckpt["null_tau"], context=ckpt.get("context", 0),
                        inducing=ckpt.get("inducing", 16), weight_power=ckpt.get("weight_power", 1.0)).to(device)
    model.load_state_dict(ckpt["model"])
    model.support = ckpt.get("support", "v1")   # its fragment support (chem/fragments.fragment_sets; v2 since 2026-10-17)
    return model.eval()
