"""Forward model (structure -> MS/MS) in the GrAFF-MS formulation (Murphy et al., ICML 2023, Enveda).

A spectrum is a distribution over sub-formulas of the precursor ion. A fixed vocabulary of frequent
product-ion formulas f and neutral-loss formulas l covers most of the signal: for a precursor ion P, entry f
predicts the fragment f and entry l the fragment P - l (entries that do not fit inside P are masked). The model
outputs one logit per vocabulary entry; the loss is the peak-marginal cross entropy: each observed peak's
probability is the sum over the vocabulary entries its formula annotations (chem/decompose.py) map to.

This is the cheap version used to probe whether forward-predicted spectra separate isomers: the molecule is
encoded by its ECFP4 + MACCS bits and an MLP, not GrAFF's graph network. Packed formula codes are linear in the
counts, so the code of a loss P - f is code(P) - code(f) whenever f <= P.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..chem.decompose import ELECTRON, MASSES, unpack


class Vocabulary:
    """Product-ion codes then neutral-loss codes (int64 packed formulas, chem/decompose.pack)."""

    def __init__(self, product, loss):
        self.product = np.asarray(product, np.int64)
        self.loss = np.asarray(loss, np.int64)
        self.codes = np.concatenate([self.product, self.loss])
        self.n_product = len(self.product)
        self.counts = unpack(self.codes).astype(np.int16)                     # [K, n_elements]
        self.masses = self.counts.astype(np.float64) @ MASSES
        self._sorted = [np.argsort(self.product, kind="stable"), np.argsort(self.loss, kind="stable")]

    def __len__(self):
        return len(self.codes)

    @classmethod
    def build(cls, product_codes, loss_codes, weights, k):
        """Top k entries of either type by summed weight (each annotation counts its peak's full intensity)."""
        frames = []
        for kind, codes in ((0, product_codes), (1, loss_codes)):
            uniq, inv = np.unique(codes, return_inverse=True)
            frames.append((kind, uniq, np.bincount(inv, weights=weights, minlength=len(uniq))))
        kinds = np.concatenate([np.full(len(u), kind) for kind, u, _ in frames])
        codes = np.concatenate([u for _, u, _ in frames])
        w = np.concatenate([w for _, _, w in frames])
        top = np.argsort(-w, kind="stable")[:k]
        return cls(np.sort(codes[top][kinds[top] == 0]), np.sort(codes[top][kinds[top] == 1]))

    def index(self, codes, kind):
        """Vocabulary index of each code (kind 0: product, 1: loss), -1 if absent."""
        table = self.product if kind == 0 else self.loss
        order = self._sorted[kind]
        codes = np.asarray(codes, np.int64)
        pos = np.searchsorted(table, codes, sorter=order)
        pos = np.clip(pos, 0, max(len(table) - 1, 0))
        hit = (table[order[pos]] == codes) if len(table) else np.zeros(len(codes), bool)
        return np.where(hit, order[pos] + (0 if kind == 0 else self.n_product), -1)

    def tensors(self, device):
        return (torch.as_tensor(self.counts, device=device), torch.as_tensor(self.masses, device=device),
                torch.as_tensor(np.arange(len(self)) >= self.n_product, device=device))


def valid_entries(vocab_counts, is_loss, ion):
    """[B, K] mask: product f with f <= P (f != P), loss l with l <= P (l != 0, l != P). vocab_counts [K, E],
    is_loss [K] bool, ion [B, E] (all on one device)."""
    fits = torch.ones((ion.shape[0], vocab_counts.shape[0]), dtype=torch.bool, device=ion.device)
    equal = torch.ones_like(fits)
    for e in range(vocab_counts.shape[1]):
        v, p = vocab_counts[:, e][None, :], ion[:, e][:, None]
        fits &= v <= p
        equal &= v == p
    empty = (vocab_counts == 0).all(dim=1)[None, :]
    return fits & ~equal & ~(is_loss[None, :] & empty)


def fragment_mz(vocab_counts, vocab_masses, is_loss, ion, z):
    """[B, K] m/z of each entry's fragment (singly charged): f, or P - l for a loss entry."""
    ion_mass = ion.to(torch.float64) @ torch.as_tensor(MASSES, device=ion.device)
    mass = torch.where(is_loss[None, :], ion_mass[:, None] - vocab_masses[None, :], vocab_masses[None, :].expand(ion.shape[0], -1))
    return mass - torch.as_tensor(z, device=ion.device).to(torch.float64)[:, None].sign() * ELECTRON


class ForwardMLP(nn.Module):
    """[structure bits, ion formula features, condition vector] -> logits over the vocabulary."""
    encoder_kind = "mlp"

    def __init__(self, n_in, n_out, hidden=2048, layers=3, dropout=0.1):
        super().__init__()
        blocks, width = [], n_in
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_out)

    def forward(self, x):
        return self.head(self.body(x))

    def embed(self, structs):
        """Structure representation of candidates: their ECFP4 + MACCS bits ([n, 2215] float tensor)."""
        return structs

    def head_logits(self, emb, ion, cond):
        return self.forward(torch.cat([emb, ion_features(ion), cond], dim=1))


class ForwardGNN(nn.Module):
    """Graph encoder (models/graph.py, GrAFF-MS style) + MLP head over [embedding, ion formula, condition]."""
    encoder_kind = "gnn"

    def __init__(self, n_extra, n_out, dim=384, layers=6, hidden=2048, head_layers=2, dropout=0.1):
        super().__init__()
        from .graph import GraphEncoder
        self.encoder = GraphEncoder(dim, layers, dropout)
        self.mlp = ForwardMLP(dim + n_extra, n_out, hidden, head_layers, dropout)

    def embed(self, structs):
        """structs: a list of featurized graphs (graph.featurize) or a (GraphStore, ids) pair -> [n, dim]."""
        from .graph import GraphStore
        if isinstance(structs, tuple):
            store, ids = structs
            ids = torch.as_tensor(ids, device=store.device)
            unique, inverse = torch.unique(ids, return_inverse=True)   # many spectra share a structure
            return self.encoder(*store.batch(unique))[inverse]
        store = GraphStore(structs, next(self.parameters()).device)
        return self.encoder(*store.batch(np.arange(len(structs))))

    def head_logits(self, emb, ion, cond):
        return self.mlp(torch.cat([emb, ion_features(ion), cond], dim=1))


def ion_features(ion):
    """log1p element counts of the precursor ion, [B, E] float."""
    return torch.log1p(ion.float())


def masked_log_softmax(logits, valid):
    return torch.log_softmax(logits.float().masked_fill(~valid, float("-inf")), dim=1)


def peak_marginal_nll(logp, ent_sample, ent_vocab, ent_peak, peak_weight):
    """Mean over samples of -sum_i y_i log sum_{v in F_i} p_v. logp [B, K]; entries (sample, vocab, peak) list
    each peak's vocabulary entries; peak_weight [n_peaks] sums to 1 per sample over peaks with entries."""
    lp = logp[ent_sample, ent_vocab]
    n_peaks = peak_weight.shape[0]
    top = torch.full((n_peaks,), float("-inf"), device=lp.device).scatter_reduce(0, ent_peak, lp, reduce="amax")
    total = torch.zeros(n_peaks, device=lp.device).index_add_(0, ent_peak, torch.exp(lp - top[ent_peak]))
    peak_lp = top + torch.log(total)
    peak_lp = torch.where(torch.isfinite(peak_lp), peak_lp, torch.zeros_like(peak_lp))   # a peak with no valid entry
    return -(peak_weight * peak_lp).sum() / logp.shape[0]


def peak_marginal_ll(logp, ent_sample, ent_vocab, ent_peak, peak_weight):
    """Per sample (row of logp [R, K]): sum_i y_i log sum_{v in F_i} p_v, the log-likelihood peak_marginal_nll averages
    (with the opposite sign); entries and peaks as there, peak indices unique over all samples."""
    lp = logp[ent_sample, ent_vocab]
    n_peaks = peak_weight.shape[0]
    top = torch.full((n_peaks,), float("-inf"), device=lp.device).scatter_reduce(0, ent_peak, lp, reduce="amax")
    total = torch.zeros(n_peaks, device=lp.device).index_add_(0, ent_peak, torch.exp(lp - top[ent_peak]))
    peak_lp = top + torch.log(total)
    peak_lp = torch.where(torch.isfinite(peak_lp), peak_lp, torch.zeros_like(peak_lp))
    peak_sample = torch.zeros(n_peaks, dtype=torch.long, device=lp.device).scatter_(0, ent_peak, ent_sample)
    return torch.zeros(logp.shape[0], device=lp.device).index_add_(0, peak_sample, peak_weight * peak_lp)


def match_peaks(prob, frag_mz, obs_mz, obs_tol):
    """Predicted probability mass within tolerance of each observed peak: [B, n_obs]. prob, frag_mz [B, K];
    obs_mz, obs_tol [B, n_obs] (padded peaks: tolerance < 0 matches nothing)."""
    out = torch.zeros(obs_mz.shape, dtype=prob.dtype, device=prob.device)
    for i in range(obs_mz.shape[1]):
        near = (frag_mz - obs_mz[:, i:i + 1]).abs() <= obs_tol[:, i:i + 1]
        out[:, i] = (prob * near).sum(dim=1)
    return out


def matched_cosine(q, y):
    """Cosine between observed intensities y [B, n] and matched predicted mass q [B, n], with the predicted mass
    that matches no observed peak as one extra dimension (so spreading mass elsewhere is penalized)."""
    unmatched = (1.0 - q.sum(dim=1, keepdim=True)).clamp_min(0.0)
    qq = torch.cat([q, unmatched], dim=1)
    yy = torch.cat([y, torch.zeros_like(unmatched)], dim=1)
    return (qq * yy).sum(dim=1) / (qq.norm(dim=1) * yy.norm(dim=1)).clamp_min(1e-12)


class ForwardScorer:
    """Forward-model scores of candidate structures against query bundles, shared by the CV
    (scripts/forward_cv.py) and the submission. For every spectrum of a bundle (curated peaks at >= floor of the
    base peak and below the precursor m/z minus 0.5, the max_peaks most intense, normalized) and every candidate
    (its formula under the spectrum's adduct, its ECFP4 + MACCS bits, the spectrum's condition vector), the
    predicted spectrum's top entries (by probability) give q_i = predicted probability within max(ppm, abs) of
    observed peak i; ll = sum_i y_i log(q_i + eps) and the matched cosine. Both are averaged over the bundle's
    spectra; a candidate whose ion formula cannot be formed under some spectrum's adduct gets -inf / 0. Rows of
    many bundles are scored together in batches of batch_rows."""

    def __init__(self, model, vocab, device, floor=0.01, ppm=10.0, tol_abs=0.002, eps=1e-4, top=256, max_peaks=64,
                 batch_rows=1024, bf16=False):
        self.model, self.device = model.eval(), device
        # float32 by default: the submission scores on the CPU, so the CV must not use GPU bf16 (on 40 queries bf16
        # moved |ll| by up to 0.41 and changed the answer's rank in 2)
        self.bf16 = bool(bf16) and device.type == "cuda"
        counts, self.masses, self.is_loss = vocab.tensors(device)
        self.counts = counts.long()
        self.floor, self.ppm, self.tol_abs, self.eps = floor, ppm, tol_abs, eps
        self.top, self.max_peaks, self.batch_rows = min(int(top), len(vocab)), int(max_peaks), int(batch_rows)
        self._ions = {}
        self._electron_masses = torch.as_tensor(MASSES, device=device)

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

    @torch.no_grad()
    def _score_rows(self, emb, ion, z, cond, obs_mz, obs_y):
        """Per row (candidate x spectrum): (ll, cosine). emb: the candidates' structure representation (model.embed);
        obs_*: [B, P] padded with mz 0 / y 0."""
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            logits = self.model.head_logits(emb, ion, cond)
        logp = masked_log_softmax(logits, valid_entries(self.counts, self.is_loss, ion))
        p, idx = logp.exp().topk(self.top, dim=1)
        ion_mass = ion.to(torch.float64) @ self._electron_masses
        v_mass = self.masses[idx]
        frag = torch.where(self.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
        tol = torch.clamp(obs_mz * self.ppm * 1e-6, min=self.tol_abs)
        tol = torch.where(obs_y > 0, tol, torch.full_like(tol, -1.0))
        near = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
        q = (p.double()[:, :, None] * near).sum(dim=1).float()
        y = obs_y.float()
        ll = (y * torch.log(q + self.eps)).sum(dim=1)
        return ll, matched_cosine(q, y)

    @torch.no_grad()
    def score_many(self, items):
        """items: list of (structures, n formulas, spectra: list of (mz, intensity, precursor_mz, adduct, cond vector));
        structures as model.embed takes them (MLP: [n, 2215] float bits on the device; GNN: featurized graphs).
        Returns a list of (ll, cosine) numpy arrays."""
        rows = []   # (item, candidate index, spectrum peaks index, parsed ion, cond)
        peaks, results = [], []
        offsets = np.concatenate(([0], np.cumsum([len(it[1]) for it in items])))
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            all_emb = torch.cat([self.model.embed(it[0]).float() for it in items]) if items else None
        for k, (bits, formulas, spectra) in enumerate(items):
            n = len(formulas)
            results.append([np.zeros(n), np.zeros(n), np.zeros(n, bool), 0])
            for mz, intensity, precursor, adduct, cond in spectra:
                pk = self._peaks(mz, intensity, precursor)
                if pk is None:
                    continue
                peaks.append(pk)
                results[k][3] += 1
                for i, f in enumerate(formulas):
                    parsed = self._ion(f, adduct)
                    rows.append((k, i, len(peaks) - 1, parsed, np.asarray(cond, np.float32)))
        for s in range(0, len(rows), self.batch_rows):
            chunk = rows[s:s + self.batch_rows]
            ok = [r[3] is not None for r in chunk]
            emb = all_emb[torch.as_tensor([offsets[r[0]] + r[1] for r in chunk], device=self.device)]
            ion = torch.as_tensor(np.stack([r[3][0] if r[3] is not None else np.zeros(len(MASSES), np.int64) for r in chunk]),
                                  device=self.device)
            z = torch.as_tensor([r[3][1] if r[3] is not None else 1 for r in chunk], device=self.device)
            cond = torch.as_tensor(np.stack([r[4] for r in chunk]), device=self.device)
            width = max(len(peaks[r[2]][0]) for r in chunk)
            obs_mz, obs_y = np.zeros((len(chunk), width)), np.zeros((len(chunk), width))
            for j, r in enumerate(chunk):
                m, y = peaks[r[2]]
                obs_mz[j, :len(m)], obs_y[j, :len(y)] = m, y
            ll, cos = self._score_rows(emb, ion, z, cond, torch.as_tensor(obs_mz, device=self.device),
                                       torch.as_tensor(obs_y, device=self.device))
            ll, cos = ll.cpu().numpy(), cos.cpu().numpy()
            for j, r in enumerate(chunk):
                res = results[r[0]]
                res[0][r[1]] += ll[j]
                res[1][r[1]] += cos[j]
                res[2][r[1]] |= not ok[j]
        out = []
        for ll_sum, cos_sum, bad, used in results:
            if not used:
                out.append((np.zeros(len(ll_sum)), np.zeros(len(ll_sum))))
                continue
            ll, cos = ll_sum / used, cos_sum / used
            ll[bad], cos[bad] = -np.inf, 0.0
            out.append((ll, cos))
        return out

    def score(self, bits, formulas, spectra):
        """One bundle: (ll, cosine) numpy arrays over its candidates."""
        return self.score_many([(bits, formulas, spectra)])[0]


def load_forward(run_dir, device, weights="best.pt", vocab="vocab.npz"):
    """(model, vocabulary) of a train_forward.py run, or of a submission bundle's flat copies (weights / vocab are
    file names inside run_dir)."""
    from pathlib import Path
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / weights, map_location=device, weights_only=False)
    v = np.load(run_dir / vocab)
    if ckpt.get("encoder", "mlp") == "gnn":
        model = ForwardGNN(ckpt["n_extra"], ckpt["k"], ckpt["dim"], ckpt["gnn_layers"], ckpt["hidden"], ckpt["layers"],
                           ckpt["dropout"]).to(device)
    else:
        model = ForwardMLP(ckpt["n_in"], ckpt["k"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), Vocabulary(v["product"], v["loss"])
