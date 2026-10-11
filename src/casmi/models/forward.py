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

from ..chem.decompose import ELECTRON, INDEX, MASSES, SHIFTS, unpack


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

    def head_logits(self, emb, ion, cond, z=None):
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

    def head_logits(self, emb, ion, cond, z=None):
        return self.mlp(torch.cat([emb, ion_features(ion), cond], dim=1))


N_SHIFT = 5   # fragment ion = piece + carrier H (+1 positive, -1 negative mode) + (s - 2) H, s = 0..4 (as chem/fragments.explained)


class FragEmb:
    """ForwardFragGNN's structure representation of rows: pooled graph vectors [n, dim] and, through row_struct, the
    fragments of each row's structure (frag_start / n_frag per structure into phi [F, frag_dim] and counts [F, E])."""

    def __init__(self, pooled, row_struct, frag_start, n_frag, phi, counts):
        self.pooled, self.row_struct = pooled, row_struct
        self.frag_start, self.n_frag, self.phi, self.counts = frag_start, n_frag, phi, counts

    def __getitem__(self, idx):
        return FragEmb(self.pooled[idx], self.row_struct[idx], self.frag_start, self.n_frag, self.phi, self.counts)

    def __len__(self):
        return len(self.pooled)

    def float(self):
        return self

    @staticmethod
    def cat(parts):
        s_off = np.cumsum([0] + [len(p.n_frag) for p in parts[:-1]])
        f_off = np.cumsum([0] + [len(p.phi) for p in parts[:-1]])
        return FragEmb(torch.cat([p.pooled for p in parts]), torch.cat([p.row_struct + int(o) for p, o in zip(parts, s_off)]),
                       torch.cat([p.frag_start + int(o) for p, o in zip(parts, f_off)]), torch.cat([p.n_frag for p in parts]),
                       torch.cat([p.phi for p in parts]), torch.cat([p.counts for p in parts]))


class ForwardFragGNN(ForwardGNN):
    """ForwardGNN plus a fragment route (the fragment-level idea of ICEBERG / GLACIER on the GrAFF-MS vocabulary): every
    piece of the candidate left by one or two bond cleavages (chem/fragments.fragment_sets) gets, per hydrogen shift, a
    score from its atoms' graph states (mean inside, mean outside, size) and the spectrum (graph vector, ion formula,
    condition). A vocabulary entry that some piece's ion formula reaches (the product entry, else the complementary loss
    entry) adds to its logit the log-mean-exp of those pieces' scores (bounded by bound * tanh); other entries add nothing,
    so the scores are relative to the unreachable entries (a separate penalty for those is a per-row constant under the
    softmax: in version 2 it drifted to +9.6 and dragged the scores into the tanh saturation at +9.9). With all route
    weights at zero the model equals the gnn model. Version 1 mixed exp(route + gamma) into the probabilities and
    collapsed (every piece score near -1,400 after one epoch). Isomers that cannot form the observed fragments by such
    cleavages lose probability there. Probe 2026-10-11: 1-2 bond pieces explain 51-56% of the answer's spectrum intensity
    against 29-32% for the other PubChem candidates."""
    encoder_kind = "gnnfrag"

    def __init__(self, n_extra, n_out, dim=384, layers=6, hidden=2048, head_layers=2, dropout=0.1, frag_dim=128, frag_hidden=512,
                 version=4):
        super().__init__(n_extra, n_out, dim, layers, hidden, head_layers, dropout)
        # 4: reachable entries get a free per-row offset plus bounded row-centred piece scores (current);
        # 2 / 3: earlier variants, kept to load their runs (2: penalty of unreachable entries; 3: bounded scores only)
        self.version = version
        self.node_proj = nn.Linear(dim, frag_dim)
        self.frag_mlp = nn.Sequential(nn.Linear(2 * frag_dim + 1, frag_hidden), nn.SiLU(), nn.Linear(frag_hidden, frag_dim))
        self.spec_mlp = nn.Sequential(nn.Linear(dim + n_extra, frag_hidden), nn.SiLU(), nn.Linear(frag_hidden, frag_dim))
        self.shift = nn.Embedding(N_SHIFT, frag_dim)
        self.shift_bias = nn.Parameter(torch.zeros(N_SHIFT))
        if version == 2:
            self.unreach = nn.Linear(frag_dim, 1)
        if version == 4:
            self.offset = nn.Linear(frag_dim, 1)
        extra = [self.unreach] if version == 2 else [self.offset] if version == 4 else []
        for layer in (self.frag_mlp[-1], self.spec_mlp[-1], *extra):   # start exactly at the gnn model
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.bound = 10.0
        self.register_buffer("product_codes", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("loss_codes", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("code_shifts", torch.as_tensor(SHIFTS, dtype=torch.long), persistent=False)
        self.n_product = 0

    def set_vocab(self, vocab):
        product, loss = np.asarray(vocab.product, np.int64), np.asarray(vocab.loss, np.int64)
        assert (np.diff(product) > 0).all() and (np.diff(loss) > 0).all(), "vocabulary codes must be sorted"
        self.product_codes = torch.as_tensor(product, device=self.shift_bias.device)
        self.loss_codes = torch.as_tensor(loss, device=self.shift_bias.device)
        self.n_product = len(product)
        return self

    def route_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith(("encoder.", "mlp."))]

    def embed(self, structs):
        """structs: a list of (featurized graph, fragment set) pairs, or a (GraphStore, FragmentStore, ids) triple."""
        from .graph import FragmentStore, GraphStore
        if isinstance(structs, tuple):
            gstore, fstore, ids = structs
            unique, inverse = torch.unique(torch.as_tensor(ids, device=gstore.device), return_inverse=True)
        else:
            device = self.shift_bias.device
            gstore, fstore = GraphStore([s[0] for s in structs], device), FragmentStore([s[1] for s in structs], device)
            unique = inverse = torch.arange(len(structs), device=device)
        atoms, edge_index, bonds, owner, n = gstore.batch(unique)
        x, pooled = self.encoder.encode(atoms, edge_index, bonds, owner, n)
        x = self.node_proj(x).float()
        n_nodes = torch.bincount(owner, minlength=n)
        frag, f_owner, pair_atom, pair_frag = fstore.batch(unique)
        node = (torch.cumsum(n_nodes, 0) - n_nodes)[f_owner[pair_frag]] + pair_atom
        size = torch.bincount(pair_frag, minlength=len(frag)).clamp_min(1).float()
        member = torch.sparse_coo_tensor(torch.stack([pair_frag, node]), torch.ones(len(node), device=x.device),
                                         (len(frag), len(x)), check_invariants=False)   # pieces x nodes: no [pairs, dim] copy
        with torch.autocast(x.device.type, enabled=False):   # no bf16 sparse matmul on CUDA
            inside = torch.sparse.mm(member, x.float())
        total = torch.zeros((n, x.shape[1]), device=x.device).index_add_(0, owner, x)
        whole = n_nodes[f_owner].float().clamp_min(1.0)
        feats = torch.cat([inside / size[:, None], (total[f_owner] - inside) / (whole - size).clamp_min(1.0)[:, None],
                           torch.log(size / whole)[:, None]], dim=1)
        n_frag = torch.bincount(f_owner, minlength=n)
        return FragEmb(pooled[inverse], inverse, torch.cumsum(n_frag, 0) - n_frag, n_frag, self.frag_mlp(feats), fstore.counts[frag].long())

    def head_logits(self, emb, ion, cond, z=None):
        h = torch.cat([emb.pooled, ion_features(ion), cond], dim=1)
        base = self.mlp(h).float()
        if z is None:
            z = torch.ones(len(ion), dtype=torch.long, device=ion.device)
        psi = self.spec_mlp(h)
        reach = self.route(emb, psi, ion, z)
        if self.version == 4:
            reach = reach + self.offset(psi).float()
        other = self.unreach(psi).float().expand_as(reach) if self.version == 2 else torch.zeros_like(reach)
        return base + torch.where(torch.isfinite(reach), reach, other)

    @staticmethod
    def _lookup(table, code):
        if not len(table):
            return torch.full_like(code, -1)
        pos = torch.searchsorted(table, code).clamp_max(len(table) - 1)
        return torch.where(table[pos] == code, pos, torch.full_like(pos, -1))

    def route(self, emb, psi, ion, z):
        """[R, K] log-mean-exp of the bounded scores of the (piece, shift) pairs reaching each vocabulary entry, -inf where
        none does."""
        rows, k = len(psi), self.mlp.head.out_features
        dev = psi.device
        nf = emb.n_frag[emb.row_struct]
        row = torch.repeat_interleave(torch.arange(rows, device=dev), nf)
        frag = emb.frag_start[emb.row_struct][row] + torch.arange(len(row), device=dev) - (torch.cumsum(nf, 0) - nf)[row]
        row, frag = row.repeat_interleave(N_SHIFT), frag.repeat_interleave(N_SHIFT)
        s = torch.arange(N_SHIFT, device=dev).repeat(len(row) // N_SHIFT)
        logit = ((emb.phi[frag] + self.shift.weight[s]) * psi[row]).sum(dim=1).float() + self.shift_bias[s]
        if self.version == 4:   # centred per row: the level is the offset's job, the bound only limits the differences
            mean = torch.zeros(rows, device=dev).index_add_(0, row, logit) / torch.bincount(row, minlength=rows).clamp_min(1)
            logit = logit - mean[row]
        logit = self.bound * torch.tanh(logit / self.bound)
        c = emb.counts[frag].clone()
        c[:, INDEX["H"]] += torch.where(z[row] < 0, -1, 1) + s - 2
        p = ion[row].long()
        ok = (c >= 0).all(dim=1) & (c <= p).all(dim=1) & (c != p).any(dim=1)
        v = self._lookup(self.product_codes, (c.clamp_min(0) << self.code_shifts).sum(dim=1))
        lv = self._lookup(self.loss_codes, ((p - c).clamp_min(0) << self.code_shifts).sum(dim=1))
        v = torch.where(v >= 0, v, torch.where(lv >= 0, lv + self.n_product, torch.full_like(lv, -1)))
        keep = ok & (v >= 0)
        flat, logit = row[keep] * k + v[keep], logit[keep]
        top = torch.full((rows * k,), float("-inf"), device=dev).scatter_reduce(0, flat, logit, reduce="amax")
        total = torch.zeros(rows * k, device=dev).index_add_(0, flat, torch.exp(logit - top[flat]))
        count = torch.zeros(rows * k, device=dev).index_add_(0, flat, torch.ones_like(logit))
        return (top + torch.log(total) - torch.log(count)).view(rows, k)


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
            logits = self.model.head_logits(emb, ion, cond, z=z)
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
            parts = [self.model.embed(it[0]).float() for it in items]
        all_emb = (FragEmb.cat(parts) if isinstance(parts[0], FragEmb) else torch.cat(parts)) if parts else None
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
    vocabulary = Vocabulary(v["product"], v["loss"])
    if ckpt.get("encoder", "mlp") == "gnnfrag":
        model = ForwardFragGNN(ckpt["n_extra"], ckpt["k"], ckpt["dim"], ckpt["gnn_layers"], ckpt["hidden"], ckpt["layers"],
                               ckpt["dropout"], ckpt.get("frag_dim", 128), ckpt.get("frag_hidden", 512),
                               version=2 if "unreach.weight" in ckpt["model"] else 4 if "offset.weight" in ckpt["model"] else 3
                               ).to(device)
        model.load_state_dict(ckpt["model"])
        return model.set_vocab(vocabulary).eval(), vocabulary
    if ckpt.get("encoder", "mlp") == "gnn":
        model = ForwardGNN(ckpt["n_extra"], ckpt["k"], ckpt["dim"], ckpt["gnn_layers"], ckpt["hidden"], ckpt["layers"],
                           ckpt["dropout"]).to(device)
    else:
        model = ForwardMLP(ckpt["n_in"], ckpt["k"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), vocabulary
