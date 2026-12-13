"""XENC (R20-c): the matcher's inputs of one fold, built from the R20-a lists and the R20-b export (numpy, no model).

Order everywhere: instance (ascending qidx) -> list row (W1 position 1..K) -> used spectrum (the base query's order) -> curated peak (the
spectrum's m/z order). An LP entry = (list row, used spectrum); a token = (list row, used spectrum, peak).
Token (59): peak 7 [y, log10(y + 1e-4), intensity rank / n peaks (rank 1 = strongest), m/z / precursor, (precursor - m/z) / precursor,
  log1p(precursor - m/z), precursor / 1000] | condition vector 23 | evidence 9 [log10(q + 1e-4) of MLP8, L24, L768; per FragForward family
  (production, FF-L24): log10(explained + 1e-4), log_q / ln 10, hit flag] | list context 15 [per family's main evidence (MLP / GNN:
  log10(q + 1e-4); FragForward: log10(explained + 1e-4)): minus the list mean, minus the list max, descending rank in the list (ties: the
  smallest rank) / list length; the list = the instance's K rows on the same peak] | cross-family 5 [mean, min, max, standard deviation
  (ddof 0), number of families with main evidence > -3 / 5].
LP scalars (13): unmatched mass of MLP8, L24, L768; p_null and matched mass of FragForward production, FF-L24 (p_null, p_null, matched,
  matched); n peaks / 64; ion-cannot-be-formed flag of the five families.
Missing evidence (rows whose ion cannot be formed: the export holds zeros) -> the floor -4 on every log10 evidence column, hit 0; the flag
is in the LP scalars.
Never read here: source flags, structures, vocabulary ids, priors, label-quality columns (R20-c's input white list).
XENC-U (R20 supplement 1): every list row carries its pin flag from base/pins_f<k>.parquet (scripts/probes/xenc/xenc_pins.py; row-aligned
with names_f<k>, checked). The flag is a mask only: it is never a token or scalar column, and the list-context features stay computed over
all K rows of the list (as registered), so no matcher input depends on it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import xc

LN10 = float(np.log(10.0))
FLOOR = -4.0
N_TOK, N_SC = 59, 13
TOKEN_NAMES = (["y", "log10_y", "int_rank_frac", "mz_over_prec", "loss_over_prec", "log1p_loss", "prec_over_1000"]
               + [f"cond{j}" for j in range(23)]
               + ["ev_mlp8_logq", "ev_l24_logq", "ev_l768_logq", "ev_ffprod_logexpl", "ev_ffprod_logq", "ev_ffprod_hit",
                  "ev_ffl24_logexpl", "ev_ffl24_logq", "ev_ffl24_hit"]
               + [f"ctx_{f}_{s}" for f in xc.FAMILIES for s in ("minus_mean", "minus_max", "rank_frac")]
               + ["x_mean", "x_min", "x_max", "x_std", "x_n_above_m3"])
SCALAR_NAMES = (["unm_mlp8", "unm_l24", "unm_l768", "pnull_ffprod", "pnull_ffl24", "matched_ffprod", "matched_ffl24", "npk_over_64"]
                + [f"bad_{f}" for f in xc.FAMILIES])
assert len(TOKEN_NAMES) == N_TOK and len(SCALAR_NAMES) == N_SC


def _ranges(starts, counts):
    """Flat indices of [start, start + count) ranges and the position within each range."""
    counts = np.asarray(counts, np.int64)
    tot = int(counts.sum())
    within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(np.asarray(starts, np.int64), counts) + within, within


class FoldInputs:
    """One fold's lists and their tokens. Arrays (numpy):
      inst: qidx [I], view [I], n_rows [I], row0 [I] (first list row), ans [I] (answer row index within the list, -1 absent)
      inst: ... ans_pinned [I] (the answer row is pinned; False without an answer), qidx_base [I]
      rows: inst_of_row [R], a [R] (W1 z within the list), pos [R], is_answer [R], pinned [R] (XENC-U mask), lp0 [R], n_lp [R]
      lp:   row_of_lp [L], tok0 [L], n_tok [L], scalars float32 [L, 13]
      tok:  lp_of_tok [T], y float32 [T], X float16 [T, 59] (raw, unstandardized)
    names_f<k>.parquet supplies the lists; <export>/f<k> the evidence. pairs_only: skip the token matrix (counts only)."""

    def __init__(self, k, export_dir, base_dir=None, inst_subset=None, build_tokens=True, log=print):
        base_dir = Path(base_dir) if base_dir else xc.OUT / "base"
        d = Path(export_dir) / f"f{k}"
        self.k = k
        names = pd.read_parquet(base_dir / f"names_f{k}.parquet")
        pins = pd.read_parquet(base_dir / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"])
        if not (np.array_equal(pins.qidx.to_numpy(), names.qidx.to_numpy()) and np.array_equal(pins.pos.to_numpy(), names.pos.to_numpy())):
            raise SystemExit(f"fold {k}: pins_f{k}.parquet does not line up with names_f{k}.parquet")
        names["pinned"] = pins.pinned.to_numpy(bool)
        del pins
        if inst_subset is not None:
            names = names[names.qidx.isin(inst_subset)].reset_index(drop=True)
        cands = pd.read_parquet(d / "cands.parquet", columns=["qidx_base", "source", "id"])
        bases = pd.read_parquet(d / "bases.parquet")
        specs = pd.read_parquet(d / "specs.parquet")
        pairs = pd.read_parquet(d / "pairs.parquet")
        key = lambda qb, s, i: (np.asarray(qb, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
        cpos = pd.Index(key(cands.qidx_base, cands.source, cands.id)).get_indexer(key(names.qidx_base, names.source, names.id))
        if (cpos < 0).any():
            raise SystemExit(f"fold {k}: {int((cpos < 0).sum())} list rows without an exported candidate")
        q = names.qidx.to_numpy()
        if not (np.diff(q) >= 0).all():
            raise SystemExit("names not sorted by instance")
        start = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        self.inst_qidx = q[start]
        self.inst_qidx_base = names.qidx_base.to_numpy(np.int64)[start]
        self.inst_view = names.view.to_numpy()[start]
        self.inst_n_rows = np.diff(np.r_[start, len(q)])
        self.inst_row0 = start
        R = len(names)
        self.inst_of_row = np.repeat(np.arange(len(start)), self.inst_n_rows)
        if not np.array_equal(names.pos.to_numpy(), (np.arange(R) - start[self.inst_of_row] + 1)):
            raise SystemExit("list positions are not 1..n within each instance")
        self.row_a = names.a.to_numpy(np.float64)
        self.row_pos = names.pos.to_numpy(np.int64)
        self.row_ans = names.is_answer.to_numpy(bool)
        self.row_w1 = names.w1.to_numpy(np.float64)
        self.row_pinned = names.pinned.to_numpy(bool)
        ans_rows = np.flatnonzero(self.row_ans)
        self.inst_ans = np.full(len(start), -1, np.int64)
        self.inst_ans[self.inst_of_row[ans_rows]] = ans_rows - start[self.inst_of_row[ans_rows]]
        self.inst_ans_pinned = np.zeros(len(start), bool)
        self.inst_ans_pinned[self.inst_of_row[ans_rows]] = self.row_pinned[ans_rows]
        # LP entries: (row, used spectrum ordinal)
        bpos = pd.Index(bases.qidx_base.to_numpy()).get_indexer(names.qidx_base.to_numpy())
        if (bpos < 0).any():
            raise SystemExit("list bases missing from the export")
        n_used = bases.n_used.to_numpy(np.int64)[bpos]
        self.row_n_lp = n_used
        self.row_lp0 = np.cumsum(n_used) - n_used
        L = int(n_used.sum())
        self.lp_row = np.repeat(np.arange(R), n_used)
        lp_j = np.arange(L) - np.repeat(self.row_lp0, n_used)
        cand_local = cpos - bases.cand0.to_numpy(np.int64)[bpos]
        pair = (bases.pair0.to_numpy(np.int64)[bpos][self.lp_row] + lp_j * bases.n_cand.to_numpy(np.int64)[bpos][self.lp_row]
                + cand_local[self.lp_row])
        if not np.array_equal(pairs.cand.to_numpy()[pair], cpos[self.lp_row]):
            raise SystemExit("pair layout: candidate mismatch")
        self.lp_pair = pair
        self.lp_spec = pairs.spec.to_numpy()[pair].astype(np.int64)
        npk = pairs.npk.to_numpy().astype(np.int64)[pair]
        self.lp_npk = npk
        self.lp_tok0 = np.cumsum(npk) - npk
        T = int(npk.sum())
        self.n_inst, self.n_rows, self.n_lp, self.n_tok = len(start), R, L, T
        sc = np.zeros((L, N_SC), np.float32)
        for j, f in enumerate(("mlp8", "l24", "l768")):
            sc[:, j] = np.load(d / f"{f}_unm.npy", mmap_mode="r")[pair]
        sc[:, 3] = np.load(d / "ffprod_pnull.npy", mmap_mode="r")[pair]
        sc[:, 4] = np.load(d / "ffl24_pnull.npy", mmap_mode="r")[pair]
        sc[:, 5] = np.load(d / "ffprod_matched.npy", mmap_mode="r")[pair]
        sc[:, 6] = np.load(d / "ffl24_matched.npy", mmap_mode="r")[pair]
        sc[:, 7] = npk / 64.0
        bad = {}
        for j, f in enumerate(xc.FAMILIES):
            bad[f] = np.load(d / f"{f}_bad.npy", mmap_mode="r")[pair]
            sc[:, 8 + j] = bad[f]
        self.lp_scalars = sc
        self.lp_any_bad = np.any(np.stack([bad[f] for f in xc.FAMILIES]), axis=0)
        # tokens
        pp, within = _ranges(pairs.pk0.to_numpy()[pair], npk)              # pair-peak index of each token
        self.tok_lp = np.repeat(np.arange(L), npk).astype(np.int64)
        spec_of_tok = self.lp_spec[self.tok_lp]
        sp = specs.peak0.to_numpy(np.int64)[spec_of_tok] + within
        spec_y = np.load(d / "spec_y.npy")
        self.tok_y = spec_y[sp].astype(np.float32)
        self.X = None
        if not build_tokens:
            return
        X = np.empty((T, N_TOK), np.float16)
        spec_mz = np.load(d / "spec_mz.npy")
        prec = specs.precursor_mz.to_numpy(np.float64)[spec_of_tok]
        mz = spec_mz[sp]
        y = spec_y[sp]
        # intensity rank within each spectrum (1 = strongest; stable by m/z order on ties)
        nsp = specs.n_peaks.to_numpy(np.int64)
        used = specs.used.to_numpy(bool)
        sp_rank = np.zeros(len(spec_y), np.float64)
        spec_of_peak = np.repeat(np.arange(len(specs))[used], nsp[used])
        order = np.lexsort((-spec_y, spec_of_peak))
        pos_in = np.empty(len(spec_y), np.int64)
        firsts = np.r_[0, np.cumsum(nsp[used])[:-1]]
        rank_sorted = np.arange(len(spec_y)) - np.repeat(firsts, nsp[used])
        pos_in[order] = rank_sorted
        sp_rank[:] = (pos_in + 1) / np.repeat(nsp[used], nsp[used])
        loss = prec - mz
        X[:, 0] = y
        X[:, 1] = np.log10(y + 1e-4)
        X[:, 2] = sp_rank[sp]
        X[:, 3] = mz / prec
        X[:, 4] = loss / prec
        X[:, 5] = np.log1p(np.maximum(loss, 0.0))
        X[:, 6] = prec / 1000.0
        cond = np.load(d / "spec_cond.npy")
        X[:, 7:30] = cond[spec_of_tok]
        del mz, prec, loss, cond, y
        tok_bad = {f: bad[f][self.tok_lp] for f in xc.FAMILIES}
        main = np.empty((T, 5), np.float32)
        for j, f in enumerate(("mlp8", "l24", "l768")):
            v = np.log10(np.load(d / f"{f}_q.npy", mmap_mode="r")[pp].astype(np.float64) + 1e-4)
            v = np.where(tok_bad[f], FLOOR, v)
            X[:, 30 + j] = v
            main[:, j] = v
        for j, f in enumerate(("ffprod", "ffl24")):
            e = np.log10(np.load(d / f"{f}_expl.npy", mmap_mode="r")[pp].astype(np.float64) + 1e-4)
            e = np.where(tok_bad[f], FLOOR, e)
            lq = np.load(d / f"{f}_logq.npy", mmap_mode="r")[pp].astype(np.float64) / LN10
            lq = np.where(tok_bad[f], FLOOR, lq)
            hit = np.load(d / f"{f}_hit.npy", mmap_mode="r")[pp] & ~tok_bad[f]
            X[:, 33 + 3 * j] = e
            X[:, 34 + 3 * j] = lq
            X[:, 35 + 3 * j] = hit
            main[:, 3 + j] = e
        del pp
        # list context: groups (instance, spectrum ordinal, peak) = the K rows of an instance on one observed peak
        tok_row = self.lp_row[self.tok_lp]
        tok_inst = self.inst_of_row[tok_row]
        row_q = np.zeros(R, np.int64)                                     # tokens per list row (same for every row of an instance)
        np.add.at(row_q, self.lp_row, npk)
        inst_q = row_q[start]
        if not np.array_equal(row_q, inst_q[self.inst_of_row]):
            raise SystemExit("rows of one instance differ in their token counts")
        tok_off = np.arange(T, dtype=np.int64) - np.repeat(np.cumsum(row_q) - row_q, row_q)   # offset within the row's tokens
        g0 = np.cumsum(inst_q) - inst_q
        g = g0[tok_inst] + tok_off
        G = int(inst_q.sum())
        Lrow = self.inst_n_rows[tok_inst].astype(np.float64)
        for j in range(5):
            mm, mx, rk = list_context(main[:, j].astype(np.float64), g, G, Lrow)
            X[:, 39 + 3 * j] = mm
            X[:, 40 + 3 * j] = mx
            X[:, 41 + 3 * j] = rk
        m64 = main.astype(np.float64)
        X[:, 54] = m64.mean(axis=1)
        X[:, 55] = m64.min(axis=1)
        X[:, 56] = m64.max(axis=1)
        X[:, 57] = m64.std(axis=1)
        X[:, 58] = (m64 > -3.0).sum(axis=1) / 5.0
        if not np.isfinite(X).all():
            raise SystemExit(f"fold {k}: non-finite token features")
        self.X = X
        log(f"fold {k}: {self.n_inst:,} lists, {R:,} rows, {L:,} LP entries, {T:,} tokens")


def list_context(v, g, G, Lrow):
    """Per token: (v - the group mean, v - the group max, the descending rank in the group / Lrow); ties take the smallest rank
    (1 + the number of strictly larger values). g = dense group id [T] (G groups), Lrow = the list length of each token."""
    T = len(v)
    s = np.bincount(g, weights=v, minlength=G)
    cnt = np.bincount(g, minlength=G)
    mean = s / np.maximum(cnt, 1)
    order = np.lexsort((-v, g))
    gs, vs = g[order], v[order]
    gstart = np.r_[True, gs[1:] != gs[:-1]] if T else np.zeros(0, bool)
    mx = np.full(G, -np.inf)
    mx[gs[gstart]] = vs[gstart]
    run_start = np.r_[True, (gs[1:] != gs[:-1]) | (vs[1:] != vs[:-1])] if T else np.zeros(0, bool)
    idx = np.arange(T)
    run_first = np.maximum.accumulate(np.where(run_start, idx, 0)) if T else idx
    grp_first = np.maximum.accumulate(np.where(gstart, idx, 0)) if T else idx
    rank = np.empty(T, np.float64)
    rank[order] = run_first - grp_first + 1
    return v - mean[g], v - mx[g], rank / Lrow


def standardizer(X_parts, train_masks, binary_eps=0.0):
    """Mean / standard deviation per column over the training tokens (float64 from the stored float16); binary columns (training values
    in {0, 1}) and constant columns keep (0, 1)."""
    n = 0
    s = np.zeros(X_parts[0].shape[1])
    ss = np.zeros(X_parts[0].shape[1])
    is01 = np.ones(X_parts[0].shape[1], bool)
    for X, m in zip(X_parts, train_masks):
        for a in range(0, len(X), 4_000_000):
            x = X[a:a + 4_000_000][m[a:a + 4_000_000]].astype(np.float64)
            n += len(x)
            s += x.sum(axis=0)
            ss += (x * x).sum(axis=0)
            is01 &= np.all((x == 0) | (x == 1), axis=0)
    mu = s / max(n, 1)
    sd = np.sqrt(np.maximum(ss / max(n, 1) - mu * mu, 0.0))
    keep = is01 | (sd <= binary_eps)
    mu = np.where(keep, 0.0, mu)
    sd = np.where(keep, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32), is01
