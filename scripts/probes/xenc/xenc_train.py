#!/usr/bin/env python
"""XENC P1, R20-c with XENC-U (R20 supplement 1): the matchers (S0r residual, S0 standalone; T1r attention) trained on folds 1-4 only.
Fold 0 is never read here.

XENC-U: every list row carries a pin flag (base/pins_f<k>.parquet, scripts/probes/xenc/xenc_pins.py: the candidate's structure was trained
by the fold's forward models, has visible reference spectra, is the restored A_x answer, or is in the instance's reference library). Pinned
rows keep their W1 position; the softmax runs over the movable rows only; lists whose answer is pinned leave training (every A and A_x list:
their answers are all pinned). The flag is a mask, never a matcher input.
Training population (R20-c): instances of folds 1-4 with a list (gate-out, listed), the answer in the list, w_hot > 0
(train_nn_rankers.py's rule; w_hot = the rankers' weights.parquet, checked bit for bit against runs/probes/hot_c/hot_C_s0/weights.parquet and
S_g7's copies), and (XENC-U) the answer movable; nested dev = the input tables' 'dev' column (component hash 10 %, the rankers' split):
train = not dev, early stopping on dev. The input tables' 'weight' column is not w_hot and is not read.
S0r: token MLP 59 -> 128 -> 64 -> 2 (input LayerNorm, SiLU, dropout .2) -> spectrum score = sum o1 + sum y o2 + MLP 13 -> 16 -> 1 (LP
scalars); e_c = mean over the candidate's used spectra (0 without one); logit = alpha a_c + e_c (alpha = softplus(rho) > 0, initialised
at the 1-D minimiser of the base-only weighted list cross entropy over the movable rows of the training lists, then learnt); weighted
listwise softmax cross entropy over the movable rows (weight w_hot); AdamW lr 1e-3, weight decay 1e-2 (not on rho), 64 lists per batch,
cosine over 30 epochs (per step, no warm-up), seed as given. Output layers start at zero, so the initial model is e = 0 exactly: "epoch 0"
(e = 0, alpha0) takes part in the selection by the lowest nested-dev weighted cross entropy; selected -> X = W1.
S0 standalone (report only): the same network, logit = e_c; late fusion z_K(W1) + w z_K(S0) over the movable rows (pinned rows fixed),
w in the registered grid by the nested dev's weighted RR@25 (ties: the smaller w).
Self-check (b), shuffled labels (R20-f; supplement 2 ruling 2): the answer of every population list replaced by a uniformly drawn movable
row; passes when the selected epoch improves the nested dev on epoch 0 by less than max(2 SE, 1e-3) (SE of the weighted mean of the
per-list paired differences, lists independent; the base-query-clustered SE is reported too).
Continuous token / scalar columns are standardised with the training tokens' mean and standard deviation; binary and constant columns
are kept.

    .venv/bin/python -I -B scripts/probes/xenc/xenc_train.py tables --export runs/probes/xenc/p1/export --out runs/probes/xenc/p1/models
    .venv/bin/python -I -B scripts/probes/xenc/xenc_train.py fit --arch s0 \
        --runs residual:0,residual:1,residual:2,standalone:0,residual:0:shuffle,residual:1:shuffle,residual:2:shuffle \
        --export runs/probes/xenc/p1/export --out runs/probes/xenc/p1/models [--device cuda] [--epochs 30]
"""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "32")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402
import xenc_feats as XF  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TRAIN_FOLDS = (1, 2, 3, 4)
W_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
HP = {"s0": {"lr": 1e-3, "wd": 1e-2, "batch": 64, "epochs": 30, "dropout": 0.2},
      "t1r": {"lr": 5e-4, "wd": 1e-2, "batch": 16, "epochs": 30, "dropout": 0.3, "d": 96, "peak_layers": 2, "heads": 4,
              "max_peak_tokens": 128, "miss_per_family": 8}}
TRAIN_POP_REG = {"total": 48636, "B": 15065, "B_pc": 16449, "C_gen": 9984, "A_x": 6622, "A": 516}     # R20-c (no mask)
TRAIN_POP_U = {"total": 41498, "B": 15065, "B_pc": 16449, "C_gen": 9984, "A_x": 0, "A": 0}           # XENC-U: A / A_x answers pinned
SELFCHECK_B_FLOOR = 1e-3


# ---------------------------------------------------------------------------------------------------------------------------------
def w_hot_table():
    """w_hot (qidx -> float64) of the rankers' weights.parquet; S_g7's copies must equal the registered check file bit for bit."""
    ref = pd.read_parquet(xc.W_HOT_REF)
    rec = {"reference": str(xc.W_HOT_REF), "reference_sha256": xc.sha256(xc.W_HOT_REF), "copies": {}}
    for g in ("hot_base", "hot_C"):
        for s in range(3):
            for root in (xc.TREE_RAM, xc.TREE_DISK):
                p = root / f"{g}_s{s}" / "weights.parquet"
                if p.is_file():
                    t = pd.read_parquet(p)
                    rec["copies"][str(p)] = bool(np.array_equal(t.qidx.to_numpy(), ref.qidx.to_numpy())
                                                 and np.array_equal(t.w_hot.to_numpy(), ref.w_hot.to_numpy()))
    if not rec["copies"] or not all(rec["copies"].values()):
        raise SystemExit(f"w_hot copies differ from {xc.W_HOT_REF}: {rec['copies']}")
    if len(ref) != 93348:
        raise SystemExit("weights.parquet: not 93,348 view instances")
    return ref.set_index("qidx").w_hot.astype(np.float64), rec


def dev_flags(k, qidx):
    """The 'dev' flag per instance of fold k from S_g5's input table (constant within an instance; checked)."""
    t = pq.read_table(str(xc.INPUT_DEV).format(k=k), columns=["qidx", "dev"]).to_pandas()
    g = t.groupby("qidx", sort=False).dev
    first, lo, hi = g.first(), g.min(), g.max()
    if not (lo == hi).all():
        raise SystemExit(f"fold {k}: dev not constant within an instance")
    f = first.reindex(qidx)
    if f.isna().any():
        raise SystemExit(f"fold {k}: instances without a dev flag")
    return f.to_numpy(bool)


def pins_record():
    """sha256 of base/pins.json (with its known answers passing) and of the per-fold pin files: the mask a model was trained / read with."""
    pj = xc.OUT / "base" / "pins.json"
    rec = xc.read_json(pj)
    if not rec.get("pass"):
        raise SystemExit("base/pins.json: the XENC-U known answers did not pass")
    files = {f"pins_f{k}.parquet": xc.sha256(xc.OUT / "base" / f"pins_f{k}.parquet") for k in range(5)}
    if files != rec["pins_sha256"]:
        raise SystemExit("pin files differ from base/pins.json's record")
    return {"pins_json_sha256": xc.sha256(pj), "pins_parquet_sha256": files}


class Data:
    """Lists of several folds concatenated (host arrays), with per-list contiguous ranges of rows, LP entries and tokens."""

    def __init__(self, folds, export_dir, build_tokens=True, w_hot=None, log=xc.log, inst_subset=None):
        from concurrent.futures import ThreadPoolExecutor
        n_thr = max(1, min(len(folds), int(os.environ.get("XENC_BUILD_THREADS", "4"))))
        with ThreadPoolExecutor(n_thr) as ex:          # numpy releases the GIL in the heavy steps; one fold per thread
            parts = list(ex.map(lambda k: XF.FoldInputs(k, export_dir, build_tokens=build_tokens, log=log, inst_subset=inst_subset), folds))
        self.parts = parts
        ri, li, ti = 0, 0, 0
        cols = {n: [] for n in ("fold", "qidx", "qidx_base", "view", "row0", "n_rows", "ans", "ans_pinned", "lp0", "n_lp", "tok0", "n_tok",
                                "part", "tok0_local")}
        rows = {n: [] for n in ("a", "pos", "w1", "inst", "lp0", "n_lp", "pinned")}
        lps = {n: [] for n in ("row", "tok0", "n_tok", "sc")}
        toks = {n: [] for n in ("lp", "y", "X")}
        for k, p in zip(folds, parts):
            I = p.n_inst
            cols["fold"].append(np.full(I, k))
            cols["qidx"].append(p.inst_qidx)
            cols["qidx_base"].append(p.inst_qidx_base)
            cols["view"].append(p.inst_view)
            cols["row0"].append(p.inst_row0 + ri)
            cols["n_rows"].append(p.inst_n_rows)
            cols["ans"].append(p.inst_ans)
            cols["ans_pinned"].append(p.inst_ans_pinned)
            first_lp = p.row_lp0[p.inst_row0]
            last_row = p.inst_row0 + p.inst_n_rows - 1
            n_lp_inst = p.row_lp0[last_row] + p.row_n_lp[last_row] - first_lp
            cols["lp0"].append(first_lp + li)
            cols["n_lp"].append(n_lp_inst)
            tok_first = np.where(n_lp_inst > 0, p.lp_tok0[np.minimum(first_lp, max(p.n_lp - 1, 0))] if p.n_lp else 0, 0)
            lp_last = first_lp + n_lp_inst - 1
            tok_end = np.where(n_lp_inst > 0, p.lp_tok0[np.maximum(lp_last, 0)] + p.lp_npk[np.maximum(lp_last, 0)], tok_first)
            cols["tok0"].append(tok_first + ti)
            cols["n_tok"].append(tok_end - tok_first)
            cols["part"].append(np.full(I, len(cols["part"])))
            cols["tok0_local"].append(tok_first)
            rows["a"].append(p.row_a)
            rows["pos"].append(p.row_pos)
            rows["w1"].append(p.row_w1)
            rows["inst"].append(p.inst_of_row + sum(len(c) for c in cols["qidx"][:-1]))
            rows["lp0"].append(p.row_lp0 + li)
            rows["n_lp"].append(p.row_n_lp)
            rows["pinned"].append(p.row_pinned)
            lps["row"].append(p.lp_row + ri)
            lps["tok0"].append(p.lp_tok0 + ti)
            lps["n_tok"].append(p.lp_npk)
            lps["sc"].append(p.lp_scalars)
            toks["lp"].append((p.tok_lp + li).astype(np.int64))
            toks["y"].append(p.tok_y)
            if build_tokens:
                toks["X"].append(p.X)
            ri, li, ti = ri + p.n_rows, li + p.n_lp, ti + p.n_tok
        self.inst = {n: np.concatenate(v) for n, v in cols.items()}
        self.rows = {n: np.concatenate(v) for n, v in rows.items()}
        self.lps = {n: np.concatenate(v) for n, v in lps.items()}
        self.tok_lp = np.concatenate(toks["lp"])
        self.tok_y = np.concatenate(toks["y"])
        self.Xs = toks["X"] if build_tokens else None          # one float16 token matrix per fold (never concatenated: memory)
        for p in parts:
            p.X = None
        n = len(self.inst["qidx"])
        self.n = n
        if w_hot is not None:
            w = w_hot.reindex(self.inst["qidx"]).to_numpy(np.float64)
            if np.isnan(w).any():
                raise SystemExit("lists without w_hot")
            self.w = w
        self.dev = np.concatenate([dev_flags(k, p.inst_qidx) for k, p in zip(folds, parts)])

    def population(self, xenc_u=True):
        """(train, dev) list masks: the answer in the list, w_hot > 0 and (XENC-U) the answer movable."""
        has = self.inst["ans"] >= 0
        if xenc_u:
            has = has & ~self.inst["ans_pinned"]
        pos_w = self.w > 0
        return has & pos_w & ~self.dev, has & pos_w & self.dev

    def batch(self, lists, labels=None, tokens=True):
        """Host arrays of a batch of lists: tokens (X float16, y, lp id), LP (scalars, row id), rows (a, list id, pinned / movable),
        answers (row ids); tokens=False: rows and answers only."""
        I = self.inst
        r0, nr = I["row0"][lists], I["n_rows"][lists]
        l0, nl = I["lp0"][lists], I["n_lp"][lists]
        t0, nt = I["tok0"][lists], I["n_tok"][lists]
        rb = np.cumsum(nr) - nr
        lb = np.cumsum(nl) - nl
        rows = np.concatenate([np.arange(a, a + b) for a, b in zip(r0, nr)])
        lpi = np.concatenate([np.arange(a, a + b) for a, b in zip(l0, nl)]) if nl.sum() else np.zeros(0, np.int64)
        if not tokens:
            nt = np.zeros_like(nt)
        toks_sl = [slice(a, a + b) for a, b in zip(t0, nt)]
        pt, tl0 = I["part"][lists], I["tok0_local"][lists]
        X = (np.concatenate([self.Xs[p][a:a + n] for p, a, n in zip(pt, tl0, nt)]) if self.Xs is not None and nt.sum()
             else np.zeros((0, XF.N_TOK), np.float16))
        y = np.concatenate([self.tok_y[s] for s in toks_sl]) if nt.sum() else np.zeros(0, np.float32)
        tlp = np.concatenate([self.tok_lp[s] - a + o for s, a, o in zip(toks_sl, l0, lb)]) if nt.sum() else np.zeros(0, np.int64)
        lp_row = (self.lps["row"][lpi] - np.repeat(r0, nl) + np.repeat(rb, nl)) if len(lpi) else np.zeros(0, np.int64)
        sc = self.lps["sc"][lpi]
        row_list = np.repeat(np.arange(len(lists)), nr)
        ans = (labels if labels is not None else I["ans"])[lists]
        pinned = self.rows["pinned"][rows]
        return {"X": X, "y": y, "tok_lp": tlp, "sc": sc, "lp_row": lp_row, "n_lp_row": self.rows["n_lp"][rows], "a": self.rows["a"][rows],
                "row_list": row_list, "ans_row": rb + ans, "w": self.w[lists] if hasattr(self, "w") else np.ones(len(lists)),
                "n_lists": len(lists), "n_rows": int(nr.sum()), "pos": self.rows["pos"][rows], "row0": rb, "nr": nr,
                "pinned": pinned, "mv": ~pinned}


# ---------------------------------------------------------------------------------------------------------------------------------
def make_s0(residual, rho0, dropout):
    import torch
    from torch import nn

    class S0(nn.Module):
        def __init__(self):
            super().__init__()
            self.residual = residual
            self.ln = nn.LayerNorm(XF.N_TOK)
            self.tok = nn.Sequential(nn.Linear(XF.N_TOK, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 64), nn.SiLU(),
                                     nn.Dropout(dropout), nn.Linear(64, 2))
            self.sc = nn.Sequential(nn.Linear(XF.N_SC, 16), nn.SiLU(), nn.Linear(16, 1))
            for m in (self.tok[-1], self.sc[-1]):          # e = 0 exactly at the start ("epoch 0")
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            self.rho = nn.Parameter(torch.tensor(float(rho0))) if residual else None

        def alpha(self):
            return torch.nn.functional.softplus(self.rho) if self.residual else None

        def e(self, X, y, tok_lp, sc, lp_row, n_lp_row, n_rows):
            o = self.tok(self.ln(X))
            n_lp = sc.shape[0]
            s = torch.zeros(n_lp, device=X.device, dtype=o.dtype).index_add_(0, tok_lp, o[:, 0] + y * o[:, 1])
            s = s + self.sc(sc).squeeze(1)
            e = torch.zeros(n_rows, device=X.device, dtype=s.dtype).index_add_(0, lp_row, s)
            return e / n_lp_row.clamp_min(1).to(e.dtype)

        def forward(self, X, y, tok_lp, sc, lp_row, n_lp_row, a, n_rows):
            e = self.e(X, y, tok_lp, sc, lp_row, n_lp_row, n_rows)
            return (self.alpha() * a + e if self.residual else e), e
    return S0()


def list_ce(logit, row_list, ans_row, w, n_lists, movable=None):
    """Weighted listwise softmax cross entropy: sum_l w_l (logsumexp over the list's movable rows - logit_ans) / sum_l w_l (and the
    per-list terms). movable None: every row; otherwise pinned rows are left out of the softmax (XENC-U; the answer must be movable)."""
    import torch
    z = logit if movable is None else logit.masked_fill(~movable, float("-inf"))
    m = torch.full((n_lists,), -torch.inf, device=logit.device, dtype=logit.dtype).scatter_reduce(0, row_list, z, reduce="amax")
    s = torch.zeros(n_lists, device=logit.device, dtype=logit.dtype).index_add_(0, row_list, torch.exp(z - m[row_list]))
    ce = m + torch.log(s) - logit[ans_row]
    return (w * ce).sum() / w.sum(), ce


def base_ce_np(a_rows, row_list, ans_row, w, alpha, movable=None):
    """Base-only weighted list cross entropy in float64 numpy over the movable rows (the self-check's independent computation)."""
    z = alpha * np.asarray(a_rows, np.float64)
    if movable is not None:
        z = np.where(movable, z, -np.inf)
    n = len(w)
    m = np.full(n, -np.inf)
    np.maximum.at(m, row_list, z)
    s = np.bincount(row_list, weights=np.exp(z - m[row_list]), minlength=n)
    ce = m + np.log(s) - z[ans_row]
    return float((w * ce).sum() / w.sum())


def alpha0_search(D, lists):
    """argmin over alpha > 0 of the base-only weighted list cross entropy (movable rows) on these lists (golden section on log alpha)."""
    b = D.batch(lists, tokens=False)
    f = lambda la: base_ce_np(b["a"], b["row_list"], b["ans_row"], b["w"], math.exp(la), b["mv"])  # noqa: E731
    lo, hi = math.log(1e-4), math.log(1e2)
    g = (math.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
        if hi - lo < 1e-10:
            break
    la = 0.5 * (lo + hi)
    return math.exp(la), f(la)


def alpha0_search_labels(D, lists, labels):
    b = D.batch(lists, labels, tokens=False)
    f = lambda la: base_ce_np(b["a"], b["row_list"], b["ans_row"], b["w"], math.exp(la), b["mv"])  # noqa: E731
    best = min(((f(la), la) for la in np.linspace(math.log(1e-4), math.log(1e2), 400)))
    return math.exp(best[1]), best[0]


def prefetched(D, chunks, labels=None):
    """D.batch of each chunk, the next one assembled in a thread while the current one is used (same order, same content)."""
    from concurrent.futures import ThreadPoolExecutor
    if not chunks:
        return
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(D.batch, chunks[0], labels)
        for i in range(len(chunks)):
            b = fut.result()
            if i + 1 < len(chunks):
                fut = ex.submit(D.batch, chunks[i + 1], labels)
            yield b


def to_dev(b, mu, sd, mus, sds, device):
    import torch
    X = torch.as_tensor(b["X"], device=device).float()
    X = (X - mu) / sd
    sc = (torch.as_tensor(b["sc"], device=device) - mus) / sds
    return {"X": X, "y": torch.as_tensor(b["y"], device=device), "tok_lp": torch.as_tensor(b["tok_lp"], device=device),
            "sc": sc, "lp_row": torch.as_tensor(b["lp_row"], device=device), "n_lp_row": torch.as_tensor(b["n_lp_row"], device=device),
            "a": torch.as_tensor(b["a"], device=device).float(), "row_list": torch.as_tensor(b["row_list"], device=device),
            "ans_row": torch.as_tensor(b["ans_row"], device=device), "w": torch.as_tensor(b["w"], device=device).float(),
            "mv": torch.as_tensor(b["mv"], device=device), "n_lists": b["n_lists"], "n_rows": b["n_rows"]}


def evaluate(model, D, lists, norm, device, labels=None, batch=256):
    """(weighted CE over these lists, per-row e, per-list CE) with the model in eval mode; the softmax over the movable rows."""
    import torch
    model.eval()
    num, den, es, ces = 0.0, 0.0, [], []
    with torch.no_grad():
        for b in prefetched(D, [lists[s:s + batch] for s in range(0, len(lists), batch)], labels):
            t = to_dev(b, *norm, device)
            logit, e = model(t["X"], t["y"], t["tok_lp"], t["sc"], t["lp_row"], t["n_lp_row"], t["a"], t["n_rows"])
            loss, ce = list_ce(logit, t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            num += float((t["w"] * ce).sum())
            den += float(t["w"].sum())
            es.append(e.cpu().numpy())
            ces.append(ce.double().cpu().numpy())
    return num / max(den, 1e-12), (np.concatenate(es) if es else np.zeros(0)), (np.concatenate(ces) if ces else np.zeros(0))


def zk(v, row_list, n):
    """z of v within each list (sample standard deviation; 0 when it is 0 or undefined)."""
    s = pd.DataFrame({"l": row_list, "v": v}).groupby("l").v
    mu, sd = s.transform("mean").to_numpy(), s.transform("std").to_numpy()
    ok = np.isfinite(sd) & (sd > 0)
    return np.where(ok, (v - mu) / np.where(ok, sd, 1.0), 0.0)


def reorder_positions(score, row_list, pos, pinned=None):
    """XENC-U: X's position of every row. Pinned rows keep their W1 position; the movable rows of each list take the list's movable
    positions in the order of descending score (ties: W1 position). pinned None: every row is movable (rows of a list hold positions
    1..n). With a score that is non-increasing in W1 position (e = 0: alpha a_c), every row keeps its position."""
    score = np.asarray(score, np.float64)
    pos = np.asarray(pos, np.int64)
    row_list = np.asarray(row_list)
    pinned = np.zeros(len(score), bool) if pinned is None else np.asarray(pinned, bool)
    new = pos.copy()
    mv = np.flatnonzero(~pinned)
    by_score = mv[np.lexsort((pos[mv], -score[mv], row_list[mv]))]
    by_pos = mv[np.lexsort((pos[mv], row_list[mv]))]
    new[by_score] = pos[by_pos]
    return new


def answer_pos(score, row_list, pos, ans_row, n, pinned=None):
    """1-based position of each list's answer row in X (reorder_positions; pinned rows fixed)."""
    return reorder_positions(score, row_list, pos, pinned)[ans_row]


def fusion_w(D, lists, e_rows):
    """Standalone S0's late-fusion weight on the nested dev: argmax_w weighted RR@25 of z_K(W1) + w z_K(S0), movable rows re-ordered,
    pinned rows fixed (ties: the smaller w)."""
    b = D.batch(lists, tokens=False)
    zw = b["a"]
    zs = zk(e_rows, b["row_list"], b["n_lists"])
    out = {}
    for w in W_GRID:
        r = answer_pos(zw + w * zs, b["row_list"], b["pos"], b["ans_row"], b["n_lists"], b["pinned"])
        rr = np.where(r <= 25, 1.0 / r, 0.0)
        out[w] = float((b["w"] * rr).sum() / b["w"].sum())
    best = max(out.values())
    w_sel = min(w for w, v in out.items() if v == best)
    return w_sel, out


def paired_dev(ce0, ce_sel, w, groups):
    """Weighted mean of the per-list paired differences (selected - epoch 0) and its SE: lists independent, and clustered by base query."""
    d = np.asarray(ce_sel, np.float64) - np.asarray(ce0, np.float64)
    W = float(w.sum())
    mean = float((w * d).sum() / W)
    r = w * (d - mean)
    se_ind = float(np.sqrt((r * r).sum()) / W)
    g = pd.factorize(groups)[0]
    gs = np.bincount(g, weights=r)
    se_cl = float(np.sqrt((gs * gs).sum()) / W)
    return {"mean_diff_selected_minus_epoch0": mean, "se_lists_independent": se_ind, "se_base_clustered": se_cl,
            "z_independent": mean / se_ind if se_ind > 0 else None, "lists": int(len(d)), "bases": int(g.max() + 1) if len(g) else 0}


def fit_one(D, train_l, dev_l, norm, mode, seed, device, epochs, log, labels=None):
    import torch
    hp = HP["s0"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    residual = mode == "residual"
    if residual:
        a0, ce0_train = alpha0_search(D, train_l) if labels is None else alpha0_search_labels(D, train_l, labels)
        rho0 = math.log(math.expm1(a0))
    else:
        a0, ce0_train, rho0 = None, None, 0.0
    model = make_s0(residual, rho0, hp["dropout"]).to(device)
    decay = [p for n, p in model.named_parameters() if n != "rho"]
    groups = [{"params": decay, "weight_decay": hp["wd"]}]
    if residual:
        groups.append({"params": [model.rho], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=hp["lr"])
    steps_per_epoch = math.ceil(len(train_l) / hp["batch"])
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total) / total)))
    dev0, e0, ce_dev0 = evaluate(model, D, dev_l, norm, device, labels)
    selfcheck = {"max_abs_e_at_start_dev": float(np.abs(e0).max()) if len(e0) else 0.0}
    bdev = D.batch(dev_l, labels, tokens=False)
    if residual:
        ref = base_ce_np(bdev["a"], bdev["row_list"], bdev["ans_row"], bdev["w"], a0, bdev["mv"])
        selfcheck.update({"dev_loss_model_at_start": dev0, "dev_loss_base_only_numpy": ref, "abs_diff": abs(dev0 - ref),
                          "pass": bool(abs(dev0 - ref) <= 1e-5 and selfcheck["max_abs_e_at_start_dev"] == 0.0)})
    else:
        ref = base_ce_np(np.zeros_like(bdev["a"]), bdev["row_list"], bdev["ans_row"], bdev["w"], 1.0, bdev["mv"])
        selfcheck.update({"dev_loss_model_at_start": dev0, "dev_loss_uniform_numpy": ref, "abs_diff": abs(dev0 - ref),
                          "pass": bool(abs(dev0 - ref) <= 1e-5 and selfcheck["max_abs_e_at_start_dev"] == 0.0)})
    if not bdev["mv"][bdev["ans_row"]].all():
        raise SystemExit("dev lists with a pinned answer")
    log(f"[{mode} seed {seed}{' shuffled labels' if labels is not None else ''}] alpha0 {a0}, epoch 0 dev {dev0:.6f}; self-check {selfcheck}")
    best, best_ep, best_state, best_ce = dev0, 0, copy.deepcopy(model.state_dict()), ce_dev0
    hist = [{"epoch": 0, "dev": dev0, "train": ce0_train, "alpha": a0}]
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_l)
        tl, tw = 0.0, 0.0
        t_ep = time.monotonic()
        for b in prefetched(D, [perm[s:s + hp["batch"]] for s in range(0, len(perm), hp["batch"])], labels):
            t = to_dev(b, *norm, device)
            logit, _ = model(t["X"], t["y"], t["tok_lp"], t["sc"], t["lp_row"], t["n_lp_row"], t["a"], t["n_rows"])
            loss, _ = list_ce(logit, t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * float(t["w"].sum())
            tw += float(t["w"].sum())
        dv, _, ce_dv = evaluate(model, D, dev_l, norm, device, labels)
        al = float(model.alpha().detach()) if residual else None
        hist.append({"epoch": ep, "dev": dv, "train": tl / max(tw, 1e-12), "alpha": al, "seconds": round(time.monotonic() - t_ep, 1)})
        if dv < best:
            best, best_ep, best_state, best_ce = dv, ep, copy.deepcopy(model.state_dict()), ce_dv
        log(f"[{mode} seed {seed}] epoch {ep}: train {tl / max(tw, 1e-12):.6f}, dev {dv:.6f}" + (f", alpha {al:.4f}" if residual else "")
            + f" ({hist[-1]['seconds']} s)")
    model.load_state_dict(best_state)
    paired = paired_dev(ce_dev0, best_ce, D.w[dev_l], D.inst["qidx_base"][dev_l])
    rec = {"alpha0": a0, "rho0": rho0, "train_ce_base_only_at_alpha0": ce0_train, "selected_epoch": best_ep, "selected_dev": best,
           "history": hist, "selfcheck": selfcheck, "alpha_selected": float(model.alpha().detach()) if residual else None,
           "dev_paired_selected_vs_epoch0": paired}
    if labels is not None:          # self-check (b), supplement 2 ruling 2
        improvement = dev0 - best
        bound = max(2.0 * paired["se_lists_independent"], SELFCHECK_B_FLOOR)
        rec["selfcheck_b_shuffled_labels"] = {"selected_epoch": best_ep, "improvement_on_epoch0": improvement, "bound_max_2se_1e-3": bound,
                                              "pass": bool(improvement < bound)}
    return model, rec


def norm_stats(D, train_l, device):
    import torch
    tmasks = [np.zeros(len(X), bool) for X in D.Xs]
    lmask = np.zeros(len(D.lps["row"]), bool)
    I = D.inst
    for i in train_l:
        tmasks[I["part"][i]][I["tok0_local"][i]:I["tok0_local"][i] + I["n_tok"][i]] = True
        lmask[I["lp0"][i]:I["lp0"][i] + I["n_lp"][i]] = True
    mu, sd, is01 = XF.standardizer(D.Xs, tmasks)
    mus, sds, is01s = XF.standardizer([D.lps["sc"]], [lmask])
    t = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
    return (t(mu), t(sd), t(mus), t(sds)), {"token_mean": mu.tolist(), "token_sd": sd.tolist(), "token_binary": is01.tolist(),
                                             "scalar_mean": mus.tolist(), "scalar_sd": sds.tolist(), "scalar_binary": is01s.tolist(),
                                             "train_tokens": int(sum(m.sum() for m in tmasks)), "train_lp": int(lmask.sum())}


def shuffled_labels(D, lists, seed):
    """Labels drawn at random within each list: the answer row index replaced by a uniformly drawn movable row of the same list."""
    rng = np.random.default_rng(1000 + seed)
    lab = D.inst["ans"].copy()
    I, pinned = D.inst, D.rows["pinned"]
    u = rng.random(len(lists))
    for j, i in enumerate(lists):
        r0, n = I["row0"][i], I["n_rows"][i]
        mv = np.flatnonzero(~pinned[r0:r0 + n])
        lab[i] = mv[min(int(u[j] * len(mv)), len(mv) - 1)]
    return lab


# ---------------------------------------------------------------------------------------------------------------------------------
def gpu_device(args, log):
    import torch
    if args.device != "cuda":
        return torch.device("cpu"), None
    from xenc_export import GpuGate
    gate = GpuGate(60.0)
    if not gate.acquire():
        log("GPU blocked for more than 60 min: training on the CPU")
        return torch.device("cpu"), None
    torch.cuda.set_per_process_memory_fraction(0.6)
    return torch.device("cuda"), gate


def check_inputs(export_dir):
    rec = {"base_json_sha256": xc.sha256(xc.OUT / "base" / "base.json")}
    if not xc.read_json(xc.OUT / "base" / "base.json")["pass"]:
        raise SystemExit("base.json does not pass")
    for k in range(5):
        p = Path(export_dir) / f"f{k}" / "SCORED.json"
        if not p.is_file():
            raise SystemExit(f"{p} missing")
        rec[f"f{k}_SCORED_sha256"] = xc.sha256(p)
    done = Path(export_dir) / "EXPORT_DONE"
    rec["EXPORT_DONE"] = done.read_text().strip() if done.is_file() else None
    rec["pins"] = pins_record()
    return rec


def pop_counts(D, mask):
    views = D.inst["view"]
    return {"total": int(mask.sum()), **{v: int((mask & (views == v)).sum()) for v in xc.VIEWS}}


def cmd_tables(args):
    """Population counts and input checks on folds 1-4 (no tokens): the registered population without the mask (48,636 lists) and the
    XENC-U population (the same minus every list whose answer is pinned: all A and A_x lists)."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w_hot, wrec = w_hot_table()
    D = Data(TRAIN_FOLDS, args.export, build_tokens=False, w_hot=w_hot)
    tr0, dv0 = D.population(xenc_u=False)
    tr, dv = D.population(xenc_u=True)
    got0, got = pop_counts(D, tr0 | dv0), pop_counts(D, tr | dv)
    rep = {"inputs": check_inputs(args.export), "w_hot": wrec, "lists": int(D.n), "with_answer": int((D.inst["ans"] >= 0).sum()),
           "population_no_mask": got0, "registered_no_mask": TRAIN_POP_REG, "population_no_mask_equal_registered": got0 == TRAIN_POP_REG,
           "population_xenc_u": got, "expected_xenc_u": TRAIN_POP_U, "population_xenc_u_equal_expected": got == TRAIN_POP_U,
           "train_lists": int(tr.sum()), "dev_lists": int(dv.sum()),
           "base_misranked_in_population": int(((tr | dv) & (D.inst["ans"] > 0)).sum()),
           "base_misranked_by_view": pop_counts(D, (tr | dv) & (D.inst["ans"] > 0)),
           "rows": int(len(D.rows["a"])), "rows_pinned": int(D.rows["pinned"].sum()), "lp": int(len(D.lps["row"])), "tokens": int(len(D.tok_y)),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    xc.write_json(out / "tables.json", rep)
    xc.log(f"tables: population without mask {got0} (registered equal: {rep['population_no_mask_equal_registered']}); XENC-U {got} "
           f"(expected equal: {rep['population_xenc_u_equal_expected']}); train {rep['train_lists']:,}, dev {rep['dev_lists']:,}; "
           f"tokens {rep['tokens']:,}")
    if not (rep["population_no_mask_equal_registered"] and rep["population_xenc_u_equal_expected"]):
        raise SystemExit(1)


def parse_runs(spec):
    out = []
    for r in spec.split(","):
        f = r.split(":")
        if f[0] not in ("residual", "standalone") or len(f) not in (2, 3) or (len(f) == 3 and f[2] != "shuffle"):
            raise SystemExit(f"run spec {r}: mode:seed[:shuffle]")
        out.append((f[0], int(f[1]), len(f) == 3))
    return out


def cmd_fit(args):
    import torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = xc.log
    inputs = check_inputs(args.export)
    w_hot, wrec = w_hot_table()
    runs = parse_runs(args.runs)
    todo = [(m, s, sh) for m, s, sh in runs if not (out / run_name(args, m, s, sh) / "DONE.json").is_file()]
    if not todo:
        log("all runs done")
        return
    t0 = time.monotonic()
    code_start = code_sha()
    D = Data(TRAIN_FOLDS, args.export, build_tokens=True, w_hot=w_hot)
    tr, dv = D.population()
    if pop_counts(D, tr | dv) != TRAIN_POP_U:
        raise SystemExit(f"XENC-U training population {pop_counts(D, tr | dv)} differs from {TRAIN_POP_U}")
    train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
    log(f"data: {D.n:,} lists ({len(train_l):,} train, {len(dev_l):,} dev; XENC-U), {len(D.tok_y):,} tokens; "
        f"{(time.monotonic() - t0) / 60:.1f} min; cgroup rss {xc.cgroup_gb()[0]:.1f} GB")
    device, gate = gpu_device(args, log)
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "32")))
    try:
        norm, norm_rec = norm_stats(D, train_l, device)
        for mode, seed, shuffle in todo:
            rd = out / run_name(args, mode, seed, shuffle)
            rd.mkdir(parents=True, exist_ok=True)
            labels = shuffled_labels(D, np.r_[train_l, dev_l], seed) if shuffle else None
            t1 = time.monotonic()
            model, rec = fit_one(D, train_l, dev_l, norm, mode, seed, device, args.epochs, log, labels)
            res = {"arch": "s0", "mode": mode, "seed": seed, "epochs": args.epochs, "hp": HP["s0"], "shuffle_labels": bool(shuffle),
                   "xenc_u": True, "device": str(device), "train_folds": list(TRAIN_FOLDS), "train_lists": int(len(train_l)),
                   "dev_lists": int(len(dev_l)), "population": pop_counts(D, tr | dv), "inputs": inputs, "w_hot": wrec, "norm": norm_rec, **rec,
                   "minutes": round((time.monotonic() - t1) / 60, 2), "torch_threads": torch.get_num_threads()}
            if mode == "standalone" and not shuffle:
                _, e_dev, _ = evaluate(model, D, dev_l, norm, device)
                w_sel, curve = fusion_w(D, dev_l, e_dev)
                res["fusion_w"] = w_sel
                res["fusion_curve_dev_rr25"] = {str(k): v for k, v in curve.items()}
                log(f"[standalone seed {seed}] late-fusion w on the nested dev: {w_sel} ({curve})")
            torch.save({"state_dict": model.state_dict(), "mode": mode, "arch": "s0", "seed": seed, "norm": norm_rec, "xenc_u": True,
                        "alpha": res.get("alpha_selected"), "fusion_w": res.get("fusion_w"), "token_names": XF.TOKEN_NAMES,
                        "scalar_names": XF.SCALAR_NAMES, "hp": HP["s0"], "pins": inputs["pins"]}, rd / "model.pt")
            res["model_sha256"] = xc.sha256(rd / "model.pt")
            res["code_sha256_at_start"] = code_start
            res["code_unchanged_since_start"] = code_sha() == code_start
            res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            xc.write_json(rd / "DONE.json", res)
            extra = f"; self-check (b) {res['selfcheck_b_shuffled_labels']}" if shuffle else ""
            log(f"[{mode} seed {seed}{' shuffled' if shuffle else ''}] selected epoch {rec['selected_epoch']} (dev {rec['selected_dev']:.6f}); "
                f"{res['minutes']} min{extra}")
    finally:
        if gate is not None:
            gate.release()


def code_sha():
    return {f: xc.sha256(xc.HERE / f) for f in ("xenc_train.py", "xenc_feats.py", "xc.py", "xenc_pins.py")}


def run_name(args, mode, seed, shuffle=False):
    base = {"residual": "s0r", "standalone": "s0_standalone"}[mode]
    return f"{base}_seed{seed}" + ("_shufflelabels" if shuffle else "") + (f"_ep{args.epochs}" if args.epochs != HP["s0"]["epochs"] else "")


# ---------------------------------------------------------------------------------------------------------------------------------
def load_model(path, device):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["arch"] != "s0":
        raise SystemExit(f"{path}: arch {ck['arch']}")
    model = make_s0(ck["mode"] == "residual", 0.0, ck["hp"]["dropout"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    n = ck["norm"]
    t = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)  # noqa: E731
    return model, (t(n["token_mean"]), t(n["token_sd"]), t(n["scalar_mean"]), t(n["scalar_sd"])), ck


def predict_rows(model, norm, D, lists, device, batch=256):
    """(logit, e) per row of these lists in their row order (eval mode, float32)."""
    import torch
    lo, es = [], []
    with torch.no_grad():
        for s in range(0, len(lists), batch):
            b = D.batch(lists[s:s + batch])
            t = to_dev(b, *norm, device)
            logit, e = model(t["X"], t["y"], t["tok_lp"], t["sc"], t["lp_row"], t["n_lp_row"], t["a"], t["n_rows"])
            lo.append(logit.double().cpu().numpy())
            es.append(e.double().cpu().numpy())
    return np.concatenate(lo), np.concatenate(es)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("tables", "fit"))
    ap.add_argument("--export", default=str(xc.OUT / "export"))
    ap.add_argument("--out", default=str(xc.OUT / "models"))
    ap.add_argument("--arch", default="s0", choices=("s0",))
    ap.add_argument("--runs", default="residual:0", help="comma-separated mode:seed[:shuffle] (shuffle = the shuffled-label self-check)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=HP["s0"]["epochs"])
    args = ap.parse_args()
    if args.stage == "tables":
        cmd_tables(args)
    else:
        cmd_fit(args)


if __name__ == "__main__":
    main()
