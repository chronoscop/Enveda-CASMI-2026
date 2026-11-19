"""Listwise MLP ranker on the M3 ranker's own inputs (2026-10-21; a ranker group of final A since 2026-11-19).

Model: every feature is mapped to a normal score through its quantiles on a sample of the training rows (ties get the middle of their
probability mass; missing values 0 plus a missing flag for the columns that had missing values in training); a candidate is its
features and their differences to the best value in its query (the list context the trees see only through the rank / gap features);
a per-candidate MLP scores it; training minimises the softmax cross entropy of the query's answer among its candidates (listwise),
weighted by the query's training weight (scripts/train_nn_rankers.py).

At inference a saved model (save_model: the best epoch's weights, the quantile tables, the flagged columns, the feature order) scores
the rows of whole queries: NetRanker.predict_table(features, used), batches of QUERIES_PER_BATCH queries as in training's evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

GRID = 1025
QUERIES_PER_BATCH = 256
FORMAT = "casmi-listwise-mlp-1"


def quantile_tables(x, rows, sample, rng):
    """Per feature (edges [F, GRID], mids [F, GRID]): unique quantiles of a sample of the rows, each with the middle of its probability
    mass, padded with increasing edges past the maximum (constant mid) so that every row is strictly increasing."""
    sampled = x[np.sort(rng.choice(rows, size=min(sample, len(rows)), replace=False))]
    grid = np.linspace(0.0, 1.0, GRID)
    edges, mids = np.zeros((x.shape[1], GRID), np.float64), np.zeros((x.shape[1], GRID), np.float64)
    for j in range(x.shape[1]):
        v = sampled[:, j]
        v = v[np.isfinite(v)]
        if not len(v):
            v = np.zeros(1)
        q = np.quantile(v, grid)
        uq, first, counts = np.unique(q, return_index=True, return_counts=True)
        mid = (grid[first] + grid[first + counts - 1]) / 2
        pad = GRID - len(uq)
        edges[j] = np.concatenate([uq, uq[-1] + np.arange(1, pad + 1) * max(1.0, abs(uq[-1]))])
        mids[j] = np.concatenate([mid, np.full(pad, mid[-1])])
    return edges, mids


def normal_scores(x, edges, mids):
    """x [B, F] float32 (NaN = missing) -> (normal scores [B, F], missing flags [B, F])."""
    missing = ~torch.isfinite(x)
    xt = torch.where(missing, edges[:, :1].T.float(), x).T.contiguous().double()     # [F, B]
    i = torch.searchsorted(edges, xt).clamp(1, GRID - 1)
    x0, x1 = edges.gather(1, i - 1), edges.gather(1, i)
    y0, y1 = mids.gather(1, i - 1), mids.gather(1, i)
    t = ((xt - x0) / (x1 - x0)).clamp(0.0, 1.0)
    p = (y0 + t * (y1 - y0)).clamp(5e-4, 1 - 5e-4)
    z = torch.special.ndtri(p).T.float()
    return torch.where(missing, torch.zeros_like(z), z), missing.float()


class Scorer(nn.Module):
    """keep None: a candidate is z and z minus the query's best (the global inputs); keep = the query-level features (constant
    within a query): z minus the query's best, z minus the query's mean, and z of the kept features only (relative inputs)."""

    def __init__(self, n_in, hidden=512, dropout=0.1, keep=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden // 2, 1))
        self.relative = keep is not None
        self.register_buffer("keep", torch.as_tensor(keep if keep is not None else [], dtype=torch.long), persistent=False)

    def forward(self, z, flags, owner, n_queries):
        """z, flags [rows, F]; owner [rows] the query (0..n_queries-1) of each row -> scores [rows]."""
        top = torch.full((n_queries, z.shape[1]), float("-inf"), device=z.device).scatter_reduce(
            0, owner[:, None].expand(-1, z.shape[1]), z, reduce="amax")
        if not self.relative:
            return self.net(torch.cat([z, z - top[owner], flags], dim=1)).squeeze(1)
        count = torch.zeros(n_queries, device=z.device).index_add_(0, owner, torch.ones(len(owner), device=z.device))
        mean = torch.zeros((n_queries, z.shape[1]), device=z.device).index_add_(0, owner, z) / count[:, None]
        return self.net(torch.cat([z - top[owner], z - mean[owner], z[:, self.keep], flags], dim=1)).squeeze(1)


def save_model(path, state_dict, edges, mids, features, flag_columns, hidden, dropout, extra=None):
    """A trained model as one file: the weights (best epoch), the quantile tables, the feature order and the flagged columns."""
    torch.save({"format": FORMAT, "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
                "edges": torch.as_tensor(edges).detach().cpu().double(), "mids": torch.as_tensor(mids).detach().cpu().double(),
                "features": list(features), "flag_columns": [int(i) for i in flag_columns], "hidden": int(hidden),
                "dropout": float(dropout), "extra": extra or {}}, str(path))


class NetRanker:
    """A saved listwise MLP for inference. predict_table(features, used): the score of every row of a candidate table whose rows are
    grouped by query (contiguous qidx), in the table's row order; used must be the model's feature list."""

    def __init__(self, path, device=None):
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        blob = torch.load(str(path), map_location="cpu", weights_only=True)
        if blob.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} model")
        self.device = device
        self.features = list(blob["features"])
        self.flag_columns = torch.as_tensor(blob["flag_columns"], dtype=torch.long, device=device)
        self.edges, self.mids = blob["edges"].to(device), blob["mids"].to(device)
        self.model = Scorer(2 * len(self.features) + len(blob["flag_columns"]), blob["hidden"], blob["dropout"]).to(device)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.extra = blob.get("extra", {})

    @torch.no_grad()
    def predict_table(self, features, used):
        if list(used) != self.features:
            raise ValueError("the table's feature list is not the model's")
        x = features[list(used)].to_numpy(np.float32)
        q = features.qidx.to_numpy()
        if not len(q):
            return np.zeros(0, np.float32)
        starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        ends = np.r_[starts[1:], len(q)]
        if len(starts) != len(np.unique(q)):
            raise ValueError("rows of a query are not contiguous")
        out = []
        for s in range(0, len(starts), QUERIES_PER_BATCH):
            lo, hi = starts[s], ends[min(s + QUERIES_PER_BATCH, len(starts)) - 1]
            sizes = ends[s:s + QUERIES_PER_BATCH] - starts[s:s + QUERIES_PER_BATCH]
            owner = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes), device=self.device)
            z, flags = normal_scores(torch.as_tensor(x[lo:hi], device=self.device), self.edges, self.mids)
            out.append(self.model(z, flags[:, self.flag_columns], owner, len(sizes)).float().cpu().numpy())
        return np.concatenate(out)

    def predict(self, x):   # the LightGBM interface has no query structure: a network must be called through predict_table
        raise TypeError("NetRanker scores whole queries: use predict_table(features, used)")
