"""POPKEY shared code: official / alias / new popularity counts per candidate row, the popularity features from them, and the CPU
inference of the listwise networks on a feature matrix.

Counts (step0.py's rule): counts_off = the table's counts of the official key; counts_alias = those of the alias key (alias_keys.py:
COCONUT form for pool rows, the CID's own key for PubChem rows, none for training-only pool rows and generated rows);
counts_new = element-wise max. Per row as train_m3: generated rows carry no counts, in a C_gen twin the rows of the answer's
component carry none. Features: casmi.ranker.features.add_popularity_features on the rows of one fold (the dumps' grouping).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))      # this checkout's package
from casmi.chem.popularity import Popularity  # noqa: E402
from casmi.ranker.features import add_popularity_features  # noqa: E402

OUT = ROOT / "runs/probes/popkey"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
POP = ROOT / "artifacts/pubchem_popularity/c1d1429c293bbf9a"
SPLIT = ROOT / "artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
GEN3 = ROOT / "runs/gen_20261020T084817Z"          # the low branch's generation run
GEN15 = ROOT / "runs/gen_20261015T043315Z"         # the high branch V's
COMP = ROOT / "artifacts/cv/b61da58a34ee356e/structures.parquet"
POPF = ["pop_syn", "pop_pmid", "pop_gap", "pop_rank", "pop_rank_src", "pop_src", "pop_vbio", "pop_vend", "pop_lit", "pop_db", "pop_scr"]
M2F = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]


class ExtCounts:
    """Official and new counts per extended pool id (pool, PubChem, then the given generation run's structures)."""

    def __init__(self, gen_run, rule="main"):
        ap = pd.read_parquet(OUT / "alias_pool.parquet")
        pc = pd.read_parquet(OUT / "alias_pc.parquet")
        gen = pd.read_parquet(Path(gen_run) / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id")
        if not (gen.gen_id.to_numpy() == np.arange(len(gen))).all():
            raise SystemExit("gen ids are not positions")
        self.n_pool, self.n_pc, self.n_gen = len(ap), len(pc), len(gen)
        self.keys = np.concatenate([ap.official_key.to_numpy(object), pc.official_key.to_numpy(object), gen.official_key.to_numpy(object)])
        alias_pool = (ap.coco_key if rule == "main" else ap.rep_key).to_numpy(object)
        known = self.n_pool + self.n_pc
        alias = np.concatenate([alias_pool, pc.alias_key.to_numpy(object)])
        alias = np.where(alias == self.keys[:known], "", alias)
        pop = Popularity(POP, SPLIT)
        self.off = pop.lookup(self.keys[:known])
        al = np.zeros_like(self.off)
        has = alias != ""
        al[has] = pop.lookup(alias[has])
        self.new = np.maximum(self.off, al)

    def ext_ids(self, source, ident):
        source = np.asarray(source)
        off = np.where(source == 0, 0, np.where(source == 1, self.n_pool, self.n_pool + self.n_pc))
        return np.asarray(ident, np.int64) + off

    def row_counts(self, ext, qidx, res):
        """(counts_off, counts_new) [rows, 11] for rows (extended ids, their qidx), generated rows and C_gen-hidden rows 0."""
        comp = pd.read_parquet(COMP, columns=["official_key", "component_id"]).drop_duplicates("official_key").set_index("official_key").component_id
        by_q = res.set_index("qidx")
        row_comp = comp.reindex(self.keys[ext]).to_numpy(object)
        hidden = (by_q.view.reindex(qidx).to_numpy(object) == "C_gen") & (row_comp == by_q.component_id.reindex(qidx).to_numpy(object))
        known = ext < self.n_pool + self.n_pc
        out = []
        for src in (self.off, self.new):
            c = np.zeros((len(ext), src.shape[1]), src.dtype)
            c[known] = src[ext[known]]
            c[hidden] = 0
            out.append(c)
        return out[0], out[1], int(hidden.sum())


def pop_features(qidx, pubchem, generated, counts):
    """The 11 popularity features of the dumps (POPF order) from counts, on rows grouped as given (one fold's rows)."""
    g = pd.DataFrame({"qidx": np.asarray(qidx), "pubchem": np.asarray(pubchem), "generated": np.asarray(generated)})
    add_popularity_features(g, counts)
    return np.stack([g[c].to_numpy(np.float32) for c in POPF], axis=1)


def net_predict(net, x, q):
    """casmi.ranker.nn.NetRanker.predict_table on a float32 matrix x (columns in net.features order) with query ids q (contiguous)."""
    import torch
    from casmi.ranker.nn import QUERIES_PER_BATCH, normal_scores
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(q)]
    if len(starts) != len(np.unique(q)):
        raise ValueError("rows of a query are not contiguous")
    out = []
    with torch.no_grad():
        for s in range(0, len(starts), QUERIES_PER_BATCH):
            lo, hi = starts[s], ends[min(s + QUERIES_PER_BATCH, len(starts)) - 1]
            sizes = ends[s:s + QUERIES_PER_BATCH] - starts[s:s + QUERIES_PER_BATCH]
            owner = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes), device=net.device)
            z, flags = normal_scores(torch.as_tensor(x[lo:hi], device=net.device), net.edges, net.mids)
            out.append(net.model(z, flags[:, net.flag_columns], owner, len(sizes)).float().cpu().numpy())
    return np.concatenate(out)
