"""Learned pre-ranking of generated candidates before the forward scorers (A1, docs/experiments.md 2026-10-18 18:20 UTC).

One feature definition for the CV (scripts/prune_generated.py, cross-fitted) and the submission (the bundle's final model),
so that both prune the same way: per generated row M2, the generator's fields (parent rank and similarity, number of
parents, edit code, mass error, 1-based position in the generator's list), heavy atoms, and per query the M2 percentile,
the gap to the query's best M2 and the list size.
"""
import numpy as np
import pandas as pd

FEATURES = ["m2", "gen_rank", "gen_sim", "gen_parents", "gen_edit", "mass_ppm", "list_rank", "heavy_atoms", "m2_pct", "m2_gap", "n_list"]
CATEGORICAL = ["gen_edit"]


def add_relative_features(frame):
    """Adds m2_pct, m2_gap and n_list per qidx (in place); frame needs qidx, m2."""
    g = frame.groupby("qidx", sort=False)
    frame["m2_pct"] = g.m2.rank(pct=True)
    frame["m2_gap"] = frame.m2 - g.m2.transform("max")
    frame["n_list"] = g.qidx.transform("size").astype(np.float64)
    return frame


def feature_matrix(frame):
    return frame[FEATURES].astype(np.float64).to_numpy()


def prune_lists(gen_lists, booster, top):
    """The submission path: per molecule the generator's records (retrieval/generation.GenerationChannel.query order),
    scored by the pre-ranker (one booster, or a list whose mean is used: the CV's seeds); each list keeps its `top` best
    records in their original order."""
    rows = [{"qidx": i, "list_rank": pos, **{k: rec[k] for k in ("m2", "gen_rank", "gen_sim", "gen_parents", "gen_edit", "mass_ppm", "heavy_atoms")}}
            for i, records in enumerate(gen_lists) for pos, rec in enumerate(records, 1)]
    if not rows:
        return [list(r) for r in gen_lists]
    frame = add_relative_features(pd.DataFrame(rows))
    boosters = booster if isinstance(booster, (list, tuple)) else [booster]
    x = feature_matrix(frame)
    frame["score"] = np.mean([b.predict(x) for b in boosters], axis=0)
    frame["keep"] = frame.groupby("qidx", sort=False).score.rank(ascending=False, method="first") <= top
    keep = frame[frame.keep].groupby("qidx").list_rank.apply(lambda s: set(s.tolist())).to_dict()
    return [[rec for pos, rec in enumerate(records, 1) if pos in keep.get(i, ())] for i, records in enumerate(gen_lists)]
