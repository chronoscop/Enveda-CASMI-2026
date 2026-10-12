#!/usr/bin/env python
"""Probe: does averaging the log-likelihoods of several forward models (seeds / recipes) improve PubChem-list retrieval?

    python scripts/probes/forward_ensemble.py runs/fwd_<A> runs/fwd_<B> [runs/fwd_<C> ...] [--items runs/probes/fwd_epochs/items.pkl]

Same queries and scorer as scripts/probes/forward_epochs.py (its cached items: fold-0 B queries per maxT band and E twins,
every listed PubChem candidate). Each run's best.pt scores the candidates; reported per band: MRR@25 of the answer by each
model's ll, by the mean ll of every pair and of all models, and the paired difference of each ensemble from the first
model with a bootstrap 95% CI over queries. Writes runs/probes/forward_ensemble.md.
"""
import argparse
from itertools import combinations
from pathlib import Path
import pickle

import numpy as np
import torch

from casmi.models.forward import ForwardScorer, load_forward
from casmi.ranker.features import FWD_LL_FLOOR

BANDS = ["B <0.5", "B 0.5-0.7", "B >=0.7", "E"]


def scores_of(run, items, device, group=16):
    model, vocab = load_forward(run, device)
    scorer = ForwardScorer(model.float(), vocab, device)
    graphs, formula, queries = items["graphs"], items["formula"], items["queries"]
    out = []
    for g in range(0, len(queries), group):
        part = queries[g:g + group]
        batch = [([graphs[i] for i in q["pos"]], [formula[i] for i in q["pos"]], q["spectra"]) for q in part]
        out += [np.where(np.isfinite(ll), ll, FWD_LL_FLOOR) for ll, _ in scorer.score_many(batch)]
    del model, scorer
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--items", default="runs/probes/fwd_epochs/items.pkl")
    args = parser.parse_args()
    device = torch.device("cuda")
    items = pickle.loads(Path(args.items).read_bytes())
    queries = items["queries"]
    band = np.array([q["band"] for q in queries])
    names = [Path(r).name for r in args.runs]
    ll = {n: scores_of(r, items, device) for n, r in zip(names, args.runs)}

    def rr(members):
        out = np.zeros(len(queries))
        for i, q in enumerate(queries):
            s = np.mean([ll[m][i] for m in members], axis=0)
            rank = 1 + int((s > s[q["answer"]]).sum())
            out[i] = 1.0 / rank if rank <= 25 else 0.0
        return out

    combos = [(n,) for n in names] + [c for k in range(2, len(names) + 1) for c in combinations(names, k)]
    values = {c: rr(c) for c in combos}
    base = values[(names[0],)]
    boot = np.random.default_rng(0)
    lines = ["# Forward-model ensembles on PubChem lists (mean ll) — " + ", ".join(names), "",
             "MRR@25 of the answer within its list; in brackets the paired difference from the first model (bootstrap 95% CI over queries).", "",
             "| models | " + " | ".join(f"{b} (n {int((band == b).sum())})" for b in BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for c in combos:
        cells = []
        for b in BANDS:
            sel = band == b
            d = (values[c] - base)[sel]
            ci = np.quantile(d[boot.integers(0, len(d), (2000, len(d)))].mean(axis=1), [0.025, 0.975])
            cells.append(f"{values[c][sel].mean():.3f}" + ("" if c == (names[0],) else f" ({d.mean():+.3f}, {ci[0]:+.3f}..{ci[1]:+.3f})"))
        lines.append("| " + " + ".join(n[-9:] for n in c) + " | " + " | ".join(cells) + " |")
    Path("runs/probes/forward_ensemble.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
