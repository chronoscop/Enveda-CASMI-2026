#!/usr/bin/env python
"""Probe: would picking the most popular structures of the PubChem window in pass 1 bring more answers onto the list?

    python scripts/probes/pubchem_popularity_recall.py [--per-band 150] [--workers 6]

B queries of the PubChem CV run with the forward pass-1 picks (runs/pcx_20261010T195646Z: top 100 s_m2 ∪ top 100 s_g ∪
top 50 s_f) whose answer is among the window's structures, sampled per answer-density band. Every distinct structure of
the window (pass 1's stereo-free SMILES deduplication) gets the popularity score of the M3 features, log1p(n_sid) +
log1p(n_syn), with the counts of its index rows' CIDs (scripts/build_index_popularity.py; maximum over the rows merged into
the structure). Reported per band and test-proxy weighted (band share × in-window share): recall of the current rule, of
the current rule plus the top k by popularity, and the answer's popularity rank.
Writes runs/probes/pubchem_popularity_recall.md.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi.assets import available_cpus, read_json
from casmi.chem.structures import limit_child_threads
from casmi.retrieval.rank import neutral_mass

PCX = "runs/pcx_20261010T195646Z"
M1_RUN = "runs/m1_20261008T190411Z"
POP = "artifacts/pubchem_index_popularity/8b181373709bfcbe"
BANDS = [0.0, 0.4, 0.5, 0.6, 0.7, 1.01]
LABELS = ["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">=0.7"]
TEST_PROXY_SHARE = {"<0.4": 0.246, "0.4-0.5": 0.204, "0.5-0.6": 0.188, "0.6-0.7": 0.140, ">=0.7": 0.222}
_W = {}


def _init(index_dir, channel_config):
    from casmi.chem.pubchem_reader import PubChemBlocks
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    _W["channel"] = PubChemChannel(PubChemBlocks(index_dir), **{k: v for k, v in channel_config.items() if k in ("k_m2", "k_g", "ppm", "max_window")})
    _W["pop"] = np.load(Path(POP) / "counts.npy", mmap_mode="r")


def _rank(task):
    """(qidx, number of distinct structures, popularity rank of the answer or 0)."""
    from rdkit import Chem
    from casmi.retrieval.pubchem_channel import stereo_free_smiles
    qidx, masses, answer_smiles = task
    channel = _W["channel"]
    rows, _ = channel.window(masses)
    target = stereo_free_smiles(answer_smiles)
    best = {}
    for row, s in zip(np.asarray(rows).tolist(), channel.index.smiles(rows)):
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        c = _W["pop"][row]
        score = float(np.log1p(c[0]) + np.log1p(c[1]))
        if key not in best:
            best[key] = [score, len(best)]
        elif score > best[key][0]:
            best[key][0] = score
    if target not in best:
        return qidx, len(best), 0
    s, first = best[target]
    above = sum(1 for v, f in best.values() if v > s or (v == s and f < first))
    return qidx, len(best), above + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=150)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    pcx = read_json(Path(PCX) / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    pool_smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx").maxT
    q = pd.read_parquet(Path(PCX) / "queries.parquet")
    q = q[q.view.eq("B")].copy()
    q["band"] = pd.cut(density.reindex(q.qidx).to_numpy(), BANDS, right=False, labels=LABELS)
    in_window = q.groupby("band", observed=True).answer_rank_m2.apply(lambda r: float((r > 0).mean()))
    eligible = q[q.answer_rank_m2 > 0]
    sample = eligible.groupby("band", observed=True, group_keys=False)[eligible.columns].apply(
        lambda g: g.sample(min(args.per_band, len(g)), random_state=0)).sort_values("mass")
    tasks = [(int(r.qidx), [neutral_mass(precursor[i], adduct[i])[0] for i in np.asarray(cv_rows[r.query_id], np.int64)],
              pool_smiles[int(r.answer_pool_id)]) for r in sample.itertuples(index=False)]
    limit_child_threads()
    out = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 2),
                                                mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(pcx["index_dir"], pcx["channel"])) as ex:
        for res in ex.map(_rank, tasks, chunksize=4):
            out.append(res)
    res = pd.DataFrame(out, columns=["qidx", "n", "rank_pop"]).merge(sample[["qidx", "band", "answer_rank_m2", "answer_rank_g",
                                                                          "answer_rank_f", "answer_list_rank"]], on="qidx")
    r_m2, r_g, r_f = res.answer_rank_m2.to_numpy(), res.answer_rank_g.to_numpy(), res.answer_rank_f.to_numpy()
    now = ((r_m2 > 0) & (r_m2 <= 100)) | ((r_g > 0) & (r_g <= 100)) | ((r_f > 0) & (r_f <= 50))
    rp = res.rank_pop.to_numpy()
    rules = {"now (m2≤100 ∪ g≤100 ∪ f≤50)": now}
    for k in (25, 50, 100):
        rules[f"now ∪ pop≤{k}"] = now | ((rp > 0) & (rp <= k))
    lines = [f"# PubChem pass-1 recall with popularity picks — {PCX}", "",
             f"{len(res):,} sampled B queries (answer among the window's structures); popularity score log1p(n_sid) + log1p(n_syn) "
             f"per structure (max over its index rows). Answers found by stereo-free SMILES: {float((rp > 0).mean()):.3f}.", "",
             "| band | n | in-window share | median popularity rank | " + " | ".join(rules) + " |",
             "|---|---:|---:|---:|" + "---:|" * len(rules)]
    weighted = {name: 0.0 for name in rules}
    for band in LABELS:
        m = (res.band == band).to_numpy()
        if not m.any():
            continue
        cells = [band, f"{int(m.sum())}", f"{in_window.get(band, float('nan')):.3f}", f"{np.median(rp[m][rp[m] > 0]) if (rp[m] > 0).any() else 0:.0f}"]
        for name, sel in rules.items():
            share = float(sel[m].mean())
            weighted[name] += TEST_PROXY_SHARE[band] * in_window.get(band, 0.0) * share
            cells.append(f"{share:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Test-proxy weighted recall (band share × in-window share × selected share; pass-1 rule, before pass-2 identity matching):", ""]
    lines += [f"- {name}: {value:.3f}" for name, value in weighted.items()]
    missed = ~now & (rp > 0)
    lines += ["", f"Answers missed by the current rule: {int(missed.sum())}; their popularity rank median "
              f"{np.median(rp[missed]) if missed.any() else 0:.0f}; within the top 50 by popularity: {float((rp[missed] <= 50).mean()) if missed.any() else 0:.3f}.",
              "", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    Path("runs/probes").mkdir(parents=True, exist_ok=True)
    Path("runs/probes/pubchem_popularity_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
