#!/usr/bin/env python
"""Gate (i) of the FragForward isomer fine-tune (docs/fable_review_2026-10-12.md section 32 and its addendum): pairwise accuracy
on held-out same-scaffold isomer pairs of one CV fold. A = a structure with library spectra but none among the fold's training
rows (train_m2.fold_rows: the forward models train on a subset of them); B = a pool structure with the same formula and Murcko
scaffold (artifacts/pool_scaffolds/), also outside the training rows and on the EVALUATION side of the decoy split (official-key
hash; the fine-tune draws its decoys from the other side), so the fine-tune never saw B. A spectrum a of A (positive mode,
singly charged adducts the scorer knows) wins when the model's ll(a | A) > ll(a | B) (ties half). Reported by instrument family
and by whether A's scaffold occurs among the training structures ("seen"). Models: FragForward runs (best.pt) given in order.

    python scripts/probes/isomer_pairs_eval.py --fold 0 --models runs/ffwd_<base>[,runs/ffwd_<tuned>,...] [--pairs 3000]

Writes runs/probes/isomer_pairs_fold<k>.md (and appends one table per call).
"""
import argparse
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.assets import read_json
from casmi.chem.fragments import fragment_sets
from casmi.models.fragforward import FragForwardScorer, load_fragforward
from casmi.cv.isomer_split import eval_side
from train_m2 import dev_components, fold_rows

M1_RUN = "runs/m1_20261011T042236Z"
def held_out_pairs(fold, n_pairs, seed=0):
    """(pairs frame: a_pool, b_pool, row (library row of a spectrum of A), seen, instrument), dirs, pool)."""
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct_n", "adduct", "ionization_mode", "instrument_family"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "output_smiles"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    m2_config = read_json(Path(read_json(Path("runs/m3_20261015T190122Z") / "config.json")["m2_run"]) / "config.json")
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(np.load(Path(m2_config["binned_dir"]) / "indptr.npy")) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    _, train_rows = fold_rows(dirs, structures, usable, dev_components(meta, structures), fold)
    trained = np.zeros(len(pool), bool)
    trained[lib_pool[train_rows]] = True
    scaf = pd.read_parquet(paths.repo_root() / "artifacts" / "pool_scaffolds" / f"{dirs['pool'].name}.parquet").scaffold.to_numpy()
    seen_scaffolds = set(scaf[trained]) - {None}
    side = eval_side(pool.official_key.to_numpy())
    has_spectra = np.zeros(len(pool), bool)
    has_spectra[lib_pool[usable]] = True
    a_cand = np.flatnonzero(has_spectra & ~trained)
    b_ok = ~trained & side
    groups = pd.DataFrame({"pool_id": np.flatnonzero(b_ok), "formula": pool.formula.to_numpy()[b_ok], "scaffold": scaf[b_ok]})
    groups = groups[groups.scaffold.notna() & (groups.scaffold != "")]
    by_key = groups.groupby(["formula", "scaffold"]).pool_id.apply(np.asarray)
    rows_of = pd.Series(np.flatnonzero(usable & (meta.ionization_mode.to_numpy() == "positive")))
    rows_of = rows_of.groupby(lib_pool[rows_of.to_numpy()]).apply(np.asarray)
    rng = np.random.default_rng(seed)
    out = []
    for a in rng.permutation(a_cand):
        f, s = pool.formula.to_numpy()[a], scaf[a]
        if s in (None, "") or (f, s) not in by_key.index or a not in rows_of.index:
            continue
        others = by_key[(f, s)]
        others = others[others != a]
        if not len(others):
            continue
        rows = rows_of[a]
        out.append((a, int(others[rng.integers(len(others))]), int(rows[rng.integers(len(rows))]), s in seen_scaffolds))
        if len(out) >= n_pairs:
            break
    pairs = pd.DataFrame(out, columns=["a_pool", "b_pool", "row", "seen"])
    pairs["instrument"] = meta.instrument_family.to_numpy()[pairs.row.to_numpy()]
    return pairs, dirs, pool


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--models", required=True)
    parser.add_argument("--pairs", type=int, default=3000)
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    started = time.monotonic()
    pairs, dirs, pool = held_out_pairs(args.fold, args.pairs)
    print(f"fold {args.fold}: {len(pairs):,} pairs (seen scaffold {pairs.seen.mean():.2f}); {(time.monotonic() - started) / 60:.1f} min", flush=True)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    m2_run = Path(read_json(Path("runs/m3_20261015T190122Z") / "config.json")["m2_run"])
    cond_all = np.load(Path(read_json(m2_run / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:
        graphs = pickle.load(handle)
    smiles, formula = pool.output_smiles.to_numpy(), pool.formula.to_numpy()
    need = np.unique(np.concatenate([pairs.a_pool.to_numpy(), pairs.b_pool.to_numpy()]))
    frag = {int(i): fragment_sets(smiles[i]) for i in need}
    items = []
    for r in pairs.itertuples(index=False):
        a, b = int(lib["offsets"][r.row]), int(lib["offsets"][r.row + 1])
        spectrum = (np.asarray(lib["mz"][a:b]), np.asarray(lib["intensity"][a:b]), float(meta.precursor_mz.iat[r.row]),
                    str(meta.adduct.iat[r.row]), np.asarray(cond_all[r.row]))
        items.append(([(graphs[r.a_pool], frag[r.a_pool]), (graphs[r.b_pool], frag[r.b_pool])], [formula[r.a_pool], formula[r.b_pool]], [spectrum]))
    del graphs
    device = torch.device("cuda")
    rng = np.random.default_rng(0)
    lines = [f"## fold {args.fold}: {len(pairs):,} held-out same-scaffold pairs ({', '.join(Path(m).name for m in args.models.split(','))})", "",
             "| model | subset | pairs | pairwise accuracy (95% CI) |", "|---|---|---:|---|"]
    for run in args.models.split(","):
        scorer = FragForwardScorer(load_fragforward(run, device), device)
        ll = []
        for s in range(0, len(items), 256):
            ll += [x[0] for x in scorer.score_many(items[s:s + 256])]
        ll = np.array(ll)
        win = np.where(ll[:, 0] > ll[:, 1], 1.0, np.where(ll[:, 0] == ll[:, 1], 0.5, 0.0))
        for name, m in (("all", np.ones(len(pairs), bool)), ("scaffold seen", pairs.seen.to_numpy()), ("scaffold unseen", ~pairs.seen.to_numpy()),
                        ("timsTOF", pairs.instrument.eq("timstof").to_numpy()), ("other instruments", ~pairs.instrument.eq("timstof").to_numpy())):
            if m.sum() < 20:
                continue
            idx = rng.integers(0, m.sum(), (args.reps, m.sum()))
            boot = win[m][idx].mean(axis=1)
            lines.append(f"| {Path(run).name} | {name} | {int(m.sum()):,} | {win[m].mean():.3f} ({np.quantile(boot, 0.025):.3f}..{np.quantile(boot, 0.975):.3f}) |")
        print("\n".join(lines[-5:]), flush=True)
    out = paths.repo_root() / "runs" / "probes" / f"isomer_pairs_fold{args.fold}.md"
    with open(out, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n\n")
    print(f"-> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
