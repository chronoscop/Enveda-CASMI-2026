#!/usr/bin/env python
"""Two-edit reach of the class-3 answers the generation misses (2026-10-24 premise; docs/experiments.md): for C_gen view instances of an M3
run whose answer is not among the candidates, is the answer one edit (missed by pruning or budget) or two edits away from the generation's
top --parents parents (runs/prank_*/parents.parquet of the generation run)?

Two edits by meeting in the middle: the answer's one-edit products under the edit set (chem/edits.py; the set holds most edits with their
inverses, so these are the answer's possible intermediates) against every parent's one-edit products whose mass matches one of those
intermediates; a shared structure (InChIKey first block of the product as made; the official tautomer key would merge a few more) is a two-edit
path. Instances split by the answer's PubChem deposit count (0 = the test-like novel class 3, from artifacts/pubchem_popularity).

    python scripts/probes/two_edit_reach.py [--m3-run runs/m3_20261022T122216Z] [--sample 150] [--parents 100]

Writes runs/probes/two_edit_reach.md.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402

TOL = 0.003


def key_of(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    k = Chem.MolToInchiKey(m)
    return k[:14] if k else None


def stereo_free(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def products(smiles, edits):
    """InChIKey first block -> edit delta of the one-edit products (on the stereo-free SMILES, as the generation channel edits)."""
    from casmi.chem.edits import apply
    smiles = stereo_free(smiles)
    out = {}
    for e in edits:
        for p in apply(smiles, e, max_products=200):
            k = key_of(p)
            if k:
                out[k] = e.delta
    return out


def main():
    from rdkit import RDLogger
    from casmi.chem.edits import EDIT_SETS
    from casmi.chem.popularity import Popularity
    RDLogger.DisableLog("rdApp.*")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261022T122216Z")
    parser.add_argument("--sample", type=int, default=150)
    parser.add_argument("--parents", type=int, default=100)
    parser.add_argument("--edit-set", type=int, default=3)
    parser.add_argument("--popularity", default="artifacts/pubchem_popularity/c1d1429c293bbf9a")
    args = parser.parse_args()
    started = time.monotonic()
    run = Path(args.m3_run)
    config = json.loads((run / "config.json").read_text())
    gen_config = json.loads((Path(config["generated"]["run"]) / "config.json").read_text())
    parents = pd.read_parquet(Path(gen_config["parents"]) / "parents.parquet", columns=["qidx", "pool_id", "rank"])
    parents = parents[parents["rank"] <= args.parents]
    by_q = parents.groupby("qidx").pool_id.apply(list)
    pool_dir = Path(json.loads((Path(config["m1_run"]) / "stage1.json").read_text())["dirs"]["pool"])
    pool = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "qidx_base", "view", "pc_only", "official_key", "answer_pool_id", "rank_m3"])
    miss = res[(res.view == "C_gen") & ~res.pc_only.astype(bool) & (res.rank_m3 < 1) & (res.answer_pool_id >= 0)].drop_duplicates("official_key")
    counts = Popularity(args.popularity).lookup(miss.official_key.to_numpy(dtype=object))[:, 0]
    miss = miss.assign(records=counts)
    rng = np.random.default_rng(0)
    edits = EDIT_SETS[args.edit_set]
    lines = [f"# Two-edit reach of the C_gen answers the generation misses ({run.name}; top {args.parents} parents, edit set {args.edit_set})", "",
             f"Missed C_gen answers (distinct structures): {len(miss):,}; with 0 PubChem records {int((miss.records == 0).sum()):,}.", "",
             "| answers | sampled | parents found | one edit from a parent | two edits (not one) | neither |", "|---|---|---|---|---|---|"]
    verdict = {}
    for label, sub in (("0 PubChem records (test-like)", miss[miss.records == 0]), ("1+ records", miss[miss.records > 0])):
        take = sub.iloc[rng.permutation(len(sub))[:args.sample]]
        n_par = one = two = 0
        for _, q in take.iterrows():
            plist = by_q.get(int(q.qidx_base), [])
            if not plist:
                continue
            n_par += 1
            a_smiles = pool.output_smiles.iat[int(q.answer_pool_id)]
            a_key, a_mass = key_of(a_smiles), float(pool.exact_mass.iat[int(q.answer_pool_id)])
            back = products(a_smiles, edits)          # the answer's intermediates (key -> delta of the edit applied to the answer)
            mid_mass = {k: a_mass + d for k, d in back.items()}
            found_one = found_two = False
            for pid in plist:
                p_smiles, p_mass = pool.output_smiles.iat[int(pid)], float(pool.exact_mass.iat[int(pid)])
                want = [e for e in edits if abs(p_mass + e.delta - a_mass) <= TOL
                        or any(abs(p_mass + e.delta - m) <= TOL for m in set(round(x, 3) for x in mid_mass.values()))]
                if not want:
                    continue
                fwd = products(p_smiles, want)
                if a_key in fwd:
                    found_one = True
                    break
                if set(fwd) & set(back):
                    found_two = True
            one += found_one
            two += (found_two and not found_one)
        share = lambda x: x / max(n_par, 1)  # noqa: E731
        verdict[label] = {"n": n_par, "one": share(one), "two": share(two)}
        lines.append(f"| {label} | {len(take)} | {n_par} | {share(one):.3f} | {share(two):.3f} | {share(n_par - one - two):.3f} |")
        print(f"{label}: {n_par} with parents; one edit {share(one):.3f}, two edits {share(two):.3f}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    t = verdict.get("0 PubChem records (test-like)", {"two": 0})["two"]
    lines += ["", f"Registered line (docs/experiments.md 2026-10-24): two-edit share of the test-like missed answers >= 0.25 -> design a two-edit "
              f"channel; < 0.10 -> close; between -> note. Here {t:.3f}.", "", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs/probes/two_edit_reach.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
