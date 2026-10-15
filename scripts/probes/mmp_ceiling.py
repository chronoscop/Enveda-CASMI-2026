#!/usr/bin/env python
"""Premise check for mined transformation rules (review section 30, (B)): how many of the truly novel answers that no one-
or two-edit template path reaches differ from a close pool neighbour by one single-cut matched-molecular-pair replacement,
and how many of those replacements do the most frequent rules of the other folds cover?

    python scripts/probes/mmp_ceiling.py [--max-answers 0]

Targets: B queries whose answer has no PubChem deposit record (the true-novel scale) with no forward-verified one-edit pool
parent (generation_reach_full fwd_pairs) and no two-edit pool parent (two_pool). Rule source: every B answer (pool structure)
and its pool neighbours. Neighbours: the 5 most ECFP4-similar pool structures outside the answer's leakage component with
Tanimoto >= 0.6. A pair (neighbour N, answer A) is a single-cut MMP when one acyclic single bond cut (rdMMPA, plus the
H-replacement cuts) gives the same constant part C in both, the variable parts differ, and C has at least as many heavy
atoms as either variable part; its rule is (variable of N -> variable of A). Per fold, rules are counted over the other
folds' answers (each answer counts a rule once); a target is covered at R when one of its rules is among the R most
frequent. Reported: the ceiling (share of targets with any single-cut MMP to a neighbour; to the nearest neighbour only) and
the cumulative coverage for R in 10 .. 1000, unweighted and density-weighted (w). Writes runs/probes/mmp_ceiling.md.
"""
import argparse
from collections import Counter
import concurrent.futures
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.chem.pool import load_pool
from casmi.retrieval.fusion import tanimoto_packed

M1 = Path("runs/m1_20261011T042236Z")
GRID = (10, 20, 50, 100, 200, 500, 1000)


def _fragments(smiles):
    """{constant part: {variable parts}} of the single cuts of a structure (both orientations) and its H replacements."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMMPA
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    out = {}
    if mol is None:
        return out
    Chem.RemoveStereochemistry(mol)

    def heavy(text):
        m = Chem.MolFromSmiles(text)
        return sum(a.GetAtomicNum() > 1 for a in m.GetAtoms()) if m is not None else 0
    try:
        cuts = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False)
    except (RuntimeError, ValueError):
        cuts = []
    for _, chains in cuts:
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        try:
            a, b = Chem.CanonSmiles(parts[0]), Chem.CanonSmiles(parts[1])
        except Exception:   # noqa: BLE001  (RDKit raises several types on odd fragments)
            continue
        ha, hb = heavy(a), heavy(b)
        if ha >= hb:
            out.setdefault(a, set()).add(b)
        if hb >= ha:
            out.setdefault(b, set()).add(a)
    for atom in mol.GetAtoms():   # H -> X: the structure with one H of this atom replaced by the attachment point
        if atom.GetTotalNumHs() == 0:
            continue
        rw = Chem.RWMol(mol)
        dummy = rw.AddAtom(Chem.Atom(0))
        rw.GetAtomWithIdx(dummy).SetAtomMapNum(1)
        rw.AddBond(atom.GetIdx(), dummy, Chem.BondType.SINGLE)
        target = rw.GetAtomWithIdx(atom.GetIdx())
        target.SetNoImplicit(False)
        target.SetNumExplicitHs(max(0, target.GetNumExplicitHs() - 1))
        try:
            m = rw.GetMol()
            Chem.SanitizeMol(m)
            core = Chem.CanonSmiles(Chem.MolToSmiles(m))
        except Exception:   # noqa: BLE001
            continue
        out.setdefault(core, set()).add("[H][*:1]")
    return out


def _pair_rules(task):
    """(answer index, [(neighbour rank, rule)]) for one answer and its neighbours."""
    i, answer, neighbours = task
    fa = _fragments(answer)
    rules = []
    for rank, smiles in neighbours:
        fn = _fragments(smiles)
        found = set()
        for core in fa.keys() & fn.keys():
            for va in fa[core]:
                for vn in fn[core]:
                    if va != vn:
                        found.add((vn, va))
        rules += [(rank, r) for r in found]
    return i, rules


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-answers", type=int, default=0, help="rule-source answers (smoke test)")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    pool, ecfp, _ = load_pool(dirs["pool"])
    ecfp = np.asarray(ecfp)
    smiles = pool.output_smiles.to_numpy()
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    component = pool.official_key.map(structures.drop_duplicates("official_key").set_index("official_key").component_id).to_numpy(dtype=object)
    audit = pd.read_parquet("runs/probes/generation_reach_full.parquet", columns=["qidx", "w", "fwd_pairs", "two_pool"])
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "fold", "answer_pool_id", "component_id"]).set_index("qidx")
    records = pd.read_parquet(M1 / "answer_popularity.parquet").set_index("qidx").n_sid
    audit["answer"] = q.answer_pool_id.reindex(audit.qidx).to_numpy(np.int64)
    audit["fold"] = q.fold.reindex(audit.qidx).to_numpy()
    audit["novel"] = records.reindex(audit.qidx).to_numpy() == 0
    audit["target"] = audit.novel & audit.fwd_pairs.fillna("").eq("") & (audit.two_pool.to_numpy() == 0)
    audit = audit.drop_duplicates("answer").reset_index(drop=True)   # one row per answer structure
    if args.max_answers:
        keep = audit.target | (np.random.default_rng(0).random(len(audit)) < args.max_answers / len(audit))
        audit = audit[keep].reset_index(drop=True)
    print(f"{len(audit):,} answers ({int(audit.target.sum()):,} targets: novel, no one- or two-edit pool parent)", flush=True)
    tasks = []
    for start in range(0, len(audit), 64):
        ids = audit.answer.to_numpy()[start:start + 64]
        sim = tanimoto_packed(ecfp[ids], ecfp)
        for j, a in enumerate(ids):
            s = sim[j]
            s[component == component[a]] = -1.0
            top = np.argpartition(-s, 5)[:5]
            top = top[np.argsort(-s[top])]
            tasks.append((start + j, smiles[a], [(r, smiles[t]) for r, t in enumerate(top) if s[t] >= 0.6]))
        if start % 3200 == 0:
            print(f"neighbours: {start + len(ids):,} / {len(audit):,}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        found = dict(ex.map(_pair_rules, tasks, chunksize=16))
    has_neighbour = np.array([len(t[2]) > 0 for t in tasks])
    rules_of = [{r for _, r in found[i]} for i in range(len(audit))]
    nearest_mmp = np.array([any(rank == 0 for rank, _ in found[i]) for i in range(len(audit))])
    any_mmp = np.array([len(r) > 0 for r in rules_of])
    target, w, fold = audit.target.to_numpy(), audit.w.to_numpy(), audit.fold.to_numpy()
    covered = {r: np.zeros(len(audit), bool) for r in GRID}
    for f in np.unique(fold):
        counts = Counter(rule for i in np.flatnonzero(fold != f) for rule in rules_of[i])
        ranked = [rule for rule, _ in counts.most_common(max(GRID))]
        position = {rule: k for k, rule in enumerate(ranked)}
        for i in np.flatnonzero((fold == f) & target):
            best = min((position.get(rule, 10 ** 9) for rule in rules_of[i]), default=10 ** 9)
            for r in GRID:
                covered[r][i] = best < r
    t = target

    def share(mask):
        return f"{mask[t].mean():.3f} (dm {np.average(mask[t], weights=w[t]):.3f})"
    all_counts = Counter(rule for i in range(len(audit)) for rule in rules_of[i])
    lines = ["# Mined transformation rules: ceiling and coverage (premise check, review section 30)", "",
             f"Targets: {int(t.sum()):,} true-novel answers with no one- or two-edit pool parent; rule source: {len(audit):,} B answers.", "",
             f"- with a pool neighbour of Tanimoto >= 0.6: {share(has_neighbour)}",
             f"- single-cut MMP to the nearest neighbour: {share(nearest_mmp)}",
             f"- single-cut MMP to any of the 5 nearest neighbours (T >= 0.6) - the ceiling: {share(any_mmp)}", "",
             "| R (most frequent rules of the other folds) | targets covered |", "|---:|---|"]
    lines += [f"| {r} | {share(covered[r])} |" for r in GRID]
    lines += ["", f"Rule-source answers with at least one rule: {any_mmp.mean():.3f}; distinct rules {len(all_counts):,}. The 20 most frequent:", "",
              "| rule (neighbour part -> answer part) | answers |", "|---|---:|"]
    lines += [f"| `{a}` -> `{b}` | {n:,} |" for (a, b), n in all_counts.most_common(20)]
    text = "\n".join(lines) + "\n"
    if not args.max_answers:
        Path("runs/probes/mmp_ceiling.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
