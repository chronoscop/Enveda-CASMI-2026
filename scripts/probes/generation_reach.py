#!/usr/bin/env python
"""Probe: why does the class-3 generator recover so few answers (recall 0.08)? Reachability of the answers by edits.

    python scripts/probes/generation_reach.py [--per-band 300] [--workers 6] [--novel] [--gen runs/gen_<UTC>] [--edit-set 2]

The generator (retrieval/generation.py) applies one edit of chem/edits.py to each of the query's 20 most similar analog
structures. For B queries of the generation CV run (the C_gen twins' base queries; sampled per maxT band), working
backwards from the answer with the inverse edits and looking the products up among the pool's structures (stereo-free
canonical SMILES; the answer's own key and leakage component excluded):
  one edit:  parents P with edit(P) = answer (every hit is checked forwards with the generator's own apply());
  two edits: parents P with edit2(edit1(P)) = answer through any intermediate (in the pool or not), including the
             mass-neutral pairs (a substituent moved: an isomer of a pool structure).
For each answer: is there such a parent anywhere in the pool (the ceiling with a perfect choice of the analog), among
the query's 300 analog structures of the M1 stage-1 run, and among its top 20 (what the generator edits); and what the
generation run actually listed. Reported per band and weighted by the test-proxy density weights.
Parent retrieval without spectra: every pool structure whose mass is the answer's minus an edit's mass change (±10 ppm,
all edits of the set) is a possible parent; they are ranked by the M2 score (the query's fold-model logits . the
structure's bits), by the analog score G (max over the spectral analogs of similarity x Tanimoto) and by the sum of the
two ranks, and the best rank of a verified one-edit parent is reported (the generator could edit the top K of that list
instead of the top 20 spectral analogs). Writes runs/probes/generation_reach[_novel][_set2].{parquet,md}.

--edit-set 2 (2026-10-14): the second edit set (chem/edits.EDIT_SETS[2], 32 edits) everywhere: the inverse edits (the
pairs of EXTRA_PAIRS), the forward checks and the mass-compatible structures.
Listing audit (2026-10-14): for every answer the generation run's own parents are reproduced (its top_analogs most
similar spectral analogs and its top_parents mass parents: retrieval/generation.mass_parents on the query's observed
neutral masses with the run's logits, analogs, hidden component and edit set), and every structure of the
mass-compatible window (the same function with the edit set of --edit-set, all ranks) is edited forwards with the edits
its mass difference selects, as GenerationChannel.query does; a product counts when its stereo-free canonical SMILES is
the answer's or one of its tautomers'. Per answer (fwd_*): such parents, the best rank of one in the window's rank-sum
order, and whether the run edited one (top analogs / top mass parents), next to whether the run listed the answer.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi.assets import available_cpus, read_json

GEN = "runs/gen_20261011T224453Z"
PCX = "runs/pcx_20261011T154602Z"
M1_RUN = "runs/m1_20261011T042236Z"
BANDS, LABELS = [0.0, 0.4, 0.5, 0.7, 1.01], ["<0.4", "0.4-0.5", "0.5-0.7", ">=0.7"]
# Removal templates for the edits of chem/edits.py that have no inverse there (probe only).
EXTRA_INVERSE = {"deoxyhexosylation": ("[O:1]-[CH1]1-O-[CH1](-[CH3])-[CH1](-O)-[CH1](-O)-[CH1]-1-O>>[O:1]",),
                 "pentosylation": ("[O:1]-[CH1]1-O-[CH2]-[CH1](-O)-[CH1](-O)-[CH1]-1-O>>[O:1]",),
                 "prenylation": ("[c,O:1]-[CH2]-[CH]=[C](-[CH3])-[CH3]>>[*:1]",),
                 "sulfation": ("[O:1]-S(=O)(=O)-[OH1]>>[O:1]",)}
PAIRS = {"methylation": "demethylation", "hydroxylation": "deoxygenation", "hydrogenation": "dehydrogenation",
         "acetylation": "deacetylation", "hexosylation": "dehexosylation", "hydration": "dehydration"}
# The second edit set (chem/edits.EXTRA_EDITS) comes in forward / inverse pairs.
EXTRA_PAIRS = {"methoxylation": "demethoxylation", "carbonyl_from_methylene": "methylene_from_carbonyl",
               "carbonyl_reduction": "alcohol_oxidation", "formylation": "deformylation", "ethylation": "deethylation",
               "chain_extension": "chain_shortening", "chlorination": "dechlorination", "carboxylation": "decarboxylation"}
_W = {}


def _canonical(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None)
    return out


def _init(lookup, edit_set=1, forward_only=False):
    from rdkit import RDLogger
    from casmi.chem.edits import EDIT_SETS, Edit
    RDLogger.DisableLog("rdApp.*")
    by_name = {e.name: e for e in EDIT_SETS[edit_set]}
    if forward_only:   # labels for the parent ranker: the forward window check only (any edit set; no inverses needed)
        _W.update(lookup=lookup, edits=by_name, inverse={})
        return
    pairs = {**PAIRS, **(EXTRA_PAIRS if edit_set == 2 else {})}
    inverse = {a: by_name[b] for a, b in pairs.items()}
    inverse.update({b: by_name[a] for a, b in pairs.items()})
    inverse.update({name: Edit("un" + name, -by_name[name].delta, templates) for name, templates in EXTRA_INVERSE.items()})
    if set(inverse) != set(by_name):
        raise ValueError(f"edits without an inverse: {sorted(set(by_name) - set(inverse))}")
    _W.update(lookup=lookup, edits=by_name, inverse=inverse)


def _tautomers(smiles):
    """Stereo-free canonical SMILES of a structure and of its tautomers (the official identity merges tautomers)."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    out = {smiles}
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        try:
            out.update(Chem.MolToSmiles(t, isomericSmiles=False) for t in rdMolStandardize.TautomerEnumerator().Enumerate(mol))
        except (RuntimeError, ValueError):
            pass
    return out


def _reach(task):
    """One answer: pool parents one and two edits away (backwards) and the forward check of its mass window. Returns
    (qidx, [(pool id, edit)], verified one-edit [(pool id, edit)], [(pool id, edit1, edit2)], number of intermediates,
    forward-verified [(pool id, edit)] of the window)."""
    from casmi.chem.edits import apply
    qidx, answer, banned, window = task
    lookup, edits, inverse = _W["lookup"], _W["edits"], _W["inverse"]
    if answer is None:
        return qidx, [], [], [], 0, []
    one, verified, two, level1 = [], [], {}, {}
    for name, inv in inverse.items():                       # answer = edit_name(parent)  <=>  parent in inverse(answer)
        for parent in apply(answer, inv):
            level1.setdefault(parent, name)
            pid = lookup.get(parent)
            if pid is not None and pid not in banned:
                one.append((pid, name))
                if answer in apply(parent, edits[name]):
                    verified.append((pid, name))
    for intermediate, second in list(level1.items())[:400]:   # answer = second(intermediate), intermediate = first(parent)
        for name, inv in inverse.items():
            for parent in apply(intermediate, inv, max_products=200):
                pid = lookup.get(parent)
                if pid is not None and pid not in banned and parent != answer:
                    two.setdefault(pid, (name, second))
    targets = _tautomers(answer)
    forward = [(pid, name) for pid, smiles, names in window for name in names if not targets.isdisjoint(apply(smiles, edits[name]))]
    return qidx, one, verified, [(pid, a, b) for pid, (a, b) in two.items()], len(level1), forward


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--tag", default="", help="suffix for the outputs (e.g. a sample used to train the parent ranker)")
    parser.add_argument("--novel", action="store_true", help="all B queries whose answer has no PubChem deposit record (the class-3 "
                        "yardstick of 2026-10-13) instead of the per-band sample; writes generation_reach_novel.*")
    parser.add_argument("--gen", default=GEN, help="generation run whose list recall is reported next to the ceilings")
    parser.add_argument("--edit-set", type=int, choices=(1, 2, 3), default=1, help="chem/edits.EDIT_SETS: 1 = the 16 edits, 2 = with the "
                        "16 additions of 2026-10-13 (their inverses: EXTRA_PAIRS); outputs get the suffix _set2; 3 needs --forward-only")
    parser.add_argument("--forward-only", action="store_true", help="2026-10-21: only the forward window check (fwd_* columns, the parent "
                        "ranker's labels fwd_pairs); the backward one- / two-edit searches are skipped (their columns stay empty)")
    args = parser.parse_args()
    if args.edit_set == 3 and not args.forward_only:
        parser.error("--edit-set 3 needs --forward-only (the relaxed edits have no inverse templates)")
    started = time.monotonic()
    from casmi.chem.edits import EDIT_SETS, edits_for
    edit_set, edit_list = args.edit_set, EDIT_SETS[args.edit_set]
    deltas, first_set = {e.name: e.delta for e in edit_list}, {e.name for e in EDIT_SETS[1]}
    suffix = ("_novel" if args.novel else "") + (f"_set{edit_set}" if edit_set != 1 else "") + (f"_{args.tag}" if args.tag else "")
    gen_config = read_json(Path(args.gen) / "config.json")
    for key, expected in (("m1_run", M1_RUN), ("pubchem_run", PCX)):
        if Path(gen_config[key]).resolve() != Path(expected).resolve():
            raise SystemExit(f"{args.gen} used {key} {gen_config[key]}; this probe reads {expected}")
    channel = gen_config["channel"]
    run_set, top_analogs, top_parents = int(channel.get("edit_set", 1)), int(channel["top_analogs"]), int(channel.get("top_parents", 0))
    print(f"edit set {edit_set} ({len(edit_list)} edits); {args.gen}: top {top_analogs} analogs, top {top_parents} mass parents, "
          f"edit set {run_set}", flush=True)
    workers = args.workers or max(1, available_cpus() - 2)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = pd.read_parquet(Path(args.gen) / "queries.parquet")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q["maxT"], q["w"] = density.maxT.reindex(q.qidx).to_numpy(), density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    q["band"] = pd.cut(q.maxT, BANDS, right=False, labels=LABELS).astype(str)
    proxy = q.groupby("band").w.sum() / q.w.sum()
    if args.novel:
        n_sid = pd.read_parquet(Path(M1_RUN) / "answer_popularity.parquet").set_index("qidx").n_sid
        sample = q[n_sid.reindex(q.qidx).to_numpy() == 0]
    else:
        sample = pd.concat([g.sample(min(args.per_band, len(g)), random_state=0) for _, g in q.groupby("band")])
    print(f"{len(sample):,} B queries {sample.band.value_counts().sort_index().to_dict()}; test-proxy band share {proxy.round(3).to_dict()}; "
          f"generation run recall in the sample {float((sample.answer_list_rank > 0).mean()):.3f}", flush=True)
    chunks = [pool.output_smiles.iloc[i:i + 5000].tolist() for i in range(0, len(pool), 5000)]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as ex:
        canonical = [s for part in ex.map(_canonical, chunks) for s in part]
    lookup = {}
    for pid, s in enumerate(canonical):
        if s is not None:
            lookup.setdefault(s, pid)
    print(f"pool: {len(lookup):,} distinct stereo-free SMILES of {len(pool):,} structures; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    component = structures.set_index("official_key").component_id
    members = structures.groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    banned_of, hidden_of = {}, {}
    for r in sample.itertuples(index=False):
        keys = members.get(component.get(r.official_key), {r.official_key}) | {r.official_key}
        banned_of[int(r.qidx)] = frozenset(pool_id_of.reindex(list(keys)).dropna().astype(np.int64).tolist())
        run_keys = members.get(r.component_id, {r.official_key})   # the generation run's hidden component (generation_cv.py)
        hidden_of[int(r.qidx)] = pool_id_of.reindex(list(run_keys)).dropna().astype(np.int64).to_numpy()
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    analog_rank = {}
    for k, g in analogs.groupby("qidx"):
        order = np.argsort(-g.sim.to_numpy(), kind="stable")
        analog_rank[k] = dict(zip(g.pool_id.to_numpy()[order].tolist(), range(1, len(g) + 1)))
    from casmi.ranker.features import analog_features
    from casmi.retrieval.generation import mass_parents
    from casmi.retrieval.m1 import m2_candidate_scores
    from casmi.retrieval.rank import neutral_mass
    mass = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["exact_mass"]).exact_mass.to_numpy()
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    answer_mass = dict(zip(sample.qidx.astype(int), mass[sample.answer_pool_id.to_numpy(np.int64)]))

    def parent_ranks(qidx, verified):
        """(number of mass-compatible pool structures, best rank of a verified parent by M2, by G, by the rank sum)."""
        m = answer_mass[qidx]
        ids = np.unique(np.concatenate([np.arange(np.searchsorted(mass, (m - e.delta) * (1 - 1e-5), "left"),
                                                  np.searchsorted(mass, (m - e.delta) * (1 + 1e-5), "right")) for e in edit_list]))
        ids = ids[~np.isin(ids, list(banned_of[qidx]))]
        if not len(ids) or not verified:
            return len(ids), 0, 0, 0
        s_m2 = m2_candidate_scores(ids, ecfp, maccs, np.asarray(logits[qidx], np.float32))
        a_ids, a_sim = analog_of.get(qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
        g, own = analog_features(ids, a_ids, a_sim, ecfp)
        g = np.maximum(g, own)                                   # a parent that is itself a spectral analog counts with its similarity
        r_m2, r_g = pd.Series(-s_m2).rank(method="min").to_numpy(), pd.Series(-g).rank(method="min").to_numpy()
        r_mix = pd.Series(r_m2 + r_g).rank(method="min").to_numpy()
        hit = np.isin(ids, verified)
        return len(ids), int(r_m2[hit].min()), int(r_g[hit].min()), int(r_mix[hit].min())

    # Listing audit: the run's own parents and the forward window, from the query's observed neutral masses (generation_cv.py).
    spectra = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    precursor, adduct = spectra.precursor_mz.to_numpy(), spectra.adduct.to_numpy()
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    tasks, audit = [], {}
    for r in sample.itertuples(index=False):
        qidx = int(r.qidx)
        masses = np.asarray([neutral_mass(precursor[i], adduct[i])[0] for i in np.asarray(cv_rows[r.query_id], np.int64)], np.float64)
        bundle = masses[np.isfinite(masses) & (masses > 0)]
        a_ids, a_sim = analog_of.get(qidx, empty)
        row_logits = np.asarray(logits[qidx], np.float32)
        order = mass_parents(bundle, row_logits, a_ids, a_sim, mass, ecfp, maccs, len(mass), 10.0, hidden_of[qidx], edit_set)[0]
        run_mass = order[:top_parents] if run_set == edit_set else \
            mass_parents(bundle, row_logits, a_ids, a_sim, mass, ecfp, maccs, top_parents, 10.0, hidden_of[qidx], run_set)[0]
        top_a = a_ids[np.argsort(-a_sim.astype(np.float64), kind="stable")[:top_analogs]]
        window = []
        for pid in order.tolist():
            names = sorted({e.name for m in bundle for e in edits_for(m - mass[pid], m * 1e-5, edit_set)})
            if names and canonical[pid] is not None:
                window.append((pid, canonical[pid], tuple(names)))
        ppm = float((np.abs(answer_mass[qidx] - bundle) / bundle * 1e6).min()) if len(bundle) else float("inf")
        audit[qidx] = (dict(zip(order.tolist(), range(1, len(order) + 1))), set(top_a.tolist()), set(run_mass.tolist()), ppm,
                       len(set(hidden_of[qidx].tolist()) ^ set(banned_of[qidx])))
        tasks.append((qidx, canonical[int(r.answer_pool_id)], banned_of[qidx], window))
    print(f"windows: median {np.median([len(t[3]) for t in tasks]):.0f} structures; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    rows = []
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context, initializer=_init, initargs=(lookup, edit_set, args.forward_only)) as ex:
        for k, (qidx, one, verified, two, n_level1, forward) in enumerate(ex.map(_reach, tasks, chunksize=4), 1):
            rank = analog_rank.get(qidx, {})
            verified_ids = sorted({pid for pid, _ in verified})
            one_ids, two_ids = {pid for pid, _ in one}, {pid for pid, _, _ in two}
            best1 = min((rank.get(pid, 10 ** 6) for pid in verified_ids), default=0)
            best2 = min((rank.get(pid, 10 ** 6) for pid in two_ids), default=0)
            neutral = [pid for pid, a, b in two if abs(deltas[a] + deltas[b]) < 1e-3]
            n_window, rank_m2, rank_g, rank_mix = parent_ranks(qidx, verified_ids)
            window_rank, top_a, run_mass, ppm, hidden_diff = audit[qidx]
            fwd_ids, fwd_names = {pid for pid, _ in forward}, {name for _, name in forward}
            rows.append({"qidx": qidx, "level1": n_level1, "parent_window": n_window, "parent_rank_m2": rank_m2, "parent_rank_g": rank_g,
                         "parent_rank_mix": rank_mix, "one_pool": len(one_ids), "one_verified": len(verified_ids), "one_best_analog_rank": best1,
                         "two_pool": len(two_ids), "two_best_analog_rank": best2, "two_neutral": len(set(neutral)),
                         "one_edits": ",".join(sorted({name for _, name in verified})), "one_parent_ids": ",".join(map(str, verified_ids)),
                         "answer_ppm": ppm, "hidden_diff": hidden_diff, "fwd_window": len(window_rank), "fwd_parents": len(fwd_ids),
                         "fwd_first_set": bool(fwd_names & first_set), "fwd_rank": min((window_rank[p] for p in fwd_ids), default=0),
                         "fwd_top_analogs": bool(fwd_ids & top_a), "fwd_top_parents": bool(fwd_ids & run_mass),
                         "fwd_edits": ",".join(sorted(fwd_names)),
                         "fwd_pairs": ";".join(f"{p}:{n}:{window_rank[p]}{':A' if p in top_a else ''}{':M' if p in run_mass else ''}"
                                               for p, n in sorted(forward))})
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} answers; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = sample[["qidx", "band", "maxT", "w", "gen_listed", "answer_list_rank"]].merge(pd.DataFrame(rows), on="qidx")
    probes = Path("runs/probes")
    probes.mkdir(parents=True, exist_ok=True)
    res.to_parquet(probes / f"generation_reach{suffix}.parquet", index=False)

    def cells(flag):
        shares = [float(flag[res.band == b].mean()) for b in LABELS]
        weighted = float(np.average(flag, weights=res.w)) if res.w.sum() > 0 else float("nan")
        return " | ".join(f"{s:.3f}" for s in shares) + f" | {float(flag.mean()):.3f} ({int(flag.sum())}) | {weighted:.3f} | " \
            f"**{sum(proxy.get(b, 0.0) * s for b, s in zip(LABELS, shares)):.3f}** |"

    head = " | ".join(LABELS) + " | all (n) | density-weighted | test-proxy weighted |"
    listed = res.answer_list_rank > 0
    columns = {"listed by the run": listed,
               "1 edit: parent in top 20 analogs": (res.one_best_analog_rank > 0) & (res.one_best_analog_rank <= 20),
               "1 edit: parent in the 300 analogs": (res.one_best_analog_rank > 0) & (res.one_best_analog_rank <= 300),
               "1 edit: parent anywhere in the pool": res.one_verified > 0,
               "2 edits: parent in top 20 analogs": (res.two_best_analog_rank > 0) & (res.two_best_analog_rank <= 20),
               "2 edits: parent in the 300 analogs": (res.two_best_analog_rank > 0) & (res.two_best_analog_rank <= 300),
               "2 edits: parent anywhere in the pool": res.two_pool > 0,
               "of which a moved substituent (mass-neutral pair)": res.two_neutral > 0,
               "1 or 2 edits, anywhere in the pool": (res.one_verified > 0) | (res.two_pool > 0)}
    what = "whose answer has no PubChem deposit record" if args.novel else "sampled per maxT band (the C_gen twins' base queries)"
    lines = ["# Class-3 generator: reachability of the answers by edits of pool structures", "",
             f"{len(res):,} B queries of {args.gen} {what}; edit set {edit_set} ({len(edit_list)} edits). Share of answers with a parent "
             "structure one / two edits away (chem/edits.py and the inverses of its edits), by where the parent is. One-edit hits are "
             "verified forwards with the generator's apply(); two-edit hits are found backwards only (an upper bound). The answer's "
             "leakage component is excluded from the parents. Density-weighted: the answers' analog-density weights (w_B_all).", "",
             "| | " + head, "|---|" + "---:|" * (len(LABELS) + 3)]
    lines += [f"| {name} | " + cells(flag) for name, flag in columns.items()]
    fwd, edited = res.fwd_parents > 0, res.fwd_top_analogs | res.fwd_top_parents
    audit_rows = {"listed by the run": listed, "1 edit, forwards: parent in the mass window": fwd}
    if edit_set != 1:
        audit_rows.update({"... by an edit of the first set": res.fwd_first_set, "... by the second set only": fwd & ~res.fwd_first_set})
    audit_rows.update({f"parent among the run's top {top_analogs} analogs": res.fwd_top_analogs,
                       f"parent among the run's top {top_parents} mass parents": res.fwd_top_parents,
                       "parent edited by the run": edited, "parent edited, answer not listed": edited & ~listed,
                       "parent in the window, not edited": fwd & ~edited, "listed, no forward parent (check)": listed & ~fwd})
    lines += ["", f"## Listing audit: the run's own parents (top {top_analogs} analogs, top {top_parents} mass parents of edit set {run_set})", "",
              "Forwards: every pool structure of the mass window (observed neutral masses ±10 ppm minus an edit's mass change) edited "
              "with the edits its mass difference selects; a hit is the answer or one of its tautomers (stereo-free canonical SMILES). "
              f"Answers whose observed masses are all more than 10 ppm from the answer's: {int((res.answer_ppm > 10).sum())}; "
              f"hidden-component mismatches with the probe's exclusion: {int((res.hidden_diff > 0).sum())}.", "",
              "| | " + head, "|---|" + "---:|" * (len(LABELS) + 3)]
    lines += [f"| {name} | " + cells(flag) for name, flag in audit_rows.items()]
    missed = res[fwd & ~listed]
    lines += ["", f"Not listed with a parent in the window: {len(missed)}; best rank of the parent in the window's order <= 100 / 300 / "
              f"1000: {int((missed.fwd_rank <= 100).sum())} / {int((missed.fwd_rank <= 300).sum())} / {int((missed.fwd_rank <= 1000).sum())}."]
    lines += ["", f"## One-edit parents among all mass-compatible pool structures (median {res.parent_window.median():.0f} per answer)", "",
              "Share of answers whose best verified one-edit parent ranks within the top K of the mass-compatible pool structures "
              "(the last ranking: the forward parents in the run's own order, observed masses).", "",
              "| ranking of the possible parents | K | " + head, "|---|---:|" + "---:|" * (len(LABELS) + 3)]
    for name, column in (("M2 score", "parent_rank_m2"), ("analog score G", "parent_rank_g"), ("rank sum of M2 and G", "parent_rank_mix"),
                         ("mass_parents order (forwards)", "fwd_rank")):
        for k in (20, 50, 100, 300, 1000):
            lines.append(f"| {name} | {k} | " + cells((res[column] > 0) & (res[column] <= k)))
    edits = res.one_edits[res.one_edits != ""].str.split(",").explode().value_counts()
    forward_edits = res.fwd_edits[res.fwd_edits != ""].str.split(",").explode().value_counts()
    lines += ["", "One-edit hits by edit (answers, backwards): " + ", ".join(f"{k} {v}" for k, v in edits.items()), "",
              "One-edit hits by edit (answers, forwards): " + ", ".join(f"{k} {v}" for k, v in forward_edits.items()), "",
              f"Median number of distinct one-step precursors of an answer: {res.level1.median():.0f}. Total {(time.monotonic() - started) / 60:.1f} min."]
    (probes / f"generation_reach{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
