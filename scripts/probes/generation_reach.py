#!/usr/bin/env python
"""Probe: why does the class-3 generator recover so few answers (recall 0.08)? Reachability of the answers by edits.

    python scripts/probes/generation_reach.py [--per-band 300] [--workers 6]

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
all 16 edits) is a possible parent; they are ranked by the M2 score (the query's fold-model logits . the structure's
bits), by the analog score G (max over the spectral analogs of similarity x Tanimoto) and by the sum of the two ranks,
and the best rank of a verified one-edit parent is reported (the generator could edit the top K of that list instead
of the top 20 spectral analogs). Writes runs/probes/generation_reach.{parquet,md}.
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
_W = {}


def _canonical(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None)
    return out


def _init(lookup):
    from rdkit import RDLogger
    from casmi.chem.edits import EDITS, Edit
    RDLogger.DisableLog("rdApp.*")
    by_name = {e.name: e for e in EDITS}
    inverse = {a: by_name[b] for a, b in PAIRS.items()}
    inverse.update({b: by_name[a] for a, b in PAIRS.items()})
    inverse.update({name: Edit("un" + name, -by_name[name].delta, templates) for name, templates in EXTRA_INVERSE.items()})
    _W.update(lookup=lookup, edits=by_name, inverse=inverse)


def _reach(task):
    """One answer: pool parents one and two edits away. Returns (qidx, [(pool id, edit)], verified one-edit ids,
    [(pool id, edit1, edit2)], number of intermediates)."""
    from casmi.chem.edits import apply
    qidx, answer, banned = task
    lookup, edits, inverse = _W["lookup"], _W["edits"], _W["inverse"]
    if answer is None:
        return qidx, [], [], [], 0
    one, verified, two, level1 = [], set(), {}, {}
    for name, inv in inverse.items():                       # answer = edit_name(parent)  <=>  parent in inverse(answer)
        for parent in apply(answer, inv):
            level1.setdefault(parent, name)
            pid = lookup.get(parent)
            if pid is not None and pid not in banned:
                one.append((pid, name))
                if pid not in verified and answer in apply(parent, edits[name]):
                    verified.add(pid)
    for intermediate, second in list(level1.items())[:400]:   # answer = second(intermediate), intermediate = first(parent)
        for name, inv in inverse.items():
            for parent in apply(intermediate, inv, max_products=200):
                pid = lookup.get(parent)
                if pid is not None and pid not in banned and parent != answer:
                    two.setdefault(pid, (name, second))
    return qidx, one, sorted(verified), [(pid, a, b) for pid, (a, b) in two.items()], len(level1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--novel", action="store_true", help="all B queries whose answer has no PubChem deposit record (the class-3 "
                        "yardstick of 2026-10-13) instead of the per-band sample; writes generation_reach_novel.*")
    parser.add_argument("--gen", default=GEN, help="generation run whose list recall is reported next to the ceilings")
    args = parser.parse_args()
    started = time.monotonic()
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
    tasks = []
    for r in sample.itertuples(index=False):
        keys = members.get(component.get(r.official_key), {r.official_key}) | {r.official_key}
        banned = frozenset(pool_id_of.reindex(list(keys)).dropna().astype(np.int64).tolist())
        tasks.append((int(r.qidx), canonical[int(r.answer_pool_id)], banned))
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    analog_rank = {}
    for k, g in analogs.groupby("qidx"):
        order = np.argsort(-g.sim.to_numpy(), kind="stable")
        analog_rank[k] = dict(zip(g.pool_id.to_numpy()[order].tolist(), range(1, len(g) + 1)))
    from casmi.chem.edits import EDITS
    from casmi.ranker.features import analog_features
    from casmi.retrieval.m1 import m2_candidate_scores
    mass = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["exact_mass"]).exact_mass.to_numpy()
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    answer_mass = dict(zip(sample.qidx.astype(int), mass[sample.answer_pool_id.to_numpy(np.int64)]))
    banned_of = {t[0]: t[2] for t in tasks}

    def parent_ranks(qidx, verified):
        """(number of mass-compatible pool structures, best rank of a verified parent by M2, by G, by the rank sum)."""
        m = answer_mass[qidx]
        ids = np.unique(np.concatenate([np.arange(np.searchsorted(mass, (m - e.delta) * (1 - 1e-5), "left"),
                                                  np.searchsorted(mass, (m - e.delta) * (1 + 1e-5), "right")) for e in EDITS]))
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

    rows = []
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context, initializer=_init, initargs=(lookup,)) as ex:
        for k, (qidx, one, verified, two, n_level1) in enumerate(ex.map(_reach, tasks, chunksize=8), 1):
            rank = analog_rank.get(qidx, {})
            one_ids, two_ids = {pid for pid, _ in one}, {pid for pid, _, _ in two}
            best1 = min((rank.get(pid, 10 ** 6) for pid in verified), default=0)
            best2 = min((rank.get(pid, 10 ** 6) for pid in two_ids), default=0)
            neutral = [pid for pid, a, b in two if PAIRS.get(a) == b or PAIRS.get(b) == a]
            n_window, rank_m2, rank_g, rank_mix = parent_ranks(qidx, verified)
            rows.append({"qidx": qidx, "level1": n_level1, "parent_window": n_window, "parent_rank_m2": rank_m2, "parent_rank_g": rank_g,
                         "parent_rank_mix": rank_mix, "one_pool": len(one_ids), "one_verified": len(verified), "one_best_analog_rank": best1,
                         "two_pool": len(two_ids), "two_best_analog_rank": best2, "two_neutral": len(set(neutral)),
                         "one_edits": ",".join(sorted({name for pid, name in one if pid in verified}))})
            if k % 200 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} answers; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = sample[["qidx", "band", "maxT", "w", "gen_listed", "answer_list_rank"]].merge(pd.DataFrame(rows), on="qidx")
    probes = Path("runs/probes")
    probes.mkdir(parents=True, exist_ok=True)
    res.to_parquet(probes / f"generation_reach{'_novel' if args.novel else ''}.parquet", index=False)
    columns = {"listed by the run (1 edit, top 20 analogs)": res.answer_list_rank > 0,
               "1 edit: parent in top 20 analogs": (res.one_best_analog_rank > 0) & (res.one_best_analog_rank <= 20),
               "1 edit: parent in the 300 analogs": (res.one_best_analog_rank > 0) & (res.one_best_analog_rank <= 300),
               "1 edit: parent anywhere in the pool": res.one_verified > 0,
               "2 edits: parent in top 20 analogs": (res.two_best_analog_rank > 0) & (res.two_best_analog_rank <= 20),
               "2 edits: parent in the 300 analogs": (res.two_best_analog_rank > 0) & (res.two_best_analog_rank <= 300),
               "2 edits: parent anywhere in the pool": res.two_pool > 0,
               "of which a moved substituent (mass-neutral pair)": res.two_neutral > 0,
               "1 or 2 edits, anywhere in the pool": (res.one_verified > 0) | (res.two_pool > 0)}
    lines = ["# Class-3 generator: reachability of the answers by edits of pool structures", "",
             f"{len(res):,} B queries of {GEN} sampled per maxT band (the C_gen twins' base queries). Share of answers with a parent "
             "structure one / two edits away (chem/edits.py and the inverses of its edits), by where the parent is. One-edit hits are "
             "verified forwards with the generator's apply(); two-edit hits are found backwards only (an upper bound). The answer's "
             "leakage component is excluded from the parents.", "",
             "| | " + " | ".join(LABELS) + " | test-proxy weighted |", "|---|" + "---:|" * (len(LABELS) + 1)]
    for name, flag in columns.items():
        shares = [float(flag[res.band == b].mean()) for b in LABELS]
        lines.append(f"| {name} | " + " | ".join(f"{s:.3f}" for s in shares) + f" | **{sum(proxy.get(b, 0.0) * s for b, s in zip(LABELS, shares)):.3f}** |")
    lines += ["", f"## One-edit parents among all mass-compatible pool structures (median {res.parent_window.median():.0f} per answer)", "",
              "Share of answers whose best verified one-edit parent ranks within the top K of the mass-compatible pool structures.", "",
              "| ranking of the possible parents | K | " + " | ".join(LABELS) + " | test-proxy weighted |", "|---|---:|" + "---:|" * (len(LABELS) + 1)]
    for name, column in (("M2 score", "parent_rank_m2"), ("analog score G", "parent_rank_g"), ("rank sum of M2 and G", "parent_rank_mix")):
        for k in (20, 50, 100, 300):
            flag = (res[column] > 0) & (res[column] <= k)
            shares = [float(flag[res.band == b].mean()) for b in LABELS]
            lines.append(f"| {name} | {k} | " + " | ".join(f"{x:.3f}" for x in shares) + f" | **{sum(proxy.get(b, 0.0) * x for b, x in zip(LABELS, shares)):.3f}** |")
    edits = res.one_edits[res.one_edits != ""].str.split(",").explode().value_counts()
    lines += ["", "One-edit hits by edit (answers): " + ", ".join(f"{k} {v}" for k, v in edits.items()), "",
              f"Median number of distinct one-step precursors of an answer: {res.level1.median():.0f}. Total {(time.monotonic() - started) / 60:.1f} min."]
    (probes / f"generation_reach{'_novel' if args.novel else ''}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
