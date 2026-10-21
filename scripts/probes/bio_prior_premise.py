#!/usr/bin/env python
"""Premise (2026-10-21; backlog item 'three structure libraries as a prior'): on the pairs M3 gets wrong, does membership in
PubChemLite / ChEBI / LIPID MAPS point to the answer rather than to the same-formula competitor ranked above it, and is it more
than the popularity M3 already uses?

Pairs as scripts/probes/relative_peaks.py: queries M3 ranks wrong give (answer, the highest wrong same-formula candidate above it),
queries it ranks right give (answer, the highest same-formula candidate below it). Membership by InChIKey first block (the
libraries' standard InChIKeys against the candidates' official keys; tautomer-canonical keys can differ for a few). Per view
(B; B_pc split into the enveda-180 E queries, whose answers are synthetic, and the rest; C_gen): the share of discordant pairs
(exactly one side in a library), the AUC of membership (P(answer member, competitor not) + ties / 2), and on the discordant
pairs whether the library member is also the more popular side (PubChem popularity: the number of substance deposits, n_sid):
membership that only repeats popularity adds nothing.

    python scripts/probes/bio_prior_premise.py --m3-run runs/m3_20261020T195007Z_3

Writes runs/probes/bio_prior_premise.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import read_json
from casmi.chem.popularity import Popularity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bio_coverage import lipidmaps_keys  # noqa: E402


def auc(a, o, w):
    a, o, w = np.asarray(a, float), np.asarray(o, float), np.asarray(w, float)
    return float(np.average((a > o) + 0.5 * (a == o), weights=w)) if len(a) else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--bio", default="/root/ext/bio_dl")
    args = parser.parse_args()
    bio = Path(args.bio)
    libs = {"PubChemLite": set(pd.read_csv(bio / "pubchemlite" / "PubChemLite_exposomics_20260925.csv", usecols=["FirstBlock"]).FirstBlock.dropna().astype(str)),
            "ChEBI": set(pd.read_csv(bio / "chebi" / "structures.tsv.gz", sep="\t", usecols=["standard_inchi_key"]).standard_inchi_key.dropna().astype(str).str[:14]),
            "LIPID MAPS": lipidmaps_keys(bio / "lipidmaps" / "structures.sdf")}
    any_lib = set().union(*libs.values())
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "view", "query_lib", "rank_m3", "w_B_all", "component_id"])
    res = res[res.view.isin(["B", "B_pc", "C_gen"]) & (res.rank_m3 > 0)]
    res["cell"] = np.where(res.view.eq("B_pc") & res.query_lib.astype(str).eq("enveda-180"), "E (B_pc, enveda-180)",
                           np.where(res.view.eq("B_pc"), "B_pc (other)", res.view))
    oof = ds.dataset(m3_run / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(res.qidx.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount()
    ans_pos = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
    oof = oof[oof.pos <= ans_pos.reindex(oof.qidx).to_numpy() + 30].reset_index(drop=True)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula"])
    key, formula = np.empty(len(oof), object), np.empty(len(oof), object)
    src, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    m = src == 0
    key[m], formula[m] = pool.official_key.to_numpy()[pid[m]], pool.formula.to_numpy()[pid[m]]
    for s, path in ((1, Path(cfg["pubchem"]["run"]) / "structures.parquet"), (2, Path(cfg["generated"]["run"]) / "structures.parquet")):
        m = src == s
        ids, inv = np.unique(pid[m], return_inverse=True)
        t = pq.read_table(path, columns=["official_key", "formula"]).take(ids).to_pandas()
        key[m], formula[m] = t.official_key.to_numpy()[inv], t.formula.to_numpy()[inv]
    oof["key"], oof["formula"] = key, formula
    res = res.set_index("qidx")
    pairs = []
    for q, g in oof.groupby("qidx", sort=True):
        a = g[g.is_answer.astype(bool)].iloc[0]
        wrong = int(res.at[q, "rank_m3"]) > 1
        same = g[(g.formula == a.formula) & (g.key != a.key)]
        same = same[same.pos < a.pos] if wrong else same[same.pos > a.pos]
        if len(same):
            o = same.iloc[0]
            pairs.append((q, wrong, a.key, o.key, int(o.source)))
    pt = pd.DataFrame(pairs, columns=["qidx", "wrong", "a_key", "o_key", "o_source"])
    pt["cell"] = res.cell.reindex(pt.qidx).to_numpy()
    pt["w"] = res.w_B_all.reindex(pt.qidx).to_numpy(float)
    for name, keys in list(libs.items()) + [("any", any_lib)]:
        pt[f"a_{name}"] = pt.a_key.isin(keys).astype(int)
        pt[f"o_{name}"] = pt.o_key.isin(keys).astype(int)
    pop = Popularity(cfg["popularity"], cfg.get("popularity_split"))
    pa, po = pop.lookup(pt.a_key.to_numpy(dtype=object)), pop.lookup(pt.o_key.to_numpy(dtype=object))
    pt["a_pop"], pt["o_pop"] = np.asarray(pa, float)[:, 0], np.asarray(po, float)[:, 0]   # n_sid: PubChem substance deposits
    lines = [f"# Three structure libraries as a prior: premise on M3's pairs ({args.m3_run})", "",
             "AUC = P(answer in a library, competitor not) + ties / 2 over all pairs (raw / dm); discordant = exactly one side in a library; "
             "'member more popular' = on discordant pairs, the library member also has more PubChem substance deposits.", "",
             "| cell | M3 | pairs | answer in any library | competitor in any library | discordant | AUC any (raw / dm) | AUC PubChemLite | AUC ChEBI | AUC LIPID MAPS | member more popular |",
             "|" + "---|" * 11]
    for cell in ["B", "B_pc (other)", "E (B_pc, enveda-180)", "C_gen"]:
        for wrong in (True, False):
            g = pt[(pt.cell == cell) & (pt.wrong == wrong)]
            if not len(g):
                continue
            disc = g[g.a_any != g.o_any]
            member_pop = np.where(disc.a_any > disc.o_any, disc.a_pop > disc.o_pop, disc.o_pop > disc.a_pop)
            lines.append(f"| {cell} | {'wrong' if wrong else 'right'} | {len(g):,} | {g.a_any.mean():.3f} | {g.o_any.mean():.3f} | {len(disc) / len(g):.3f} | "
                         f"{auc(g.a_any, g.o_any, np.ones(len(g))):.3f} / {auc(g.a_any, g.o_any, g.w):.3f} | "
                         f"{auc(g['a_PubChemLite'], g['o_PubChemLite'], np.ones(len(g))):.3f} | {auc(g['a_ChEBI'], g['o_ChEBI'], np.ones(len(g))):.3f} | "
                         f"{auc(g['a_LIPID MAPS'], g['o_LIPID MAPS'], np.ones(len(g))):.3f} | {member_pop.mean() if len(disc) else np.nan:.3f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "bio_prior_premise.md").write_text(text, encoding="utf-8")
    pt.to_parquet(paths.repo_root() / "runs" / "probes" / "bio_prior_premise.parquet", index=False)
    print(text, flush=True)


if __name__ == "__main__":
    main()
