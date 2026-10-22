#!/usr/bin/env python
"""Class 3: when the answer is generated but ranked wrong, what beats it? (2026-10-22; docs/experiments.md 03:00 UTC)

View C_gen of an M3 run: for queries whose answer is listed but not first, the highest-ranked candidate above it; for a random
sample of first-ranked answers, the best candidate below (reference). Each pair is classified as scripts/probes/isomer_anatomy.py does
(Murcko relation, Tanimoto, compound class), with the competitor's source (pool / PubChem / generated) and, when both are generated,
whether the generator made them with the same edit (scripts/generation_cv.py candidates' gen_edit: same edit at another site =
a site question, which a prior over edit sites learned from known natural products could address). Weighted by the base query's
analog-density weight (dm).

    python scripts/probes/cgen_anatomy.py [--m3-run runs/m3_20261020T195007Z_3] [--workers 3]

Writes runs/probes/cgen_anatomy.md and .parquet.
"""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import read_json
from isomer_anatomy import analyse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--right-sample", type=int, default=4000)
    args = parser.parse_args()
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "qidx_base", "view", "rank_m3"])
    res = res[res.view.eq("C_gen") & (res.rank_m3 > 0)].set_index("qidx")
    dens = pd.read_parquet(Path(cfg["m1_run"]) / "answer_density.parquet", columns=["qidx", "w_B_all"]).set_index("qidx").w_B_all
    res["w"] = dens.reindex(res.qidx_base).fillna(0.0).to_numpy()
    oof = ds.dataset(m3_run / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(res.index.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount()
    ans_pos = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
    oof = oof[oof.pos <= ans_pos.reindex(oof.qidx).to_numpy() + 5].reset_index(drop=True)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    key, smiles = np.empty(len(oof), object), np.empty(len(oof), object)
    src, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    m = src == 0
    key[m], smiles[m] = pool.official_key.to_numpy()[pid[m]], pool.output_smiles.to_numpy()[pid[m]]
    gen_run = Path(cfg["generated"]["run"])
    for s, path in ((1, Path(cfg["pubchem"]["run"]) / "structures.parquet"), (2, gen_run / "structures.parquet")):
        m = src == s
        ids, inv = np.unique(pid[m], return_inverse=True)
        t = pq.read_table(path, columns=["official_key", "output_smiles"]).take(ids).to_pandas()
        key[m], smiles[m] = t.official_key.to_numpy()[inv], t.output_smiles.to_numpy()[inv]
    oof["key"], oof["smiles"] = key, smiles
    # the generator's edit of each generated candidate, keyed by the base query (generation_cv.py candidates)
    cand = ds.dataset(gen_run / "candidates.parquet").to_table(columns=["qidx", "gen_id", "gen_edit", "gen_parents"],
                                                               filter=ds.field("qidx").isin(res.qidx_base.unique())).to_pandas()
    edit_of = cand.drop_duplicates(["qidx", "gen_id"]).set_index(["qidx", "gen_id"])
    pairs = []
    for q, g in oof.groupby("qidx", sort=True):
        a = g[g.is_answer.astype(bool)].iloc[0]
        wrong = int(res.at[q, "rank_m3"]) > 1
        other = g[g.key != a.key]
        other = other[other.pos < a.pos] if wrong else other[other.pos > a.pos]
        if not len(other):
            continue
        o = other.iloc[0]
        base = int(res.at[q, "qidx_base"])

        def edit(row):
            if int(row.source) != 2:
                return ""
            k = (base, int(row.id))
            return str(edit_of.gen_edit.get(k, "")) if k in edit_of.index else ""
        pairs.append((q, wrong, a.smiles, o.smiles, int(a.source), int(o.source), edit(a), edit(o)))
    pt = pd.DataFrame(pairs, columns=["qidx", "wrong", "a_smiles", "o_smiles", "a_source", "o_source", "a_edit", "o_edit"])
    right = pt[~pt.wrong]
    if len(right) > args.right_sample:
        pt = pd.concat([pt[pt.wrong], right.sample(args.right_sample, random_state=0)])
    with get_context("spawn").Pool(args.workers) as p:
        got = p.map(analyse, list(zip(pt.qidx, pt.a_smiles, pt.o_smiles)), chunksize=64)
    pt = pt.merge(pd.DataFrame(got), on="qidx")
    pt["w"] = res.w.reindex(pt.qidx).to_numpy(float)
    pt["same_edit"] = (pt.a_edit != "") & (pt.a_edit == pt.o_edit)
    pt.to_parquet(paths.repo_root() / "runs" / "probes" / "cgen_anatomy.parquet", index=False)
    err = pt[pt.wrong]
    tot_raw, tot_dm = len(err), err.w.sum()
    source_name = {0: "pool", 1: "PubChem", 2: "generated"}
    lines = ["# Class 3 (view C_gen): what beats a listed answer?", "",
             f"{len(pt[pt.wrong]):,} wrong queries (answer listed, not first); {len(pt[~pt.wrong]):,} right ones sampled. Shares raw / dm.", "",
             "| competitor source | relation | share of errors | Tanimoto median | same edit as the answer |", "|---|---|---|---:|---:|"]
    for (s, rel), g in err.groupby([err.o_source.map(source_name), "relation"]):
        if len(g) < 0.01 * tot_raw:
            continue
        lines.append(f"| {s} | {rel} | {len(g) / tot_raw:.3f} / {g.w.sum() / tot_dm:.3f} | {g.tanimoto.median():.2f} | "
                     f"{g.same_edit.mean():.3f} |")
    gg = err[(err.a_source == 2) & (err.o_source == 2)]
    lines += ["", f"Both generated: {len(gg) / tot_raw:.3f} / {gg.w.sum() / tot_dm:.3f} of the errors; same edit {gg.same_edit.mean():.3f} of them; "
              f"same edit and substituents moved (a site question) {((gg.same_edit) & (gg.relation == 'same scaffold, substituents moved')).mean():.3f}.",
              "Answer's class among the errors (dm): " + ", ".join(f"{k} {v:.2f}" for k, v in (err.groupby('class').w.sum() / tot_dm).sort_values(ascending=False).head(6).items())]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "cgen_anatomy.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
