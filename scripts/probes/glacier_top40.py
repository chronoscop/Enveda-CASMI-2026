#!/usr/bin/env python
"""Class-2 premise check with the external forward models (2026-10-16; the user's read: class 2 is the main gap to the public
plateau, whose isomer separation is ICEBERG / GLACIER re-ranking inside formula groups; our 2026-10-11 GLACIER probe on
PubChem lists was +0.034 stacked, n 217, n.s.): inputs for scoring the base ranker's top 40 with GLACIER (MassSpecGym-trained,
coleygroup/ms-pred; scripts/glacier/score_probe.py in the ms-pred environment).

    python scripts/probes/glacier_top40.py --oof runs/m3_<UTC> [--clean 200] [--msg 30]

View instances: the B and B_pc twins of fold-stratified base B queries with their answer listed; per fold --clean base queries
whose answer has no MassSpecGym spectra in its train or validation fold (unseen by GLACIER: the fair test, as class-2 test
molecules have no public spectra) and --msg whose answer has (leak check). Candidates: each instance's top 40 by the base
out-of-fold score. Outputs runs/glprobe40_<UTC>/: queries.parquet (qidx = view instance, qidx_base, view, fold, band, in_msg),
candidates.parquet (qidx, pc_id = source * 1e9 + id, smiles, source, id, m3, rank, is_answer, formula), spectra.parquet (the
base query's spectra per instance: peaks, precursor, adduct, mode, collision energy, instrument family).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

M1_RUN = "runs/m1_20261011T042236Z"
TOP = 40


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--clean", type=int, default=200, help="per fold")
    parser.add_argument("--msg", type=int, default=30, help="per fold (leak check)")
    args = parser.parse_args()
    run = Path(args.oof)
    config = read_json(run / "config.json")
    m1 = Path(M1_RUN)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    out = paths.new_run_dir("glprobe40")
    print("Run directory:", out, flush=True)
    queries = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "official_key"])
    density = pd.read_parquet(m1 / "answer_density.parquet", columns=["qidx", "maxT"]).set_index("qidx").maxT
    keys = pd.read_parquet(paths.repo_root() / "artifacts" / "massspecgym" / "official_keys.parquet")
    msg = set(keys.official_key[keys.msg_folds.str.contains("train|val")])
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"])
    listed = set(oof.qidx[oof.is_answer.astype(bool)])
    b = queries[queries.view.eq("B")].copy()
    b = b[b.qidx.isin(listed) & (b.qidx + 10_000_000).isin(listed)]   # both twins list their answer
    b["in_msg"] = b.official_key.isin(msg)
    b["band"] = pd.cut(density.reindex(b.qidx).to_numpy(), [-1, 0.5, 0.7, 2], labels=["<0.5", "0.5-0.7", ">=0.7"]).astype(str)
    rng_state = 0
    parts = []
    for (fold, in_msg), g in b.groupby(["fold", "in_msg"]):
        parts.append(g.sample(min(args.msg if in_msg else args.clean, len(g)), random_state=rng_state))
    sample = pd.concat(parts)
    inst = pd.concat([sample.assign(view="B"), sample.assign(view="B_pc", qidx=sample.qidx + 10_000_000)])
    inst = inst.assign(qidx_base=inst.qidx % 10_000_000)
    print(sample.groupby(["in_msg", "band"]).size().to_string(), flush=True)
    top = oof[oof.qidx.isin(inst.qidx)].sort_values(["qidx", "m3"], ascending=[True, False])
    top["rank"] = top.groupby("qidx").cumcount() + 1
    top = top[top["rank"] <= TOP].copy()
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles", "formula"])
    pc = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "output_smiles", "formula"]).set_index("pc_id")
    gen = pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles", "formula"]).set_index("gen_id")
    src, ids = top.source.to_numpy(), top.id.to_numpy(np.int64)
    smiles, formula = np.empty(len(top), dtype=object), np.empty(len(top), dtype=object)
    for s, table in ((0, None), (1, pc), (2, gen)):
        m = src == s
        if s == 0:
            smiles[m], formula[m] = pool.output_smiles.to_numpy()[ids[m]], pool.formula.to_numpy()[ids[m]]
        else:
            smiles[m], formula[m] = table.output_smiles.reindex(ids[m]).to_numpy(), table.formula.reindex(ids[m]).to_numpy()
    top = top.assign(pc_id=src.astype(np.int64) * 1_000_000_000 + ids, smiles=smiles, formula=formula)
    top[["qidx", "pc_id", "smiles", "source", "id", "m3", "rank", "is_answer", "formula"]].to_parquet(out / "candidates.parquet", index=False)
    answer_in_top = top[top.is_answer.astype(bool)].groupby("qidx").size()
    inst["answer_in_top40"] = inst.qidx.isin(answer_in_top.index)
    inst[["qidx", "qidx_base", "view", "fold", "band", "in_msg", "answer_in_top40"]].to_parquet(out / "queries.parquet", index=False)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["precursor_mz", "adduct", "ionization_mode", "ce_min", "ce_max", "instrument_family"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    qid = queries.set_index("qidx").query_id
    rows = []
    for r in inst.itertuples(index=False):
        for row in np.asarray(cv_rows[qid[r.qidx_base]], np.int64):
            a, e = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            m = meta.iloc[row]
            ce = float(np.nanmean([m.ce_min, m.ce_max])) if np.isfinite([m.ce_min, m.ce_max]).any() else np.nan
            rows.append({"qidx": r.qidx, "row": int(row), "mz": np.asarray(lib["mz"][a:e], np.float64),
                         "intensity": np.asarray(lib["intensity"][a:e], np.float64), "precursor_mz": float(m.precursor_mz),
                         "adduct": str(m.adduct), "mode": str(m.ionization_mode), "ce": ce, "instrument": str(m.instrument_family)})
    spectra = pd.DataFrame(rows)
    spectra.to_parquet(out / "spectra.parquet", index=False)
    print(f"{len(inst):,} view instances ({int(inst.answer_in_top40.mean() * 100)}% with the answer in the top {TOP}), {len(top):,} candidates, "
          f"{len(spectra):,} spectra (positive {spectra['mode'].eq('positive').mean():.2f})", flush=True)


if __name__ == "__main__":
    main()
