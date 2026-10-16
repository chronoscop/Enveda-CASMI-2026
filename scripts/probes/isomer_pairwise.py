#!/usr/bin/env python
"""Our models on the isomer pairs of the ceiling check (2026-10-16 morning, companion of scripts/probes/isomer_ceiling.py): for
B view instances (E twins left out), the answer against ONE random candidate of its list with the same formula — same Murcko
scaffold (positional isomer) or not — and the share of pairs in which each evidence column (train_m3.py --dump-features table,
row-aligned with oof.parquet) and the ranker's OOF score favour the answer (ties half). Compare with the replicate-oracle win
rate (timsTOF same scaffold 0.84). Per query instrument (timsTOF / other); dpm weights. Read-only.

    python scripts/probes/isomer_pairwise.py --run runs/m3_<UTC> --features artifacts/novelty/v15_features.parquet [--sample 6000]

Writes runs/probes/isomer_pairwise_<run name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json
from isomer_ceiling import scaffold

COLUMNS = ["fwd_ll", "gfwd_ll", "ffwd_ll", "m2", "msf_expl", "s_lib", "pop_sid", "m3"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--sample", type=int, default=6000, help="B view instances (random, fixed seed)")
    args = parser.parse_args()
    run = Path(args.run)
    config = read_json(run / "config.json")
    m1 = Path(config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "qidx_base", "view", "pc_only", "query_instrument", "rank_m3"])
    res = res[res.view.eq("B") & ~res.pc_only.astype(bool) & (res.rank_m3 > 0)]
    res = res.sample(min(args.sample, len(res)), random_state=0)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    feats = pd.read_parquet(args.features, columns=["qidx"] + [c for c in COLUMNS if c != "m3"])
    if len(feats) != len(oof) or not (feats.qidx.to_numpy() == oof.qidx.to_numpy()).all():
        raise SystemExit("the feature table is not row-aligned with oof.parquet")
    keep = oof.qidx.isin(res.qidx).to_numpy()
    f = pd.concat([oof[keep].reset_index(drop=True), feats[keep].drop(columns=["qidx"]).reset_index(drop=True)], axis=1)
    del oof, feats
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles", "formula"])
    pc = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "output_smiles", "formula"]).set_index("pc_id")
    gen = pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles", "formula"]).set_index("gen_id")
    src, ids = f.source.to_numpy(), f.id.to_numpy(np.int64)
    smi, form = np.empty(len(f), object), np.empty(len(f), object)
    for s, table in ((0, None), (1, pc), (2, gen)):
        m = src == s
        if s == 0:
            smi[m], form[m] = pool.output_smiles.to_numpy()[ids[m]], pool.formula.to_numpy()[ids[m]]
        else:
            smi[m], form[m] = table.output_smiles.reindex(ids[m]).to_numpy(), table.formula.reindex(ids[m]).to_numpy()
    f["smiles"], f["formula"] = smi, form
    ans = f[f.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    f = f.join(ans.formula.rename("ans_formula"), on="qidx")
    iso = f[~f.is_answer.astype(bool) & (f.formula == f.ans_formula)]
    rng = np.random.default_rng(0)
    print(f"{len(res):,} instances, {len(iso):,} same-formula decoys; scaffolds ...", flush=True)
    scaf_cache = {}

    def sc(s):
        if s not in scaf_cache:
            scaf_cache[s] = scaffold(s)
        return scaf_cache[s]
    pairs = []
    for q, g in iso.groupby("qidx"):
        a = ans.loc[q]
        sa = sc(a.smiles)
        g = g.assign(same=[sc(s) == sa for s in g.smiles])
        for kind, part in (("same scaffold", g[g.same]), ("different scaffold", g[~g.same])):
            if len(part):
                b = part.iloc[rng.integers(len(part))]
                pairs.append((q, kind, *[(a[c], b[c]) for c in COLUMNS]))
    p = pd.DataFrame(pairs, columns=["qidx", "kind"] + COLUMNS)
    meta = res.set_index("qidx")
    p["tims"] = np.where(meta.query_instrument.reindex(p.qidx).eq("timstof").to_numpy(), "timsTOF", "other")
    density = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
    popularity = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx").w_pop
    base = meta.qidx_base.reindex(p.qidx).to_numpy()
    p["w"] = density.w_B_all.reindex(base).fillna(0.0).to_numpy() * popularity.reindex(base).fillna(1.0).to_numpy()
    lines = [f"# Our models on same-formula isomer pairs: {run.name}", "",
             "Answer vs one random same-formula candidate of its list; share of pairs where the column favours the answer "
             "(ties and missing values half / left out); dpm weights (raw shares in brackets). Replicate-oracle ceiling "
             "(isomer_ceiling.md): timsTOF same scaffold 0.84, different scaffold 0.95.", "",
             "| query instrument | isomer type | pairs | " + " | ".join(COLUMNS) + " |", "|---|---|---:|" + "---:|" * len(COLUMNS)]
    for (tims, kind), g in p.groupby(["tims", "kind"]):
        cells = []
        for c in COLUMNS:
            x = np.array([v[0] for v in g[c]], np.float64)
            y = np.array([v[1] for v in g[c]], np.float64)
            okm = np.isfinite(x) & np.isfinite(y)
            if c == "s_lib":
                okm &= (x != 0) | (y != 0)
            win = np.where(x > y, 1.0, np.where(x == y, 0.5, 0.0))
            w = g.w.to_numpy()
            cells.append(f"{(win[okm] * w[okm]).sum() / max(w[okm].sum(), 1e-12):.2f} ({win[okm].mean():.2f})" if okm.any() else "—")
        lines.append(f"| {tims} | {kind} | {len(g):,} | " + " | ".join(cells) + " |")
    out = paths.repo_root() / "runs" / "probes" / f"isomer_pairwise_{run.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
