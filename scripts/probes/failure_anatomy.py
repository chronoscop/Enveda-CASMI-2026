#!/usr/bin/env python
"""Failure anatomy (2026-10-16; the user's question: does the model fail on what it never saw, or on what it saw and did not
learn?). For each class-2 view instance (B, B_pc; E twins left out) whose answer is listed: the answer against its closest
competitor — the candidate ranked first when the answer is not (a failure), the runner-up when it is (a success). Per pair:
same formula?, Tanimoto of the Morgan radius-2 environments, and the training exposure of the environments that tell them
apart: environments of the answer missing from the competitor, each counted over the pool structures with spectra among
the instance's fold's M2 training rows (train_m2.fold_rows; the forward models train on the same rows). Exposure of a pair =
the count of its rarest answer-specific environment ("does the model know the part that makes the answer different?").
Tables (dpm weights, as the main cell; raw counts beside): failure rate by exposure band (a falling curve = data-limited,
"never saw it"; a flat high one = model-limited, "saw it, did not learn it"), and the formula / similarity profile of
failures. Read-only.

    PYTHONPATH=scripts python scripts/probes/failure_anatomy.py --run runs/m3_<UTC>

Writes runs/probes/failure_anatomy_<run name>.md and the per-instance table beside it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from casmi import paths
from casmi.assets import read_json
from train_m2 import dev_components, fold_rows

BANDS = [-1, 0, 9, 99, 999, 10 ** 9]
LABELS = ["0", "1-9", "10-99", "100-999", ">=1000"]


def environments(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(np.array(sorted(gen.GetSparseCountFingerprint(mol).GetNonzeroElements()), np.int64) if mol is not None else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    config = read_json(run / "config.json")
    m1 = Path(config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    r = pd.read_parquet(run / "results.parquet", columns=["qidx", "qidx_base", "view", "fold", "pc_only", "rank_m3", "is_np", "query_instrument"])
    r = r[r.view.isin(["B", "B_pc"]) & ~r.pc_only.astype(bool) & (r.rank_m3 > 0)].copy()
    density = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
    popularity = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx").w_pop
    r["w"] = density.w_B_all.reindex(r.qidx_base).fillna(0.0).to_numpy() * popularity.reindex(r.qidx_base).fillna(1.0).to_numpy()

    # the answer and its closest competitor per instance
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    oof = oof[oof.qidx.isin(r.qidx)].sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    oof["pos"] = oof.groupby("qidx").cumcount() + 1
    ans = oof[oof.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    first_wrong = oof[~oof.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    del oof
    r = r[r.qidx.isin(ans.index) & r.qidx.isin(first_wrong.index)]
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles", "formula"])
    pc = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "output_smiles", "formula"]).set_index("pc_id")
    gen = pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles", "formula"]).set_index("gen_id")

    def lookup(frame):
        src, ids = frame.source.to_numpy(), frame.id.to_numpy(np.int64)
        smi, form = np.empty(len(frame), object), np.empty(len(frame), object)
        for s, table in ((0, None), (1, pc), (2, gen)):
            m = src == s
            if s == 0:
                smi[m], form[m] = pool.output_smiles.to_numpy()[ids[m]], pool.formula.to_numpy()[ids[m]]
            else:
                smi[m], form[m] = table.output_smiles.reindex(ids[m]).to_numpy(), table.formula.reindex(ids[m]).to_numpy()
        return smi, form
    a, w_ = ans.reindex(r.qidx), first_wrong.reindex(r.qidx)
    r["ans_smiles"], r["ans_formula"] = lookup(a)
    r["comp_smiles"], r["comp_formula"] = lookup(w_)
    r["comp_source"] = w_.source.to_numpy()
    r["failure"] = r.rank_m3.to_numpy() > 1

    # training exposure per fold: Morgan environments of the pool structures with training spectra
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct_n"])
    code = pd.Series(np.arange(len(pool)), index=pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"]).official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    indptr = np.load(Path(read_json(Path(config["m2_run"]) / "config.json")["binned_dir"]) / "indptr.npy")
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(indptr) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    dev_flag = dev_components(meta, structures)
    has = {}
    for k in sorted(r.fold.unique()):
        _, rows = fold_rows(dirs, structures, usable, dev_flag, int(k))
        has[int(k)] = np.unique(lib_pool[rows])
    train_ids = np.unique(np.concatenate(list(has.values())))
    env = environments(pool.output_smiles.to_numpy()[train_ids])
    vocab = np.unique(np.concatenate([e for e in env if e is not None]))
    col = [np.searchsorted(vocab, e) if e is not None else np.zeros(0, np.int64) for e in env]
    mat = sparse.csr_matrix((np.ones(sum(len(c) for c in col), np.float32), np.concatenate(col),
                             np.concatenate([[0], np.cumsum([len(c) for c in col])])), shape=(len(train_ids), len(vocab)))
    counts = {}
    for k, ids in has.items():
        mask = np.isin(train_ids, ids).astype(np.float32)
        counts[k] = np.asarray(mat.T @ mask).ravel()
    print(f"{len(train_ids):,} training structures, {len(vocab):,} environments; {len(r):,} instances", flush=True)

    ea, ec = environments(r.ans_smiles.to_numpy()), environments(r.comp_smiles.to_numpy())
    exposure, n_specific, tanimoto = np.full(len(r), np.nan), np.zeros(len(r), np.int64), np.full(len(r), np.nan)
    folds = r.fold.to_numpy()
    for i in range(len(r)):
        x, y = ea[i], ec[i]
        if x is None or y is None:
            continue
        inter = np.intersect1d(x, y, assume_unique=True)
        tanimoto[i] = len(inter) / max(len(x) + len(y) - len(inter), 1)
        spec = np.setdiff1d(x, y, assume_unique=True)
        n_specific[i] = len(spec)
        if len(spec):
            pos = np.searchsorted(vocab, spec)
            known = (pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == spec)
            c = np.where(known, counts[int(folds[i])][np.minimum(pos, len(vocab) - 1)], 0.0)
            exposure[i] = c.min()
    r["exposure"], r["n_specific"], r["tanimoto"] = exposure, n_specific, tanimoto
    r["same_formula"] = r.ans_formula.to_numpy() == r.comp_formula.to_numpy()
    r["band"] = pd.cut(r.exposure.fillna(-2), [-3, -1.5] + BANDS[1:], labels=["no specific env"] + LABELS).astype(str)

    lines = [f"# Failure anatomy: {run.name}", "",
             f"{len(r):,} class-2 instances with the answer listed (B {int(r.view.eq('B').sum()):,}, B_pc {int(r.view.eq('B_pc').sum()):,}); "
             "weights dpm. Exposure = training structures containing the answer's rarest environment absent from its closest competitor.", ""]
    for v in ("B", "B_pc"):
        g = r[r.view.eq(v)]
        w = g.w.to_numpy()
        lines += [f"## {v}", "", "| exposure of the rarest answer-specific environment | n | weighted share | failure rate (weighted) | failure rate (raw) |",
                  "|---|---:|---:|---:|---:|"]
        for b in ["no specific env"] + LABELS:
            m = g.band.eq(b).to_numpy()
            if m.sum() == 0:
                continue
            lines.append(f"| {b} | {int(m.sum()):,} | {w[m].sum() / w.sum():.3f} | {(g.failure.to_numpy()[m] * w[m]).sum() / max(w[m].sum(), 1e-12):.3f} | "
                         f"{g.failure.to_numpy()[m].mean():.3f} |")
        f = g[g.failure]
        wf = f.w.to_numpy()
        lines += ["", f"Failures ({len(f):,}; weighted share of listed {wf.sum() / w.sum():.3f}): same formula as the winner "
                  f"{(f.same_formula.to_numpy() * wf).sum() / wf.sum():.3f}; Tanimoto (environments) median "
                  f"{np.nanmedian(f.tanimoto):.2f}; winner's source pool / PubChem / generated "
                  + " / ".join(f"{(wf * (f.comp_source.to_numpy() == s)).sum() / wf.sum():.2f}" for s in (0, 1, 2))
                  + f"; answers with no specific environment (competitor contains all of the answer's) "
                  f"{(wf * f.band.eq('no specific env').to_numpy()).sum() / wf.sum():.3f}", ""]
    out = paths.repo_root() / "runs" / "probes"
    r.drop(columns=["ans_smiles", "comp_smiles"]).to_parquet(out / f"failure_anatomy_{run.name}.parquet", index=False)
    text = "\n".join(lines) + "\n"
    (out / f"failure_anatomy_{run.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
