#!/usr/bin/env python
"""PAIRLAB, external set R2 (CASMI 2022 exam: 361 AnalytiCon NP standards + 31 eMolecules, Orbitrap; final B there = v27, the x17c
low branch + v16sv high branch, runs/probes/casmi22_exam). Same schema as the CV bench, file prefix ext_r2_, one pair per molecule:
error (B's rank != 1): w = top-1, a = the answer (its listed row at rank 2, else the label's SMILES); correct: a = top-1, w = top-2.
Identities, ranks, modes, fused scores: runs/probes/err_tax/ext_struct.parquet / ext_wide_r2_B.parquet (ERR-TAX). Spectra: the exam's
test.parquet curated as the submission does (data.library.curate_lists; adducts and condition vectors as submission.v3._forward_inputs).
Predictions: the final forward models of the x17c bundle (forward / forward2 / forward3: MLP, GNN, FragForward trained on every training
structure; an answer that is a training structure was seen by them: column a_in_train_pool flags the pool answers). MLP bits of every
candidate from its SMILES (chem.structures.structure_record: canonical tautomer ECFP4 + MACCS). Folds for cross-fitting: five
molecule-hash splits (seed 0); component = molecule. Placebo: another R2 molecule of the same adduct set, nearest mass.
Writes runs/probes/pairlab/ext_r2_{pairs,structures,spectra,pred_mlp,pred_gnn,pred_ffwd}.parquet.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
for p in ("src", "scripts", "scripts/probes", "scripts/probes/pairlab"):
    sys.path.insert(0, str(ROOT / p))
import build as B  # noqa: E402

EXAM = ROOT / "runs" / "probes" / "casmi22_exam" / "data" / "all"
BUNDLE = ROOT / "outputs" / "bundles" / "casmi-v3-x17c"
PREFIX = "ext_r2_"
QB0 = 10_000_000


def main():
    import torch
    from casmi.chem.structures import init_worker, structure_record
    from casmi.data.library import curate_lists
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.models.forward import ForwardScorer, load_forward
    from casmi.models.fragforward import FragForwardScorer, load_fragforward
    from casmi.submission.v3 import _forward_inputs
    E = pd.read_parquet(B.ERRTAX / "ext_struct.parquet")
    E = E[(E.set == "r2") & (E.con == "B")]
    Wx = pd.read_parquet(B.ERRTAX / "ext_wide_r2_B.parquet").set_index("molecule_id")
    mols = Wx.index.to_numpy()
    slot = {s: E[E.slot == s].set_index("molecule_id").reindex(mols) for s in ("top1", "top2", "answer")}
    r = Wx["rank"].fillna(0).to_numpy().astype(int)
    err = r != 1
    t1, t2, ta = slot["top1"], slot["top2"], slot["answer"]
    P = pd.DataFrame({"qidx": QB0 + np.arange(len(mols)), "molecule_id": mols, "subset": Wx.subset.to_numpy(), "rank": r, "is_error": err,
                      "status": Wx.status.to_numpy(), "wsrc": Wx.wsrc.to_numpy(), "mode": Wx["mode"].to_numpy(), "rr": Wx.rr.to_numpy(),
                      "high": Wx.high.to_numpy(bool), "s_star": t1.s_star.to_numpy(), "a_in_pool": Wx.answer_in_pool.to_numpy(bool),
                      "a_in_lib": Wx.answer_in_lib.to_numpy(bool)})
    P["qidx_base"] = P.qidx
    r1, r2 = r == 1, r == 2
    for col in ("source", "official_key", "smiles", "formula", "score", "in_full_lib", "z_H", "z_CC", "z_V", "mass_ppm"):
        P["w_" + col] = np.where(err, t1[col].to_numpy(object), t2[col].to_numpy(object))
        P["a_" + col] = np.where(r1, t1[col].to_numpy(object), np.where(r2, t2[col].to_numpy(object), ta[col].to_numpy(object)))
    # answers not in the list: the label's SMILES / key / formula
    na = ~(r1 | r2) & pd.isna(P.a_smiles).to_numpy()
    P.loc[na, "a_smiles"] = t1.answer_smiles.to_numpy()[na]
    P.loc[na, "a_official_key"] = t1.answer_key.to_numpy()[na]
    P.loc[na, "a_formula"] = t1.answer_formula.to_numpy()[na]
    P = P.rename(columns={"a_official_key": "a_key", "w_official_key": "w_key", "a_score": "fused_a", "w_score": "fused_w"})
    if not (P.a_key.to_numpy() == t1.answer_key.to_numpy()).all():
        raise SystemExit("answer keys")
    P["a_listed"] = r > 0
    P["same_formula"] = P.a_formula.to_numpy() == P.w_formula.to_numpy()
    P["margin12"] = t1.score.to_numpy(np.float64) - t2.score.to_numpy(np.float64)
    s1 = t1.source.to_numpy()
    inl = t1.in_full_lib.to_numpy().astype(bool)
    P["top1_class"] = np.where(s1 == 0, np.where(inl, "pool+ref", "pool-ref"), np.where(s1 == 1, "PubChem", np.where(s1 == 2, "generated", "none")))
    P["iso12"] = np.where(r1, t2.same_formula.to_numpy(bool), np.where(r2, t1.same_formula.to_numpy(bool), False))
    P["top2_exists"] = pd.notna(t2.official_key).to_numpy()
    codes = pd.factorize(P.molecule_id)[0]
    P["fold"] = np.random.default_rng(0).permutation(len(P))[codes] % 5
    P["component_id"] = P.molecule_id
    n_ac = (P.subset == "AnalytiCon").sum()
    P["w_r2"] = 1.0 / len(P)
    P["w_r2_ac"] = np.where(P.subset == "AnalytiCon", 1.0 / n_ac, 0.0)
    for c in ("w_source", "a_source"):
        P[c] = pd.to_numeric(P[c], errors="coerce").fillna(-1).astype(int)
    # structures: one per (key, smiles)
    sk = pd.concat([P[["a_key", "a_smiles", "a_formula"]].set_axis(["key", "smiles", "formula"], axis=1),
                    P[["w_key", "w_smiles", "w_formula"]].set_axis(["key", "smiles", "formula"], axis=1)])
    st = sk.dropna(subset=["smiles"]).drop_duplicates(["smiles"]).reset_index(drop=True)
    st["struct_id"] = np.arange(len(st))
    sid = pd.Series(st.struct_id.to_numpy(), index=st.smiles.to_numpy())
    P["a_struct"] = sid.reindex(P.a_smiles.to_numpy()).fillna(-1).astype(int).to_numpy()
    P["w_struct"] = sid.reindex(P.w_smiles.to_numpy()).fillna(-1).astype(int).to_numpy()
    init_worker()
    recs = [structure_record(s, False) for s in st.smiles]
    ok = np.array([rr_["status"] == "ok" for rr_ in recs])
    ecfp = np.stack([np.frombuffer(rr_["ecfp"], np.uint8) if o else np.zeros(256, np.uint8) for rr_, o in zip(recs, ok)])
    maccs = np.stack([np.frombuffer(rr_["maccs"], np.uint8) if o else np.zeros(21, np.uint8) for rr_, o in zip(recs, ok)])
    bits = unpack_fingerprints(ecfp, maccs)
    st["fp_ok"] = ok
    B.log(f"R2: {len(P)} molecules, {int(err.sum())} errors, {len(st)} structures (fingerprint failures {int((~ok).sum())})")
    # spectra
    test = pd.read_parquet(EXAM / "test.parquet").reset_index(drop=True)
    precursor = pd.to_numeric(test.precursor_mz, errors="coerce").to_numpy(np.float64)
    mz32, in32, offsets, _, _ = curate_lists(test.ms2_mzs.tolist(), test.ms2_normalized_intensities.tolist(), precursor)
    adducts, cond = _forward_inputs(test)
    cond = np.asarray(cond, np.float32)
    qmap = dict(zip(P.molecule_id, P.qidx))
    sp = pd.DataFrame({"qidx_base": test.molecule_id.map(qmap).to_numpy(), "spec_row": np.arange(len(test)), "adduct": adducts,
                       "precursor_mz": precursor, "instrument_type": test.instrument_type.to_numpy(), "ionization_mode": test.ionization_mode.to_numpy(),
                       "ce_min": np.nan, "ce_max": np.nan})
    sp = sp[sp.qidx_base.notna()].copy()
    sp["qidx_base"] = sp.qidx_base.astype(np.int64)
    sp = sp.sort_values(["qidx_base", "spec_row"], kind="stable").reset_index(drop=True)
    sp["spec_pos"] = sp.groupby("qidx_base").cumcount()
    rows = sp.spec_row.to_numpy()
    a, b = offsets[rows].astype(np.int64), offsets[rows + 1].astype(np.int64)
    sel = np.concatenate([np.arange(x, y) for x, y in zip(a, b)])
    offs = np.r_[0, np.cumsum(b - a)].astype(np.int32)
    tab = pa.Table.from_pandas(sp[["qidx_base", "spec_pos", "spec_row", "adduct", "precursor_mz", "instrument_type", "ionization_mode", "ce_min", "ce_max"]],
                               preserve_index=False)
    tab = tab.append_column("mz", pa.ListArray.from_arrays(pa.array(offs), pa.array(np.asarray(mz32[sel], np.float64))))
    tab = tab.append_column("intensity", pa.ListArray.from_arrays(pa.array(offs), pa.array(np.asarray(in32[sel], np.float32))))
    cv = cond[rows]
    tab = tab.append_column("cond", pa.FixedSizeListArray.from_arrays(pa.array(cv.reshape(-1)), cv.shape[1]))
    pq.write_table(tab, B.OUT / f"{PREFIX}spectra.parquet", compression="zstd")
    P["n_spectra"] = sp.groupby("qidx_base").size().reindex(P.qidx).to_numpy()
    # placebo: same adduct set, nearest mass, another molecule, key neither a nor w
    adset = sp.groupby("qidx_base").adduct.agg(lambda x: "|".join(sorted(set(x))))
    mass = sp.groupby("qidx_base").precursor_mz.mean()
    pb, pspec = [], []
    for i, q in enumerate(P.qidx.to_numpy()):
        cands = adset.index[(adset == adset[q]).to_numpy() & (adset.index != q)]
        cands = [c for c in cands if P.a_key.iat[c - QB0] not in (P.a_key.iat[i], P.w_key.iat[i])]
        if not cands:
            pb.append(-1)
            pspec.append([])
            continue
        d = min(cands, key=lambda c: abs(mass[c] - mass[q]))
        pb.append(int(d))
        rq, rd = sp[sp.qidx_base == q], sp[sp.qidx_base == d]
        pspec.append([int(rd.spec_pos.to_numpy()[np.flatnonzero(rd.adduct.to_numpy() == ad)[0]]) if (rd.adduct.to_numpy() == ad).any()
                      else int(rd.spec_pos.iat[0]) for ad in rq.adduct])
    P["placebo_base"], P["placebo_spec_pos"] = pb, pspec
    P["placebo_ppm"] = [(mass[d] - mass[q]) / mass[q] * 1e6 if d >= 0 else np.nan for q, d in zip(P.qidx, pb)]
    st.to_parquet(B.OUT / f"{PREFIX}structures.parquet", index=False)
    P.to_parquet(B.OUT / f"{PREFIX}pairs.parquet", index=False)
    # predictions with the final models
    device = torch.device("cuda")
    spec = {q: [(np.asarray(x.mz, np.float64), np.asarray(x.intensity, np.float64), float(x.precursor_mz), x.adduct, np.asarray(x.cond, np.float32))
                for x in g.itertuples(index=False)] for q, g in pq.read_table(B.OUT / f"{PREFIX}spectra.parquet").to_pandas().groupby("qidx_base", sort=True)}
    need = pd.concat([P[["qidx_base", "a_struct"]].set_axis(["q", "s"], axis=1), P[["qidx_base", "w_struct"]].set_axis(["q", "s"], axis=1)])
    need = need[need.s >= 0].drop_duplicates().sort_values(["q", "s"])
    smiles, formula = st.smiles.to_numpy(object), st.formula.to_numpy(object)
    ff = load_fragforward(BUNDLE, device, weights="forward3_best.pt")
    graphs = {s: B._struct_input((smiles[s], ff.support)) for s in need.s.unique().tolist()}
    groups = list(need.groupby("q", sort=True))
    for fam in ("mlp", "gnn", "ffwd"):
        if fam == "ffwd":
            scorer = FragForwardScorer(ff, device)
        else:
            w, v = ("forward_best.pt", "forward_vocab.npz") if fam == "mlp" else ("forward2_best.pt", "forward2_vocab.npz")
            model, vocab = load_forward(BUNDLE, device, weights=w, vocab=v)
            scorer = ForwardScorer(model, vocab, device)
            scorer._codes = vocab.codes
        col = B.Collector()
        col._sid = []
        for g0 in range(0, len(groups), 16):
            items, metas = [], []
            for q, grp in groups[g0:g0 + 16]:
                sids = grp.s.to_numpy()
                if fam == "mlp":
                    structs = torch.as_tensor(bits[sids], device=device).float()
                elif fam == "gnn":
                    structs = [graphs[s][0] for s in sids.tolist()]
                else:
                    structs = [graphs[s] for s in sids.tolist()]
                items.append((structs, list(formula[sids]), spec[q]))
                metas.append((q, sids))
            (B.predict_ffwd if fam == "ffwd" else B.predict_vocab)(scorer, items, [(m[0],) for m in metas], col)
            col._sid.append(metas)
        B.write_pred(fam, col, name=f"{PREFIX}pred_{fam}")
        del scorer
        torch.cuda.empty_cache()
    B.log("R2 done")


if __name__ == "__main__":
    main()
