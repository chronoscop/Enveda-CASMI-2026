#!/usr/bin/env python
"""PAIRLAB: one compact bench of final B's pairs on the five CV folds, for premise checks of new isomer-discrimination evidence.

Every one of the 93,348 CV view instances is one pair (a = the answer, w = the other candidate):
  error instance (B's rank != 1): w = B's top-1 (the winner), a = the answer (listed at rank r, or absent: its pool row)
  correct instance (rank 1):       w = B's top-2 (the runner-up), a = the answer (= top-1); the contrast class a swap rule must not break
Instances, ranks, modes, fused scores and stored evidence features: runs/probes/err_tax/cv_wide_B.parquet (ERR-TAX, final B = v36 on
CV: s* >= 0.8 -> v16sv, else .5 z H + .5 z CC); identities: cv_rows / cv_struct.parquet. Population masks and composite weights:
err_tax/analyse.pop_masks, err_tax/modes.composite_weights, late_tail.Yardstick (raw / dm / dpm).
Query spectra: every spectrum of the instance's base query (B_pc / C_gen / A_x twins share their base's), as the forward models saw them
(library mz / intensity arrays, adduct, precursor m/z, condition vector of artifacts/binned/394d5b4a3af8a385).
Predicted spectra (stage 'predict', GPU): for both candidates under each query spectrum's own adduct and condition, the production fold
forward models that feed the low frame (runs/fwdcv_20261020T132042Z{,_2,_3}: MLP, GNN, FragForward; the fold-k model never saw fold k's
structures): per (base query, structure, spectrum, family) the scorer's ll and cosine / matched mass and the top-K predicted peaks after
merging entries of one fragment formula (MLP / GNN: fragment ion formula code, chem/decompose.pack; FragForward: piece formula code,
hydrogen shift and the piece's index in chem/fragments.fragment_sets(smiles, support) -> its atoms).
Placebo: per instance another base query of the same adduct set and instrument (fallbacks recorded), different component, whose
official key is neither candidate's, nearest in mass; each real spectrum is mapped to the placebo spectrum of the same adduct with the
nearest condition vector (exact match flagged).

    python scripts/probes/pairlab/build.py --stage pairs
    python scripts/probes/pairlab/build.py --stage predict --workers 28
Writes runs/probes/pairlab/{pairs,structures,spectra,pred}.parquet and build.json.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
for p in ("src", "scripts", "scripts/probes", "scripts/probes/dreams_ft", "scripts/probes/err_tax"):
    sys.path.insert(0, str(ROOT / p))

OUT = ROOT / "runs" / "probes" / "pairlab"
ERRTAX = ROOT / "runs" / "probes" / "err_tax"
HOT0 = ROOT / "runs" / "m3_20261025T063530Z"
M1 = ROOT / "runs" / "m1_20261011T042236Z"
POOL = ROOT / "artifacts" / "pool" / "5af2c82e445b5e69"
PC = ROOT / "runs" / "pcx_20261014T172314Z" / "structures.parquet"
GEN = {"low": ROOT / "runs" / "gen_20261020T084817Z" / "structures.parquet", "high": ROOT / "runs" / "gen_20261015T043315Z" / "structures.parquet"}
FWDCV = {"mlp": ROOT / "runs" / "fwdcv_20261020T132042Z", "gnn": ROOT / "runs" / "fwdcv_20261020T132042Z_2",
         "ffwd": ROOT / "runs" / "fwdcv_20261020T132042Z_3"}
FAMILY_CODE = {"mlp": 0, "gnn": 1, "ffwd": 2}
STORED = {"mlp": "f_fwd_ll", "gnn": "f_gfwd_ll", "ffwd": "f_ffwd_ll"}
FEATS = ["f_in_lib", "f_s_lib", "f_g", "f_m2", "f_m2C", "f_fwd_ll", "f_gfwd_ll", "f_ffwd_ll", "f_pop", "f_pop_lit", "f_sp_np",
         "f_msf_expl", "f_fam_parents", "f_mass_ppm", "z_H", "z_CC", "z_HC", "z_NM", "z_NC", "v_score"]
K_RAW, K_KEEP = 64, 24
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------- stage: pairs
def stage_pairs():
    from late_tail import Yardstick
    from analyse import pop_masks
    from modes import composite_weights, fused
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_parquet(HOT0 / "results.parquet")
    inst = res.qidx.to_numpy()
    stick = Yardstick(res, M1, 2)
    masks = pop_masks(res)
    comps = composite_weights(res, masks, stick)
    W = pd.read_parquet(ERRTAX / "cv_wide_B.parquet").reindex(inst)
    L = pd.read_parquet(ERRTAX / "cv_rows.parquet", columns=["qidx", "con", "slot", "source", "id", "gen_table", "exists"])
    S = pd.read_parquet(ERRTAX / "cv_struct.parquet", columns=["key", "smiles", "formula"])
    L = pd.concat([L, S], axis=1)
    L = L[L.con == "B"]
    slot = {s: L[L.slot == s].set_index("qidx").reindex(inst) for s in ("top1", "top2", "answer")}
    r = W["rank"].to_numpy()
    err = r != 1
    log(f"instances {len(inst):,}; errors {err.sum():,}")
    P = pd.DataFrame({"qidx": inst, "qidx_base": res.qidx_base.to_numpy(), "query_id": res.query_id.to_numpy(), "fold": res.fold.to_numpy(),
                      "view": res.view.to_numpy(), "component_id": res.component_id.to_numpy(), "is_np": res.is_np.to_numpy(bool),
                      "pc_only": res.pc_only.to_numpy(bool), "query_instrument": res.query_instrument.to_numpy(),
                      "query_lib": res.query_lib.to_numpy(), "n_spectra": res.n_spectra.to_numpy(), "mass": res.mass.to_numpy(),
                      "s_star": res.s_star.to_numpy(), "high": W.high_1.to_numpy(bool), "rank": r, "is_error": err,
                      "status": W.status.to_numpy(), "wsrc": W.wsrc.to_numpy(), "mode": W["mode"].to_numpy(), "rr": W.rr.to_numpy()})
    for name, m in masks.items():
        P["pop_" + name.replace(" ", "_").replace("(全)", "all")] = m
    for wname in ("dm", "dpm"):
        P["w_" + wname] = stick.weights[wname]
    P["w_np12"], P["w_np13"], P["w_wide"] = comps["NP-tims 1-2"], comps["NP-tims 1-3"], comps["wide 1-2 (dm)"]
    # the pair's two candidates: a = answer, w = winner (error) / runner-up (correct)
    # a's row = the answer's row in B's final list: top-1 (rank 1), top-2 (rank 2: the row a top-2 swap moves; on the high branch the
    # V frame's row, whose (source, id) can differ from the low frame's answer row), else the answer slot (low frame row; absent: pool)
    t1, t2, ta = slot["top1"], slot["top2"], slot["answer"]
    r1, r2 = r == 1, r == 2
    for col in ("source", "id", "gen_table", "key", "smiles", "formula"):
        P["w_" + col] = np.where(err, t1[col].to_numpy(object), t2[col].to_numpy(object))
        P["a_" + col] = np.where(r1, t1[col].to_numpy(object), np.where(r2, t2[col].to_numpy(object), ta[col].to_numpy(object)))
    absent = ~ta.exists.to_numpy(bool)
    if absent.sum() != (r == 0).sum():
        raise SystemExit("absent answers != rank 0")
    # absent answers: the pool row of the answer
    apid = res.answer_pool_id.to_numpy()
    if (apid[absent] < 0).any():
        raise SystemExit("an absent answer has no pool row")
    pool = pd.read_parquet(POOL / "pool.parquet", columns=["official_key", "output_smiles", "formula"])
    P.loc[absent, "a_source"] = 0
    P.loc[absent, "a_id"] = apid[absent]
    P.loc[absent, "a_gen_table"] = ""
    P.loc[absent, "a_key"] = pool.official_key.to_numpy()[apid[absent]]
    P.loc[absent, "a_smiles"] = pool.output_smiles.to_numpy()[apid[absent]]
    P.loc[absent, "a_formula"] = pool.formula.to_numpy()[apid[absent]]
    if not (P.a_key.to_numpy() == res.official_key.to_numpy()).all():
        raise SystemExit("answer keys differ from the instances' official keys")
    for c in ("source", "id"):
        P["a_" + c] = P["a_" + c].astype(np.int64)
        P["w_" + c] = P["w_" + c].astype(np.int64)
    P["a_listed"] = ~absent
    P["a_is_top1"] = ~err
    P["a_is_top2"] = r == 2
    P["w_rank"] = np.where(err, 1, 2)
    P["same_formula"] = P.a_formula.to_numpy() == P.w_formula.to_numpy()
    P["tanimoto"] = np.where(err, W.tanimoto_1.to_numpy(), W.tanimoto_2.to_numpy())
    P["same_scaffold"] = np.where(err, W.same_scaffold_1.to_numpy(object), W.same_scaffold_2.to_numpy(object)).astype(bool)
    # fused scores of final B (the construction's own score of each row), margin top-1 - top-2, stored features
    f1, f2, fa = fused(W, "B", "_1"), fused(W, "B", "_2"), fused(W, "B", "_a")
    P["fused_1"], P["fused_2"] = f1, f2
    P["fused_a"] = np.where(r1, f1, np.where(r2, f2, fa))
    P["fused_w"] = np.where(err, f1, f2)
    P["margin12"] = f1 - f2
    P["top2_key"] = t2.key.to_numpy(object)
    for c in FEATS:
        for who, suf in (("a", None), ("w", None)):
            if who == "a":
                v = np.where(r1, W[c + "_1"].to_numpy(np.float64), np.where(r2, W[c + "_2"].to_numpy(np.float64), W[c + "_a"].to_numpy(np.float64)))
            else:
                v = np.where(err, W[c + "_1"].to_numpy(np.float64), W[c + "_2"].to_numpy(np.float64))
            P[f"{who}_{c}"] = v
    # top-1 class as ERR-SWAP defines it (pool with / without reference spectra in the fold's library, PubChem, generated)
    s1 = W.source_1.to_numpy()
    inl1 = W.f_in_lib_1.to_numpy(np.float64)
    inl1 = np.where(np.isnan(inl1), W.in_full_lib_1.to_numpy().astype(float), inl1)
    P["top1_class"] = np.where(s1 == 0, np.where(inl1 > 0, "pool+ref", "pool-ref"), np.where(s1 == 1, "PubChem", np.where(s1 == 2, "generated", "none")))
    P["iso12"] = np.where(r == 1, W.same_formula_2.to_numpy(bool), np.where(r == 2, W.same_formula_1.to_numpy(bool), False))
    P["top2_exists"] = W.source_2.to_numpy() >= 0
    # structures (one per (source, gen_table, id)): SMILES / formula / key / fingerprint location
    sk = pd.concat([P[["a_source", "a_gen_table", "a_id", "a_key", "a_smiles", "a_formula"]].set_axis(["source", "gen_table", "id", "key", "smiles", "formula"], axis=1),
                    P[["w_source", "w_gen_table", "w_id", "w_key", "w_smiles", "w_formula"]].set_axis(["source", "gen_table", "id", "key", "smiles", "formula"], axis=1)])
    sk["gen_table"] = sk.gen_table.fillna("").astype(str)
    st = sk.drop_duplicates(["source", "gen_table", "id"]).reset_index(drop=True)
    st["struct_id"] = np.arange(len(st), dtype=np.int64)
    idx = pd.MultiIndex.from_frame(st[["source", "gen_table", "id"]])
    for who in ("a", "w"):
        P[f"{who}_gen_table"] = P[f"{who}_gen_table"].fillna("").astype(str)
        P[f"{who}_struct"] = idx.get_indexer(pd.MultiIndex.from_frame(P[[f"{who}_source", f"{who}_gen_table", f"{who}_id"]].set_axis(["source", "gen_table", "id"], axis=1)))
    if (P.a_struct < 0).any() or (P.w_struct < 0).any():
        raise SystemExit("structure index")
    log(f"structures {len(st):,}")
    # spectra of every base query (instances' bases and every base as a placebo donor)
    mq = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "official_key", "component_id", "query_instrument", "mass"])
    dirs = json.loads((M1 / "stage1.json").read_text())["dirs"]
    cvq = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet", columns=["adduct", "precursor_mz", "instrument_type", "ionization_mode", "ce_min", "ce_max"])
    lib = {k: np.load(Path(dirs["library"]) / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    binned = json.loads((Path(json.loads((FWDCV["mlp"] / "config.json").read_text())["models"]["0"]) / "config.json").read_text())["binned_dir"]
    cond = np.load(Path(binned) / "cond.npy", mmap_mode="r")
    recs = []
    for q, qid in zip(mq.qidx.to_numpy(), mq.query_id.to_numpy()):
        for j, row in enumerate(np.asarray(cvq[qid], np.int64)):
            recs.append((q, j, row))
    sp = pd.DataFrame(recs, columns=["qidx_base", "spec_pos", "spec_row"])
    rows = sp.spec_row.to_numpy()
    a, b = lib["offsets"][rows].astype(np.int64), lib["offsets"][rows + 1].astype(np.int64)
    sel = np.concatenate([np.arange(x, y) for x, y in zip(a, b)])
    offs = np.r_[0, np.cumsum(b - a)].astype(np.int32)
    sp["adduct"] = meta.adduct.to_numpy()[rows]
    sp["precursor_mz"] = meta.precursor_mz.to_numpy()[rows]
    sp["instrument_type"] = meta.instrument_type.to_numpy()[rows]
    sp["ionization_mode"] = meta.ionization_mode.to_numpy()[rows]
    sp["ce_min"], sp["ce_max"] = meta.ce_min.to_numpy()[rows], meta.ce_max.to_numpy()[rows]
    cv = np.asarray(cond[rows], np.float32)
    tab = pa.Table.from_pandas(sp, preserve_index=False)
    tab = tab.append_column("mz", pa.ListArray.from_arrays(pa.array(offs), pa.array(np.asarray(lib["mz"][sel], np.float64))))
    tab = tab.append_column("intensity", pa.ListArray.from_arrays(pa.array(offs), pa.array(np.asarray(lib["intensity"][sel], np.float32))))
    tab = tab.append_column("cond", pa.FixedSizeListArray.from_arrays(pa.array(cv.reshape(-1)), cv.shape[1]))
    pq.write_table(tab, OUT / "spectra.parquet", compression="zstd")
    log(f"spectra {len(sp):,} of {mq.qidx.nunique():,} base queries")
    # placebo
    P = placebo(P, mq, sp, cv)
    st.to_parquet(OUT / "structures.parquet", index=False)
    P.to_parquet(OUT / "pairs.parquet", index=False, compression="zstd")
    info = {"instances": len(P), "errors": int(err.sum()), "structures": len(st), "spectra": len(sp), "base_queries": int(mq.qidx.nunique()),
            "placebo_level": P.placebo_level.value_counts().to_dict(), "placebo_abs_ppm_median": float(P.placebo_ppm.abs().median()),
            "placebo_cond_exact_all": float(P.placebo_cond_exact.mean())}
    (OUT / "build_pairs.json").write_text(json.dumps(info, indent=1, default=str))
    log("pairs written", info)


def placebo(P, mq, sp, cv):
    """Per instance: a donor base query (different component, key not a or w), same adduct set + instrument (level 0), same main adduct +
    instrument (1), same main adduct (2); nearest mass. Each real spectrum -> donor spectrum of the same adduct with the nearest cond."""
    g = sp.groupby("qidx_base", sort=True)
    adducts = g.adduct.agg(lambda x: "|".join(sorted(set(x))))
    main = g.adduct.agg(lambda x: x.value_counts().index[0])
    base = mq.set_index("qidx").reindex(adducts.index)
    B = pd.DataFrame({"qidx": adducts.index, "adducts": adducts.to_numpy(), "main": main.to_numpy(), "inst": base.query_instrument.to_numpy(),
                      "mass": base.mass.to_numpy(), "comp": base.component_id.to_numpy(), "key": base.official_key.to_numpy()})
    levels = [["adducts", "inst"], ["main", "inst"], ["main"]]
    sorted_groups = []
    for cols in levels:
        d = {}
        for k, grp in B.groupby(cols, sort=False):
            grp = grp.sort_values("mass", kind="stable")
            d[k if isinstance(k, tuple) else (k,)] = (grp.mass.to_numpy(), grp.qidx.to_numpy(), grp.comp.to_numpy(), grp.key.to_numpy())
        sorted_groups.append(d)
    Bi = B.set_index("qidx")
    out_q = np.full(len(P), -1, np.int64)
    out_lvl = np.full(len(P), -1, np.int8)
    out_ppm = np.full(len(P), np.nan)
    qb, comp, ak, wk = P.qidx_base.to_numpy(), P.component_id.to_numpy(), P.a_key.to_numpy(), P.w_key.to_numpy()
    for i in range(len(P)):
        row = Bi.loc[qb[i]]
        m = row.mass
        for lvl, cols in enumerate(levels):
            key = tuple(row[c] for c in cols)
            masses, qs, comps, keys = sorted_groups[lvl][key]
            pos = np.searchsorted(masses, m)
            best = None
            lo, hi = pos - 1, pos
            for _ in range(60):
                cand = []
                if lo >= 0:
                    cand.append(lo)
                if hi < len(masses):
                    cand.append(hi)
                if not cand:
                    break
                j = min(cand, key=lambda t: abs(masses[t] - m))
                if j == lo:
                    lo -= 1
                else:
                    hi += 1
                if comps[j] != comp[i] and keys[j] != ak[i] and keys[j] != wk[i] and qs[j] != qb[i]:
                    best = j
                    break
            if best is not None:
                out_q[i], out_lvl[i], out_ppm[i] = qs[best], lvl, (masses[best] - m) / m * 1e6
                break
    P["placebo_base"], P["placebo_level"], P["placebo_ppm"] = out_q, out_lvl, out_ppm
    # spectrum map: real spec_pos -> donor spec_pos (same adduct, nearest cond; any adduct if none)
    spos = {q: (grp.spec_pos.to_numpy(), grp.adduct.to_numpy(), grp.index.to_numpy()) for q, grp in sp.groupby("qidx_base", sort=False)}
    maps, exact = {}, {}
    pairs_needed = set(zip(qb.tolist(), out_q.tolist()))
    for q, d in pairs_needed:
        if d < 0:
            maps[(q, d)], exact[(q, d)] = [], False
            continue
        rp, ra, ri = spos[q]
        dp, da, di = spos[d]
        mp, ex = [], True
        for j in range(len(rp)):
            same = np.flatnonzero(da == ra[j])
            cands = same if len(same) else np.arange(len(dp))
            dist = np.abs(cv[di[cands]] - cv[ri[j]]).sum(axis=1)
            k = cands[int(np.argmin(dist))]
            mp.append(int(dp[k]))
            ex &= bool(len(same)) and float(dist.min()) < 1e-6
        maps[(q, d)], exact[(q, d)] = mp, ex
    P["placebo_spec_pos"] = [maps[(q, d)] for q, d in zip(qb.tolist(), out_q.tolist())]
    P["placebo_cond_exact"] = [exact[(q, d)] for q, d in zip(qb.tolist(), out_q.tolist())]
    log(f"placebo: levels {pd.Series(out_lvl).value_counts().to_dict()}; |ppm| median {np.nanmedian(np.abs(out_ppm)):.1f}; "
        f"cond exact {np.mean(P.placebo_cond_exact):.3f}")
    return P


# -------------------------------------------------------------------------------------------------------------- stage: predict
def fp_bits(st):
    """[n, 2215] uint8 ECFP4 + MACCS bits of each structure, from its own table (pool npy, PubChem / generator structures)."""
    from casmi.models.fingerprint import unpack_fingerprints
    out = np.zeros((len(st), 2215), np.uint8)
    m = (st.source == 0).to_numpy()
    if m.any():
        ids = st.id.to_numpy()[m]
        e, mc = np.load(POOL / "ecfp4_2048.npy", mmap_mode="r"), np.load(POOL / "maccs167.npy", mmap_mode="r")
        out[m] = unpack_fingerprints(np.asarray(e[ids]), np.asarray(mc[ids]))
    for src, gt, path, idcol in ((1, "", PC, "pc_id"), (2, "low", GEN["low"], "gen_id"), (2, "high", GEN["high"], "gen_id")):
        m = ((st.source == src) & (st.gen_table == gt)).to_numpy() if src == 2 else (st.source == src).to_numpy()
        if not m.any():
            continue
        ids = st.id.to_numpy()[m]
        t = pq.read_table(path, columns=[idcol, "ecfp", "maccs"])
        if not np.array_equal(t.column(idcol).to_numpy()[:1000], np.arange(min(1000, len(t)))):
            raise SystemExit(f"{path}: id is not the row position")
        sub = t.take(pa.array(ids.astype(np.int64)))
        e = np.frombuffer(b"".join(sub.column("ecfp").to_pylist()), np.uint8).reshape(len(ids), -1)
        mc = np.frombuffer(b"".join(sub.column("maccs").to_pylist()), np.uint8).reshape(len(ids), -1)
        out[m] = unpack_fingerprints(e, mc)
        del t
    return out


def _struct_input(task):
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    smiles, support = task
    return featurize(smiles), fragment_sets(smiles, support=support)


class Collector:
    """Flat per-(item, candidate, spectrum) records: ll, cos, null, and the merged top-K peaks."""

    def __init__(self):
        self.meta, self.mz, self.prob, self.code, self.shift, self.piece, self.n = [], [], [], [], [], [], []

    def add(self, meta, mz, prob, code, shift=None, piece=None):
        self.meta.append(meta)
        self.mz.append(mz.astype(np.float32))
        self.prob.append(prob.astype(np.float32))
        self.code.append(code.astype(np.int64))
        self.shift.append((shift if shift is not None else np.zeros(len(mz))).astype(np.int8))
        self.piece.append((piece if piece is not None else np.full(len(mz), -1)).astype(np.int32))


def merge_top(row_ids, key, prob, k):
    """Per row: entries of one key summed, the k most probable kept (by summed probability, descending). Returns (row, index of the
    group's first entry in the input order, summed probability); input order within a row should be by descending probability, so the
    first entry is the group's most probable one."""
    o = np.lexsort((key, row_ids))
    r, kk, p = row_ids[o], key[o], prob[o]
    new = np.r_[True, (r[1:] != r[:-1]) | (kk[1:] != kk[:-1])]
    gid = np.cumsum(new) - 1
    ps = np.bincount(gid, weights=p)
    # first input position of each group (o is stable: the first of a group in o is its earliest input index)
    first = o[np.flatnonzero(new)]
    gr = r[np.flatnonzero(new)]
    o2 = np.lexsort((-ps, gr))
    gr, first, ps = gr[o2], first[o2], ps[o2]
    start = np.r_[0, np.flatnonzero(gr[1:] != gr[:-1]) + 1] if len(gr) else np.zeros(0, np.int64)
    pos = np.arange(len(gr)) - np.repeat(start, np.diff(np.r_[start, len(gr)]))
    keep = pos < k
    return gr[keep], first[keep], ps[keep]


def predict_vocab(scorer, items, metas, col):
    """MLP / GNN: forward.ForwardScorer.score_many with, per row, the top K_KEEP merged predicted peaks (fragment formula codes)."""
    import torch
    from casmi.chem.decompose import ELECTRON, pack
    from casmi.models.forward import FragEmb, masked_log_softmax, valid_entries, matched_cosine
    with torch.no_grad():
        parts = [scorer.model.embed(it[0]).float() for it in items]
        all_emb = (FragEmb.cat(parts) if isinstance(parts[0], FragEmb) else torch.cat(parts))
        offsets = np.concatenate(([0], np.cumsum([len(it[1]) for it in items])))
        rows, peaks = [], []
        for k, (_, formulas, spectra) in enumerate(items):
            for j, (mz, inten, prec, adduct, cond) in enumerate(spectra):
                pk = scorer._peaks(mz, inten, prec)
                if pk is None:
                    continue
                peaks.append(pk)
                for i, f in enumerate(formulas):
                    rows.append((k, i, len(peaks) - 1, scorer._ion(f, adduct), np.asarray(cond, np.float32), j))
        codes_v = torch.as_tensor(np.asarray(scorer_codes(scorer)), device=scorer.device)
        for s in range(0, len(rows), scorer.batch_rows):
            chunk = rows[s:s + scorer.batch_rows]
            ok = np.array([r[3] is not None for r in chunk])
            emb = all_emb[torch.as_tensor([offsets[r[0]] + r[1] for r in chunk], device=scorer.device)]
            ion_np = np.stack([r[3][0] if r[3] is not None else np.zeros(scorer.counts.shape[1], np.int64) for r in chunk])
            ion = torch.as_tensor(ion_np, device=scorer.device)
            z = torch.as_tensor([r[3][1] if r[3] is not None else 1 for r in chunk], device=scorer.device)
            cnd = torch.as_tensor(np.stack([r[4] for r in chunk]), device=scorer.device)
            width = max(len(peaks[r[2]][0]) for r in chunk)
            obs_mz, obs_y = np.zeros((len(chunk), width)), np.zeros((len(chunk), width))
            for jj, r in enumerate(chunk):
                m_, y_ = peaks[r[2]]
                obs_mz[jj, :len(m_)], obs_y[jj, :len(y_)] = m_, y_
            obs_mz, obs_y = torch.as_tensor(obs_mz, device=scorer.device), torch.as_tensor(obs_y, device=scorer.device)
            logits = scorer.model.head_logits(emb, ion, cnd, z=z)
            logp = masked_log_softmax(logits, valid_entries(scorer.counts, scorer.is_loss, ion))
            p, idx = logp.exp().topk(scorer.top, dim=1)
            ion_mass = ion.to(torch.float64) @ scorer._electron_masses
            v_mass = scorer.masses[idx]
            frag = torch.where(scorer.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
            tol = torch.clamp(obs_mz * scorer.ppm * 1e-6, min=scorer.tol_abs)
            tol = torch.where(obs_y > 0, tol, torch.full_like(tol, -1.0))
            near = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
            q = (p.double()[:, :, None] * near).sum(dim=1).float()
            y = obs_y.float()
            ll = (y * torch.log(q + scorer.eps)).sum(dim=1).cpu().numpy()
            cos = matched_cosine(q, y).cpu().numpy()
            pk_p, pk_m = p[:, :K_RAW].cpu().numpy(), frag[:, :K_RAW].cpu().numpy()
            is_loss = scorer.is_loss[idx[:, :K_RAW]].cpu().numpy()
            vcode = codes_v[idx[:, :K_RAW]].cpu().numpy()
            ion_code = pack(ion_np)
            fcode = np.where(is_loss, ion_code[:, None] - vcode, vcode)
            rid = np.repeat(np.arange(len(chunk)), K_RAW)
            fc, fm = fcode.reshape(-1), pk_m.reshape(-1)
            gr, gf, gp = merge_top(rid, fc, pk_p.reshape(-1).astype(np.float64), K_KEEP)
            gk, gm = fc[gf], fm[gf]
            bounds = np.searchsorted(gr, np.arange(len(chunk) + 1))
            for jj, r in enumerate(chunk):
                a, b = bounds[jj], bounds[jj + 1]
                lv, cv_ = (float(ll[jj]), float(cos[jj])) if ok[jj] else (-np.inf, 0.0)
                col.add((*metas[r[0]], r[1], r[5], lv, cv_, np.nan, float(gp[a:b].sum())), gm[a:b], gp[a:b], gk[a:b])


def scorer_codes(scorer):
    return scorer._codes


def predict_ffwd(scorer, items, metas, col):
    """FragForward: per row ll, the pieces' matched mass, the null's share, and the top K_KEEP merged entries (piece formula, shift)."""
    import torch
    from casmi.chem.decompose import pack
    from casmi.models.fragforward import H_MASS, carrier_offsets
    from casmi.models.forward import N_SHIFT
    with torch.no_grad():
        for call in scorer._calls(items):
            sub = [(items[k][0][a:b], items[k][1][a:b], items[k][2]) for k, a, b in call]
            sub_meta = [(k, a) for k, a, b in call]
            prepared = scorer._rows(sub)
            all_emb, rows, peaks, struct, _, n_pieces = prepared
            # spectrum position of each peaks index (same order as _rows)
            spec_of_peak = []
            for _, _, spectra in sub:
                for j, (mz, inten, prec, adduct, cond) in enumerate(spectra):
                    if scorer._peaks(mz, inten, prec) is not None:
                        spec_of_peak.append(j)
            pos = 0
            for chunk, ok, (ll, p_null, matched) in scorer._evaluate(prepared):
                a, b = pos, pos + len(chunk)
                pos = b
                emb = all_emb[torch.as_tensor(struct[a:b], device=scorer.device)]
                ion = torch.as_tensor(np.stack([r[3][0] if r[3] is not None else np.zeros(len(scorer.model.masses), np.int64) for r in chunk]),
                                      device=scorer.device)
                z = np.array([r[3][1] if r[3] is not None else 1 for r in chunk])
                carrier = torch.as_tensor(carrier_offsets([r[4] for r in chunk], z), device=scorer.device)
                cnd = torch.as_tensor(np.stack([r[5] for r in chunk]), device=scorer.device)
                row, piece, logp, _ = scorer.model.log_probs(emb, ion, cnd)
                mass = emb.counts[piece].double() @ scorer.model.masses.double()
                shift = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
                mzs = mass[:, None] + carrier.double()[row][:, None] + shift[None, :] * H_MASS
                pr = torch.exp(logp).double()
                E = pr.numel()
                er = row.repeat_interleave(N_SHIFT)
                key = er.double() * 2.0 + (1.0 - pr.reshape(-1))
                order = torch.argsort(key)
                er_s = er[order]
                starts = torch.searchsorted(er_s, torch.arange(len(chunk), device=er_s.device))
                rank = torch.arange(E, device=er_s.device) - starts[er_s]
                keep = order[rank < K_RAW]
                kr = er[keep].cpu().numpy()
                kp = pr.reshape(-1)[keep].cpu().numpy()
                km = mzs.reshape(-1)[keep].cpu().numpy()
                kpiece_flat = piece.repeat_interleave(N_SHIFT)[keep]
                kshift = (torch.arange(N_SHIFT, device=er.device).repeat(len(piece))[keep] - N_SHIFT // 2).cpu().numpy()
                kcode = pack(emb.counts[kpiece_flat].long().cpu().numpy())
                local_piece = (kpiece_flat - emb.frag_start[emb.row_struct[er[keep]]]).cpu().numpy()
                mkey = pd.factorize(pd.MultiIndex.from_arrays([kcode, kshift]))[0]
                gr, gf, gp = merge_top(kr, mkey, kp, K_KEEP)
                bounds = np.searchsorted(gr, np.arange(len(chunk) + 1))
                for jj, r in enumerate(chunk):
                    s0, s1 = bounds[jj], bounds[jj + 1]
                    f = gf[s0:s1]
                    k_item, a0 = sub_meta[r[0]]
                    lv = float(ll[jj]) if ok[jj] else -np.inf
                    mv = float(matched[jj]) if ok[jj] else 0.0
                    col.add((*metas[k_item], a0 + r[1], spec_of_peak[r[2]], lv, mv, float(p_null[jj]), float(gp[s0:s1].sum())),
                            km[f], gp[s0:s1], kcode[f], kshift[f], local_piece[f])
            if pos != len(rows):
                raise SystemExit("ffwd chunk bookkeeping")


def stage_predict(workers, families, max_bases):
    import torch
    from casmi.models.forward import ForwardScorer, load_forward
    from casmi.models.fragforward import FragForwardScorer, load_fragforward
    from casmi.chem.structures import limit_child_threads
    device = torch.device("cuda")
    P = pd.read_parquet(OUT / "pairs.parquet", columns=["qidx_base", "fold", "a_struct", "w_struct"])
    st = pd.read_parquet(OUT / "structures.parquet")
    sp = pd.read_parquet(OUT / "spectra.parquet")
    need = pd.concat([P[["qidx_base", "fold", "a_struct"]].set_axis(["qidx_base", "fold", "struct"], axis=1),
                      P[["qidx_base", "fold", "w_struct"]].set_axis(["qidx_base", "fold", "struct"], axis=1)]).drop_duplicates()
    if need.groupby("qidx_base").fold.nunique().max() != 1:
        raise SystemExit("a base query in two folds")
    if max_bases:
        keep = need.drop_duplicates("qidx_base").groupby("fold").head(max_bases).qidx_base
        need = need[need.qidx_base.isin(keep)]
    need = need.sort_values(["fold", "qidx_base", "struct"]).reset_index(drop=True)
    log(f"(base query, structure) to predict: {len(need):,}; structures {need.struct.nunique():,}")
    spec = {q: [(np.asarray(r.mz, np.float64), np.asarray(r.intensity, np.float64), float(r.precursor_mz), r.adduct, np.asarray(r.cond, np.float32))
                for r in g.itertuples(index=False)] for q, g in sp.sort_values(["qidx_base", "spec_pos"]).groupby("qidx_base", sort=False)}
    smiles, formula = st.smiles.to_numpy(object), st.formula.to_numpy(object)
    bits = fp_bits(st) if "mlp" in families else None
    log("fingerprints done")
    graphs = {}
    if {"gnn", "ffwd"} & set(families):
        supports = {json.loads((Path(ROOT / v) / "config.json").read_text()).get("support", "v1")
                    for v in json.loads((FWDCV["ffwd"] / "config.json").read_text())["models"].values()}
        if len(supports) != 1:
            raise SystemExit(f"supports {supports}")
        support = supports.pop()
        uniq = need.struct.unique()
        limit_child_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for sid, g in zip(uniq.tolist(), ex.map(_struct_input, [(smiles[s], support) for s in uniq], chunksize=128)):
                graphs[sid] = g
        log(f"featurized {len(graphs):,} structures (support {support})")
    info = {}
    for fam in families:
        models = json.loads((FWDCV[fam] / "config.json").read_text())["models"]
        col = Collector()
        for fold in range(5):
            run = ROOT / models[str(fold)]
            cfg = json.loads((run / "config.json").read_text())
            if int(cfg.get("fold", -9)) != fold:
                raise SystemExit(f"{run}: fold {cfg.get('fold')} != {fold}")
            if fam == "ffwd":
                scorer = FragForwardScorer(load_fragforward(run, device), device)
            else:
                model, vocab = load_forward(run, device)
                scorer = ForwardScorer(model, vocab, device)
                scorer._codes = vocab.codes
            nf = need[need.fold == fold]
            groups = list(nf.groupby("qidx_base", sort=False))
            t = time.monotonic()
            for g0 in range(0, len(groups), 16):
                items, metas = [], []
                for q, grp in groups[g0:g0 + 16]:
                    sids = grp.struct.to_numpy()
                    if fam == "mlp":
                        structs = torch.as_tensor(bits[sids], device=device).float()
                    elif fam == "gnn":
                        structs = [graphs[s][0] for s in sids.tolist()]
                    else:
                        structs = [graphs[s] for s in sids.tolist()]
                    items.append((structs, list(formula[sids]), spec[q]))
                    metas.append((q, sids))
                if fam == "ffwd":
                    predict_ffwd(scorer, items, [(m[0],) for m in metas], col)
                else:
                    predict_vocab(scorer, items, [(m[0],) for m in metas], col)
                # candidate index -> struct id
                col._sid = getattr(col, "_sid", [])
                col._sid.append(metas)
            log(f"{fam} fold {fold}: {len(groups):,} bases, {(time.monotonic() - t) / 60:.1f} min")
            del scorer
            torch.cuda.empty_cache()
        info[fam] = write_pred(fam, col)
    (OUT / f"build_predict_{'_'.join(families)}.json").write_text(json.dumps(info, indent=1))


def write_pred(fam, col, name=None):
    # metas: (qidx_base, candidate index within the item, spec_pos, ll, cos/matched, null, topK mass)
    sid_of = {}
    for metas in col._sid:
        for q, sids in metas:
            sid_of[q] = sids
    m = np.array([(r[0], sid_of[r[0]][r[1]], r[2]) for r in col.meta], np.int64)
    v = np.array([r[3:] for r in col.meta], np.float64)
    n = np.array([len(x) for x in col.mz], np.int64)
    offs = pa.array(np.r_[0, np.cumsum(n)].astype(np.int32))
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    t = pa.table({"qidx_base": m[:, 0], "struct": m[:, 1], "spec_pos": m[:, 2].astype(np.int8), "family": np.full(len(m), FAMILY_CODE[fam], np.int8),
                  "ll": v[:, 0].astype(np.float32), "cos": v[:, 1].astype(np.float32), "null": v[:, 2].astype(np.float32),
                  "topk_mass": v[:, 3].astype(np.float32),
                  "mz": pa.ListArray.from_arrays(offs, pa.array(cat(col.mz).astype(np.float32))),
                  "prob": pa.ListArray.from_arrays(offs, pa.array(cat(col.prob).astype(np.float32))),
                  "code": pa.ListArray.from_arrays(offs, pa.array(cat(col.code).astype(np.int64))),
                  "shift": pa.ListArray.from_arrays(offs, pa.array(cat(col.shift).astype(np.int8))),
                  "piece": pa.ListArray.from_arrays(offs, pa.array(cat(col.piece).astype(np.int32)))})
    t = t.sort_by([("qidx_base", "ascending"), ("struct", "ascending"), ("spec_pos", "ascending")])
    name = name or f"pred_{fam}"
    pq.write_table(t, OUT / f"{name}.parquet", compression="zstd")
    log(f"{name}: {t.num_rows:,} rows")
    return {"rows": t.num_rows, "peaks": int(n.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pairs", "predict"])
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--families", default="mlp,gnn,ffwd")
    ap.add_argument("--max-bases", type=int, default=0, help="smoke: this many base queries per fold")
    a = ap.parse_args()
    if a.stage == "pairs":
        stage_pairs()
    else:
        stage_predict(a.workers, a.families.split(","), a.max_bases)


if __name__ == "__main__":
    main()
