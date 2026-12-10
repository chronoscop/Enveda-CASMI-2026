#!/usr/bin/env python
"""XENC P2, the external sets' per-peak evidence (TUNE registration appendix R20 supplements 5 item 3 and 7; design_p2.md 4.1): the five
families' FINAL forward models (runs/probes/xenc/assets_forward.json, folds "final"; the same files as bundle -g6p's forward_best.pt,
forward3_best.pt, gl_gfwd_best.pt, gl_gfwd768_best.pt, gl_ffwdl_best.pt) on every external molecule's S-arm list, in P1's export format
(scripts/probes/xenc/xenc_export.py: cands / specs / pairs / bases + one array per family and quantity), so that P1's
xenc_feats.FoldInputs reads it unchanged (the research side of the equivalence gate). Deploy-side implementer's research code; X-free:
no matcher is run here and no answer is read (is_answer is False on every row).

Batches b (directory f<b>): 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2 = runs/probes/deploy5/ext6/G6_<name> (the S_g6' run of
deploy5, bundle -g6p, gl_arms, candidate dumps). Molecules and spectra = the batch's data_dir test.parquet read as casmi.submission.v3.run
reads it: molecules in sorted id order (rows_by_molecule), spectra curated by casmi.data.library.curate_lists, adducts as strings,
condition vectors casmi.models.features.condition_vector(spectrum_metadata(test, {})); each molecule's spectra in test-row order.
List of a molecule (every molecule, gate-in included: XENC runs on every S list, R20 supplement 7 / draft item 12): its rows of the S
arm's candidate dump that are not vetoed, in the dump's rank order (= the S list: final score descending, the order's ties already
resolved), the first K = 50. Columns of base/names_f<b>.parquet (FoldInputs' names): qidx = qidx_base = the dump's molecule position,
view = batch name, source / id = the dump's source / extended pool_id, is_answer False, pos 1..n, w1 = final,
a = (final - mean_K(unshifted)) / sd_K(unshifted) (sample SD; 0 when the SD is 0 or undefined): W's z within the list, with the source
shift o = final - unshifted added in the same scale (design_p2.md 5.4: e = 0 keeps the S list). base/pins_f<b>.parquet: pinned =
official_key in K_train, the unique official keys of the training library (CV library asset b9625c65 = bundle label_keys.parquet's
unique keys, checked; the submission's library view is the whole training library, so "reference spectra in the view" is inside it).
Candidates: pool rows (source 0) take formula / SMILES from the bundle's pool.parquet and ECFP4 / MACCS from its arrays (SMILES checked
against the dump); PubChem (1) and generated (2) rows rebuild their record from the dump's SMILES with casmi.chem.structures.
structure_record(smiles, False), the function that made the run's records (formula, ECFP4 / MACCS of the canonical tautomer; status ok
and official key = the dump's, checked).
Stages (per batch, re-entrant; outputs under --out, default runs/probes/xenc/p2/ext_export):
  prep   lists, names, pins, candidates, curated spectra and the pair layout (CPU).
  score  the five final models on every pair (P1's xenc_detail.fwd_detail / ff_detail, scorer defaults = the bundle's empty "scorer"
         blocks, float32), GPU per block under the machine's lock convention (P1's GpuGate), --device cpu possible.
  kat    KAT-E1: per candidate, ll recomputed from the exported per-peak values (mean over used spectra, -inf when the ion cannot form
         under a spectrum, 0 without a used spectrum) against the dump's raw slot columns (l24 gfwdl_ll, l768 gfwd768l_ll, ffl24
         ffwdll_ll) and, for every family, against the scorer's own score_many on the same inputs (the only check MLP8 and FragForward
         production have: the dump carries no ll of theirs); P1's KAT-3 caps (median |d| <= 1e-4, rows |d| > 1e-3 <= 5 / 100k on the GPU,
         50 on the CPU, non-finite positions equal).
  all    prep + score + kat.
  katsum KAT-E1 pooled over the five batches (P1's per-100k caps need the pooled denominator; see katsum's doc).

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_ext_export.py all --batch 1 --device cuda --workers 8
"""
import argparse
import os
from pathlib import Path
import sys
import time
import types

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

sys.path.insert(0, str(xc.WT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")
EXT6 = xc.ROOT / "runs/probes/deploy5/ext6"
BUNDLE = xc.ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p"
BUNDLE_JSON_SHA = None          # recorded, not pinned (the bundle's own record is checked file by file below)
FINAL_FILES = {"mlp8": "forward_best.pt", "ffprod": "forward3_best.pt", "l24": "gl_gfwd_best.pt", "l768": "gl_gfwd768_best.pt",
               "ffl24": "gl_ffwdl_best.pt"}
DUMP_LL = {"l24": "gfwdl_ll", "l768": "gfwd768l_ll", "ffl24": "ffwdll_ll"}
OUT_DEFAULT = xc.ROOT / "runs/probes/xenc/p2/ext_export"
K_TRAIN_N = 274195


def key_table_sha256(keys):
    """sha256 of the sorted unique official keys, one per line ('\n' after each), UTF-8 (the overlay's K_train record)."""
    import hashlib
    u = sorted(set(str(k) for k in keys))
    return hashlib.sha256(("\n".join(u) + "\n").encode("utf-8")).hexdigest(), len(u)


def k_train():
    """(set, sha256, n) of the training library's unique official keys; the CV library asset's = label_keys.parquet's (checked)."""
    dirs = {kk: Path(v) for kk, v in xc.read_json(xc.M1 / "stage1.json")["dirs"].items()}
    if dirs["library"].name != xc.LIB_ASSET:
        raise SystemExit("library asset differs from R20-b's")
    lib = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key"]).official_key
    lib = set(lib[lib.notna()].astype(str))
    lab = pd.read_parquet(BUNDLE / "label_keys.parquet", columns=["official_key"]).official_key
    lab = set(lab[lab.notna()].astype(str))
    if lib != lab:
        raise SystemExit(f"K_train: library keys {len(lib):,} != label_keys keys {len(lab):,}")
    sha, n = key_table_sha256(lib)
    if n != K_TRAIN_N:
        raise SystemExit(f"K_train: {n:,} keys, expected {K_TRAIN_N:,}")
    return lib, sha, n


def batch_dirs(b):
    name = BATCHES[b]
    run = xc.read_json(EXT6 / f"run_G6_{name}.json")
    if Path(run["bundle"]).name != BUNDLE.name:
        raise SystemExit(f"G6_{name}: bundle {run['bundle']}")
    return name, EXT6 / f"G6_{name}", xc.ROOT / run["data_dir"], run


def notebook_inputs(data_dir):
    """test.parquet read as v3.run reads it (no smoke, no subset): molecule ids in sorted order with their row positions, curated
    spectra (curate_lists), adducts, condition vectors."""
    from casmi.data.library import curate_lists, spectrum_metadata
    from casmi.models.features import condition_vector
    test = pd.read_parquet(Path(data_dir) / "test.parquet").reset_index(drop=True)
    rows_by_molecule = test.groupby(test.molecule_id.astype(str).to_numpy()).indices
    precursor = pd.to_numeric(test.precursor_mz, errors="coerce").to_numpy(dtype=np.float64)
    mz32, in32, offsets, removed, _ = curate_lists(test.ms2_mzs.tolist(), test.ms2_normalized_intensities.tolist(), precursor)
    adducts = test.adduct.astype(str).to_numpy()
    cond = np.asarray(condition_vector(spectrum_metadata(test, {})), np.float32)
    return test, rows_by_molecule, (mz32, in32, np.asarray(offsets, np.int64), precursor), adducts, cond, int(np.asarray(removed).sum())


def lists_of(dump):
    """Per molecule: the non-vetoed dump rows in rank order, first K; a = (final - mean_K(unshifted)) / sd_K(unshifted)."""
    d = dump[~dump.veto.to_numpy(bool)].sort_values(["qidx", "rank"], kind="stable").reset_index(drop=True)
    q = d.qidx.to_numpy()
    start = np.r_[True, q[1:] != q[:-1]]
    first = np.flatnonzero(start)
    grp = np.cumsum(start) - 1
    pos = np.arange(len(d)) - first[grp] + 1
    d = d[pos <= xc.K].reset_index(drop=True)
    d["pos"] = pos[pos <= xc.K].astype(np.int16)
    g = d.groupby("qidx", sort=False).unshifted
    mu, sd = g.transform("mean").to_numpy(), g.transform("std").to_numpy()      # sample standard deviation (ddof 1)
    ok = np.isfinite(sd) & (sd > 0)
    d["a"] = np.where(ok, (d.final.to_numpy(np.float64) - mu) / np.where(ok, sd, 1.0), 0.0)
    return d


def prep(args, b):
    from casmi.chem import structures as ST
    from casmi.models.forward import ForwardScorer
    name, run_dir, data_dir, run = batch_dirs(b)
    d = Path(args.out) / "export" / f"f{b}"
    base = Path(args.out) / "base"
    d.mkdir(parents=True, exist_ok=True)
    base.mkdir(parents=True, exist_ok=True)
    if (d / "prep.json").is_file():
        xc.log(f"batch {b} ({name}): prep exists")
        return
    xc.check_model_sources()
    dump_cols = ["molecule_id", "qidx", "pool_id", "source", "official_key", "smiles", "fused", "veto", "unshifted", "final", "rank"] + list(DUMP_LL.values())
    dump = pd.read_parquet(run_dir / "candidate_dump" / "candidates.parquet", columns=dump_cols)
    queries = pd.read_parquet(run_dir / "candidate_dump" / "queries.parquet", columns=["molecule_id", "qidx", "s_star", "n_spectra", "query_instrument"])
    test, rows_by_molecule, curated, adducts, cond, removed = notebook_inputs(data_dir)
    mol_ids = list(rows_by_molecule.keys())
    if not (queries.qidx.to_numpy() == np.arange(len(queries))).all() or list(queries.molecule_id.astype(str)) != mol_ids:
        raise SystemExit(f"batch {b}: the dump's molecules are not test.parquet's sorted ids")
    n_spec = np.asarray([len(rows_by_molecule[m]) for m in mol_ids])
    if not np.array_equal(n_spec, queries.n_spectra.to_numpy()):
        raise SystemExit(f"batch {b}: spectra per molecule differ from the dump's queries")
    if args.sample:
        keep_q = np.sort(np.random.default_rng(20261209).choice(len(mol_ids), min(args.sample, len(mol_ids)), replace=False))
        dump = dump[dump.qidx.isin(keep_q)].reset_index(drop=True)
    else:
        keep_q = np.arange(len(mol_ids))
    L = lists_of(dump)
    # ---- K_train pins
    ktr, ktr_sha, ktr_n = k_train()
    L["pinned"] = L.official_key.astype(str).isin(ktr).to_numpy()
    # ---- candidates (one per list row: (qidx, pool_id) is unique in the dump)
    src, ids = L.source.to_numpy(np.int64), L.pool_id.to_numpy(np.int64)
    if (ids >= (1 << 24)).any():
        raise SystemExit("extended ids beyond the P1 key's 24 bits")
    pool = pd.read_parquet(BUNDLE / "pool.parquet", columns=["formula", "output_smiles", "official_key"])
    formula = np.empty(len(L), object)
    smiles = L.smiles.to_numpy(object).copy()
    ecfp = np.zeros((len(L), 256), np.uint8)
    maccs = np.zeros((len(L), 21), np.uint8)
    m = src == 0
    if (ids[m] >= len(pool)).any():
        raise SystemExit("pool rows with an id beyond the pool")
    if not (pool.output_smiles.to_numpy(object)[ids[m]] == smiles[m]).all() or not (pool.official_key.to_numpy(object)[ids[m]] == L.official_key.to_numpy(object)[m]).all():
        raise SystemExit("pool rows: the dump's SMILES / key differ from the bundle pool's")
    formula[m] = pool.formula.to_numpy(object)[ids[m]]
    ecfp[m] = np.load(BUNDLE / "ecfp4_2048.npy", mmap_mode="r")[ids[m]]
    maccs[m] = np.load(BUNDLE / "maccs167.npy", mmap_mode="r")[ids[m]]
    ST.init_worker()
    rec_bad = 0
    want = sorted({smiles[i] for i in np.flatnonzero(~m)})
    if args.rec_workers > 1 and len(want) > 200:          # big natural products: tautomer canonicalization dominates (seconds each)
        import concurrent.futures
        import multiprocessing
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.rec_workers, mp_context=multiprocessing.get_context("spawn"),
                                                    initializer=ST.init_worker) as ex:
            cache = dict(zip(want, ex.map(_record, want, chunksize=16)))
    else:
        cache = {s: ST.structure_record(s, False) for s in want}
    for i in np.flatnonzero(~m):
        s = smiles[i]
        r = cache[s]
        if r["status"] != "ok" or r["official_key"] != L.official_key.iat[i] or r["output_smiles"] != s:
            rec_bad += 1
            continue
        formula[i] = r["formula"]
        ecfp[i] = np.frombuffer(r["ecfp"], np.uint8)
        maccs[i] = np.frombuffer(r["maccs"], np.uint8)
    if rec_bad:
        raise SystemExit(f"batch {b}: {rec_bad} PubChem / generated rows whose record does not rebuild (status, key or SMILES)")
    names = pd.DataFrame({"qidx": L.qidx.to_numpy(np.int64), "view": name, "qidx_base": L.qidx.to_numpy(np.int64), "source": src.astype(np.int8),
                          "id": ids, "is_answer": np.zeros(len(L), bool), "pos": L.pos.to_numpy(np.int16), "w1": L.final.to_numpy(np.float64),
                          "a": L.a.to_numpy(np.float64)})
    pins = pd.DataFrame({"qidx": names.qidx, "pos": names.pos, "pinned": L.pinned.to_numpy(bool), "official_key": L.official_key.astype(str).to_numpy()})
    rowinfo = pd.DataFrame({"qidx": names.qidx, "pos": names.pos, "molecule_id": L.molecule_id.astype(str).to_numpy(), "official_key": pins.official_key,
                            "fused": L.fused.to_numpy(np.float64), "unshifted": L.unshifted.to_numpy(np.float64), "final": L.final.to_numpy(np.float64),
                            "rank": L["rank"].to_numpy(np.int64), **{c: L[c].to_numpy(np.float64) for c in DUMP_LL.values()}})
    # cands sorted by (qidx_base, source, id) as P1's triples; FoldInputs maps names rows to them by key
    cands = pd.DataFrame({"qidx_base": names.qidx_base.to_numpy(np.int64), "source": names.source.to_numpy(np.int8), "id": ids,
                          "formula": formula.astype(str), "smiles": smiles.astype(str)})
    order = np.lexsort((cands.id.to_numpy(), cands.source.to_numpy(), cands.qidx_base.to_numpy()))
    cands = cands.iloc[order].reset_index(drop=True)
    ecfp, maccs = ecfp[order], maccs[order]
    # ---- spectra (each listed molecule's spectra in test-row order) and curated peaks (ForwardScorer._peaks, scorer defaults)
    mz32, in32, offsets, precursor = curated
    curate = types.SimpleNamespace(floor=0.01, max_peaks=64)
    bases = np.unique(names.qidx_base.to_numpy())
    srow, sj, sbase, sprec, sadd, sused, snp, sp0, sord = [], [], [], [], [], [], [], [], []
    pk_mz, pk_y = [], []
    n_peak = 0
    for q in bases:
        used = 0
        for j, r in enumerate(np.asarray(rows_by_molecule[mol_ids[q]], np.int64)):
            pk = ForwardScorer._peaks(curate, mz32[offsets[r]:offsets[r + 1]], in32[offsets[r]:offsets[r + 1]], float(precursor[r]))
            srow.append(int(r))
            sj.append(j)
            sbase.append(int(q))
            sprec.append(float(precursor[r]))
            sadd.append(str(adducts[r]))
            if pk is None:
                sused.append(False)
                snp.append(0)
                sp0.append(-1)
                sord.append(-1)
                continue
            sused.append(True)
            snp.append(len(pk[0]))
            sp0.append(n_peak)
            sord.append(used)
            used += 1
            n_peak += len(pk[0])
            pk_mz.append(pk[0])
            pk_y.append(pk[1])
    specs = pd.DataFrame({"qidx_base": np.asarray(sbase, np.int64), "j": np.asarray(sj, np.int16), "lib_row": np.asarray(srow, np.int64),
                          "peak_row": np.asarray(srow, np.int64), "precursor_mz": np.asarray(sprec), "adduct": sadd, "used": np.asarray(sused),
                          "n_peaks": np.asarray(snp, np.int16), "peak0": np.asarray(sp0, np.int64), "ordinal": np.asarray(sord, np.int16)})
    spec_cond = np.asarray(cond[specs.lib_row.to_numpy()], np.float32)
    spec_mz = np.concatenate(pk_mz) if pk_mz else np.zeros(0)
    spec_y = np.concatenate(pk_y) if pk_y else np.zeros(0)
    cb = cands.qidx_base.to_numpy()
    cand0 = np.searchsorted(cb, bases)
    n_cand = np.searchsorted(cb, bases, side="right") - cand0
    sb = specs.qidx_base.to_numpy()
    spec0 = np.searchsorted(sb, bases)
    n_spec_b = np.searchsorted(sb, bases, side="right") - spec0
    used_cnt = np.add.reduceat(specs.used.to_numpy().astype(np.int64), spec0)
    pc, ps, pk0, pn, pair0, npairs = [], [], [], [], [], []
    n_pk = 0
    used_rows = np.flatnonzero(specs.used.to_numpy())
    for bi, q in enumerate(bases):
        pair0.append(len(pc))
        urows = used_rows[(used_rows >= spec0[bi]) & (used_rows < spec0[bi] + n_spec_b[bi])]
        for r in urows:
            npk = int(specs.n_peaks.iat[r])
            for c in range(cand0[bi], cand0[bi] + n_cand[bi]):
                pc.append(c)
                ps.append(int(r))
                pk0.append(n_pk)
                pn.append(npk)
                n_pk += npk
        npairs.append(len(pc) - pair0[-1])
    pairs = pd.DataFrame({"cand": np.asarray(pc, np.int32), "spec": np.asarray(ps, np.int32), "pk0": np.asarray(pk0, np.int64),
                          "npk": np.asarray(pn, np.int16)})
    qid = np.asarray([mol_ids[q] for q in bases], object)
    bt = pd.DataFrame({"qidx_base": bases.astype(np.int64), "query_id": qid, "donor_query_id": qid, "cand0": cand0, "n_cand": n_cand,
                       "spec0": spec0, "n_spec": n_spec_b, "n_used": used_cnt, "pair0": np.asarray(pair0, np.int64),
                       "n_pairs": np.asarray(npairs, np.int64)})
    cands.to_parquet(d / "cands.parquet", index=False)
    np.save(d / "cand_ecfp.npy", ecfp)
    np.save(d / "cand_maccs.npy", maccs)
    specs.to_parquet(d / "specs.parquet", index=False)
    np.save(d / "spec_cond.npy", spec_cond)
    np.save(d / "spec_mz.npy", spec_mz)
    np.save(d / "spec_y.npy", spec_y)
    np.save(d / "cur_mz.npy", mz32)
    np.save(d / "cur_in.npy", in32)
    np.save(d / "cur_off.npy", offsets)
    np.save(d / "cur_prec.npy", precursor)
    pairs.to_parquet(d / "pairs.parquet", index=False)
    bt.to_parquet(d / "bases.parquet", index=False)
    names.to_parquet(base / f"names_f{b}.parquet", index=False)
    pins.to_parquet(base / f"pins_f{b}.parquet", index=False)
    rowinfo.to_parquet(base / f"rows_f{b}.parquet", index=False)
    q_in = queries.set_index("qidx").reindex(keep_q)
    gate_out = ~(q_in.s_star.to_numpy(np.float64) >= xc.GATE)
    inst = pd.DataFrame({"qidx": keep_q.astype(np.int64), "molecule_id": q_in.molecule_id.astype(str).to_numpy(), "s_star": q_in.s_star.to_numpy(np.float64),
                         "gate_out": gate_out, "query_instrument": q_in.query_instrument.astype(str).to_numpy(),
                         "n_rows": names.groupby("qidx").size().reindex(keep_q).fillna(0).to_numpy(np.int64),
                         "n_pinned": pins.groupby("qidx").pinned.sum().reindex(keep_q).fillna(0).to_numpy(np.int64)})
    inst.to_parquet(base / f"inst_f{b}.parquet", index=False)
    hist = np.bincount(np.minimum(inst.n_pinned.to_numpy(), 50), minlength=51)
    rep = {"batch": b, "name": name, "run_dir": str(run_dir), "data_dir": str(data_dir), "run_record": run, "molecules": int(len(keep_q)),
           "sample": args.sample, "gate_out_molecules": int(gate_out.sum()), "list_rows": int(len(names)), "lists_shorter_than_K": int((inst.n_rows < xc.K).sum()),
           "candidates_by_source": [int((src == s).sum()) for s in (0, 1, 2)], "pinned_rows": int(pins.pinned.sum()),
           "pinned_rows_by_source": [int((pins.pinned.to_numpy() & (src == s)).sum()) for s in (0, 1, 2)],
           "pinned_per_list_hist_0_to_50": hist.tolist(), "k_train": {"n": ktr_n, "sha256": ktr_sha},
           "spectra": int(len(specs)), "used_spectra": int(specs.used.sum()), "pairs": int(len(pairs)), "pair_peaks": int(n_pk),
           "test_peaks_removed_above_precursor_plus_2da": removed, "records_rebuilt": int(len(cache)),
           "dump_sha256": {f: xc.sha256(run_dir / "candidate_dump" / f) for f in ("candidates.parquet", "queries.parquet", "dump.json")},
           "test_parquet_sha256": xc.sha256(Path(data_dir) / "test.parquet"),
           "bundle_pool_sha256": xc.sha256(BUNDLE / "pool.parquet"),
           "files_sha256": {f.name: xc.sha256(f) for f in sorted(d.iterdir()) if f.is_file()},
           "base_files_sha256": {f"{p}_f{b}.parquet": xc.sha256(base / f"{p}_f{b}.parquet") for p in ("names", "pins", "rows", "inst")},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_sha256": xc.sha256(__file__)}
    xc.write_json(d / "prep.json", rep)
    xc.log(f"batch {b} ({name}) prep: {rep['molecules']} molecules ({rep['gate_out_molecules']} gate-out), {rep['list_rows']:,} list rows "
           f"{rep['candidates_by_source']}, pinned {rep['pinned_rows']:,}, {rep['used_spectra']}/{rep['spectra']} spectra used, "
           f"{rep['pairs']:,} pairs, {rep['pair_peaks']:,} pair-peaks")


def _record(smiles):
    from casmi.chem import structures as ST
    return ST.structure_record(smiles, False)


def load_final_models(device, fams=xc.FAMILIES):
    """The five families' final models from assets_forward.json (config fold -1, best.pt sha256 = the census = the bundle file's)."""
    import torch
    from casmi.models.forward import ForwardScorer, load_forward
    from casmi.models.fragforward import FragForwardScorer, load_fragforward
    fa = xc.assets()
    scorers, info = {}, {}
    for fam in fams:
        rec = fa[fam]["folds"]["final"]
        run = xc.ROOT / rec["run"]
        cfg = xc.read_json(run / "config.json")
        if int(cfg["fold"]) != -1 or int(rec["config_fold"]) != -1:
            raise SystemExit(f"{fam} final: {run} config fold {cfg['fold']}")
        sha = xc.sha256(run / "best.pt")
        if sha != rec["best_pt_sha256"] or sha != xc.sha256(BUNDLE / FINAL_FILES[fam]):
            raise SystemExit(f"{fam} final: best.pt sha256 differs from assets_forward.json or from the bundle's {FINAL_FILES[fam]}")
        if Path(cfg["binned_dir"]).name != xc.COND_ASSET:
            raise SystemExit(f"{fam} final: binned asset {cfg['binned_dir']}")
        if fam in xc.FWD_FAMILIES:
            if xc.sha256(run / "vocab.npz") != rec["vocab_sha256"]:
                raise SystemExit(f"{fam} final: vocab.npz sha256 differs")
            model, vocab = load_forward(run, device)
            kind = getattr(model, "encoder_kind", "?")
            if kind != ("mlp" if fam == "mlp8" else "gnn"):
                raise SystemExit(f"{fam} final: encoder {kind}")
            scorers[fam] = ForwardScorer(model, vocab, device)
        else:
            model = load_fragforward(run, device)
            if model.support != "v1" or float(getattr(model, "weight_power", 1.0)) != 1.0:
                raise SystemExit(f"{fam} final: support {model.support}")
            scorers[fam] = FragForwardScorer(model, device)
        epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
        info[fam] = {"run": str(run), "best_pt_sha256": sha, "bundle_file": FINAL_FILES[fam], "epoch": epoch, "config_fold": -1}
    return scorers, info


def _blocks_inputs(d):
    cands = pd.read_parquet(d / "cands.parquet")
    specs = pd.read_parquet(d / "specs.parquet")
    pairs = pd.read_parquet(d / "pairs.parquet")
    bt = pd.read_parquet(d / "bases.parquet")
    arr = {n: np.load(d / f"{n}.npy") for n in ("cand_ecfp", "cand_maccs", "spec_cond", "spec_mz", "spec_y", "cur_mz", "cur_in", "cur_off", "cur_prec")}
    return cands, specs, pairs, bt, arr


def base_items(r, cands, specs, arr, pk0):
    """One base's dicts for xenc_detail (P1's score loop): used spectra's curated peaks, every spectrum raw (curated test arrays)."""
    c0, c1 = int(r.cand0), int(r.cand0 + r.n_cand)
    srows = np.arange(r.spec0, r.spec0 + r.n_spec)
    used = srows[specs.used.to_numpy()[srows]]
    spectra = [(arr["spec_mz"][specs.peak0.iat[s]:specs.peak0.iat[s] + specs.n_peaks.iat[s]],
                arr["spec_y"][specs.peak0.iat[s]:specs.peak0.iat[s] + specs.n_peaks.iat[s]], specs.adduct.iat[s], arr["spec_cond"][s]) for s in used]
    raw = []
    off = arr["cur_off"]
    for s in srows:
        row = int(specs.peak_row.iat[s])
        raw.append((arr["cur_mz"][off[row]:off[row + 1]], arr["cur_in"][off[row]:off[row + 1]], float(specs.precursor_mz.iat[s]),
                    specs.adduct.iat[s], arr["spec_cond"][s]))
    return {"formulas": list(cands.formula.to_numpy()[c0:c1]), "spectra": spectra, "raw": raw, "pair0": int(r.pair0),
            "pk": pk0[r.pair0:r.pair0 + r.n_pairs], "c0": c0, "c1": c1}


def score(args, b):
    import concurrent.futures
    import multiprocessing
    import torch
    from casmi.chem.structures import limit_child_threads
    from casmi.models.fingerprint import unpack_fingerprints
    import xenc_export as XE
    from xenc_detail import ff_detail, fwd_detail
    d = Path(args.out) / "export" / f"f{b}"
    if not (d / "prep.json").is_file():
        raise SystemExit(f"batch {b}: run prep first")
    if (d / "SCORED.json").is_file():
        xc.log(f"batch {b}: already scored")
        return
    xc.check_model_sources()
    fams = list(xc.FAMILIES)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memfrac)
    gate = XE.GpuGate(args.max_wait_min) if device.type == "cuda" else None
    scorers, model_info = load_final_models(device, fams)
    cands, specs, pairs, bt, arr = _blocks_inputs(d)
    n_pairs, n_pp = len(pairs), int(pairs.pk0.iat[-1] + pairs.npk.iat[-1]) if len(pairs) else 0
    out = XE.open_outputs(d, fams, n_pairs, n_pp, create=True)
    pk0 = pairs.pk0.to_numpy()
    smiles = cands.smiles.to_numpy()
    blocks = [(b0, min(b0 + args.block, len(bt))) for b0 in range(0, len(bt), args.block)]
    (d / "blocks").mkdir(exist_ok=True)
    todo = [i for i in range(len(blocks)) if not (d / "blocks" / f"b{i:05d}.json").is_file()]
    xc.log(f"batch {b}: {len(bt):,} molecules in {len(blocks)} blocks ({len(todo)} to do), {n_pairs:,} pairs, {n_pp:,} pair-peaks; device {device}")
    limit_child_threads()
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(i):
        if i >= len(todo):
            return None
        b0, b1 = blocks[todo[i]]
        c0, c1 = int(bt.cand0.iat[b0]), int(bt.cand0.iat[b1 - 1] + bt.n_cand.iat[b1 - 1])
        uniq = pd.unique(smiles[c0:c1])
        chunks = [uniq[j:j + 200].tolist() for j in range(0, len(uniq), 200)]
        return uniq, [ex.submit(XE._featurize_chunk, c) for c in chunks]

    pending = submit(0)
    t_start = time.monotonic()
    for n_done, bi in enumerate(todo):
        b0, b1 = blocks[bi]
        uniq, futs = pending
        feats = dict(zip(uniq.tolist(), [g for f in futs for g in f.result()]))
        pending = submit(n_done + 1)
        tb = time.monotonic()
        block_fwd, block_ff = [], []
        for r in bt.iloc[b0:b1].itertuples(index=False):
            base = base_items(r, cands, specs, arr, pk0)
            fs = [feats[x] for x in smiles[base["c0"]:base["c1"]].tolist()]
            block_fwd.append(dict(base, graphs=[g for g, _ in fs]))
            block_ff.append(dict(base, structs=fs))
        on_gpu = device.type == "cuda"
        if on_gpu and not gate.acquire():
            xc.log(f"batch {b}: GPU blocked for more than {args.max_wait_min} min; the rest on the CPU")
            device = torch.device("cpu")
            torch.set_num_threads(args.cpu_threads)
            scorers, model_info = load_final_models(device, fams)
            on_gpu = False
        try:
            for fam in fams:
                sc = scorers[fam]
                if fam == "mlp8":
                    blk = [dict(x, structs=torch.as_tensor(unpack_fingerprints(arr["cand_ecfp"][x["c0"]:x["c1"]], arr["cand_maccs"][x["c0"]:x["c1"]]),
                                                         device=device).float()) for x in block_fwd]
                    fwd_detail(sc, blk, out[fam], XE.N_MISS)
                elif fam in xc.FWD_FAMILIES:
                    fwd_detail(sc, [dict(x, structs=x["graphs"]) for x in block_fwd], out[fam], XE.N_MISS)
                else:
                    ff_detail(sc, block_ff, out[fam], check_peaks=True)
            if on_gpu:
                torch.cuda.synchronize()
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                torch.cuda.empty_cache()
            else:
                peak_gib = 0.0
        finally:
            if on_gpu:
                gate.release()
        for fam in fams:
            for a in out[fam].values():
                a.flush()
        xc.write_json(d / "blocks" / f"b{bi:05d}.json", {"block": bi, "bases": [b0, b1], "device": str(device), "seconds": round(time.monotonic() - tb, 2),
                                                          "gpu_peak_gib": round(peak_gib, 3), "pid": os.getpid()})
        if n_done % 5 == 0 or n_done == len(todo) - 1:
            rss, shm = xc.cgroup_gb()
            xc.log(f"batch {b}: block {bi + 1}/{len(blocks)} ({(time.monotonic() - t_start) / 60:.1f} min; GPU peak {peak_gib:.2f} GiB; cgroup rss {rss:.1f} + shmem {shm:.1f} GB)")
        del feats, block_fwd, block_ff
    ex.shutdown()
    if all((d / "blocks" / f"b{i:05d}.json").is_file() for i in range(len(blocks))):
        devices = sorted({xc.read_json(d / "blocks" / f"b{i:05d}.json")["device"] for i in range(len(blocks))})
        rep = {"batch": b, "models": model_info, "devices": devices, "blocks": len(blocks), "block": args.block, "pairs": n_pairs, "pair_peaks": n_pp,
               "nan_in_arrays": {f"{fam}_{n}": int(np.isnan(a).sum()) for fam in fams for n, a in out[fam].items() if a.dtype.kind == "f"},
               "arrays_sha256": {f"{fam}_{n}.npy": xc.sha256(d / f"{fam}_{n}.npy") for fam in fams for n in XE.arrays_of(fam)},
               "script_sha256": {"x2_ext_export.py": xc.sha256(__file__), "xenc_export.py": xc.sha256(xc.HERE / "xenc_export.py"),
                                 "xenc_detail.py": xc.sha256(xc.HERE / "xenc_detail.py"), "xc.py": xc.sha256(xc.HERE / "xc.py")},
               "model_sources_sha256": xc.MODEL_SRC_PINS, "torch": torch.__version__, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        xc.write_json(d / "SCORED.json", rep)
        xc.log(f"batch {b}: scored; devices {devices}; NaN cells {sum(rep['nan_in_arrays'].values())}")


def kat(args, b):
    """KAT-E1 (see the module doc)."""
    import torch
    import xenc_export as XE
    from casmi.models.fingerprint import unpack_fingerprints
    d = Path(args.out) / "export" / f"f{b}"
    base = Path(args.out) / "base"
    if not (d / "SCORED.json").is_file():
        raise SystemExit(f"batch {b}: not scored")
    cands, specs, pairs, bt, arr = _blocks_inputs(d)
    npk = pairs.npk.to_numpy().astype(np.int64)
    sp0 = specs.peak0.to_numpy()[pairs.spec.to_numpy()]
    idx = np.repeat(sp0, npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
    y_pp = arr["spec_y"][idx].astype(np.float32).astype(np.float64)
    devices = xc.read_json(d / "SCORED.json")["devices"]
    cap = XE.KAT3_CAPS["per_100k_cpu"] if "cpu" in devices else XE.KAT3_CAPS["per_100k_gpu"]
    rows = pd.read_parquet(base / f"rows_f{b}.parquet")
    names = pd.read_parquet(base / f"names_f{b}.parquet", columns=["qidx_base", "source", "id"])
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    pos = pd.Index(key(cands.qidx_base, cands.source, cands.id)).get_indexer(key(names.qidx_base, names.source, names.id))
    if (pos < 0).any():
        raise SystemExit("names rows without a candidate")
    # the scorers' own score_many on the same inputs (every family; MLP8 / FragForward production have no dump column)
    device = torch.device(args.device)
    scorers, _ = load_final_models(device)
    feats = {}
    import concurrent.futures
    import multiprocessing
    from casmi.chem.structures import limit_child_threads
    limit_child_threads()
    uniq = pd.unique(cands.smiles.to_numpy())
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        chunks = [uniq[j:j + 200].tolist() for j in range(0, len(uniq), 200)]
        for c, res in zip(chunks, ex.map(XE._featurize_chunk, chunks)):
            feats.update(zip(c, res))
    off = arr["cur_off"]
    sm = {fam: np.zeros(len(cands)) for fam in xc.FAMILIES}
    gate = XE.GpuGate(args.max_wait_min) if device.type == "cuda" else None
    if gate is not None and not gate.acquire():
        raise SystemExit("GPU blocked")
    try:
        for b0 in range(0, len(bt), 32):
            items = {fam: [] for fam in xc.FAMILIES}
            spans = []
            for r in bt.iloc[b0:b0 + 32].itertuples(index=False):
                c0, c1 = int(r.cand0), int(r.cand0 + r.n_cand)
                raw = []
                for s in range(r.spec0, r.spec0 + r.n_spec):
                    row = int(specs.peak_row.iat[s])
                    raw.append((arr["cur_mz"][off[row]:off[row + 1]], arr["cur_in"][off[row]:off[row + 1]], float(specs.precursor_mz.iat[s]),
                                specs.adduct.iat[s], arr["spec_cond"][s]))
                f = list(cands.formula.to_numpy()[c0:c1])
                g = [feats[x] for x in cands.smiles.to_numpy()[c0:c1].tolist()]
                bits = torch.as_tensor(unpack_fingerprints(arr["cand_ecfp"][c0:c1], arr["cand_maccs"][c0:c1]), device=device).float()
                items["mlp8"].append((bits, f, raw))
                for fam in ("l24", "l768"):
                    items[fam].append(([x for x, _ in g], f, raw))
                for fam in xc.FF_FAMILIES:
                    items[fam].append((g, f, raw))
                spans.append((c0, c1))
            for fam in xc.FAMILIES:
                for (c0, c1), (ll, _) in zip(spans, scorers[fam].score_many(items[fam])):
                    sm[fam][c0:c1] = ll
    finally:
        if gate is not None:
            gate.release()
    rep = {"batch": b, "devices": devices, "cap_per_100k": cap, "caps": XE.KAT3_CAPS, "candidates": int(len(cands)), "families": {}}
    ok_all = True

    def compare(ll, ref):
        fin_r, fin_a = np.isfinite(ll), np.isfinite(ref)
        both = fin_r & fin_a
        dlt = np.abs(ll[both] - ref[both])
        big = int((dlt > XE.KAT3_CAPS["big"]).sum())
        r = {"nonfinite_positions_equal": bool(np.array_equal(~fin_r, ~fin_a)), "neginf_positions_equal": bool(np.array_equal(np.isneginf(ll), np.isneginf(ref))),
             "nonfinite": int((~fin_r).sum()), "median_abs": float(np.median(dlt)) if len(dlt) else 0.0,
             "q999_abs": float(np.quantile(dlt, 0.999)) if len(dlt) else 0.0, "max_abs": float(dlt.max()) if len(dlt) else 0.0,
             "rows_abs_gt_1e-3": big, "per_100k": round(big / max(len(ll), 1) * 1e5, 3)}
        r["pass"] = bool(r["nonfinite_positions_equal"] and r["median_abs"] <= XE.KAT3_CAPS["median_abs"] and r["per_100k"] <= cap)
        return r
    for fam in xc.FAMILIES:
        ll, pair_dev, _ = XE.recompute_ll(d, fam, pairs, y_pp, len(cands))
        r = {"vs_score_many": compare(ll, sm[fam]), "max_abs_pair_ll_recomputed_vs_scorer": pair_dev}
        if fam in DUMP_LL:
            dump_ll = np.full(len(cands), np.nan)
            dump_ll[pos] = rows[DUMP_LL[fam]].to_numpy(np.float64)
            r["vs_dump"] = compare(ll, dump_ll)
            r["dump_column"] = DUMP_LL[fam]
        r["pass"] = bool(r["vs_score_many"]["pass"] and r.get("vs_dump", {"pass": True})["pass"])
        ok_all = ok_all and r["pass"]
        rep["families"][fam] = r
        xc.log(f"batch {b} KAT-E1 {fam}: score_many median {r['vs_score_many']['median_abs']:.1e} max {r['vs_score_many']['max_abs']:.1e}"
               + (f"; dump {r['dump_column']} median {r['vs_dump']['median_abs']:.1e} max {r['vs_dump']['max_abs']:.1e} >1e-3 {r['vs_dump']['rows_abs_gt_1e-3']} "
                  f"nonfinite equal {r['vs_dump']['nonfinite_positions_equal']}" if "vs_dump" in r else "") + f" -> {'pass' if r['pass'] else 'FAIL'}")
    rep["pass"] = bool(ok_all)
    rep["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["script_sha256"] = xc.sha256(__file__)
    xc.write_json(d / "kat.json", rep)
    if args.strict and not ok_all:
        raise SystemExit(1)


def katsum(args):
    """KAT-E1 over the pooled external export (P1's KAT-3 caps are per 100,000 rows: a batch of 9,250 rows would fail on one GPU
    tolerance-edge flip, so the rate is read over the five batches together, 67,650 rows; every batch's non-finite positions must be
    equal and its median |d| <= 1e-4 on its own)."""
    import xenc_export as XE
    reps = {b: xc.read_json(Path(args.out) / "export" / f"f{b}" / "kat.json") for b in range(len(BATCHES))}
    n = sum(r["candidates"] for r in reps.values())
    gpu = all("cpu" not in r["devices"] for r in reps.values())
    cap = XE.KAT3_CAPS["per_100k_gpu"] if gpu else XE.KAT3_CAPS["per_100k_cpu"]
    out = {"candidates": n, "cap_per_100k": cap, "families": {}}
    ok = True
    for fam in xc.FAMILIES:
        f = {}
        for ref in ("vs_score_many", "vs_dump"):
            parts = [r["families"][fam].get(ref) for r in reps.values()]
            if any(p is None for p in parts):
                continue
            big = sum(p["rows_abs_gt_1e-3"] for p in parts)
            f[ref] = {"rows_abs_gt_1e-3": big, "per_100k": round(big / n * 1e5, 3), "max_abs": max(p["max_abs"] for p in parts),
                      "median_abs_max_over_batches": max(p["median_abs"] for p in parts),
                      "nonfinite_positions_equal": all(p["nonfinite_positions_equal"] for p in parts)}
            f[ref]["pass"] = bool(f[ref]["nonfinite_positions_equal"] and f[ref]["median_abs_max_over_batches"] <= XE.KAT3_CAPS["median_abs"]
                                  and big / n * 1e5 <= cap)
            ok = ok and f[ref]["pass"]
        out["families"][fam] = f
    out["pass"] = bool(ok)
    out["kat_json_sha256"] = {b: xc.sha256(Path(args.out) / "export" / f"f{b}" / "kat.json") for b in reps}
    out["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(Path(args.out) / "kat_pooled.json", out)
    xc.log(f"KAT-E1 pooled over {n:,} rows: " + "; ".join(f"{fam} " + ", ".join(f"{k} {v['rows_abs_gt_1e-3']} ({v['per_100k']}/100k) max {v['max_abs']:.1e}"
                                                                              for k, v in f.items()) for fam, f in out["families"].items())
           + f" -> {'pass' if ok else 'FAIL'}")
    if args.strict and not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("prep", "score", "kat", "all", "katsum"))
    ap.add_argument("--batch", required=True, help="batch indices, comma separated (0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--sample", type=int, default=0, help="smoke only: this many molecules of the batch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memfrac", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rec-workers", type=int, default=16, help="prep: processes rebuilding the PubChem / generated records")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--max-wait-min", type=float, default=60.0)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    if args.device == "cpu":
        args.threads = args.cpu_threads
    x2c.point_p1_at(args.out)
    if args.stage == "katsum":
        katsum(args)
        return
    for b in [int(x) for x in args.batch.split(",") if x != ""]:
        if args.stage in ("prep", "all"):
            prep(args, b)
        if args.stage in ("score", "all"):
            score(args, b)
        if args.stage in ("kat", "all"):
            kat(args, b)


if __name__ == "__main__":
    main()
