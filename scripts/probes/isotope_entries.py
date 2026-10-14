#!/usr/bin/env python
"""Would isotope-aware scoring separate the answer from same-formula decoys (isomers), especially on timsTOF?

    python scripts/probes/isotope_entries.py [--sample 0] [--workers 8] [--block 250]

Decision it informs: train 13C entries into FragForward, or deisotope the observed spectra (which would also change
the GNN forward model's and the library search's input), or neither. Background (runs/probes/null_share.md): 44% of the
answer's curated intensity has no 1-2-cut support entry; on timsTOF 19% of that is 13C isotope peaks (piece m/z +
1.00336), for which neither forward model has entries.

Queries, spectra, decoys and models as scripts/probes/null_share.py (whose helpers this script imports): the B-view
queries of CV fold 0 in runs/m1_20261011T042236Z, every spectrum of a query (the CV's row_ids), curated as the scorers
curate them (>= 1% of the base peak, below precursor m/z - 0.5, the 64 most intense, normalized); the fold-0
FragForward runs/ffwd_20261013T194211Z and the fold-0 GNN forward model runs/fwd_20261011T101809Z (no retraining).
Candidates: the answer and every same-formula candidate of the query's M1 pool window, plus decoy p (FragForward's top
same-formula PubChem candidate of the PubChem run behind runs/fwdcv_20261013T205323Z, neither the answer nor in its
leakage component). Decoys: r = a random same-formula pool candidate (same draw as null_share.py), f = FragForward's
top same-formula pool candidate (by the CV bundle score: selected on the base score, so every variant regresses
towards the answer on f; read f against r and the list-level table), p as above.

Scores of a (candidate, spectrum) row; the bundle score is the mean over the query's spectra (as the scorers):
  support entries  every 1-2-cut piece (chem/fragments.fragment_sets) as an ion: piece + carrier
                   (models.fragforward.carrier_offsets) + k H, k = -2..2; matched to a peak within max(10 ppm, 2 mDa).
                   The 13C entry of an entry sits at its m/z + 1.0033548; r_e = 0.0107 x n_C(piece).
  mf_base          model-free: curated intensity on peaks with a support entry (null_share.py's 'explained, base');
  mf_iso           ... or with a 13C entry;
  mf_isow          ... a peak reached only by 13C entries counts min(1, 0.0107 x mean n_C of those entries) of its
                   intensity;
  mf_deiso         mf_base on the deisotoped spectrum;
  ff_base          FragForward log-likelihood, sum_i y_i log q_i, q_i = explained_i + p_null s_i (the model's own
                   arithmetic; s = softmax(-y / tau) over the row's peaks);
  ff_add           q_i = explained_i + isotope_i + p_null s_i, isotope_i = sum of p_e r_e over entries whose 13C
                   position is within tolerance of peak i (adds probability mass: a scoring variant, not a distribution);
  ff_renorm        each entry's p_e split into p_e / (1 + r_e) at its m/z and p_e r_e / (1 + r_e) at m/z + 1.00336;
  ff_deiso         ff_base on the deisotoped spectrum;
  gnn_base         the GNN scorer's ll (sum_i y_i log(q_i + 1e-4), top-256 entries; models.forward.ForwardScorer);
  gnn_deiso        gnn_base on the deisotoped spectrum.
Deisotoping (raw library spectrum, before curation, so isotope peaks no longer take curated slots): peaks in ascending
m/z; a peak merges into the most intense peak 1.0033548 below it (within max(10 ppm, 2 mDa) of its own m/z) when its
original intensity is <= 0.6 x that peak's original intensity; chains M+2 -> M+1 -> M end at the root, whose intensity
becomes the sum; then the usual curation and normalization.

Reported: (1) how often 13C peaks occur in the curated spectra (timsTOF vs other, by library), and for the answer's
strong explained peaks how often an M+1 peak is observed and its intensity ratio to the predicted 0.0107 n_C; (2) per
decoy, the share of queries whose answer scores higher than the decoy (ties half) under each variant, and the paired
change against the variant's base; (3) list level: the answer's rank among the answer and its same-formula pool
candidates (ties half), MRR@25, over queries with at least two such candidates; all by instrument (a query is timsTOF
when its spectra are). 95% CIs: 1,000 bootstrap resamples of CV components (one query per component here). Queries
whose answer has no pieces (> 80 heavy atoms) are excluded (counted), as in null_share.py; candidates without pieces
are scored by the null alone (as the scorer). Checks: the base bundle scores of every scored candidate against the CV
scores (runs/fwdcv_20261013T205323Z FragForward, runs/fwdcv_20261013T212015Z GNN); per-row ll against
FragForward.log_likelihood; the GPU entry counts on the answer's peaks against an independent numpy count.
Read-only; writes runs/probes/isotope_entries.{md,parquet} (one row per query x candidate: bundle scores) and
runs/probes/isotope_entries_spectra.parquet (one row per spectrum: isotope statistics).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

M1 = Path("runs/m1_20261011T042236Z")
FFWD = Path("runs/ffwd_20261013T194211Z")
GNN = Path("runs/fwd_20261011T101809Z")
FF_SCORES = Path("runs/fwdcv_20261013T205323Z")
GNN_SCORES = Path("runs/fwdcv_20261013T212015Z")
OUT = Path("runs/probes/isotope_entries")
PPM, TOL_ABS, C13, R_C, DEISO_RATIO = 10.0, 0.002, 1.0033548, 0.0107, 0.6
PC_OFFSET = 10 ** 9
MF = ("mf_base", "mf_iso", "mf_isow", "mf_deiso")
FF = ("ff_base", "ff_add", "ff_renorm", "ff_deiso")
GN = ("gnn_base", "gnn_deiso")
VARIANTS = MF + FF + GN
BASE_OF = {v: v.split("_")[0] + "_base" for v in VARIANTS}


# ----------------------------------------------------------------------------------------------------------- workers

def structure_task(smiles_list):
    """[(featurized graph or None, fragment set)] of SMILES strings (as scripts/forward_cv.py's structure_input)."""
    from rdkit import RDLogger
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_list:
        try:
            out.append((featurize(s), fragment_sets(s)))
        except Exception:   # noqa: BLE001 - an unparseable candidate is scored by the null alone
            out.append((None, fragment_sets(None)))
    return out


# --------------------------------------------------------------------------------------------------------- spectra

def tolerance(mz):
    return np.maximum(np.asarray(mz, np.float64) * PPM * 1e-6, TOL_ABS)


def curate(mz, intensity, precursor, floor=0.01, max_peaks=64):
    """FragForwardScorer._peaks / ForwardScorer._peaks: (mz, y normalized) or None."""
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    if not len(mz) or intensity.max() <= 0:
        return None
    keep = (intensity >= floor * intensity.max()) & (mz < precursor - 0.5)
    if not keep.any():
        return None
    mz, y = mz[keep], intensity[keep]
    if len(mz) > max_peaks:
        sel = np.sort(np.argsort(-y, kind="stable")[:max_peaks])
        mz, y = mz[sel], y[sel]
    return mz, y / y.sum()


def deisotope(mz, y):
    """(mz, merged intensity) of the root peaks and the intensity share moved (module docstring's rule)."""
    mz, y = np.asarray(mz, np.float64), np.asarray(y, np.float64)
    order = np.argsort(mz, kind="stable")
    mz, y = mz[order], y[order]
    n = len(mz)
    root = np.arange(n)
    if n > 1:
        tol = tolerance(mz)
        lo = np.searchsorted(mz, mz - C13 - tol, "left")
        hi = np.searchsorted(mz, mz - C13 + tol, "right")
        for j in np.nonzero(hi > lo)[0]:
            cand = np.arange(lo[j], min(hi[j], j))
            if len(cand):
                i = cand[np.argmax(y[cand])]
                if y[j] <= DEISO_RATIO * y[i]:
                    root[j] = root[i]
    keep = root == np.arange(n)
    merged = np.bincount(root, weights=y, minlength=n)
    total = y.sum()
    return mz[keep], merged[keep], (float(y[~keep].sum() / total) if total > 0 else 0.0)


def deiso_share(mz, y):
    """Intensity share of a (curated) spectrum the deisotoping rule would merge."""
    _, _, moved = deisotope(mz, y)
    return moved


def ranges(starts, counts):
    """Flat indices of [start, start + count) ranges and the position within each range."""
    starts, counts = np.asarray(starts, np.int64), np.asarray(counts, np.int64)
    total = int(counts.sum())
    offsets = np.cumsum(counts) - counts
    within = np.arange(total) - np.repeat(offsets, counts)
    return np.repeat(starts, counts) + within, within


# --------------------------------------------------------------------------------------------------------- scoring

def ff_iso_terms(model, emb, ion, cond, carrier, peak_sets):
    """FragForward entries with their 13C copies. Returns p_null [R] and per peak set (peak_row, peak_mz, peak_y) a dict:
    mono / iso: [sum p, sum p/(1+r) (mono) or p r/(1+r) (iso, with 'add' = sum p r), entry count, sum n_C] of the entries
    (13C positions for iso) within tolerance of each peak; null: p_null s_i. Same key arithmetic as
    FragForward.log_likelihood."""
    from casmi.chem.decompose import INDEX
    from casmi.models.forward import N_SHIFT
    from casmi.models.fragforward import H_MASS, KEY_STEP
    row, piece, logp, log_null = model.log_probs(emb, ion, cond)
    rows = len(emb)
    with torch.autocast(logp.device.type, enabled=False):
        counts = emb.counts[piece]
        mass = counts.double() @ model.masses.double()
        n_c = counts[:, INDEX["C"]].double()
        shift = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
        mz = mass[:, None] + carrier.double()[row][:, None] + shift[None, :] * H_MASS
        p = torch.exp(logp).double()
        r = (R_C * n_c)[:, None].expand_as(p)
        nc = n_c[:, None].expand_as(p)
        rowd = row.double()[:, None]
        zero = torch.zeros(1, dtype=torch.float64, device=mass.device)

        def build(offset, weights):
            key = (rowd * KEY_STEP + (mz + offset).clamp(0.0, KEY_STEP - 1.0)).reshape(-1)
            order = torch.argsort(key)
            return key[order], [torch.cat([zero, torch.cumsum(w.reshape(-1)[order], 0)]) for w in weights]
        ones = torch.ones_like(p)
        mono_key, mono_c = build(0.0, [p, p / (1 + r), ones, nc])
        iso_key, iso_c = build(C13, [p * r, p * r / (1 + r), ones, nc])
        p_null = torch.exp(log_null)
        out = []
        for peak_row, peak_mz, peak_y in peak_sets:
            pm = peak_mz.double()
            tol = (pm * model.ppm * 1e-6).clamp_min(model.tol_abs)
            base = peak_row.double() * KEY_STEP + pm
            res = {}
            for name, key, cums in (("mono", mono_key, mono_c), ("iso", iso_key, iso_c)):
                hi, lo = torch.searchsorted(key, base + tol, right=True), torch.searchsorted(key, base - tol)
                res[name] = [c[hi] - c[lo] for c in cums]
            score = -peak_y.float() / model.null_tau
            top = torch.full((rows,), float("-inf"), device=score.device).scatter_reduce(0, peak_row, score, reduce="amax")
            share = torch.exp(score - top[peak_row])
            share = share / torch.zeros(rows, device=score.device).index_add_(0, peak_row, share)[peak_row]
            res["null"] = p_null[peak_row] * share
            out.append(res)
    return p_null, out


def gnn_lls(scorer, emb, ion, z, cond, obs_sets):
    """ForwardScorer._score_rows' ll for several padded peak sets [(obs_mz [B, P], obs_y [B, P])], logits computed once."""
    from casmi.chem.decompose import ELECTRON
    from casmi.models.forward import masked_log_softmax, valid_entries
    logits = scorer.model.head_logits(emb, ion, cond, z=z)
    logp = masked_log_softmax(logits, valid_entries(scorer.counts, scorer.is_loss, ion))
    p, idx = logp.exp().topk(scorer.top, dim=1)
    ion_mass = ion.to(torch.float64) @ scorer._electron_masses
    v_mass = scorer.masses[idx]
    frag = torch.where(scorer.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
    out = []
    for obs_mz, obs_y in obs_sets:
        tol = torch.clamp(obs_mz * scorer.ppm * 1e-6, min=scorer.tol_abs)
        tol = torch.where(obs_y > 0, tol, torch.full_like(tol, -1.0))
        near = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
        q = (p.double()[:, :, None] * near).sum(dim=1).float()
        out.append((obs_y.float() * torch.log(q + scorer.eps)).sum(dim=1))
    return out


# ------------------------------------------------------------------------------------------------------- reporting

def signed(est):
    value, lo, hi = est
    if not np.isfinite(value):
        return "–"
    return f"{value:+.3f} ({lo:+.3f}–{hi:+.3f})" if np.isfinite(lo) else f"{value:+.3f}"


def groups_of(frame):
    return [("all", frame), ("timsTOF", frame[frame.timstof]), ("other", frame[~frame.timstof])]


# ------------------------------------------------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=0, help="random sample of this many fold-0 B queries (0 = all)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--block", type=int, default=250, help="queries scored together (structures featurized one block ahead)")
    parser.add_argument("--check-chunks", type=int, default=40, help="FragForward chunks checked against log_likelihood")
    parser.add_argument("--out", default=str(OUT), help="output stem (.md / .parquet appended)")
    args = parser.parse_args()
    started = time.monotonic()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import null_share as ns
    from casmi.assets import read_json
    from casmi.chem.decompose import MASSES, precursor_ion
    from casmi.chem.structures import limit_child_threads
    from casmi.models.forward import FragEmb, ForwardScorer, load_forward
    from casmi.models.fragforward import H_MASS, FragForwardScorer, carrier_offsets, load_fragforward
    from casmi.models.graph import FragmentStore, GraphStore
    ns.H_SHIFTS = (np.arange(5, dtype=np.float64) - 2) * H_MASS
    device = torch.device("cuda")
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    for path, model in ((FF_SCORES, FFWD), (GNN_SCORES, GNN)):
        cfg = read_json(path / "config.json")
        assert Path(cfg["models"]["0"]).name == model.name and Path(cfg["m1_run"]).name == M1.name, f"{path} is not of {model}"

    # ------------------------------------------------------------------ queries, candidates, decoys (as null_share.py)
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "component_id", "answer_pool_id"])
    q = q[q.fold.eq(0) & q.view.eq("B")].sort_values("qidx").reset_index(drop=True)
    q = q.merge(pd.read_parquet(M1 / "answer_density.parquet", columns=["qidx", "maxT"]), on="qidx", how="left")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    formula, smiles = pool.formula.to_numpy(), pool.output_smiles.to_numpy()
    del pool
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(q.qidx)].merge(q[["qidx", "answer_pool_id"]], on="qidx")
    same = cand[(formula[cand.pool_id.to_numpy()] == formula[cand.answer_pool_id.to_numpy()])
                & cand.pool_id.ne(cand.answer_pool_id)][["qidx", "pool_id"]].drop_duplicates()
    del cand
    rng = np.random.default_rng(20261014)   # null_share.py's draw of decoy r
    q["r_pool_id"] = q.qidx.map({k: int(rng.choice(np.sort(g.pool_id.to_numpy()))) for k, g in same.groupby("qidx")})
    if args.sample:
        q = q.sample(min(args.sample, len(q)), random_state=0).sort_values("qidx").reset_index(drop=True)
        same = same[same.qidx.isin(q.qidx)]
    pc_run = Path(read_json(FF_SCORES / "config.json")["pubchem_run"])
    pcs = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "formula", "output_smiles"]).sort_values("pc_id")
    assert (pcs.pc_id.to_numpy() == np.arange(len(pcs))).all()
    pc_formula, pc_smiles = pcs.formula.to_numpy(), pcs.output_smiles.to_numpy()
    del pcs
    pcc = pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id", "is_answer", "in_answer_component"])
    pcc = pcc[pcc.qidx.isin(q.qidx)].merge(q[["qidx", "answer_pool_id"]], on="qidx")
    sf = pc_formula[pcc.pc_id.to_numpy()] == formula[pcc.answer_pool_id.to_numpy()]
    same_pc = pcc[sf & ~pcc.is_answer.to_numpy(bool) & ~pcc.in_answer_component.to_numpy(bool)][["qidx", "pc_id"]].rename(columns={"pc_id": "id"})
    del pcc
    refs = {}
    for name, path in (("ff", FF_SCORES), ("gnn", GNN_SCORES)):
        s = pd.read_parquet(path / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        s = s[s.qidx.isin(q.qidx) & s.source.isin([0, 1])]
        if name == "ff":
            answer = s[s.source.eq(0)].merge(q[["qidx", "answer_pool_id"]], left_on=["qidx", "id"], right_on=["qidx", "answer_pool_id"])
            answer = answer.set_index("qidx").fwd_ll.reindex(q.qidx)
            rk_sf = ns.decoy_scores(s[s.source.eq(0)][["qidx", "id", "fwd_ll"]], answer, same.rename(columns={"pool_id": "id"}))
            rk_pc = ns.decoy_scores(s[s.source.eq(1)][["qidx", "id", "fwd_ll"]], answer, same_pc)
            q["f_pool_id"] = q.qidx.map(rk_sf.best_id)
            q["p_pc_id"] = q.qidx.map(rk_pc.best_id)
        refs[name] = s.rename(columns={"fwd_ll": f"{name}_ref"})
        del s
    for c in ("r_pool_id", "f_pool_id", "p_pc_id"):
        q[c] = q[c].fillna(-1).astype(np.int64)
    same_by_q = {k: np.sort(g.pool_id.to_numpy()) for k, g in same.groupby("qidx")}
    del same, same_pc
    print(f"{len(q):,} fold-0 B queries; same-formula pool decoys r {int((q.r_pool_id >= 0).sum()):,}, f {int((q.f_pool_id >= 0).sum()):,}, "
          f"PubChem decoy p {int((q.p_pc_id >= 0).sum()):,}", flush=True)

    # ------------------------------------------------------------------------------- spectra: original and deisotoped
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz", "ingest_lib", "instrument_family"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(FFWD / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    spectra, sets = [], {"o": ([], []), "d": ([], [])}
    skipped = {"no_curated_peaks": 0, "no_curated_peaks_after_deisotoping": 0, "adduct_not_formable": 0}
    q_spectra = [[] for _ in range(len(q))]
    lost_q = set()
    for qpos, r in enumerate(q.itertuples(index=False)):
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            mz, it = np.asarray(lib["mz"][a:b], np.float64), np.asarray(lib["intensity"][a:b], np.float64)
            precursor, adduct = float(meta.precursor_mz.iat[row]), str(meta.adduct.iat[row])
            orig = curate(mz, it, precursor)
            if orig is None:
                skipped["no_curated_peaks"] += 1
                continue
            dmz, dit, moved_raw = deisotope(mz, it)
            deiso = curate(dmz, dit, precursor)
            if deiso is None:   # the spectrum leaves every variant (its query's base bundle then differs from the CV's)
                skipped["no_curated_peaks_after_deisotoping"] += 1
                lost_q.add(r.qidx)
                continue
            ion = precursor_ion(formula[r.answer_pool_id], adduct)
            if ion is None:
                skipped["adduct_not_formable"] += 1
                continue
            iso = ns.isotope_peaks(orig[0], orig[1])
            q_spectra[qpos].append(len(spectra))
            spectra.append({"qpos": qpos, "qidx": r.qidx, "query_id": r.query_id, "component_id": r.component_id, "row": int(row),
                            "ingest_lib": str(meta.ingest_lib.iat[row]), "instrument_family": str(meta.instrument_family.iat[row]),
                            "adduct": adduct, "ion": ion[0], "z": int(ion[1]), "n_peaks": len(orig[0]), "n_peaks_deiso": len(deiso[0]),
                            "n_iso": int(iso.sum()), "y_iso": float(orig[1][iso].sum()), "moved_raw": moved_raw,
                            "moved_curated": deiso_share(*orig)})
            for k, pk in (("o", orig), ("d", deiso)):
                sets[k][0].append(pk[0])
                sets[k][1].append(pk[1])
    spec = pd.DataFrame(spectra)
    del spectra
    spec["carrier"] = carrier_offsets(spec.adduct.to_numpy(), spec.z.to_numpy())
    spec["timstof"] = spec.instrument_family.eq("timstof")
    pk = {}
    for k, (mzs, ys) in sets.items():
        n = np.array([len(x) for x in mzs])
        pk[k] = (np.concatenate(mzs), np.concatenate(ys), np.concatenate(([0], np.cumsum(n))), n)
    del sets
    ion_all = np.stack(spec.ion.to_numpy())
    cond_rows = np.asarray(cond_all[spec.row.to_numpy()], np.float32)
    print(f"{len(spec):,} spectra ({len(pk['o'][0]):,} curated peaks, {len(pk['d'][0]):,} after deisotoping); skipped {skipped}", flush=True)

    # ---------------------------------------------------------------------------- candidates per query and blocks
    def keys_of(qpos):
        r = q.iloc[qpos]
        keys = [int(r.answer_pool_id)] + [int(k) for k in same_by_q.get(r.qidx, ())]
        if r.p_pc_id >= 0:
            keys.append(PC_OFFSET + int(r.p_pc_id))
        return keys
    q_keys = [keys_of(i) for i in range(len(q))]
    order = [i for i in range(len(q)) if q_spectra[i]]
    blocks = [order[i:i + args.block] for i in range(0, len(order), args.block)]

    def smiles_of(key):
        return pc_smiles[key - PC_OFFSET] if key >= PC_OFFSET else smiles[key]

    limit_child_threads()
    ex = concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(block):
        keys = sorted({k for i in block for k in q_keys[i]})
        chunks = [keys[i:i + 64] for i in range(0, len(keys), 64)]
        return keys, [ex.submit(structure_task, [smiles_of(k) for k in c]) for c in chunks]

    ff = load_fragforward(FFWD, device)
    ff_scorer = FragForwardScorer(ff, device)
    gnn, vocab = load_forward(GNN, device)
    g_scorer = ForwardScorer(gnn, vocab, device)
    res = {v: [] for v in VARIANTS}
    res_spec, res_key = [], []
    checks = {"ff_row_ll_max_abs_diff": 0.0, "ff_rows_checked": 0}
    n_answer_pieces = {}
    ans_peak = {k: np.full(len(pk["o"][0]), np.nan) for k in ("mono_cnt", "mono_nc", "iso_cnt")}
    ans_masses = {}
    n_checked_chunks = 0
    pending = submit(blocks[0]) if blocks else None
    t_feat = t_ff = t_gnn = 0.0
    with torch.no_grad():
        for bi, block in enumerate(blocks):
            t = time.monotonic()
            keys, futs = pending
            if bi + 1 < len(blocks):
                pending = submit(blocks[bi + 1])
            feats = [x for f in futs for x in f.result()]
            t_feat += time.monotonic() - t
            pos = {k: j for j, k in enumerate(keys)}
            for i in block:
                n_answer_pieces[i] = len(feats[pos[q_keys[i][0]]][1][1]) - 1
                a_frag = feats[pos[q_keys[i][0]]][1]
                ans_masses[i] = np.unique(np.round(a_frag[2].astype(np.float64) @ MASSES, 6)) if len(a_frag[1]) > 1 else np.zeros(0)
            # rows: (spectrum, structure position) for every spectrum of a query x every candidate
            r_spec = np.concatenate([np.repeat(q_spectra[i], len(q_keys[i])) for i in block])
            r_struct = np.concatenate([np.tile([pos[k] for k in q_keys[i]], len(q_spectra[i])) for i in block])
            r_key = np.array(keys, np.int64)[r_struct]
            res_spec.append(r_spec)
            res_key.append(r_key)
            is_answer = r_key == q.answer_pool_id.to_numpy()[spec.qpos.to_numpy()[r_spec]]

            # FragForward
            t = time.monotonic()
            gstore = GraphStore([f[0] for f in feats], device)
            fstore = FragmentStore([f[1] for f in feats], device)
            n_pieces = fstore.n_frag.cpu().numpy()
            emb = FragEmb.cat([ff.embed(gstore, fstore, torch.arange(a, b, device=device)) for a, b in ff_scorer._slices(n_pieces)])
            out = {v: np.zeros(len(r_spec)) for v in MF + FF}
            for a, b in ff_scorer._slices(n_pieces[r_struct]):
                sp, st = r_spec[a:b], r_struct[a:b]
                ion = torch.as_tensor(ion_all[sp], device=device)
                cond = torch.as_tensor(cond_rows[sp], device=device)
                carrier = torch.as_tensor(spec.carrier.to_numpy()[sp], device=device)
                e = emb[torch.as_tensor(st, device=device)]
                peak_sets, flats, owners = [], [], []
                for k in ("o", "d"):
                    p_mz, p_y, p_start, p_n = pk[k]
                    flat, _ = ranges(p_start[sp], p_n[sp])
                    owner = np.repeat(np.arange(len(sp)), p_n[sp])
                    flats.append(flat)
                    owners.append(owner)
                    peak_sets.append((torch.as_tensor(owner, device=device), torch.as_tensor(p_mz[flat], device=device),
                                      torch.as_tensor(p_y[flat], device=device).float()))
                _, terms = ff_iso_terms(ff, e, ion, cond, carrier, peak_sets)
                n_rows = len(sp)
                for k, (peak_row, _, y_t), tm in zip(("o", "d"), peak_sets, terms):
                    expl = tm["mono"][0].float().clamp_min(0.0)
                    null = tm["null"]

                    def ll(qv):
                        return torch.zeros(n_rows, device=device).index_add_(0, peak_row, y_t * torch.log(qv.clamp_min(1e-12))).cpu().numpy()
                    y_np = y_t.double().cpu().numpy()
                    own = owners[0] if k == "o" else owners[1]
                    mono = (tm["mono"][2] > 0.5).cpu().numpy()
                    if k == "o":
                        out["ff_base"][a:b] = ll(expl + null)
                        out["ff_add"][a:b] = ll(expl + tm["iso"][0].float().clamp_min(0.0) + null)
                        out["ff_renorm"][a:b] = ll(tm["mono"][1].float().clamp_min(0.0) + tm["iso"][1].float().clamp_min(0.0) + null)
                        iso_cnt = tm["iso"][2].cpu().numpy()
                        iso = iso_cnt > 0.5
                        w_iso = np.minimum(1.0, R_C * tm["iso"][3].cpu().numpy() / np.maximum(iso_cnt, 1.0))
                        out["mf_base"][a:b] = np.bincount(own, weights=np.where(mono, y_np, 0.0), minlength=n_rows)
                        out["mf_iso"][a:b] = np.bincount(own, weights=np.where(mono | iso, y_np, 0.0), minlength=n_rows)
                        out["mf_isow"][a:b] = np.bincount(own, weights=np.where(mono, y_np, np.where(iso, w_iso * y_np, 0.0)), minlength=n_rows)
                        mine = is_answer[a:b][own]
                        if mine.any():
                            ans_peak["mono_cnt"][flats[0][mine]] = tm["mono"][2].cpu().numpy()[mine]
                            ans_peak["mono_nc"][flats[0][mine]] = tm["mono"][3].cpu().numpy()[mine]
                            ans_peak["iso_cnt"][flats[0][mine]] = iso_cnt[mine]
                        if n_checked_chunks < args.check_chunks:
                            ll_ref, _, _ = ff.log_likelihood(e, ion, cond, carrier, peak_row, peak_sets[0][1], y_t)
                            checks["ff_row_ll_max_abs_diff"] = max(checks["ff_row_ll_max_abs_diff"],
                                                                   float(np.abs(out["ff_base"][a:b] - ll_ref.cpu().numpy()).max()))
                            checks["ff_rows_checked"] += n_rows
                            n_checked_chunks += 1
                    else:
                        out["ff_deiso"][a:b] = ll(expl + null)
                        out["mf_deiso"][a:b] = np.bincount(own, weights=np.where(mono, y_np, 0.0), minlength=n_rows)
            del emb, fstore, gstore
            for v in MF + FF:
                res[v].append(out[v])
            t_ff += time.monotonic() - t

            # GNN
            t = time.monotonic()
            graphs = [f[0] for f in feats]
            g_emb = torch.cat([gnn.embed(graphs[a:a + 1024]).float() for a in range(0, len(graphs), 1024)])
            out = {v: np.zeros(len(r_spec)) for v in GN}
            for a in range(0, len(r_spec), 1024):
                sp, st = r_spec[a:a + 1024], r_struct[a:a + 1024]
                ion = torch.as_tensor(ion_all[sp], device=device)
                z = torch.as_tensor(spec.z.to_numpy()[sp], device=device)
                cond = torch.as_tensor(cond_rows[sp], device=device)
                obs = []
                for k in ("o", "d"):
                    p_mz, p_y, p_start, p_n = pk[k]
                    flat, within = ranges(p_start[sp], p_n[sp])
                    owner = np.repeat(np.arange(len(sp)), p_n[sp])
                    om, oy = np.zeros((len(sp), int(p_n[sp].max()))), np.zeros((len(sp), int(p_n[sp].max())))
                    om[owner, within], oy[owner, within] = p_mz[flat], p_y[flat]
                    obs.append((torch.as_tensor(om, device=device), torch.as_tensor(oy, device=device)))
                lo, ld = gnn_lls(g_scorer, g_emb[torch.as_tensor(st, device=device)], ion, z, cond, obs)
                out["gnn_base"][a:a + len(sp)], out["gnn_deiso"][a:a + len(sp)] = lo.cpu().numpy(), ld.cpu().numpy()
            del g_emb
            for v in GN:
                res[v].append(out[v])
            t_gnn += time.monotonic() - t
            torch.cuda.empty_cache()
            print(f"block {bi + 1}/{len(blocks)}: {len(keys):,} structures, {len(r_spec):,} rows; featurize wait {t_feat:.0f} s, "
                  f"FragForward {t_ff:.0f} s, GNN {t_gnn:.0f} s, elapsed {(time.monotonic() - started) / 60:.1f} min", flush=True)
    ex.shutdown()

    # ------------------------------------------------------------------------------------ bundle scores per candidate
    rows = pd.DataFrame({"spec": np.concatenate(res_spec), "key": np.concatenate(res_key)})
    for v in VARIANTS:
        rows[v] = np.concatenate(res[v])
    rows["qpos"] = spec.qpos.to_numpy()[rows.spec.to_numpy()]
    bt = rows.groupby(["qpos", "key"], sort=False)[list(VARIANTS)].mean().reset_index()
    bt["n_spectra"] = bt.qpos.map(pd.Series({i: len(s) for i, s in enumerate(q_spectra)}))
    del rows
    for v in MF:   # model-free sums: exact ties must stay ties
        bt[v] = bt[v].round(10)
    qq = q.iloc[bt.qpos.to_numpy()].reset_index(drop=True)
    bt["qidx"], bt["query_id"], bt["component_id"], bt["maxT"] = qq.qidx.to_numpy(), qq.query_id.to_numpy(), qq.component_id.to_numpy(), qq.maxT.to_numpy()
    bt["source"] = np.where(bt.key >= PC_OFFSET, 1, 0)
    bt["id"] = np.where(bt.source.eq(1), bt.key - PC_OFFSET, bt.key)
    role = np.full(len(bt), "", object)
    role[bt.key.to_numpy() == qq.answer_pool_id.to_numpy()] = "a"
    role[(bt.source.to_numpy() == 1) & (bt.id.to_numpy() == qq.p_pc_id.to_numpy())] = "p"
    bt["role"] = role   # decoys r and f (which may coincide) are flagged in is_r / is_f
    bt["is_r"] = bt.key.to_numpy() == qq.r_pool_id.to_numpy()
    bt["is_f"] = bt.key.to_numpy() == qq.f_pool_id.to_numpy()
    tims_q = spec.groupby("qpos").timstof.mean()
    bt["timstof_share"] = bt.qpos.map(tims_q)
    bt["timstof"] = bt.timstof_share > 0.5
    bt["answer_pieces"] = bt.qpos.map(pd.Series(n_answer_pieces))
    # checks against the CV scores
    bundle = {}
    for name, var in (("ff", "ff_base"), ("gnn", "gnn_base")):
        m = bt[["qidx", "source", "id", var]].merge(refs[name], on=["qidx", "source", "id"], how="left")
        ok = np.isfinite(m[f"{name}_ref"]) & np.isfinite(m[var]) & ~m.qidx.isin(lost_q)
        diff = np.abs(m[var] - m[f"{name}_ref"])[ok]
        bundle[name] = {"rows": int(len(m)), "not_in_cv_scores": int((~np.isfinite(m[f"{name}_ref"])).sum()),
                        "compared (without queries that lost a spectrum)": int(ok.sum()), "max_abs_diff": float(diff.max()),
                        "p99_abs_diff": float(np.quantile(diff, 0.99)), "rows_above_1e-3": int((diff > 1e-3).sum())}
    del refs
    # independent numpy count of the answer's entries on its peaks (null_share.covered), plain and 13C positions
    mism = {"mono": 0, "iso": 0, "peaks": 0}
    p_mz, p_y, p_start, p_n = pk["o"]
    for s, r in enumerate(spec.itertuples(index=False)):
        masses = ans_masses.get(r.qpos)
        if masses is None:
            continue
        sl = slice(p_start[s], p_start[s + 1])
        mono = ns.covered(masses, p_mz[sl], r.carrier)
        iso = ns.covered(masses, p_mz[sl] - C13, r.carrier)
        mism["mono"] += int((mono != (ans_peak["mono_cnt"][sl] > 0.5)).sum())
        mism["iso"] += int((iso != (ans_peak["iso_cnt"][sl] > 0.5)).sum())
        mism["peaks"] += p_n[s]
    print(f"checks: rows {checks}; bundle vs CV scores {bundle}; answer entry counts vs numpy {mism}", flush=True)
    if checks["ff_row_ll_max_abs_diff"] > 1e-3 or bundle["ff"]["rows_above_1e-3"] > 10 or bundle["gnn"]["rows_above_1e-3"] > 10:
        print("WARNING: replication check: more than 10 rows above 1e-3", flush=True)

    # ------------------------------------------------------------------------------------- per-spectrum statistics
    spec["answer_pieces"] = spec.qpos.map(pd.Series(n_answer_pieces))
    ratio_rows = []
    for s, r in enumerate(spec.itertuples(index=False)):
        sl = slice(p_start[s], p_start[s + 1])
        mz, y, cnt, nc = p_mz[sl], p_y[sl], ans_peak["mono_cnt"][sl], ans_peak["mono_nc"][sl]
        strong = (cnt > 0.5) & (y >= 0.2 * y.max())
        if not strong.any():
            continue
        tol = tolerance(mz + C13)
        near = np.abs(mz[None, :] - (mz[:, None] + C13)) <= tol[:, None]
        for i in np.nonzero(strong)[0]:
            j = np.nonzero(near[i])[0]
            pred = R_C * nc[i] / cnt[i]
            ratio_rows.append((s, r.timstof, r.ingest_lib, mz[i], pred, len(j) > 0, (y[j].max() / y[i]) if len(j) else np.nan))
    ratio = pd.DataFrame(ratio_rows, columns=["spec", "timstof", "ingest_lib", "mz", "pred", "has_m1", "obs"])
    ratio["component_id"] = spec.component_id.to_numpy()[ratio.spec.to_numpy()]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep_q = bt.answer_pieces > 0
    bt.drop(columns=["qpos"]).to_parquet(out_path.with_suffix(".parquet"), index=False)
    spec.drop(columns=["ion", "qpos"]).to_parquet(out_path.parent / (out_path.name + "_spectra.parquet"), index=False)
    excluded = int(bt[~keep_q].qidx.nunique())
    bt = bt[keep_q]
    spec_k = spec[spec.answer_pieces > 0]

    # ------------------------------------------------------------------------------------------------------ tables
    def occ_row(name, g, ci=True):
        c, one, nb = g.component_id.to_numpy(), np.ones(len(g)), 1000 if ci else 0
        return {"group": name, "queries": g.qidx.nunique(), "spectra": len(g),
                "13C peaks / peaks": ns.fmt(ns.boot(g.n_iso, g.n_peaks, c, nb), ci),
                "13C intensity share": ns.fmt(ns.boot(g.y_iso, one, c, nb), ci),
                "spectra with a 13C peak": ns.fmt(ns.boot((g.n_iso > 0).astype(float), one, c, nb), ci),
                "deisotoping moves (curated)": ns.fmt(ns.boot(g.moved_curated, one, c, nb), ci),
                "deisotoping moves (raw)": ns.fmt(ns.boot(g.moved_raw, one, c, nb), ci)}
    occ_cols = ["group", "queries", "spectra", "13C peaks / peaks", "13C intensity share", "spectra with a 13C peak",
                "deisotoping moves (curated)", "deisotoping moves (raw)"]
    occ = [occ_row(n, g) for n, g in [("all", spec_k), ("timsTOF", spec_k[spec_k.timstof]), ("other", spec_k[~spec_k.timstof])]]
    occ_lib = sorted((occ_row(n, g, ci=False) for n, g in spec_k.groupby("ingest_lib") if len(g) >= 50), key=lambda r: -r["spectra"])

    def ratio_row(name, g):
        c = g.component_id.to_numpy()
        h = g[g.has_m1]
        rel = (h.obs / h.pred).to_numpy()
        return {"group": name, "strong explained peaks": len(g), "with an M+1 peak": ns.fmt(ns.boot(g.has_m1.astype(float), np.ones(len(g)), c)),
                "predicted 0.0107 n_C (median)": f"{g.pred.median():.3f}" if len(g) else "–",
                "observed M+1 / M (median, where present)": f"{np.median(h.obs):.3f}" if len(h) else "–",
                "observed / predicted (median; IQR)": (f"{np.median(rel):.2f} ({np.quantile(rel, 0.25):.2f}–{np.quantile(rel, 0.75):.2f})"
                                                       if len(h) else "–")}
    ratio_cols = ["group", "strong explained peaks", "with an M+1 peak", "predicted 0.0107 n_C (median)",
                  "observed M+1 / M (median, where present)", "observed / predicted (median; IQR)"]
    ratio_k = ratio[ratio.spec.isin(np.nonzero((spec.answer_pieces > 0).to_numpy())[0])]
    ratio_tab = [ratio_row(n, g) for n, g in [("all", ratio_k), ("timsTOF", ratio_k[ratio_k.timstof]), ("other", ratio_k[~ratio_k.timstof])]]
    ratio_tab += [ratio_row(f"{lb}", g) for lb, g in ratio_k.groupby("ingest_lib") if len(g) >= 300]

    # pairwise: answer vs decoy
    ans = bt[bt.role.eq("a")].set_index("qidx")
    pair_rows, pair_store = [], {}
    labels = {"r": "r (random pool isomer)", "f": "f (FF's top pool isomer)", "p": "p (FF's top PubChem isomer)"}
    for x in ("r", "f", "p"):
        sel = bt.is_r if x == "r" else bt.is_f if x == "f" else bt.role.eq("p")
        dx = bt[sel].drop_duplicates("qidx").set_index("qidx")
        common = ans.index.intersection(dx.index)
        a, d = ans.loc[common], dx.loc[common]
        win = pd.DataFrame({v: (a[v] > d[v]).astype(float) + 0.5 * (a[v] == d[v]).astype(float) for v in VARIANTS}, index=common)
        win["component_id"], win["timstof"] = a.component_id, a.timstof
        pair_store[x] = win
        for gname, g in groups_of(win):
            c, one = g.component_id.to_numpy(), np.ones(len(g))
            row = {"decoy": labels[x], "group": gname, "queries": len(g)}
            for v in VARIANTS:
                if v == BASE_OF[v]:
                    row[v] = ns.fmt(ns.boot(g[v], one, c))
                else:
                    row[v] = ns.fmt(ns.boot(g[v], one, c), ci=False) + " / Δ " + signed(ns.boot(g[v] - g[BASE_OF[v]], one, c))
            pair_rows.append(row)

    # list level: the answer's rank among answer + same-formula pool candidates
    pool_bt = bt[bt.source.eq(0)]
    n_cand = pool_bt.groupby("qidx").size()
    multi = n_cand[n_cand >= 2].index
    pool_bt = pool_bt[pool_bt.qidx.isin(multi)]
    a_score = pool_bt[pool_bt.role.eq("a")].set_index("qidx")
    rr = pd.DataFrame(index=a_score.index)
    for v in VARIANTS:
        av = pool_bt.qidx.map(a_score[v])
        above = (pool_bt[v] > av).groupby(pool_bt.qidx).sum()
        tie = ((pool_bt[v] == av) & ~pool_bt.role.eq("a")).groupby(pool_bt.qidx).sum()
        rank = 1 + above.reindex(rr.index) + 0.5 * tie.reindex(rr.index)
        rr[v] = np.where(rank <= 25, 1.0 / rank, 0.0)
        rr[f"top1_{v}"] = (rank <= 1).astype(float)
    rr["component_id"], rr["timstof"] = a_score.component_id, a_score.timstof
    rr["n_cand"] = n_cand.reindex(rr.index)
    list_rows = []
    for gname, g in groups_of(rr):
        c, one = g.component_id.to_numpy(), np.ones(len(g))
        row = {"group": gname, "queries": len(g), "candidates (median)": int(g.n_cand.median())}
        for v in VARIANTS:
            row[v] = (ns.fmt(ns.boot(g[v], one, c)) if v == BASE_OF[v]
                      else ns.fmt(ns.boot(g[v], one, c), ci=False) + " / Δ " + signed(ns.boot(g[v] - g[BASE_OF[v]], one, c)))
        list_rows.append(row)
    for name, frame in (("pairwise", pd.concat({k: v for k, v in pair_store.items()}, names=["decoy"])), ("list", rr)):
        frame.to_parquet(out_path.parent / f"{out_path.name}_{name}.parquet")

    var_cols = list(VARIANTS)
    n_tims_q = int(spec_k.groupby("qidx").timstof.mean().pipe(lambda s: ((s > 0) & (s < 1)).sum()))
    lines = [
        "# Isotope-aware scoring: 13C entries vs deisotoping, answer vs same-formula decoys (fold 0, B view)", "",
        f"Script `scripts/probes/isotope_entries.py` (definitions in its docstring); bundle scores per query x candidate "
        f"`{out_path.with_suffix('.parquet')}`, per spectrum `{out_path.name}_spectra.parquet`, per-query wins / reciprocal ranks "
        f"`{out_path.name}_pairwise.parquet` / `{out_path.name}_list.parquet`. Models: FragForward `{FFWD}`, GNN `{GNN}` (fold 0, trained "
        f"without fold 0's structures; no retraining). Queries: the B-view queries of fold 0 in `{M1}` ({len(q):,}"
        f"{', sampled' if args.sample else ', all'}); {excluded} excluded because the answer has no pieces; skipped spectra {skipped}. "
        f"Candidates: the answer + its same-formula pool candidates ({len(pool_bt.qidx.unique()):,} queries have >= 2) + decoy p from "
        f"`{pc_run}`. Queries with mixed instruments: {n_tims_q}. 95% CIs: 1,000 bootstrap resamples of CV components.", "",
        f"Checks: per-row FragForward ll vs `FragForward.log_likelihood` {checks}; base bundle scores vs the CV scores {bundle} "
        f"({len(lost_q)} queries that lost a spectrum to deisotoping are left out of that comparison: they keep their other "
        f"spectra in every variant, so their bundles are means over fewer spectra than the CV's); "
        f"answer's entries (plain / 13C positions) vs an independent numpy count: mismatching peaks {mism}.", "",
        "Variants: **mf_*** model-free explained intensity (base = 1-2-cut entries; iso = also 13C entries; isow = 13C-only peaks "
        "weighted min(1, 0.0107 n_C); deiso = base on the deisotoped spectrum); **ff_*** FragForward ll (base; add = + sum p_e r_e at "
        "13C positions, adds mass; renorm = p_e split p_e/(1+r_e) and p_e r_e/(1+r_e); deiso = base on the deisotoped spectrum); "
        "**gnn_*** the GNN scorer's ll (base; deiso). r_e = 0.0107 n_C(piece). Deisotoping: raw spectrum, a peak 1.00336 above a "
        "peak with <= 0.6 x its intensity is merged into it, then the usual curation.", "",
        "## 1. How often 13C peaks occur in the curated spectra", "",
        "13C peak = a curated peak 1.00336 above a stronger curated peak (null_share.py's rule); 'deisotoping moves' = intensity share "
        "the 0.6 rule merges (in the curated spectrum / in the raw spectrum).", ""] + ns.table(occ, occ_cols) + [
        "", "By library (>= 50 spectra; point estimates):", ""] + ns.table(occ_lib, occ_cols) + [
        "", "### 1b. Observed M+1 of the answer's strong explained peaks", "",
        "Peaks with an entry of the answer's support and >= 20% of the base peak (their predicted M+1 is above the 1% floor for "
        "n_C >= 5); M+1 = a curated peak 1.00336 above (within tolerance). Observed / predicted near 1 means the isolation window "
        "passes the precursor's M+1 fully; 0 means isotope-free (narrow isolation or deisotoped library).", ""] + ns.table(ratio_tab, ratio_cols) + [
        "", "## 2. Answer beats decoy (share of queries, ties half; bundle scores)", "",
        "Base variants with CI; others as rate / Δ against their own base (paired, CI). f is selected on ff_base, so every variant "
        "regresses towards the answer on f: read f against r and section 3.", ""] + ns.table(pair_rows, ["decoy", "group", "queries"] + var_cols) + [
        "", "## 3. List level: MRR@25 of the answer among answer + same-formula pool candidates", "",
        "Queries with >= 2 same-formula pool candidates; ties half; Δ = variant - its base, paired over queries.", ""] + ns.table(
        list_rows, ["group", "queries", "candidates (median)"] + var_cols) + [
        "", f"Run time {(time.monotonic() - started) / 60:.1f} min.", ""]
    out_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
