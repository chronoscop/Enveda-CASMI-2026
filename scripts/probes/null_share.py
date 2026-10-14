#!/usr/bin/env python
"""Where FragForward's null entry goes: how much of the answer's own spectra the 1-2-cut support cannot explain, whether
the GNN forward model covers that intensity, and whether a wider support (neutral losses, a third cut) would.

    python scripts/probes/null_share.py [--sample 0] [--workers 12]

Decision it informs: train a FragForward with a wider support (3 cuts + neutral losses H2O, CO, CO2, NH3, CH3OH)?
Hypothesis: the 1-2-cut support cannot explain peaks of deeper fragmentation, rearrangements and neutral losses, and
that unexplained intensity is where the GNN (GrAFF-style formula vocabulary) beats FragForward in the dense band.

Queries: the B-view queries of CV fold 0 in the M1 run (all 5,397 by default; --sample N draws N). For each query
its ANSWER structure (answer_pool_id) and every spectrum of the query (the CV's row_ids), curated as
FragForwardScorer / ForwardScorer curate them (peaks >= 1% of the base peak, below precursor m/z - 0.5, the 64 most
intense, intensities normalized to sum 1). Models: the fold-0 FragForward (runs/ffwd_20261013T194211Z) and the
fold-0 GNN forward model (runs/fwd_20261011T101809Z), both trained without fold 0's structures. Per spectrum:

  p_null      FragForward's null share (FragForward.log_likelihood); null_resp, the intensity share its posterior
              gives the null: sum_i y_i * p_null * s_i / q_i;
  U           intensity share of the curated peaks with no support entry within max(10 ppm, 2 mDa); the support is
              every piece of chem/fragments.fragment_sets as an ion: piece + charge carrier
              (models.fragforward.carrier_offsets) + k H, k = -2..2. Counted from the model's own entries (not their
              probabilities) and cross-checked against an independent numpy count; E = 1 - U;
  GNN cover   the part of U on peaks where the GNN predicts probability >= 0.01 (ForwardScorer's matching: its
              top-256 entries within the same tolerance); also at >= 0.001 and >= 0.1, and the same on E;
  extensions  the part of U that extra entries would explain, with the same carrier, H shifts and tolerance:
                nl1    piece - L, L in {H2O, CO, CO2, NH3, CH3OH}, where the piece's formula holds L (the ask);
                nl1p   the same, only where the piece's structure permits L (scripts/probes/frag_support2.py's
                       rules: a hydroxyl, an N-H, a carboxyl / ester group, a carbonyl, a methoxy group);
                p0nl0  the intact molecule (± H) and the intact molecule - L (formula-feasible): precursor-related
                       peaks such as [M+H]+ of an [M+NH4]+ precursor or [M+H-H2O]+, outside the support as well;
                cut3   every connected piece left by cutting any three bonds (ring bonds included) that is not a
                       1-2-cut piece: all bond pairs x every bridge of the remaining graph (exact; ~20 ms a structure);
                wide   the union of nl1, p0nl0 and cut3;
              and u_iso, the part of U on peaks 1.00336 above a stronger curated peak (13C isotopes, which neither model
              has entries for);
  decoys      two same-formula pool candidates of the query's M1 window, scored on the same spectra: r, a random one
              (chance level: what a wrong isomer's entries explain of the answer's U by coincidence or shared
              substructure), and f, the one the fold-0 FragForward scores highest (bundle ll in
              runs/fwdcv_20261013T205323Z: the decoy that beats the answer where FragForward fails);
  ll split    each model's log-likelihood terms (FragForward: y log q; GNN: y log(q + 1e-4), as the scorers) summed
              over U and over E, for the answer and each decoy; Δll = answer - decoy. A query is a "GNN win" when
              FragForward's bundle ll prefers decoy f to the answer and the GNN's (runs/fwdcv_20261013T212015Z)
              prefers the answer to f.

Shares of U are pooled over spectra (sum of covered intensity / sum of U; each spectrum's intensities sum to 1), means
are over spectra. Reported by maxT band of the answer (runs/m1_.../answer_density.parquet: < 0.4, 0.4-0.7, >= 0.7),
by library (ingest_lib of the spectrum's library row) and by instrument (timsTOF vs other), with 95% bootstrap CIs over
CV components (1,000 resamples; one query per component here). Answers above 80 heavy atoms have no pieces
(fragment_sets' cap) and are excluded (counted); so are spectra without curated peaks or whose adduct cannot be formed
from the answer's formula. Read-only; writes runs/probes/null_share.{md,parquet} (one row per spectrum).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

M1 = Path("runs/m1_20261011T042236Z")
FFWD = Path("runs/ffwd_20261013T194211Z")
GNN = Path("runs/fwd_20261011T101809Z")
FF_SCORES = Path("runs/fwdcv_20261013T205323Z")    # fold-0 FragForward bundle scores of every pool candidate
GNN_SCORES = Path("runs/fwdcv_20261013T212015Z")   # fold-0 GNN bundle scores (fold-0 model of the same run family)
OUT = Path("runs/probes/null_share")
LOSSES = ("H2O", "CO", "CO2", "NH3", "CH4O")   # CH4O = CH3OH
BANDS = (("< 0.4", 0.0, 0.4), ("0.4-0.7", 0.4, 0.7), (">= 0.7", 0.7, 9.0))
PPM, TOL_ABS, GNN_MIN, C13 = 10.0, 0.002, 0.01, 1.0033548
CATEGORIES = ("cut", "p0nl0", "nl1", "nl1p", "cut3")
DECOYS = ("r", "f", "p")   # random same-formula pool decoy; FragForward's top same-formula pool / PubChem decoy
ROLES = ("a",) + DECOYS    # a = the answer
PC_OFFSET = 10 ** 9        # structure keys of PubChem candidates: PC_OFFSET + pc_id (pool ids are below it)
H_SHIFTS = None


# ----------------------------------------------------------------------------------------------- structures (workers)

def _groups(mol):
    """Atoms of the groups that permit a loss (frag_support2's rules): hydroxyl O, N-H, carboxyl / ester (C, =O, -O),
    carbonyl (C, O), methoxy (O, CH3)."""
    hydroxyl, amine, carboxyl, carbonyl, methoxy = [], [], [], [], []
    for a in mol.GetAtoms():
        i, symbol = a.GetIdx(), a.GetSymbol()
        if symbol == "O" and a.GetTotalNumHs() >= 1:
            hydroxyl.append(i)
        elif symbol == "N" and a.GetTotalNumHs() >= 1:
            amine.append(i)
        elif symbol == "C":
            double_o = [b.GetOtherAtomIdx(i) for b in a.GetBonds() if b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(a).GetSymbol() == "O"]
            single_o = [b.GetOtherAtomIdx(i) for b in a.GetBonds() if b.GetBondTypeAsDouble() == 1.0 and b.GetOtherAtom(a).GetSymbol() == "O"]
            if double_o:
                carbonyl.append((i, double_o[0]))
                if single_o:
                    carboxyl.append((i, double_o[0], single_o[0]))
        if symbol == "O" and a.GetDegree() == 2:
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "C" and nb.GetTotalNumHs() == 3 and nb.GetDegree() == 1:
                    methoxy.append((i, nb.GetIdx()))
    return hydroxyl, amine, carboxyl, carbonyl, methoxy


def _permitted(s, groups):
    """Loss flags (LOSSES order) the atom set s permits."""
    hydroxyl, amine, carboxyl, carbonyl, methoxy = groups
    return (any(i in s for i in hydroxyl), any(c in s and o in s for c, o in carbonyl),
            any(c in s and o1 in s and o2 in s for c, o1, o2 in carboxyl), any(i in s for i in amine),
            any(o in s and c in s for o, c in methoxy))


def _bridges(n, adjacency, removed):
    """[(side mask, component mask)] for every bridge of the graph without the bonds in removed (iterative Tarjan; atom
    sets as bit masks): removing the bridge splits its component into side and component ^ side."""
    tin, low, mask = [-1] * n, [0] * n, [0] * n
    timer, out = 0, []
    for root in range(n):
        if tin[root] >= 0:
            continue
        tin[root] = low[root] = timer
        timer += 1
        mask[root] = 1 << root
        stack, found = [(root, -1, iter(adjacency[root]))], []
        while stack:
            v, parent_bond, it = stack[-1]
            pushed = False
            for u, bond in it:
                if bond == parent_bond or bond in removed:
                    continue
                if tin[u] >= 0:
                    low[v] = min(low[v], tin[u])
                else:
                    tin[u] = low[u] = timer
                    timer += 1
                    mask[u] = 1 << u
                    stack.append((u, bond, iter(adjacency[u])))
                    pushed = True
                    break
            if not pushed:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    mask[p] |= mask[v]
                    low[p] = min(low[p], low[v])
                    if low[v] > tin[p]:
                        found.append(v)
        out += [(mask[v], mask[root]) for v in found]
    return out


def _cut3_pieces(mol):
    """Bit masks of every connected piece left by cutting at most three bonds (any bonds): for each bond pair, every
    bridge of the remaining graph splits its component into two connected pieces. This yields every component of G
    minus three bonds that is not already a component of G minus two: such a component C of G - {a, b, c} lies in a
    component P of G - {a, b} in which c is a bridge, and C is one side."""
    n = mol.GetNumAtoms()
    adjacency = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adjacency[i].append((j, k))
        adjacency[j].append((i, k))
    n_bonds, pieces = mol.GetNumBonds(), set()
    for a in range(n_bonds):
        for b in range(a + 1, n_bonds):
            for side, comp in _bridges(n, adjacency, {a, b}):
                pieces.add(side)
                pieces.add(comp ^ side)
    pieces.discard((1 << n) - 1)
    return pieces


def _mask_masses(masks, n, atom_mass):
    if not masks:
        return np.zeros(0)
    width = (n + 7) // 8
    raw = np.frombuffer(b"".join(m.to_bytes(width, "little") for m in masks), np.uint8).reshape(len(masks), width)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :n].astype(np.float64) @ atom_mass


def structure_task(smiles):
    """(featurized graph, fragment set, {category: sorted unique neutral masses}, info) of a SMILES. Categories as
    CATEGORIES (cut = the support's pieces; extensions as the module docstring); empty arrays without pieces."""
    from rdkit import Chem, RDLogger
    from casmi.chem.decompose import INDEX, MASSES, parse_formula
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    RDLogger.DisableLog("rdApp.*")
    graph, frag = featurize(smiles), fragment_sets(smiles)
    atoms, offsets, counts = frag
    empty = {c: np.zeros(0) for c in CATEGORIES}
    info = {"n_pieces": len(offsets) - 1, "n_cut3_new": 0, "seconds_cut3": 0.0}
    if len(offsets) < 2 or graph is None:
        return graph, frag, empty, info
    mol = Chem.MolFromSmiles(smiles)
    n = mol.GetNumAtoms()
    element = np.zeros((n, len(MASSES)), np.int64)
    for a in mol.GetAtoms():
        element[a.GetIdx(), INDEX[a.GetSymbol()]] += 1
        element[a.GetIdx(), INDEX["H"]] += a.GetTotalNumHs()
    atom_mass = element.astype(np.float64) @ MASSES
    whole = element.sum(axis=0)
    loss = np.stack([parse_formula(f) for f in LOSSES])                        # [5, E]
    loss_mass = loss.astype(np.float64) @ MASSES
    counts = counts.astype(np.int64)
    piece_mass = counts.astype(np.float64) @ MASSES
    feasible = (counts[:, None, :] >= loss[None, :, :]).all(axis=2)              # [pieces, 5]
    groups = _groups(mol)
    pieces = [frozenset(atoms[offsets[k]:offsets[k + 1]].tolist()) for k in range(len(offsets) - 1)]
    permitted = np.array([_permitted(s, groups) for s in pieces], bool) & feasible
    whole_ok = (whole[None, :] >= loss).all(axis=1)
    nl = piece_mass[:, None] - loss_mass[None, :]
    t = time.monotonic()
    support = {sum(1 << a for a in s) for s in pieces}
    new = [m for m in _cut3_pieces(mol) if m not in support]
    seconds = time.monotonic() - t

    def uniq(x):
        x = np.asarray(x, np.float64)
        return np.unique(np.round(x[x > 0.5], 6))
    out = {"cut": uniq(piece_mass),
           "p0nl0": uniq(np.concatenate(([whole @ MASSES], whole @ MASSES - loss_mass[whole_ok]))),
           "nl1": uniq(nl[feasible]), "nl1p": uniq(nl[permitted]),
           "cut3": uniq(_mask_masses(new, n, atom_mass))}
    info.update(n_cut3_new=len(new), seconds_cut3=seconds, n_atoms=n)
    return graph, frag, out, info


# ------------------------------------------------------------------------------------------------------------ scoring

def covered(masses, mz, carrier):
    """bool per peak: some entry mass + carrier + k H (k = -2..2) within max(10 ppm, 2 mDa) of the peak."""
    if not len(masses) or not len(mz):
        return np.zeros(len(mz), bool)
    tol = np.maximum(mz * PPM * 1e-6, TOL_ABS)
    neutral = mz[:, None] - carrier - H_SHIFTS[None, :]
    pos = np.searchsorted(masses, neutral)
    below = masses[np.clip(pos - 1, 0, len(masses) - 1)]
    above = masses[np.clip(pos, 0, len(masses) - 1)]
    err = np.minimum(np.abs(neutral - below), np.abs(above - neutral))
    return (err <= tol[:, None]).any(axis=1)


def isotope_peaks(mz, y):
    """bool per peak: a stronger curated peak sits 1.00336 (13C) below it, within the tolerance."""
    tol = np.maximum(mz * PPM * 1e-6, TOL_ABS)
    near = np.abs((mz[:, None] - C13) - mz[None, :]) <= tol[:, None]
    return (near & (y[None, :] > y[:, None])).any(axis=1)


def ff_terms(model, emb, ion, cond, carrier, peak_row, peak_mz, peak_weight):
    """FragForward.log_likelihood per peak: (pieces' probability within tolerance, the null's part p_null * s_i,
    number of support entries within tolerance) per peak and p_null per row; same arithmetic as the model."""
    from casmi.models.forward import N_SHIFT
    from casmi.models.fragforward import H_MASS, KEY_STEP
    rows = len(emb)
    row, piece, logp, log_null = model.log_probs(emb, ion, cond)
    with torch.autocast(logp.device.type, enabled=False):
        mass = emb.counts[piece].double() @ model.masses.double()
        shift = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
        mz = mass[:, None] + carrier.double()[row][:, None] + shift[None, :] * H_MASS
        key = (row.double()[:, None] * KEY_STEP + mz.clamp(0.0, KEY_STEP - 1.0)).reshape(-1)
        order = torch.argsort(key)
        cumulative = torch.cat([torch.zeros(1, dtype=torch.float64, device=key.device),
                                torch.cumsum(torch.exp(logp).double().reshape(-1)[order], 0)])
        key = key[order]
        peak_mz = peak_mz.double()
        tolerance = (peak_mz * model.ppm * 1e-6).clamp_min(model.tol_abs)
        base = peak_row.double() * KEY_STEP + peak_mz
        hi, lo = torch.searchsorted(key, base + tolerance, right=True), torch.searchsorted(key, base - tolerance)
        explained = (cumulative[hi] - cumulative[lo]).float().clamp_min(0.0)
        score = -peak_weight.float() / model.null_tau
        top = torch.full((rows,), float("-inf"), device=score.device).scatter_reduce(0, peak_row, score, reduce="amax")
        share = torch.exp(score - top[peak_row])
        share = share / torch.zeros(rows, device=score.device).index_add_(0, peak_row, share)[peak_row]
        p_null = torch.exp(log_null)
    return explained, p_null[peak_row] * share, hi - lo, p_null


def gnn_terms(scorer, emb, ion, z, cond, obs_mz, obs_y):
    """ForwardScorer._score_rows with the per-peak matched probability q [B, P] kept (and its ll for the check)."""
    from casmi.chem.decompose import ELECTRON
    from casmi.models.forward import masked_log_softmax, valid_entries
    logits = scorer.model.head_logits(emb, ion, cond, z=z)
    logp = masked_log_softmax(logits, valid_entries(scorer.counts, scorer.is_loss, ion))
    p, idx = logp.exp().topk(scorer.top, dim=1)
    ion_mass = ion.to(torch.float64) @ scorer._electron_masses
    v_mass = scorer.masses[idx]
    frag = torch.where(scorer.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
    tol = torch.clamp(obs_mz * scorer.ppm * 1e-6, min=scorer.tol_abs)
    tol = torch.where(obs_y > 0, tol, torch.full_like(tol, -1.0))
    near = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
    q = (p.double()[:, :, None] * near).sum(dim=1).float()
    return q, (obs_y.float() * torch.log(q + scorer.eps)).sum(dim=1)


def decoy_scores(scores, answer_ll, decoys):
    """Per query (index of answer_ll): among the decoys (qidx, id: same-formula non-answer candidates of one source) with a
    finite bundle ll in scores (qidx, id, fwd_ll of that source), the best one's id and ll, and the answer's rank among
    answer + decoys (ties count half; 1 without decoys; NaN where the answer's ll is not finite)."""
    dec = scores.merge(decoys, on=["qidx", "id"])
    dec = dec[np.isfinite(dec.fwd_ll)]
    best = dec.sort_values(["qidx", "fwd_ll", "id"], ascending=[True, False, True]).drop_duplicates("qidx").set_index("qidx")
    a = dec.qidx.map(answer_ll)
    above = (dec.fwd_ll > a).astype(float).groupby(dec.qidx).sum()
    tie = (dec.fwd_ll == a).astype(float).groupby(dec.qidx).sum()
    out = pd.DataFrame({"answer_ll": answer_ll})
    out["best_id"], out["best_ll"] = best.id.reindex(out.index), best.fwd_ll.reindex(out.index)
    out["rank"] = (1 + above.reindex(out.index).fillna(0) + 0.5 * tie.reindex(out.index).fillna(0)).where(np.isfinite(out.answer_ll))
    return out


# ---------------------------------------------------------------------------------------------------------- reporting

def boot(num, den, cluster, n_boot=1000, seed=0):
    """(ratio sum(num) / sum(den), 2.5%, 97.5%) with clusters (CV components) resampled with replacement."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    codes, inverse = np.unique(np.asarray(cluster), return_inverse=True)
    n_c = np.bincount(inverse, weights=num, minlength=len(codes))
    d_c = np.bincount(inverse, weights=den, minlength=len(codes))
    if d_c.sum() <= 0:
        return np.nan, np.nan, np.nan
    if not n_boot:
        return n_c.sum() / d_c.sum(), np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    ratios = n_c[draws].sum(axis=1) / np.maximum(d_c[draws].sum(axis=1), 1e-300)
    return n_c.sum() / d_c.sum(), *np.quantile(ratios, [0.025, 0.975])


def fmt(est, ci=True):
    value, lo, hi = est
    if not np.isfinite(value):
        return "–"
    return f"{value:.3f} ({lo:.3f}–{hi:.3f})" if ci and np.isfinite(lo) else f"{value:.3f}"


def summarize(g, ci=True):
    """One row of the main tables for a group of spectra (rows of the per-spectrum table)."""
    c, one, nb = g.component_id.to_numpy(), np.ones(len(g)), 1000 if ci else 0
    out = {"queries": g.query_id.nunique(), "spectra": len(g),
           "p_null": fmt(boot(g.p_null, one, c, nb), ci), "null_resp": fmt(boot(g.null_resp, one, c, nb), ci),
           "U": fmt(boot(g.u, one, c, nb), ci),
           "GNN cover of U": fmt(boot(g.u_gnn, g.u, c, nb), ci), "GNN cover of E": fmt(boot(g.e_gnn, 1 - g.u, c, nb), ci)}
    for col in ("nl1", "nl1p", "p0nl0", "cut3", "wide", "iso"):
        out[col] = fmt(boot(g[f"u_{col}"], g.u, c, nb), ci)
    for x in ("r",):   # the chance level (decoys f / p are compared in ll_split / ex_wins)
        d = g[g[f"{x}_pool_id"] >= 0]
        if len(d):
            cd = d.component_id.to_numpy()
            for col in ("gnn", "cut", "nl1", "cut3", "wide"):
                out[f"{x}: {col}"] = fmt(boot(d[f"{x}_u_{col}"], d.u, cd, nb), ci)
    return out


def ll_split(g, x):
    """Answer - decoy x log-likelihood over the answer's U and E peaks (per spectrum, mean), both models."""
    g = g[g[f"{x}_pool_id"] >= 0]
    c, one = g.component_id.to_numpy(), np.ones(len(g))
    res = {"queries": g.query_id.nunique(), "spectra": len(g)}
    for name in ("ff", "gnn"):
        du, de = g[f"{name}_ll_u"] - g[f"{x}_{name}_ll_u"], g[f"{name}_ll_e"] - g[f"{x}_{name}_ll_e"]
        res[f"{name.upper()} Δll U"] = fmt(boot(du, one, c))
        res[f"{name.upper()} Δll E"] = fmt(boot(de, one, c))
    res["decoy's support on U"] = fmt(boot(g[f"{x}_u_cut"], g.u, c))
    res["of it: answer's wide"] = fmt(boot(g[f"{x}_u_cut_wide_a"], g[f"{x}_u_cut"], c))
    return res


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(columns))) + "|"]
    lines += ["| " + " | ".join(str(r.get(col, "")) for col in columns) + " |" for r in rows]
    return lines


# --------------------------------------------------------------------------------------------------------------- main

def main():
    global H_SHIFTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=0, help="random sample of this many fold-0 B queries (0 = all)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default=str(OUT), help="output stem (.md / .parquet appended)")
    args = parser.parse_args()
    started = time.monotonic()
    from casmi.assets import read_json
    from casmi.chem.decompose import precursor_ion
    from casmi.chem.structures import limit_child_threads
    from casmi.models.forward import FragEmb, ForwardScorer, load_forward
    from casmi.models.fragforward import H_MASS, FragForwardScorer, carrier_offsets, load_fragforward
    from casmi.models.graph import FragmentStore, GraphStore
    H_SHIFTS = (np.arange(5, dtype=np.float64) - 2) * H_MASS
    device = torch.device("cuda")
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    for path, model in ((FF_SCORES, FFWD), (GNN_SCORES, GNN)):
        cfg = read_json(path / "config.json")
        assert Path(cfg["models"]["0"]).name == model.name and Path(cfg["m1_run"]).name == M1.name, f"{path} is not of {model}"

    # queries, their spectra, answers and the two same-formula decoys
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "component_id", "answer_pool_id"])
    q = q[q.fold.eq(0) & q.view.eq("B")].sort_values("qidx").reset_index(drop=True)
    if args.sample:
        q = q.sample(min(args.sample, len(q)), random_state=0).sort_values("qidx").reset_index(drop=True)
    q = q.merge(pd.read_parquet(M1 / "answer_density.parquet", columns=["qidx", "maxT"]), on="qidx", how="left")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    formula, smiles = pool.formula.to_numpy(), pool.output_smiles.to_numpy()
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(q.qidx)].merge(q[["qidx", "answer_pool_id"]], on="qidx")
    same = cand[(formula[cand.pool_id.to_numpy()] == formula[cand.answer_pool_id.to_numpy()])
                & cand.pool_id.ne(cand.answer_pool_id)][["qidx", "pool_id"]]
    rng = np.random.default_rng(20261014)
    q["r_pool_id"] = q.qidx.map({k: int(rng.choice(np.sort(g.pool_id.to_numpy()))) for k, g in same.groupby("qidx")})
    q["n_same_formula"] = q.qidx.map(same.groupby("qidx").size()).fillna(0).astype(int) + 1
    # PubChem candidates of the PubChem run behind the forward_cv.py scores: same formula, neither the answer nor in its
    # leakage component; structure keys PC_OFFSET + pc_id
    pc_run = Path(read_json(FF_SCORES / "config.json")["pubchem_run"])
    pcs = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "formula", "output_smiles"]).sort_values("pc_id")
    assert (pcs.pc_id.to_numpy() == np.arange(len(pcs))).all()
    pc_formula, pc_smiles = pcs.formula.to_numpy(), pcs.output_smiles.to_numpy()
    del pcs
    pcc = pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id", "is_answer", "in_answer_component"])
    pcc = pcc[pcc.qidx.isin(q.qidx)].merge(q[["qidx", "answer_pool_id"]], on="qidx")
    sf = pc_formula[pcc.pc_id.to_numpy()] == formula[pcc.answer_pool_id.to_numpy()]
    pc_formula_check = float(sf[pcc.is_answer.to_numpy(bool)].mean()) if pcc.is_answer.any() else float("nan")
    same_pc = pcc[sf & ~pcc.is_answer.to_numpy(bool) & ~pcc.in_answer_component.to_numpy(bool)][["qidx", "pc_id"]].rename(columns={"pc_id": "id"})
    q["n_same_formula_pc"] = q.qidx.map(same_pc.groupby("qidx").size()).fillna(0).astype(int) + 1
    q["answer_on_pc_list"] = q.qidx.isin(pcc.qidx[pcc.is_answer.to_numpy(bool)])
    # every other candidate whatever its formula (ranking context only: the decoys of the analysis share the answer's formula)
    all_pool = cand[cand.pool_id.ne(cand.answer_pool_id)][["qidx", "pool_id"]].rename(columns={"pool_id": "id"})
    all_pc = pcc[~pcc.is_answer.to_numpy(bool) & ~pcc.in_answer_component.to_numpy(bool)][["qidx", "pc_id"]].rename(columns={"pc_id": "id"})
    q["n_all_pool"] = q.qidx.map(all_pool.groupby("qidx").size()).fillna(0).astype(int) + 1
    q["n_all_pc"] = q.qidx.map(all_pc.groupby("qidx").size()).fillna(0).astype(int) + 1
    ranks, g_index = {}, None
    for name, path in (("ff", FF_SCORES), ("gnn", GNN_SCORES)):
        s = pd.read_parquet(path / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        s = s[s.qidx.isin(q.qidx) & s.source.isin([0, 1])]
        answer = s[s.source.eq(0)].merge(q[["qidx", "answer_pool_id"]], left_on=["qidx", "id"], right_on=["qidx", "answer_pool_id"])
        answer = answer.set_index("qidx").fwd_ll.reindex(q.qidx)
        q[f"{name}_ll_bundle"] = answer.to_numpy()
        for tag, src, dec in (("sf", 0, same.rename(columns={"pool_id": "id"})), ("pc", 1, same_pc), ("poolall", 0, all_pool),
                              ("pcall", 1, all_pc)):
            ranks[(name, tag)] = decoy_scores(s[s.source.eq(src)][["qidx", "id", "fwd_ll"]], answer, dec)
            q[f"{name}_rank_{tag}"] = q.qidx.map(ranks[(name, tag)]["rank"])
        if name == "gnn":
            g_index = s.set_index(["qidx", "source", "id"]).fwd_ll
        del s
    q["f_pool_id"] = q.qidx.map(ranks[("ff", "sf")].best_id)
    q["p_pool_id"] = q.qidx.map(ranks[("ff", "pc")].best_id) + PC_OFFSET
    # bundle ll of decoys f (pool) and p (PubChem) under both models: FragForward prefers the decoy, the GNN the answer?
    for x, src, tag in (("f", 0, "sf"), ("p", 1, "pc")):
        ids_x = q[f"{x}_pool_id"].fillna(-1).astype(np.int64).to_numpy() - (PC_OFFSET if src else 0)
        q[f"ff_ll_{x}_bundle"] = q.qidx.map(ranks[("ff", tag)].best_ll)
        q[f"gnn_ll_{x}_bundle"] = g_index.reindex(list(zip(q.qidx, [src] * len(q), ids_x))).to_numpy()
        q[f"ff_prefers_{x}"] = q[f"ff_ll_{x}_bundle"] > q.ff_ll_bundle
        q[f"gnn_prefers_answer_{x}"] = q.gnn_ll_bundle > q[f"gnn_ll_{x}_bundle"]
        q[f"gnn_win_{x}"] = q[f"ff_prefers_{x}"] & q[f"gnn_prefers_answer_{x}"]
    for x in DECOYS:
        q[f"{x}_pool_id"] = q[f"{x}_pool_id"].fillna(-1).astype(np.int64)
    del g_index
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz", "ingest_lib", "instrument_family"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(FFWD / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    print(f"{len(q):,} fold-0 B queries; with a same-formula pool decoy {int((q.r_pool_id >= 0).sum()):,}, PubChem decoy "
          f"{int((q.p_pool_id >= 0).sum()):,} (formula strings agree on {pc_formula_check:.3f} of the listed answers); FragForward "
          f"prefers its top decoy to the answer: pool {int(q.ff_prefers_f.sum()):,} (GNN prefers the answer in {int(q.gnn_win_f.sum()):,}), "
          f"PubChem {int(q.ff_prefers_p.sum()):,} ({int(q.gnn_win_p.sum()):,})", flush=True)

    # structures: graph, pieces and the extended supports, in worker processes
    keys = np.unique(np.concatenate([q[f"{c}_pool_id"].to_numpy() for c in ("answer",) + DECOYS]))
    keys = keys[keys >= 0]
    tasks = [pc_smiles[k - PC_OFFSET] if k >= PC_OFFSET else smiles[k] for k in keys.tolist()]
    limit_child_threads()
    t = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        featurized = dict(zip(keys.tolist(), ex.map(structure_task, tasks, chunksize=16)))
    info = pd.DataFrame([{"pool_id": k, **v[3]} for k, v in featurized.items()])
    print(f"{len(keys):,} structures featurized in {time.monotonic() - t:.0f} s; without pieces {int((info.n_pieces == 0).sum()):,}; "
          f"pieces at the 2,000 cap {int((info.n_pieces >= 2000).sum()):,}; cut3 seconds mean {info.seconds_cut3.mean():.3f} "
          f"max {info.seconds_cut3.max():.2f}", flush=True)
    has_pieces = {k: v[3]["n_pieces"] > 0 and v[0] is not None for k, v in featurized.items()}

    # spectra: curated peaks (FragForwardScorer._peaks / ForwardScorer._peaks: >= 1% of the base peak, below precursor
    # m/z - 0.5, the 64 most intense, normalized), one record per (query, spectrum)
    spectra, peak_mz, peak_y, peak_spec = [], [], [], []
    skipped = {"answer_without_pieces": 0, "no_curated_peaks": 0, "adduct_not_formable": 0}
    for r in q.itertuples(index=False):
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            if not has_pieces[r.answer_pool_id]:
                skipped["answer_without_pieces"] += 1
                continue
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            mz, it = np.asarray(lib["mz"][a:b], np.float64), np.asarray(lib["intensity"][a:b], np.float64)
            precursor, adduct = float(meta.precursor_mz.iat[row]), str(meta.adduct.iat[row])
            pk = None
            if len(mz) and it.max() > 0:
                keep = (it >= 0.01 * it.max()) & (mz < precursor - 0.5)
                if keep.any():
                    m, y = mz[keep], it[keep]
                    if len(m) > 64:
                        sel = np.sort(np.argsort(-y, kind="stable")[:64])
                        m, y = m[sel], y[sel]
                    pk = (m, y / y.sum())
            if pk is None:
                skipped["no_curated_peaks"] += 1
                continue
            ion = precursor_ion(formula[r.answer_pool_id], adduct)
            if ion is None:
                skipped["adduct_not_formable"] += 1
                continue
            record = {"qidx": r.qidx, "query_id": r.query_id, "component_id": r.component_id, "row": int(row),
                      "answer_pool_id": int(r.answer_pool_id), "maxT": float(r.maxT), "ingest_lib": str(meta.ingest_lib.iat[row]),
                      "instrument_family": str(meta.instrument_family.iat[row]), "adduct": adduct, "precursor_mz": precursor,
                      "ion": ion[0], "z": int(ion[1]), "n_peaks": len(pk[0])}
            for x in DECOYS:
                pid = int(getattr(r, f"{x}_pool_id"))
                record[f"{x}_pool_id"] = pid if pid >= 0 and has_pieces.get(pid, False) else -1
            peak_spec.append(np.full(len(pk[0]), len(spectra)))
            spectra.append(record)
            peak_mz.append(pk[0])
            peak_y.append(pk[1])
    spec = pd.DataFrame(spectra)
    peak_mz, peak_y, peak_spec = np.concatenate(peak_mz), np.concatenate(peak_y), np.concatenate(peak_spec)
    peak_start = np.concatenate(([0], np.cumsum(spec.n_peaks.to_numpy())))
    spec["carrier"] = carrier_offsets(spec.adduct.to_numpy(), spec.z.to_numpy())
    pool_col = {"a": "answer_pool_id", **{x: f"{x}_pool_id" for x in DECOYS}}
    print(f"{len(spec):,} spectra ({len(peak_mz):,} curated peaks); skipped {skipped}", flush=True)

    # support coverage per peak, by role and category; 13C isotope peaks
    t = time.monotonic()
    cover = {(role, c): np.zeros(len(peak_mz), bool) for role in ROLES for c in CATEGORIES}
    iso = np.zeros(len(peak_mz), bool)
    for s, r in enumerate(spec.itertuples(index=False)):
        sl = slice(peak_start[s], peak_start[s + 1])
        iso[sl] = isotope_peaks(peak_mz[sl], peak_y[sl])
        for role in ROLES:
            pid = getattr(r, pool_col[role])
            if pid < 0:
                continue
            masses = featurized[pid][2]
            for c in CATEGORIES:
                cover[(role, c)][sl] = covered(masses[c], peak_mz[sl], r.carrier)
    print(f"support coverage in {time.monotonic() - t:.0f} s", flush=True)

    # model terms per peak and role
    structs = sorted({int(p) for role in ROLES for p in spec[pool_col[role]].to_numpy() if p >= 0})
    pos = {p: i for i, p in enumerate(structs)}
    terms = {(role, k): np.full(len(peak_mz), np.nan) for role in ROLES for k in ("ff_expl", "ff_null", "ff_near", "gnn_q")}
    p_null = {role: np.full(len(spec), np.nan) for role in ROLES}
    checks = {"ff_ll_max_abs_diff": 0.0, "ff_null_max_abs_diff": 0.0, "gnn_ll_max_abs_diff": 0.0}
    jobs = [(role, s, pos[int(pid)]) for role in ROLES for s, pid in enumerate(spec[pool_col[role]].to_numpy()) if pid >= 0]
    with torch.no_grad():
        ff = load_fragforward(FFWD, device)
        ff_scorer = FragForwardScorer(ff, device)
        gstore = GraphStore([featurized[p][0] for p in structs], device)
        fstore = FragmentStore([featurized[p][1] for p in structs], device)
        n_pieces = fstore.n_frag.cpu().numpy()
        emb = FragEmb.cat([ff.embed(gstore, fstore, torch.arange(a, b, device=device)) for a, b in ff_scorer._slices(n_pieces)])
        for a, b in ff_scorer._slices(n_pieces[[j[2] for j in jobs]]):
            chunk = jobs[a:b]
            sp = np.array([j[1] for j in chunk])
            ion = torch.as_tensor(np.stack(spec.ion.to_numpy()[sp]), device=device)
            cond = torch.as_tensor(np.asarray(cond_all[spec.row.to_numpy()[sp]], np.float32), device=device)
            carrier = torch.as_tensor(spec.carrier.to_numpy()[sp], device=device)
            count = spec.n_peaks.to_numpy()[sp]
            flat = np.concatenate([np.arange(peak_start[s], peak_start[s + 1]) for s in sp])
            owner = np.repeat(np.arange(len(chunk)), count)
            peak_row = torch.as_tensor(owner, device=device)
            mz_t = torch.as_tensor(peak_mz[flat], device=device)
            y_t = torch.as_tensor(peak_y[flat], device=device).float()
            e = emb[torch.as_tensor([j[2] for j in chunk], device=device)]
            expl, null_part, near, pn = ff_terms(ff, e, ion, cond, carrier, peak_row, mz_t, y_t)
            ll_ref, pn_ref, _ = ff.log_likelihood(e, ion, cond, carrier, peak_row, mz_t, y_t)
            ll = torch.zeros(len(chunk), device=device).index_add_(0, peak_row, y_t * torch.log((expl + null_part).clamp_min(1e-12)))
            checks["ff_ll_max_abs_diff"] = max(checks["ff_ll_max_abs_diff"], float((ll - ll_ref).abs().max()))
            checks["ff_null_max_abs_diff"] = max(checks["ff_null_max_abs_diff"], float((pn - pn_ref).abs().max()))
            expl, null_part, near, pn = (x.cpu().numpy() for x in (expl, null_part, near, pn))
            roles = np.array([j[0] for j in chunk])
            for role in ROLES:
                mine = roles == role
                if mine.any():
                    pm = mine[owner]
                    terms[(role, "ff_expl")][flat[pm]] = expl[pm]
                    terms[(role, "ff_null")][flat[pm]] = null_part[pm]
                    terms[(role, "ff_near")][flat[pm]] = near[pm]
                    p_null[role][sp[mine]] = pn[mine]
        del emb, fstore, gstore, ff
        torch.cuda.empty_cache()
        print(f"FragForward terms done in {(time.monotonic() - started) / 60:.1f} min", flush=True)

        gnn, vocab = load_forward(GNN, device)
        g_scorer = ForwardScorer(gnn, vocab, device)
        g_emb = torch.cat([gnn.embed([featurized[p][0] for p in structs[a:a + 1024]]).float() for a in range(0, len(structs), 1024)])
        for a in range(0, len(jobs), 1024):
            chunk = jobs[a:a + 1024]
            sp = np.array([j[1] for j in chunk])
            ion = torch.as_tensor(np.stack(spec.ion.to_numpy()[sp]), device=device)
            z = torch.as_tensor(spec.z.to_numpy()[sp], device=device)
            cond = torch.as_tensor(np.asarray(cond_all[spec.row.to_numpy()[sp]], np.float32), device=device)
            width = int(spec.n_peaks.to_numpy()[sp].max())
            obs_mz, obs_y = np.zeros((len(chunk), width)), np.zeros((len(chunk), width))
            for k, s in enumerate(sp):
                n = peak_start[s + 1] - peak_start[s]
                obs_mz[k, :n], obs_y[k, :n] = peak_mz[peak_start[s]:peak_start[s + 1]], peak_y[peak_start[s]:peak_start[s + 1]]
            obs_mz_t, obs_y_t = torch.as_tensor(obs_mz, device=device), torch.as_tensor(obs_y, device=device)
            e = g_emb[torch.as_tensor([j[2] for j in chunk], device=device)]
            qg, ll = gnn_terms(g_scorer, e, ion, z, cond, obs_mz_t, obs_y_t)
            ll_ref, _ = g_scorer._score_rows(e, ion, z, cond, obs_mz_t, obs_y_t)
            checks["gnn_ll_max_abs_diff"] = max(checks["gnn_ll_max_abs_diff"], float((ll - ll_ref).abs().max()))
            qg = qg.cpu().numpy()
            for k, (role, s, _) in enumerate(chunk):
                terms[(role, "gnn_q")][peak_start[s]:peak_start[s + 1]] = qg[k, :peak_start[s + 1] - peak_start[s]]
        del g_emb, gnn
        torch.cuda.empty_cache()
    print(f"GNN terms done; checks {checks}", flush=True)
    for key, value in checks.items():
        if value > 1e-3:
            raise SystemExit(f"replication check failed: {key} = {value}")

    # support check: the model's own entry counts against the independent numpy count
    mismatch = {role: int(((terms[(role, "ff_near")] > 0) != cover[(role, "cut")])[np.isfinite(terms[(role, "ff_near")])].sum())
                for role in ROLES}
    print(f"support check: peaks where the model's entries and the numpy count disagree {mismatch}", flush=True)

    # per-spectrum table
    y = peak_y
    U = terms[("a", "ff_near")] == 0                                           # no entry of the answer's support

    def per_spec(mask, weights=y):
        return np.bincount(peak_spec, weights=np.where(mask, weights, 0.0), minlength=len(spec))
    wide = {role: cover[(role, "nl1")] | cover[(role, "p0nl0")] | cover[(role, "cut3")] for role in ROLES}
    gq = {role: terms[(role, "gnn_q")] for role in ROLES}
    out = spec.drop(columns=["ion"]).copy()
    out["timstof"] = out.instrument_family.eq("timstof")
    out["band"] = pd.cut(out.maxT, [b[1] for b in BANDS] + [BANDS[-1][2]], right=False, labels=[b[0] for b in BANDS]).astype(str)
    qcols = ["n_same_formula", "n_same_formula_pc", "n_all_pool", "n_all_pc", "answer_on_pc_list", "ff_ll_bundle", "gnn_ll_bundle"] + [
        f"{m}_rank_{t}" for m in ("ff", "gnn") for t in ("sf", "pc", "poolall", "pcall")] + [
        f"{k}_{x}{s}" for x in ("f", "p") for k, s in (("ff_ll", "_bundle"), ("gnn_ll", "_bundle"), ("ff_prefers", ""),
                                                       ("gnn_prefers_answer", ""), ("gnn_win", ""))]
    out = out.merge(q[["qidx"] + qcols], on="qidx", how="left")
    q_ff = {role: np.maximum(terms[(role, "ff_expl")] + terms[(role, "ff_null")], 1e-12) for role in ROLES}
    out["p_null"] = p_null["a"]
    out["null_resp"] = per_spec(np.ones(len(y), bool), y * terms[("a", "ff_null")] / q_ff["a"])
    out["ff_matched"] = per_spec(np.ones(len(y), bool), terms[("a", "ff_expl")])
    out["u"] = per_spec(U)
    out["u_peak_share"] = np.bincount(peak_spec, weights=U.astype(float), minlength=len(spec)) / out.n_peaks.to_numpy()
    out["u_gnn"] = per_spec(U & (gq["a"] >= GNN_MIN))
    out["u_gnn_001"] = per_spec(U & (gq["a"] >= 0.001))
    out["u_gnn_01"] = per_spec(U & (gq["a"] >= 0.1))
    out["e_gnn"] = per_spec(~U & (gq["a"] >= GNN_MIN))
    for c in CATEGORIES[1:]:
        out[f"u_{c}"] = per_spec(U & cover[("a", c)])
    out["u_wide"] = per_spec(U & wide["a"])
    out["u_widep"] = per_spec(U & (cover[("a", "nl1p")] | cover[("a", "p0nl0")] | cover[("a", "cut3")]))
    out["u_iso"] = per_spec(U & iso)
    for c in ("nl1", "p0nl0", "cut3"):
        out[f"u_gnn_{c}"] = per_spec(U & (gq["a"] >= GNN_MIN) & cover[("a", c)])
    out["u_gnn_wide"] = per_spec(U & (gq["a"] >= GNN_MIN) & wide["a"])
    out["u_gnn_iso"] = per_spec(U & (gq["a"] >= GNN_MIN) & iso)
    for x in DECOYS:
        has = out[f"{x}_pool_id"].to_numpy() >= 0
        full = cover[(x, "cut")] | wide[x]
        cols = {f"{x}_u_{c}": per_spec(U & cover[(x, c)]) for c in CATEGORIES}
        cols[f"{x}_u_wide"] = per_spec(U & full)
        cols[f"{x}_u_gnn"] = per_spec(U & (gq[x] >= GNN_MIN))
        cols[f"{x}_u_cut_wide_a"] = per_spec(U & cover[(x, "cut")] & wide["a"])
        # U peaks where the GNN covers the answer but not this decoy, and how much of them each wide support explains
        disc = U & (gq["a"] >= GNN_MIN) & (gq[x] < GNN_MIN)
        cols[f"{x}_u_gnn_disc"] = per_spec(disc)
        cols[f"{x}_u_gnn_disc_wide_a"] = per_spec(disc & wide["a"])
        cols[f"{x}_u_gnn_disc_wide_x"] = per_spec(disc & full)
        cols[f"{x}_p_null"] = p_null[x]
        for name, qa, qx in (("ff", q_ff["a"], q_ff[x]), ("gnn", gq["a"] + 1e-4, gq[x] + 1e-4)):
            lx = y * np.log(np.where(np.isfinite(qx), qx, 1.0))
            cols[f"{x}_{name}_ll_u"], cols[f"{x}_{name}_ll_e"] = per_spec(U, lx), per_spec(~U, lx)
        for k, v in cols.items():
            out[k] = np.where(has, v, np.nan)
    for name, qa in (("ff", q_ff["a"]), ("gnn", gq["a"] + 1e-4)):
        la = y * np.log(qa)
        out[f"{name}_ll_u"], out[f"{name}_ll_e"] = per_spec(U, la), per_spec(~U, la)
    for role in ROLES:   # model-free: intensity each structure's base / wide support explains, over all curated peaks
        has = out[pool_col[role]].to_numpy() >= 0
        out[f"{role}_ex_base"] = np.where(has, per_spec(cover[(role, "cut")]), np.nan)
        out[f"{role}_ex_wide"] = np.where(has, per_spec(cover[(role, "cut")] | wide[role]), np.nan)
    sizes = info.set_index("pool_id")
    out["answer_pieces"] = out.answer_pool_id.map(sizes.n_pieces)
    for c in CATEGORIES:
        out[f"answer_masses_{c}"] = out.answer_pool_id.map({k: len(v[2][c]) for k, v in featurized.items()})

    # bundle check: per-spectrum ll averaged over a query's spectra against the forward_cv.py scores of the answer
    by_q = out.groupby("qidx").agg(ff=("ff_ll_u", "size"), ff_ll=("ff_ll_u", "mean"), ff_e=("ff_ll_e", "mean"),
                                   gnn_ll=("gnn_ll_u", "mean"), gnn_e=("gnn_ll_e", "mean"), ff_ref=("ff_ll_bundle", "first"),
                                   gnn_ref=("gnn_ll_bundle", "first"))
    ok = np.isfinite(by_q.ff_ref) & np.isfinite(by_q.gnn_ref)
    bundle = {"queries": int(ok.sum()),
              "ff_max_abs_diff": float(np.abs(by_q.ff_ll + by_q.ff_e - by_q.ff_ref)[ok].max()),
              "gnn_max_abs_diff": float(np.abs(by_q.gnn_ll + by_q.gnn_e - by_q.gnn_ref)[ok].max())}
    print(f"bundle check against the forward_cv.py scores: {bundle}", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path.with_suffix(".parquet"), index=False)

    # report
    groups = [("all", out)] + [(f"maxT {name}", out[out.band.eq(name)]) for name, _, _ in BANDS]
    main_cols = ["group", "queries", "spectra", "p_null", "null_resp", "U", "GNN cover of U", "GNN cover of E", "nl1", "nl1p", "p0nl0",
                 "cut3", "wide", "iso"]
    chance_cols = ["group", "spectra", "GNN cover of U", "r: gnn", "nl1", "r: nl1", "cut3", "r: cut3", "wide", "r: cut", "r: wide"]
    rows_main = [{"group": name, **summarize(g)} for name, g in groups]
    rows_chance = [{"group": name, **summarize(g[g.r_pool_id >= 0])} for name, g in groups]
    inst_rows = ([{"group": "timsTOF" if t else "other", **summarize(g)} for t, g in out.groupby("timstof")]
                 + [{"group": ("timsTOF" if t else "other") + f", maxT {b}", **summarize(g)} for (t, b), g in out.groupby(["timstof", "band"])])
    lib_rows = sorted(({"group": name, **summarize(g, ci=False)} for name, g in out.groupby("ingest_lib") if len(g) >= 20),
                      key=lambda r: -r["spectra"])
    lib_band = [{"group": f"{name}, maxT {b}", **summarize(g, ci=False)} for (name, b), g in out.groupby(["ingest_lib", "band"]) if len(g) >= 100]

    def overlap(g):
        c, one = g.component_id.to_numpy(), np.ones(len(g))
        res = {"U covered by the GNN": fmt(boot(g.u_gnn, one, c))}
        for col in ("nl1", "p0nl0", "cut3", "wide", "iso"):
            res[f"of it: {col}"] = fmt(boot(g[f"u_gnn_{col}"], g.u_gnn, c))
        res["U not covered: wide"] = fmt(boot(g.u_wide - g.u_gnn_wide, g.u - g.u_gnn, c))
        d = g[g.r_pool_id >= 0]
        cd = d.component_id.to_numpy()
        res["GNN-discriminative U (vs r)"] = fmt(boot(d.r_u_gnn_disc, np.ones(len(d)), cd))
        res["of it: answer's wide"] = fmt(boot(d.r_u_gnn_disc_wide_a, d.r_u_gnn_disc, cd))
        res["of it: r's full wide"] = fmt(boot(d.r_u_gnn_disc_wide_x, d.r_u_gnn_disc, cd))
        return res
    ov_cols = ["group", "U covered by the GNN", "of it: nl1", "of it: p0nl0", "of it: cut3", "of it: wide", "of it: iso",
               "U not covered: wide", "GNN-discriminative U (vs r)", "of it: answer's wide", "of it: r's full wide"]
    rows_overlap = [{"group": name, **overlap(g)} for name, g in groups]
    ll_cols = ["group", "queries", "spectra", "FF Δll U", "FF Δll E", "GNN Δll U", "GNN Δll E", "decoy's support on U", "of it: answer's wide"]
    def wins(g, x):
        return g[g[f"gnn_win_{x}"].astype(bool)]

    def both_lose(g, x):
        return g[g[f"ff_prefers_{x}"].astype(bool) & ~g[f"gnn_prefers_answer_{x}"].astype(bool)]
    label = {"f": "f (FF's top pool)", "p": "p (FF's top PubChem)"}
    rows_ll = [{"group": f"r (random), {name}", **ll_split(g, "r")} for name, g in groups]
    for x in ("f", "p"):
        rows_ll += ([{"group": f"{label[x]}, {name}", **ll_split(g, x)} for name, g in groups]
                    + [{"group": f"{x}, GNN wins, {name}", **ll_split(wins(g, x), x)} for name, g in groups]
                    + [{"group": f"{x}, both prefer {x}, {name}", **ll_split(both_lose(g, x), x)} for name, g in groups])

    def ex_wins(g, x):
        """Per query (mean over its spectra): does the answer's support explain more intensity than decoy x's, with the
        base (1-2-cut) supports and with the wide supports (ties count half)?"""
        g = g[g[f"{x}_pool_id"] >= 0]
        if not len(g):
            return {"queries": 0}
        v = g.groupby("qidx").agg(c=("component_id", "first"), ab=("a_ex_base", "mean"), aw=("a_ex_wide", "mean"),
                                  xb=(f"{x}_ex_base", "mean"), xw=(f"{x}_ex_wide", "mean"))
        win_b = (v.ab > v.xb) + 0.5 * (v.ab == v.xb)
        win_w = (v.aw > v.xw) + 0.5 * (v.aw == v.xw)
        c, one = v.c.to_numpy(), np.ones(len(v))
        return {"queries": len(v), "answer explained, base": fmt(boot(v.ab, one, c), ci=False), "decoy, base": fmt(boot(v.xb, one, c), ci=False),
                "answer, wide": fmt(boot(v.aw, one, c), ci=False), "decoy, wide": fmt(boot(v.xw, one, c), ci=False),
                "answer explains more, base": fmt(boot(win_b, one, c)), "wide": fmt(boot(win_w, one, c)),
                "wide - base": fmt(boot(win_w - win_b, one, c))}
    ex_cols = ["group", "queries", "answer explained, base", "decoy, base", "answer, wide", "decoy, wide", "answer explains more, base",
               "wide", "wide - base"]
    rows_ex = [{"group": f"r (random), {name}", **ex_wins(g, "r")} for name, g in groups]
    for x in ("f", "p"):
        rows_ex += ([{"group": f"{label[x]}, {name}", **ex_wins(g, x)} for name, g in groups]
                    + [{"group": f"{x}, GNN wins, {name}", **ex_wins(wins(g, x), x)} for name, g in groups])
    qs = out.drop_duplicates("qidx")
    rank_rows = []
    listed = qs[qs.answer_on_pc_list.astype(bool)]
    for tag, x, source, sub, n_col in (("sf", "f", "pool, same formula", qs, "n_same_formula"),
                                       ("pc", "p", "PubChem, same formula", qs, "n_same_formula_pc"),
                                       ("pc", "p", "PubChem, same formula, answer listed", listed, "n_same_formula_pc"),
                                       ("poolall", None, "pool, all formulas", qs, "n_all_pool"),
                                       ("pcall", None, "PubChem, all formulas", qs, "n_all_pc"),
                                       ("pcall", None, "PubChem, all formulas, answer listed", listed, "n_all_pc")):
        for name, g in [("all", sub)] + [(f"maxT {b}", sub[sub.band.eq(b)]) for b, _, _ in BANDS]:
            g = g[np.isfinite(g[f"ff_rank_{tag}"]) & np.isfinite(g[f"gnn_rank_{tag}"])]
            c, one = g.component_id.to_numpy(), np.ones(len(g))
            ff_rr, gnn_rr = 1 / g[f"ff_rank_{tag}"], 1 / g[f"gnn_rank_{tag}"]
            at25 = (gnn_rr.where(g[f"gnn_rank_{tag}"] <= 25, 0.0) - ff_rr.where(g[f"ff_rank_{tag}"] <= 25, 0.0))
            row = {"candidates": source, "group": name, "queries": len(g), "candidates (median)": int(g[n_col].median()) if len(g) else 0,
                   "FF MRR": fmt(boot(ff_rr, one, c)), "GNN MRR": fmt(boot(gnn_rr, one, c)), "GNN - FF": fmt(boot(gnn_rr - ff_rr, one, c)),
                   "GNN - FF (MRR@25)": fmt(boot(at25, one, c))}
            if x is not None:
                row["FF prefers its top decoy"] = fmt(boot(g[f"ff_prefers_{x}"].astype(float), one, c), ci=False)
                row["GNN wins (of all)"] = fmt(boot(g[f"gnn_win_{x}"].astype(float), one, c), ci=False)
            rank_rows.append(row)
    rank_cols = ["candidates", "group", "queries", "candidates (median)", "FF MRR", "GNN MRR", "GNN - FF", "GNN - FF (MRR@25)",
                 "FF prefers its top decoy", "GNN wins (of all)"]
    sens = [{"group": name, "GNN q >= 0.001": fmt(boot(g.u_gnn_001, g.u, g.component_id.to_numpy())),
             "GNN q >= 0.01": fmt(boot(g.u_gnn, g.u, g.component_id.to_numpy())),
             "GNN q >= 0.1": fmt(boot(g.u_gnn_01, g.u, g.component_id.to_numpy())),
             "nl1p ∪ p0nl0 ∪ cut3": fmt(boot(g.u_widep, g.u, g.component_id.to_numpy())),
             "U by peak count": fmt(boot(g.u_peak_share, np.ones(len(g)), g.component_id.to_numpy())),
             "pieces' probability on the peaks": fmt(boot(g.ff_matched, np.ones(len(g)), g.component_id.to_numpy()))}
            for name, g in groups]
    sens_cols = ["group", "GNN q >= 0.001", "GNN q >= 0.01", "GNN q >= 0.1", "nl1p ∪ p0nl0 ∪ cut3", "U by peak count",
                 "pieces' probability on the peaks"]
    med = {c: float(np.median(out.drop_duplicates("answer_pool_id")[f"answer_masses_{c}"])) for c in CATEGORIES}
    lines = [
        "# FragForward's null share and the intensity its 1-2-cut support cannot explain (fold 0, B view)", "",
        f"Script `scripts/probes/null_share.py`; per-spectrum table `{out_path.with_suffix('.parquet')}`. Models: FragForward `{FFWD}`, "
        f"GNN forward model `{GNN}` (both fold 0, trained without fold 0's structures). Queries: the B-view queries of fold 0 in `{M1}` "
        f"({len(q):,}{', sampled' if args.sample else ', all'}); the ANSWER structure; spectra curated as the scorers (>= 1% of base peak, "
        f"< precursor - 0.5, top 64, normalized). Skipped spectra: {skipped}. Decoys (same formula as the answer): r = a random "
        f"candidate of the query's M1 pool window; f = the pool-window candidate with FragForward's highest bundle ll (`{FF_SCORES}`); "
        f"p = the same among the PubChem candidates of `{pc_run}` (neither the answer nor in its leakage component); r for "
        f"{int((out.r_pool_id >= 0).sum()):,}, f for {int((out.f_pool_id >= 0).sum()):,}, p for {int((out.p_pool_id >= 0).sum()):,} "
        f"of {len(out):,} spectra.", "",
        "Definitions. **p_null**: the model's null share; **null_resp**: the intensity share its posterior gives the null; **U**: intensity "
        "share of curated peaks with no support entry (piece + carrier ± 0..2 H) within max(10 ppm, 2 mDa), counted from the model's own "
        "entries, not their probabilities; **E** = 1 - U. **GNN cover**: share of U (pooled over spectra) on peaks where the GNN's top-256 "
        "entries put probability >= 0.01 within tolerance. Extensions, as shares of U they would explain: **nl1** 1-2-cut piece - "
        "{H2O, CO, CO2, NH3, CH3OH} where the piece's formula holds the loss; **nl1p** only where the piece's structure permits it "
        "(hydroxyl, N-H, carboxyl/ester, carbonyl, methoxy); **p0nl0** intact molecule ± H and intact molecule - loss (precursor-related "
        "peaks); **cut3** connected pieces of any three bond cuts that are not 1-2-cut pieces; **wide** = nl1 ∪ p0nl0 ∪ cut3; **iso** peaks "
        "1.00336 above a stronger curated peak (13C). **r: X / f: X** = share of the answer's U explained by decoy r's / f's entries of kind "
        "X (cut = its ordinary 1-2-cut support; wide = cut ∪ nl1 ∪ p0nl0 ∪ cut3; gnn = the GNN's prediction for the decoy). 95% CIs: 1,000 "
        "bootstrap resamples of CV components (one query per component here).", "",
        f"Checks: per-peak replication vs the models' own scorers {checks}; support entries vs the independent numpy count disagree on "
        f"{mismatch} peaks; per-query mean of the per-spectrum ll vs the forward_cv.py bundle scores of the answer {bundle}.", "",
        "Distinct neutral masses per answer structure (median): " + ", ".join(f"{c} {v:.0f}" for c, v in med.items()) + ".", "",
        "## 1. By maxT band of the answer", ""] + table(rows_main, main_cols) + [
        "", "## 2. Ranking context: answer vs its candidates, bundle ll of each model alone (forward_cv.py scores)", "",
        "MRR of the answer among answer + candidates (pool: the M1 window; PubChem: the PubChem run's list, without the answer's "
        "component; same formula as the answer, or all formulas; the answer's score is its pool row's; ties count half; 'answer listed' "
        "= queries whose answer is on the PubChem list, the population of the earlier 804-query list probe). 'FF prefers its top decoy' = f (pool) / p (PubChem) "
        "beats the answer under FragForward; 'GNN wins' = that, and the GNN prefers the answer to that decoy. These rows select on "
        "FragForward's failure: any change looks better on them, so read them against the unselected rows. The earlier list probe "
        "(scripts/probes/forward_retrieval.py: GNN ahead by 0.097 / 0.057 at maxT >= 0.7) differs in its PubChem run "
        "(runs/pcx_20261009T151827Z), its sample (300 queries per band), keeping the answer's component on the list, ties broken by "
        "list order and MRR@25; its fold-0 B answers are all fold 0 here too (no leakage).", ""] + table(rank_rows, rank_cols) + [
        "", "## 3. Chance level: a random same-formula decoy's entries on the answer's U (spectra with decoy r)", ""] + table(rows_chance, chance_cols) + [
        "", "## 4. Overlap: does the wider support explain the U the GNN covers?", "",
        "Intensity shares (mean over spectra); 'of it' = share of that intensity the extension explains. GNN-discriminative U = U peaks "
        "where the GNN gives the answer >= 0.01 and decoy r < 0.01.", ""] + table(rows_overlap, ov_cols) + [
        "", "## 5. Answer vs decoy: log-likelihood split over the answer's U and E peaks", "",
        "Δll = answer - decoy per spectrum (mean), summed over U or E peaks; FF terms y log q, GNN terms y log(q + 1e-4) (the scorers'). "
        "'decoy's support on U' = share of the answer's U that the decoy's own 1-2-cut support explains; 'of it: answer's wide' = share "
        "of that the answer's wide support would explain.", ""] + table(rows_ll, ll_cols) + [
        "", "## 5b. Model-free: does widening every candidate's support separate the answer from the decoy?", "",
        "Intensity of all curated peaks each structure's support explains (base = 1-2-cut pieces; wide = base ∪ nl1 ∪ p0nl0 ∪ cut3; "
        "query mean over spectra), and the share of queries where the answer's exceeds the decoy's (ties half).", ""] + table(rows_ex, ex_cols) + [
        "", "## 6. Instrument (timsTOF vs other)", ""] + table(inst_rows, main_cols) + [
        "", "## 7. Library (ingest_lib of the spectrum; >= 20 spectra; point estimates)", ""] + table(lib_rows, main_cols + ["r: nl1", "r: cut3"]) + [
        "", "## 8. Library x maxT band (>= 100 spectra; point estimates)", ""] + table(lib_band, main_cols) + [
        "", "## 9. Sensitivity", ""] + table(sens, sens_cols) + [
        "", f"Run time {(time.monotonic() - started) / 60:.1f} min.", ""]
    out_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
