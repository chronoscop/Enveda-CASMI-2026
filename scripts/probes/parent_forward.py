#!/usr/bin/env python
"""Probe: does the forward model find the parent structure of a class-3 answer (a parent without reference spectra)?

    python scripts/probes/parent_forward.py [--per-band 300] [--workers 3]

The mass-parent generator (retrieval/generation.mass_parents) ranks the mass-compatible pool structures by the M2 score
and the analog score G; the top 100 hold a verified one-edit parent for 0.28 of the answers (ceiling 0.40,
scripts/probes/generation_reach.py). External review round 6 proposed a third score that needs no reference spectrum:
the fold's forward model predicts the parent's spectrum under the query's conditions and the query is matched against
it with the edit's mass change allowed on every predicted peak (a fragment keeps the modification site or not) — a
modified match in the forward scorer's own terms: q_i = predicted probability within tolerance of observed peak i,
directly or after shifting the predicted fragment by the mass difference between the query and the parent.
For the reach probe's sample of B queries (the C_gen twins' base queries) every mass-compatible pool structure gets that
log-likelihood and matched cosine (and the unshifted versions); reported: the share of answers with a verified one-edit
parent in the top K by M2 + G (the current rule), by the forward scores alone and by rank sums that add them.
Decision rule (set before running): the predicted-spectrum score is worth building in if coverage at 100 rises by 0.03.
Writes runs/probes/parent_forward.{parquet,md}.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch

import generation_reach as R
from casmi import paths
from casmi.assets import read_json
from casmi.chem.decompose import ELECTRON, MASSES
from casmi.chem.edits import EDITS
from casmi.models.forward import ForwardScorer, load_forward, masked_log_softmax, matched_cosine, valid_entries
from casmi.ranker.features import FWD_LL_FLOOR, analog_features
from casmi.retrieval.m1 import m2_candidate_scores

GNN = ["runs/fwd_20261011T101809Z", "runs/fwd_20261011T112414Z", "runs/fwd_20261011T123012Z", "runs/fwd_20261011T133530Z",
       "runs/fwd_20261011T144037Z"]   # big-GNN fold models of the rebuilt design
KS = (20, 50, 100, 300)


@torch.no_grad()
def shifted_scores(scorer, emb, formulas, spectra, shifts, batch=1024):
    """Per structure: mean over the spectra of (ll, cosine) with the mass shift allowed and of the plain (ll, cosine)."""
    n, device = len(formulas), scorer.device
    sums = np.zeros((4, n))
    bad, used = np.zeros(n, bool), 0
    shift = torch.as_tensor(np.asarray(shifts, np.float64), device=device)
    for mz, intensity, precursor, adduct, cond in spectra:
        peaks = scorer._peaks(mz, intensity, precursor)
        if peaks is None:
            continue
        used += 1
        obs_mz = torch.as_tensor(peaks[0], device=device)[None, :]
        obs_y = torch.as_tensor(peaks[1], device=device).float()[None, :]
        parsed = [scorer._ion(f, adduct) for f in formulas]
        bad |= np.array([p is None for p in parsed])
        ion_all = np.stack([p[0] if p is not None else np.zeros(len(MASSES), np.int64) for p in parsed])
        z_all = np.array([p[1] if p is not None else 1 for p in parsed])
        cond_row = torch.as_tensor(np.asarray(cond, np.float32), device=device)[None, :]
        tol = torch.clamp(obs_mz * scorer.ppm * 1e-6, min=scorer.tol_abs)
        for a in range(0, n, batch):
            ion = torch.as_tensor(ion_all[a:a + batch], device=device)
            z = torch.as_tensor(z_all[a:a + batch], device=device)
            logits = scorer.model.head_logits(emb[a:a + batch], ion, cond_row.expand(len(ion), -1), z=z)
            p, idx = masked_log_softmax(logits, valid_entries(scorer.counts, scorer.is_loss, ion)).exp().topk(scorer.top, dim=1)
            ion_mass = ion.to(torch.float64) @ scorer._electron_masses
            v_mass = scorer.masses[idx]
            frag = torch.where(scorer.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
            direct = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
            moved = (frag[:, :, None] + shift[a:a + batch][:, None, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
            y = obs_y.expand(len(ion), -1)
            for k, near in enumerate((direct | moved, direct)):
                q = (p.double()[:, :, None] * near).sum(dim=1).float()
                sums[2 * k, a:a + batch] += (y * torch.log(q + scorer.eps)).sum(dim=1).cpu().numpy()
                sums[2 * k + 1, a:a + batch] += matched_cosine(q, y).cpu().numpy()
    out = sums / max(used, 1)
    out[0, bad] = out[2, bad] = FWD_LL_FLOOR
    out[1, bad] = out[3, bad] = 0.0
    return out if used else np.tile(np.array([[FWD_LL_FLOOR], [0.0], [FWD_LL_FLOOR], [0.0]]), (1, n))


def ordinal(score):
    rank = np.empty(len(score), np.int64)
    rank[np.argsort(-np.asarray(score, np.float64), kind="stable")] = np.arange(len(score))
    return rank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    dirs = {k: Path(v) for k, v in read_json(Path(R.M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass", "formula"])
    mass, formula = pool.exact_mass.to_numpy(), pool.formula.to_numpy()
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:
        graphs = pickle.load(handle)
    logits = np.load(Path(R.PCX) / "logits.npy", mmap_mode="r")
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    density = pd.read_parquet(Path(R.M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = pd.read_parquet(Path(R.GEN) / "queries.parquet")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q["maxT"], q["w"] = density.maxT.reindex(q.qidx).to_numpy(), density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    q["band"] = pd.cut(q.maxT, R.BANDS, right=False, labels=R.LABELS).astype(str)
    proxy = q.groupby("band").w.sum() / q.w.sum()
    sample = pd.concat([g.sample(min(args.per_band, len(g)), random_state=0) for _, g in q.groupby("band")])
    context = multiprocessing.get_context("spawn")
    chunks = [pool.output_smiles.iloc[i:i + 5000].tolist() for i in range(0, len(pool), 5000)]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=context) as ex:
        canonical = [s for part in ex.map(R._canonical, chunks) for s in part]
    lookup = {}
    for pid, s in enumerate(canonical):
        if s is not None:
            lookup.setdefault(s, pid)
    component = structures.set_index("official_key").component_id
    members = structures.groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    banned_of, tasks = {}, []
    for r in sample.itertuples(index=False):
        keys = members.get(component.get(r.official_key), {r.official_key}) | {r.official_key}
        banned_of[int(r.qidx)] = frozenset(pool_id_of.reindex(list(keys)).dropna().astype(np.int64).tolist())
        tasks.append((int(r.qidx), canonical[int(r.answer_pool_id)], banned_of[int(r.qidx)]))
    verified = {}
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=context, initializer=R._init, initargs=(lookup,)) as ex:
        for qidx, _, ok, _, _ in ex.map(R._reach, tasks, chunksize=8):
            verified[qidx] = np.asarray(ok, np.int64)
    print(f"{len(sample):,} queries; answers with a verified one-edit parent in the pool: {np.mean([len(v) > 0 for v in verified.values()]):.3f}; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(Path(GNN[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    analogs = pd.read_parquet(Path(R.M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    rankings = ("m2+g", "ll_mod", "cos_mod", "m2+g+ll_mod", "m2+g+cos_mod", "m2+g+ll_plain")
    rows = []
    for fold, block in sample.groupby("fold"):
        scorer = ForwardScorer(*load_forward(GNN[int(fold)], device), device)
        for r in block.itertuples(index=False):
            qidx, m = int(r.qidx), float(mass[int(r.answer_pool_id)])
            ids = np.unique(np.concatenate([np.arange(np.searchsorted(mass, (m - e.delta) * (1 - 1e-5), "left"),
                                                      np.searchsorted(mass, (m - e.delta) * (1 + 1e-5), "right")) for e in EDITS]))
            ids = ids[~np.isin(ids, list(banned_of[qidx]))]
            row = {"qidx": qidx, "parents": len(ids), "has_parent": len(verified[qidx]) > 0}
            hit = np.isin(ids, verified[qidx])
            if len(ids) and hit.any():
                a_ids, a_sim = analog_of.get(qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
                keep = ~np.isin(a_ids, list(banned_of[qidx]))
                g, own = analog_features(ids, a_ids[keep], a_sim[keep], ecfp)
                base = ordinal(m2_candidate_scores(ids, ecfp, maccs, np.asarray(logits[qidx], np.float32))) + ordinal(np.maximum(g, own))
                spectra = []
                for lib_row in np.asarray(cv_rows[r.query_id], np.int64):
                    a, b = int(lib["offsets"][lib_row]), int(lib["offsets"][lib_row + 1])
                    spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(meta.precursor_mz.iloc[lib_row]),
                                    meta.adduct.iloc[lib_row], np.array(cond_all[lib_row])))
                with torch.no_grad():
                    emb = torch.cat([scorer.model.embed([graphs[i] for i in ids[a:a + 2048]]).float() for a in range(0, len(ids), 2048)])
                ll_mod, cos_mod, ll_plain, _ = shifted_scores(scorer, emb, formula[ids].tolist(), spectra, m - mass[ids])
                scores = {"m2+g": base, "ll_mod": ordinal(ll_mod), "cos_mod": ordinal(cos_mod), "m2+g+ll_mod": base + ordinal(ll_mod),
                          "m2+g+cos_mod": base + ordinal(cos_mod), "m2+g+ll_plain": base + ordinal(ll_plain)}
                for name in rankings:
                    row[name] = 1 + int(ordinal(-scores[name].astype(np.float64))[hit].min())
            rows.append(row)
        del scorer
        torch.cuda.empty_cache()
        print(f"fold {fold}: {len(block)} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = sample[["qidx", "band", "maxT", "w"]].merge(pd.DataFrame(rows), on="qidx")
    probes = Path("runs/probes")
    res.to_parquet(probes / "parent_forward.parquet", index=False)
    lines = ["# Parent ranking with the forward model's predicted spectrum (mass-shifted match)", "",
             f"{len(res):,} B queries (the reach probe's sample); mass-compatible pool structures per answer: median {res.parents.median():.0f}; "
             f"answers with a verified one-edit parent among them: {float(res.has_parent.mean()):.3f} unweighted. Share of all answers whose best "
             "verified parent is within the top K of each ranking (rank sums of ordinal ranks; ll_mod / cos_mod: the fold GNN's "
             "log-likelihood / matched cosine of the query under the parent's predicted spectrum with the edit's mass shift allowed; "
             "ll_plain: without the shift).", "",
             "| ranking | K | " + " | ".join(R.LABELS) + " | test-proxy weighted |", "|---|---:|" + "---:|" * (len(R.LABELS) + 1)]
    for name in rankings:
        for k in KS:
            flag = (res[name].fillna(0) > 0) & (res[name].fillna(0) <= k)
            shares = [float(flag[res.band == b].mean()) for b in R.LABELS]
            lines.append(f"| {name} | {k} | " + " | ".join(f"{x:.3f}" for x in shares) + f" | **{sum(proxy.get(b, 0.0) * x for b, x in zip(R.LABELS, shares)):.3f}** |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (probes / "parent_forward.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
