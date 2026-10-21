#!/usr/bin/env python
"""Class-3 site premise (registered in docs/experiments.md 2026-10-21 04:57 UTC; ModiFinder, Shahneh et al., JASMS 2024): does a
parent's measured spectrum, with the peaks of the fragments that hold the edit site moved by the edit's mass, prefer the answer's
site over a generated sibling's?

The B premise (scripts/probes/relative_peaks.py) put a relative's peaks at m and m + delta alike, which cannot tell apart two
products of one parent and one edit at different sites. Here the site comes from the edit itself: RDKit's reaction keeps the
reactant atom index of every product atom, so a product's site is the template's mapped atoms plus the parent atoms it removes.
A parent peak is explained by the parent's substructure fragments (fragments.fragment_sets v1; ion = fragment + k H +/- proton,
k in -2..2; 10 ppm / 0.005 Da, QTOF 20 ppm); its intensity goes to m + delta in the share p of its explanations that contain a
site atom and stays at m otherwise (unexplained peaks: half and half). The template spectrum is processed like a library
spectrum (precursor removed, centroided, entropy-weighted) and scored by entropy similarity against the query's spectra (best
pair over the parent's spectra and the query's). Site-blind templates (nothing moved, or every peak split in half) score two
siblings alike, so any difference comes from the sites.

Pairs (view C_gen): queries M3 ranks wrong whose answer and highest wrong same-formula candidate above it are both generated
products of one common parent with visible spectra (analogs top 20 then learned parents top 300 of the base query, the answer's
component excluded; keys matched as made, without tautomer canonicalization); control: queries M3 ranks right (answer vs the
highest same-formula generated candidate below it). Random-site control: each side's site replaced by random parent atoms of
the same count (5 draws).

    python scripts/probes/site_template.py --m3-run runs/m3_20261020T195007Z_3 [--workers 25] [--max-control 3000]

Writes runs/probes/site_template.md and runs/probes/site_template.parquet.
"""
import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import available_cpus, read_json
from casmi.chem.decompose import MASSES
from casmi.chem.edits import _reactions, edits_for
from casmi.chem.fragments import fragment_sets
from casmi.cv.design import library_mask
from casmi.retrieval.entropy import _search_view_one, entropy_similarity
from casmi.retrieval.fusion import tanimoto_packed

PROTON, H = 1.00727646688, 1.00782503207
H_SHIFTS = np.arange(-2, 3, dtype=np.float64)
TOLERANCE = {"timstof": (10.0, 0.005), "orbitrap_ft": (10.0, 0.005), "qtof": (20.0, 0.005)}
EDIT_SET, PPM, TOP_ANALOGS, TOP_PARENTS, MAX_ROWS, MIN_TANIMOTO = 3, 10.0, 20, 300, 20, 0.0
N_RANDOM = 5
G = {}   # read-only state for the forked workers


def stereo_free(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def products_with_sites(smiles, edit):
    """{InChIKey14 as made: set of sites} of one application of the edit to smiles; a site is a frozenset of parent atom indices
    (RDKit's parse of smiles, as fragment_sets): the template's mapped atoms plus the parent atoms the product lost."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    out = {}
    if mol is None:
        return out
    n = mol.GetNumAtoms()
    for reaction in _reactions(edit):
        try:
            results = reaction.RunReactants((mol,), maxProducts=500)
        except RuntimeError:
            continue
        for products in results:
            product = products[0]
            kept, mapped = set(), set()
            for atom in product.GetAtoms():
                if atom.HasProp("react_atom_idx"):
                    idx = atom.GetIntProp("react_atom_idx")
                    kept.add(idx)
                    if atom.HasProp("old_mapno"):
                        mapped.add(idx)
            try:
                Chem.SanitizeMol(product)
                again = Chem.MolFromSmiles(Chem.MolToSmiles(product, isomericSmiles=False))
                key = Chem.MolToInchiKey(again)[:14] if again is not None else ""
            except (ValueError, RuntimeError):
                continue
            if len(key) == 14:
                out.setdefault(key, set()).add(frozenset(mapped | (set(range(n)) - kept)))
    return out


def explanations(smiles):
    """Fragment ion masses of a parent (positive and negative), the fragment of each, and the fragments' atom sets."""
    atoms, offsets, counts = fragment_sets(smiles, support="v1")
    if not len(counts):
        return None
    neutral = counts.astype(np.float64) @ MASSES
    frags = [frozenset(atoms[offsets[k]:offsets[k + 1]].tolist()) for k in range(len(neutral))]
    base = (neutral[:, None] + H_SHIFTS[None, :] * H).ravel()
    owner = np.repeat(np.arange(len(neutral)), len(H_SHIFTS))
    out = {}
    for sign in (1, -1):
        ions = base + sign * PROTON
        order = np.argsort(ions, kind="stable")
        out[sign] = (ions[order], owner[order])
    return out, frags


def parent_spectra(pid, sign):
    """Visible high-resolution [M+H]+ / [M-H]- spectra of pool structure pid: (m/z, relative intensity, tolerance (ppm, Da))."""
    s = G["s_of_pool"].get(int(pid))
    if s is None:
        return []
    rows = G["rows_flat"][G["rows_off"][s]:G["rows_off"][s + 1]]
    rows = rows[G["keep"][rows] & (G["adduct"][rows] == ("[M+H]+" if sign > 0 else "[M-H]-"))][:MAX_ROWS]
    out = []
    for r in rows:
        lo, hi = int(G["offs"][r]), int(G["offs"][r + 1])
        m, i = np.asarray(G["mz"][lo:hi], np.float64), np.asarray(G["inten"][lo:hi], np.float64)
        if len(m) and i.max() > 0:
            out.append((m, i / i.max(), TOLERANCE[G["family"][r]]))
    return out


def shift_shares(m, tol, expl, sign, contains):
    """Per peak: the share of its explaining fragments that contain the site (0.5 if none explains it)."""
    ions, owner = expl[sign]
    tol_da = np.maximum(tol[1], tol[0] * 1e-6 * m)
    lo = np.searchsorted(ions, m - tol_da, side="left")
    hi = np.searchsorted(ions, m + tol_da, side="right")
    p = np.full(len(m), 0.5)
    for j in np.flatnonzero(hi > lo):
        frag = np.unique(owner[lo[j]:hi[j]])
        p[j] = contains[frag].mean()
    return p


def template_score(spectra, precursor, delta, p_list, qview):
    """Best entropy similarity between a query spectrum and a parent spectrum moved by the per-peak shares p."""
    best = 0.0
    for (m, i, _), p in zip(spectra, p_list):
        mz = np.concatenate([m, m + delta])
        inten = np.concatenate([i * (1 - p), i * p])
        keep = inten > 0
        order = np.argsort(mz[keep], kind="stable")
        tm, ti, _ = _search_view_one(mz[keep][order], inten[keep][order], precursor + delta, 1.6, 0.05, 0.01, 0, True)
        if not len(tm):
            continue
        for qm, qi in qview:
            best = max(best, float(entropy_similarity(qm, qi, tm, ti, 0.02)))
    return best


def run_pair(task):
    qidx, qrows, x, y, parents = task
    t0 = time.monotonic()
    out = {"qidx": int(qidx), "found": False, "x_found": False, "parents_tried": 0}
    sign = int(np.sign(G["adduct_z"][qrows[0]])) or 1
    qview = []
    for r in qrows:
        lo, hi = int(G["voffs"][r]), int(G["voffs"][r + 1])
        if hi > lo and np.sign(G["adduct_z"][r]) == sign:
            qview.append((np.asarray(G["vmz"][lo:hi], np.float64), np.asarray(G["vin"][lo:hi], np.float64)))
    if not qview:
        return out
    for pid in parents:
        psmi = G["pool_smiles"][pid]
        delta = x["mass"] - G["pool_mass"][pid]
        edits = edits_for(delta, x["mass"] * PPM * 1e-6, EDIT_SET)
        if not edits or psmi is None:
            continue
        spectra = parent_spectra(pid, sign)
        if not spectra:
            continue
        out["parents_tried"] += 1
        prods = {}
        for e in edits:
            for k, sites in products_with_sites(psmi, e).items():
                prods.setdefault(k, set()).update(sites)
        if x["key"] in prods:
            out["x_found"] = True
        if x["key"] not in prods or y["key"] not in prods:
            continue
        ex = explanations(psmi)
        if ex is None:
            continue
        expl, frags = ex
        n_atoms = 1 + max(max(f) for f in frags)
        member = np.zeros((len(frags), n_atoms), bool)
        for k, f in enumerate(frags):
            member[k, list(f)] = True
        precursor = G["pool_mass"][pid] + sign * PROTON

        def score(sites):
            p_list = []
            for m, _, tol in spectra:
                p = np.mean([shift_shares(m, tol, expl, sign, member[:, sorted(a for a in site if a < n_atoms)].any(axis=1))
                             for site in sites], axis=0)
                p_list.append(p)
            return template_score(spectra, precursor, delta, p_list, qview)
        sx, sy = sorted(prods[x["key"]], key=sorted), sorted(prods[y["key"]], key=sorted)
        out.update(found=True, parent=int(pid), delta=float(delta), n_spectra=len(spectra), site_x=len(sx[0]), site_y=len(sy[0]),
                   same_site=bool(set(sx) & set(sy)), s_x=score(sx), s_y=score(sy),
                   s_none=template_score(spectra, precursor, delta, [np.zeros(len(m)) for m, _, _ in spectra], qview),
                   s_half=template_score(spectra, precursor, delta, [np.full(len(m), 0.5) for m, _, _ in spectra], qview))
        rng = np.random.default_rng(int(qidx))
        for j in range(N_RANDOM):
            rx = [frozenset(rng.choice(n_atoms, min(len(s), n_atoms), replace=False).tolist()) for s in sx[:1]]
            ry = [frozenset(rng.choice(n_atoms, min(len(s), n_atoms), replace=False).tolist()) for s in sy[:1]]
            out[f"r_x{j}"], out[f"r_y{j}"] = score(rx), score(ry)
        break
    out["seconds"] = time.monotonic() - t0
    return out


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def auc(d):
    d = np.asarray(d, np.float64)
    return float(((d > 0) + 0.5 * (d == 0)).mean()) if len(d) else np.nan


def auc_ci(d, comp, n_boot=1000, seed=0):
    d = np.asarray(d, np.float64)
    codes, inv = np.unique(np.asarray(comp).astype(str), return_inverse=True)
    num = np.bincount(inv, weights=(d > 0) + 0.5 * (d == 0), minlength=len(codes))
    den = np.bincount(inv, minlength=len(codes)).astype(np.float64)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        boots.append((c * num).sum() / max((c * den).sum(), 1e-12))
    return np.percentile(boots, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2))
    parser.add_argument("--max-control", type=int, default=3000)
    parser.add_argument("--max-pairs", type=int, default=0, help="debug: at most this many pairs per group")
    parser.add_argument("--out", default="site_template")
    args = parser.parse_args()
    started = time.monotonic()
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    gen_cfg = read_json(Path(cfg["generated"]["run"]) / "config.json")
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "qidx_base", "query_id", "view", "fold", "role_seed",
                                                                  "component_id", "rank_m3", "w_B_all"])
    res = res[res.view.eq("C_gen") & (res.rank_m3 > 0)].set_index("qidx")
    oof = ds.dataset(m3_run / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(res.index.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount()
    ans_pos = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
    oof = oof[oof.source.eq(2) & (oof.pos <= ans_pos.reindex(oof.qidx).to_numpy() + 30)].reset_index(drop=True)
    gen = pq.read_table(Path(cfg["generated"]["run"]) / "structures.parquet", columns=["official_key", "output_smiles", "formula", "exact_mass", "ecfp"])
    ids, inv = np.unique(oof.id.to_numpy(np.int64), return_inverse=True)
    gen = gen.take(ids).to_pandas()
    for c in ("official_key", "output_smiles", "formula", "exact_mass", "ecfp"):
        oof[c] = gen[c].to_numpy()[inv]
    gen = None
    print(f"{len(res):,} C_gen queries; {len(oof):,} generated candidate rows ({(time.monotonic() - started) / 60:.1f} min)", flush=True)

    pairs = {True: [], False: []}
    for q, g in oof.groupby("qidx", sort=True):
        a = g[g.is_answer.astype(bool)]
        if not len(a):
            continue
        a = a.iloc[0]
        wrong = int(res.at[q, "rank_m3"]) > 1
        same = g[(g.formula == a.formula) & (g.official_key != a.official_key)]
        same = same[same.pos < a.pos] if wrong else same[same.pos > a.pos]
        if len(same):
            pairs[wrong].append((q, a, same.iloc[0]))
    rng = np.random.default_rng(0)
    for wrong in (True, False):
        cap = args.max_pairs or (0 if wrong else args.max_control)
        if cap and len(pairs[wrong]) > cap:
            pairs[wrong] = [pairs[wrong][i] for i in sorted(rng.choice(len(pairs[wrong]), cap, replace=False))]
        print(f"M3 {'wrong' if wrong else 'right'}: {len(pairs[wrong]):,} generated sibling-candidate pairs", flush=True)

    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    analogs = pd.read_parquet(Path(cfg["m1_run"]) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    learned = pd.read_parquet(Path(gen_cfg["parents"]) / "parents.parquet", columns=["qidx", "pool_id", "rank"])
    bases = {int(res.at[q, "qidx_base"]) for lst in pairs.values() for q, _, _ in lst}
    analogs = analogs[analogs.qidx.isin(bases)].sort_values(["qidx", "sim", "pool_id"], ascending=[True, False, True])
    learned = learned[learned.qidx.isin(bases) & (learned["rank"] <= TOP_PARENTS)].sort_values(["qidx", "rank"])
    by_base = {}
    for b in bases:
        first = analogs.pool_id[analogs.qidx == b].to_numpy(np.int64)[:TOP_ANALOGS]
        rest = learned.pool_id[learned.qidx == b].to_numpy(np.int64)
        by_base[b] = list(dict.fromkeys(np.concatenate([first, rest]).tolist()))
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    component = structures.drop_duplicates("official_key").set_index("official_key").component_id
    pool_component = component.reindex(pool.official_key.to_numpy()).to_numpy(dtype=object)
    needed = sorted({p for lst in by_base.values() for p in lst})
    smiles = {p: stereo_free(pool.output_smiles.iat[p]) for p in needed}
    print(f"parent lists for {len(bases):,} base queries, {len(needed):,} parents ({(time.monotonic() - started) / 60:.1f} min)", flush=True)

    meta = pd.read_parquet(dirs["library"] / "spectra.parquet")
    pool_of_key = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_of_key = pool_of_key[~pool_of_key.index.duplicated()]
    lib_pool = pool_of_key.reindex(meta.official_key.to_numpy()).fillna(-1).to_numpy(np.int64)
    family = meta.instrument_family.astype(str).to_numpy()
    usable = (lib_pool >= 0) & np.isin(family, list(TOLERANCE)) & (meta.n_peaks.to_numpy() > 0)
    s_pool, s_inv = np.unique(lib_pool[usable], return_inverse=True)
    rows = np.flatnonzero(usable)
    order = np.lexsort((rows, s_inv))
    rows_flat, s_of_row = rows[order], s_inv[order]
    G.update(dict(
        offs=np.load(dirs["library"] / "offsets.npy", mmap_mode="r"), mz=np.load(dirs["library"] / "mz.npy", mmap_mode="r"),
        inten=np.load(dirs["library"] / "intensity.npy", mmap_mode="r"), voffs=np.load(dirs["view"] / "offsets.npy", mmap_mode="r"),
        vmz=np.load(dirs["view"] / "mz.npy", mmap_mode="r"), vin=np.load(dirs["view"] / "intensity.npy", mmap_mode="r"),
        adduct=meta.adduct.astype(str).to_numpy(), adduct_z=meta.adduct_z.to_numpy(), family=family, rows_flat=rows_flat,
        rows_off=np.searchsorted(s_of_row, np.arange(len(s_pool) + 1)), s_of_pool=dict(zip(s_pool.tolist(), range(len(s_pool)))),
        pool_smiles=smiles, pool_mass=pool.exact_mass.to_numpy()))
    qrows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids

    groups = {}
    for wrong, lst in pairs.items():
        for q, a, o in lst:
            r = res.loc[q]
            comp = r.component_id
            fp = np.stack([np.frombuffer(a.ecfp, np.uint8), np.frombuffer(o.ecfp, np.uint8)])
            cand = [p for p in by_base[int(r.qidx_base)] if pool_component[p] != comp and smiles.get(p)]
            if cand:
                t = tanimoto_packed(fp, np.ascontiguousarray(ecfp[np.asarray(cand, np.int64)]))
                cand = [p for p, ok in zip(cand, (t >= MIN_TANIMOTO).all(axis=0)) if ok]
            task = (q, np.asarray(qrows[r.query_id], np.int64),
                    {"key": a.official_key, "mass": float(a.exact_mass)}, {"key": o.official_key, "mass": float(o.exact_mass)}, cand)
            groups.setdefault((int(r.fold), int(r.role_seed)), []).append((wrong, task))
    out = []
    for (fold, seed), items in sorted(groups.items()):
        G["keep"] = library_mask(meta, structures, fold, seed)[0]
        with get_context("fork").Pool(args.workers, initializer=init_worker) as p:
            got = p.map(run_pair, [t for _, t in items], chunksize=4)
        for (wrong, task), o in zip(items, got):
            o.update(wrong=wrong, component_id=res.at[task[0], "component_id"], w=float(res.at[task[0], "w_B_all"]),
                     n_parent_candidates=len(task[4]))
            out.append(o)
        print(f"fold {fold} seed {seed}: {len(items):,} pairs ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    table = pd.DataFrame(out)
    probes = paths.repo_root() / "runs" / "probes"
    table.to_parquet(probes / f"{args.out}.parquet", index=False)
    lines = [f"# Class-3 site premise: parent spectrum moved at the edit site ({args.m3_run})", "",
             "Pairs: C_gen, answer and the highest same-formula wrong generated candidate above it (M3 wrong) / below it (M3 right). "
             "Found = one parent with visible spectra yields both by one mass change (keys as made). AUC = P(s_answer > s_other) + ties / 2; "
             "random = sites replaced by random parent atoms (mean of 5 AUCs).", "",
             "| M3 | pairs | answer made by a tried parent | sibling pair found | share found (dm) | same site set | AUC site template | 95% CI | "
             "AUC random sites | ties | median s_answer / s_none / s_half |", "|" + "---|" * 11]
    for wrong in (True, False):
        g = table[table.wrong == wrong]
        f = g[g.found.astype(bool)] if "found" in g else g[:0]
        if not len(f):
            lines.append(f"| {'wrong' if wrong else 'right'} | {len(g):,} | {g.x_found.mean():.3f} | 0 | | | | | | | |")
            continue
        d = f.s_x - f.s_y
        lo, hi = auc_ci(d, f.component_id)
        rnd = np.mean([auc(f[f"r_x{j}"] - f[f"r_y{j}"]) for j in range(N_RANDOM)])
        lines.append(f"| {'wrong' if wrong else 'right'} | {len(g):,} | {g.x_found.mean():.3f} | {len(f):,} | {f.w.sum() / g.w.sum():.3f} | "
                     f"{f.same_site.mean():.3f} | {auc(d):.3f} | {lo:.3f}–{hi:.3f} | {rnd:.3f} | {(d == 0).mean():.3f} | "
                     f"{f.s_x.median():.3f} / {f.s_none.median():.3f} / {f.s_half.median():.3f} |")
    lines += ["", f"Seconds per pair: median {table.seconds.median():.1f}, p95 {table.seconds.quantile(0.95):.1f}; parents tried median "
              f"{table.parents_tried.median():.0f}."]
    text = "\n".join(lines) + "\n"
    (probes / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
