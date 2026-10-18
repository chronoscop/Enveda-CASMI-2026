#!/usr/bin/env python
"""Round 2 of the blind isomer study (user's idea, 2026-10-18: if a chemist can tell the isomers apart, codify how): cards with
a chemist's working material, mixed hard and control cases, the key in a separate file.

Cases: from runs/probes/isomer_oracle.parquet, 40 'hard' (M3 wrong, the answer's own spectra separate it from M3's leader)
and 20 'control' (M3 right; the other candidate is the runner-up), both candidates pool structures of the same formula,
[M+H]+ or [M-H]-, Orbitrap / timsTOF / QTOF queries, <= 50 heavy atoms, and at least half of the first spectrum's intensity
annotatable as sub-formulas of the precursor ion (data quality). Each card holds every spectrum of the query (collision
energy, top 25 peaks, each with up to two sub-formulas and the neutral loss), the two structures in random order (no
formula), for each structure the peaks its one- or two-bond cleavage pieces explain (with the piece as SMILES and the
hydrogen shift), and for each structure its two most similar library compounds with measured spectra (ECFP4 Tanimoto;
never the two candidates, never the answer's leakage component) and their main peaks. No scores, no labels.

    python scripts/probes/chemist_cards.py

Writes runs/probes/chemist_isomers/cards.json and key_DO_NOT_READ.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from casmi.chem.decompose import MASSES, decompose_peaks, formula_string, precursor_ion
from casmi.chem.fragments import H, PROTON, fragment_sets
from casmi.data.library import Library
from casmi.models.fingerprint import unpack_fingerprints

M3_RUN = Path("runs/m3_20261016T213118Z_3")
M2_RUN = Path("runs/m2_20261011T051116Z")
OUT = Path("runs/probes/chemist_isomers")
FAMILIES = {"orbitrap_ft", "timstof", "qtof"}


def tol_of(family):
    return (20.0, 0.005) if family == "qtof" else (10.0, 0.003)


def main():
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    oracle = pd.read_parquet("runs/probes/isomer_oracle.parquet", columns=["qidx", "m3_right", "d"])
    res = pd.read_parquet(M3_RUN / "results.parquet", columns=["qidx", "query_id", "component_id", "answer_pool_id"]).set_index("qidx")
    oof = ds.dataset(M3_RUN / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(oracle.qidx.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    head = oof.groupby("qidx").head(2).copy()
    head["pos"] = head.groupby("qidx").cumcount()
    first, second = head[head.pos.eq(0)].set_index("qidx"), head[head.pos.eq(1)].set_index("qidx")
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles", "formula", "heavy_atoms"])
    lib = Library(dirs["library"])
    meta = lib.meta
    fam = meta.instrument_family.astype(str).to_numpy()
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"]).set_index("official_key").component_id

    def curated(row, top=25):
        mz, it = lib.peaks(row)
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        keep = (it >= 0.01 * it.max()) & (mz < float(meta.precursor_mz.iloc[row]) - 0.5) if len(mz) else np.zeros(0, bool)
        mz, it = mz[keep], it[keep]
        if not len(mz):
            return mz, it
        sel = np.sort(np.argsort(-it)[:top])
        return mz[sel], it[sel] / it.max() * 100

    def candidate_pair(q, hard):
        lead = first.loc[q] if hard else second.loc[q] if q in second.index else None
        if lead is None or int(lead.source) != 0:
            return None
        return int(res.loc[q].answer_pool_id), int(lead.id)

    rng = np.random.default_rng(20261018)
    picked = {"hard": [], "control": []}
    for group, frame, want in (("hard", oracle[~oracle.m3_right & (oracle.d > 0.05)], 40), ("control", oracle[oracle.m3_right], 20)):
        for q in frame.qidx.to_numpy()[rng.permutation(len(frame))]:
            if len(picked[group]) == want:
                break
            pair = candidate_pair(q, group == "hard")
            if pair is None:
                continue
            a, b = pair
            if pool.formula.iloc[a] != pool.formula.iloc[b] or max(pool.heavy_atoms.iloc[a], pool.heavy_atoms.iloc[b]) > 50:
                continue
            rows = [int(x) for x in cv_rows[res.loc[q].query_id]]
            rows = [x for x in rows if fam[x] in FAMILIES and str(meta.adduct.iloc[x]) in ("[M+H]+", "[M-H]-")]
            if not rows:
                continue
            mz, it = curated(rows[0])
            if len(mz) < 8:
                continue
            ion = precursor_ion(pool.formula.iloc[a], str(meta.adduct.iloc[rows[0]]))
            if ion is None:
                continue
            ppm, tabs = tol_of(fam[rows[0]])
            idx, _, _, _ = decompose_peaks(mz, ion[0], ion[1], tol_ppm=ppm, tol_abs=tabs)
            if it[np.unique(idx)].sum() < 0.5 * it.sum():
                continue
            picked[group].append((int(q), a, b, rows))
    print({k: len(v) for k, v in picked.items()}, flush=True)

    # library structures with spectra, for the analogs
    keys = meta.official_key.drop_duplicates()
    keys = keys[keys.isin(pool.official_key)]
    key_to_pid = pd.Series(np.arange(len(pool)), index=pool.official_key)
    lib_pid = key_to_pid.reindex(keys).to_numpy(np.int64)
    lib_keys = keys.to_numpy()
    rows_of = meta.reset_index(drop=True).groupby("official_key").groups
    ecfp = np.load(Path(dirs["pool"]) / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(Path(dirs["pool"]) / "maccs167.npy", mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lib_fp = torch.as_tensor(unpack_fingerprints(ecfp[lib_pid], maccs[lib_pid])[:, :2048], dtype=torch.float16, device=dev)
    lib_cnt = lib_fp.float().sum(1)

    def analogs(pid, banned_keys, banned_comp, polarity, ce, k=2):
        x = torch.as_tensor(unpack_fingerprints(ecfp[[pid]], maccs[[pid]])[:, :2048], dtype=torch.float16, device=dev)
        inter = (lib_fp @ x[0]).float()
        tani = (inter / (lib_cnt + x.float().sum() - inter).clamp(min=1)).cpu().numpy()
        out = []
        for j in np.argsort(-tani)[:200]:
            key = lib_keys[j]
            if key in banned_keys or comp.get(key) == banned_comp:
                continue
            rows = [int(r) for r in rows_of[key] if str(meta.adduct.iloc[r]).endswith(polarity)]
            if not rows:
                continue
            ce_rows = meta.ce_min.iloc[rows].to_numpy(np.float64)
            r = rows[int(np.nanargmin(np.abs(np.nan_to_num(ce_rows, nan=1e3) - ce)))] if np.isfinite(ce) else rows[0]
            mz, it = curated(r, top=12)
            if len(mz) < 3:
                continue
            out.append({"smiles": pool.output_smiles.iloc[int(lib_pid[j])], "tanimoto": round(float(tani[j]), 3),
                        "adduct": str(meta.adduct.iloc[r]), "instrument": fam[r], "ce": None if not np.isfinite(meta.ce_min.iloc[r]) else float(meta.ce_min.iloc[r]),
                        "precursor_mz": round(float(meta.precursor_mz.iloc[r]), 4),
                        "peaks": [(round(float(a), 4), round(float(b), 1)) for a, b in zip(mz, it)]})
            if len(out) == k:
                break
        return out

    def explained(smiles, mz, negative, ppm, tabs):
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        atoms, offs, counts = fragment_sets(smiles)
        if mol is None or not len(counts):
            return {}
        masses = counts.astype(np.float64) @ MASSES
        carrier = -PROTON if negative else PROTON
        found = {}
        for i, peak in enumerate(mz):
            tol = max(peak * ppm * 1e-6, tabs)
            for h in (0, -1, 1, -2, 2):
                hit = np.flatnonzero(np.abs(masses + h * H + carrier - peak) <= tol)
                if len(hit):
                    p = hit[np.argmin(offs[hit + 1] - offs[hit])]
                    frag = Chem.MolFragmentToSmiles(mol, atomsToUse=[int(a) for a in atoms[offs[p]:offs[p + 1]]])
                    found[round(float(peak), 4)] = f"{frag} ({'+' if h >= 0 else ''}{h}H)"
                    break
        return found

    cards, key = [], []
    deck = [("hard", c) for c in picked["hard"]] + [("control", c) for c in picked["control"]]
    order = rng.permutation(len(deck))
    for n, i in enumerate(order, 1):
        group, (q, a, b, rows) = deck[i]
        flip = bool(rng.integers(0, 2))
        cand = [b, a] if flip else [a, b]
        neg = str(meta.adduct.iloc[rows[0]]).endswith("-")
        ppm, tabs = tol_of(fam[rows[0]])
        ion = precursor_ion(pool.formula.iloc[a], str(meta.adduct.iloc[rows[0]]))
        spectra = []
        for r in rows[:4]:
            mz, it = curated(r)
            idx, forms, errs, _ = decompose_peaks(mz, ion[0], ion[1], tol_ppm=ppm, tol_abs=tabs, max_hits=2)
            ann = {}
            for pi, fc in zip(idx, forms):
                ann.setdefault(int(pi), []).append(f"{formula_string(fc)} (loss {formula_string(ion[0] - fc) or '-'})")
            spectra.append({"ce": None if not np.isfinite(meta.ce_min.iloc[r]) else float(meta.ce_min.iloc[r]), "instrument": fam[r],
                            "peaks": [(round(float(m), 4), round(float(v), 1), ann.get(j, [])[:2]) for j, (m, v) in enumerate(zip(mz, it))]})
        mz0, _ = curated(rows[0])
        polarity = "-" if neg else "+"
        ce0 = float(np.nanmedian(meta.ce_min.iloc[rows].to_numpy(np.float64))) if np.isfinite(meta.ce_min.iloc[rows]).any() else np.nan
        banned = {pool.official_key.iloc[a], pool.official_key.iloc[b]}
        entry = {"case": n, "adduct": str(meta.adduct.iloc[rows[0]]), "precursor_mz": round(float(meta.precursor_mz.iloc[rows[0]]), 4),
                 "spectra": spectra}
        for lab, pid in zip("AB", cand):
            entry[lab] = {"smiles": pool.output_smiles.iloc[pid],
                          "explained_peaks": explained(pool.output_smiles.iloc[pid], mz0, neg, ppm, tabs),
                          "analogs": analogs(pid, banned, res.loc[q].component_id, polarity, ce0)}
        cards.append(entry)
        key.append({"case": n, "answer": "B" if flip else "A", "group": group, "qidx": q})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards.json").write_text(json.dumps(cards, indent=1, default=float))
    (OUT / "key_DO_NOT_READ.json").write_text(json.dumps(key))
    print(f"{len(cards)} cards written", flush=True)


if __name__ == "__main__":
    sys.exit(main())
