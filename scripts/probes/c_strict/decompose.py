#!/usr/bin/env python
"""C3-RECALL step 1 (runs/probes/c_strict/c3_recall_decisions.md section 1): why the answer of a C_strict instance is not in the
generated list. For every instance whose answer is not listed, the one-edit (edit set 3) parents of the answer in the masked pool
(pool - the query's mask - the answer's component): structures P with |m(answer) - m(P) - delta_e| <= 10 ppm m(answer) for which
chem.edits.apply(P's stereo-free SMILES, e) yields the answer (InChIKey first block = the answer's official key or its own standard
InChIKey first block). Classes: (a) a one-edit parent among the parents the generator used (masked learned top 300, masked top-20
analogs); (b1) else one in the parent ranker's window (an edit-set-1 mass change); (b2) else only edit-set-3-only changes; (c) none.
The same on the stored C_gen of the same instances (mask = the answer's component only) as the control.

    python decompose.py [--names batch,time] [--workers 40]   -> runs/probes/c_strict/recall/decomp_<name>.parquet, decomp.{json,md}
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
M1 = ROOT / "runs/m1_20261011T042236Z"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
GEN3 = ROOT / "runs/gen_20261020T084817Z"
PRANK = ROOT / "runs/prank_20261015T042015Z"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
MASKS = ROOT / "runs/probes/c_strict/masks"
REFS = ROOT / "runs/probes/c_strict/refs"
WORK = ROOT / "runs/probes/c_strict/work"
NP = ROOT / "artifacts/structure_prior/np_scores.parquet"
OUT = ROOT / "runs/probes/c_strict/recall"
C_OFFSET = 20_000_000
PPM = 10.0
MAX_DOI = 50
_W = {}
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def _init():
    from rdkit import RDLogger
    from casmi.chem.edits import EDIT_SETS
    RDLogger.DisableLog("rdApp.*")
    pool = pd.read_parquet(POOL, columns=["official_key", "output_smiles", "exact_mass"])
    _W["mass"] = pool.exact_mass.to_numpy()
    _W["smiles"] = pool.output_smiles.to_numpy(dtype=object)
    _W["set3"] = EDIT_SETS[3]
    _W["set1_deltas"] = np.array(sorted({round(e.delta, 5) for e in EDIT_SETS[1]}))
    _W["year"] = pd.read_parquet(REFS / "pool_refs.parquet", columns=["year"]).year.to_numpy(np.float64)


def _stereo_free(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _ik14(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:  # noqa: BLE001
        return None


def _task(item):
    """(qidx, answer pool id, answer keys, excluded ids (sorted array), year threshold (time mask; NaN: none), used ids (set))."""
    from casmi.chem.edits import apply
    qidx, a_id, keys, excluded, y_min, used = item
    year = _W["year"]
    mass = _W["mass"]
    m = float(mass[a_id])
    tol = m * PPM * 1e-6
    found = {}
    for e in _W["set3"]:
        lo, hi = np.searchsorted(mass, m - e.delta - tol, "left"), np.searchsorted(mass, m - e.delta + tol, "right")
        for p in range(lo, hi):
            if p in found and found[p][0]:
                continue
            if len(excluded) and excluded[min(np.searchsorted(excluded, p), len(excluded) - 1)] == p:
                continue
            if y_min == y_min and year[p] >= y_min:   # time mask: first reported in or after the answer's year
                continue
            sf = _stereo_free(_W["smiles"][p])
            if sf is None:
                continue
            hit = any(_ik14(prod) in keys for prod in apply(sf, e))
            if hit:
                in_window = bool(np.isclose(_W["set1_deltas"], round(e.delta, 5), atol=1e-4).any())
                prev = found.get(p, (False, False))
                found[p] = (True, prev[1] or in_window)
            else:
                found.setdefault(p, (False, False))
    parents = [(p, w) for p, (h, w) in found.items() if h]
    n_used = sum(1 for p, _ in parents if p in used)
    n_window = sum(1 for _, w in parents if w)
    cls = "c" if not parents else ("a" if n_used else ("b1" if n_window else "b2"))
    return {"qidx": qidx, "n_parents": len(parents), "n_used": n_used, "n_window": n_window, "class": cls,
            "n_checked": len(found)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="batch,time")
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    import multiprocessing
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_parquet(HOT0 / "results.parquet")
    cg = res[(res.view == "C_gen") & ~res.pc_only].set_index("qidx_base")
    pool = pd.read_parquet(POOL, columns=["official_key", "output_smiles"])
    pkey = pool.official_key.to_numpy(dtype=object)
    refs = pd.read_parquet(REFS / "pool_refs.parquet")
    year = refs.year.to_numpy(np.float64)
    dcount = pd.read_parquet(REFS / "doi_compounds.parquet").set_index("doi").n_ik14.to_dict()
    pairs = refs[["pool_id", "dois"]].dropna().explode("dois").rename(columns={"dois": "doi"})
    by_doi = pairs.groupby("doi").pool_id.apply(lambda s: np.unique(s.to_numpy(np.int64))).to_dict()
    dirs = json.loads((M1 / "stage1.json").read_text())["dirs"]
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"])
    key_id = pd.Series(np.arange(len(pkey)), index=pkey)
    comp["pool_id"] = key_id.reindex(comp.official_key).to_numpy()
    comp_ids = comp.dropna(subset=["pool_id"]).groupby("component_id").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    parents = pd.read_parquet(PRANK / "parents.parquet", columns=["qidx", "pool_id", "rank"]).sort_values(["qidx", "rank"])
    parents = parents.groupby("qidx").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    analogs = pd.read_parquet(M1 / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    gen3_q = pd.read_parquet(GEN3 / "queries.parquet", columns=["qidx", "answer_list_rank"]).set_index("qidx").answer_list_rank
    npl = pd.read_parquet(NP).drop_duplicates("official_key").set_index("official_key").np_score
    summary = {}
    for name in args.names.split(","):
        qual = pd.read_parquet(MASKS / f"affected_{name}.parquet")
        qual = qual[qual.qidx.isin(cg.index)]
        aff = qual[["analog", "parent", "candidate", "extra"]].any(axis=1).to_numpy()
        base_q = qual.qidx.to_numpy()
        masks = pd.read_parquet(MASKS / f"masks_{name}.parquet")
        pm = masks[masks.scope.eq("pool") & (masks.pool_id >= 0)].groupby("qidx").pool_id.apply(set).to_dict()
        am = masks[masks.scope.eq("analog") & (masks.pool_id >= 0)].groupby("qidx").pool_id.apply(set).to_dict()
        gen_run = Path((WORK / name / "gen_low.txt").read_text().strip())
        sq = pd.read_parquet(gen_run / "queries.parquet", columns=["qidx", "answer_list_rank"]).set_index("qidx").answer_list_rank
        listed_strict = np.where(aff, sq.reindex(base_q).fillna(0).to_numpy() > 0, gen3_q.reindex(base_q).to_numpy() > 0)
        listed_stored = gen3_q.reindex(base_q).to_numpy() > 0
        a_ids = cg.answer_pool_id.reindex(base_q).to_numpy(np.int64)
        comps = cg.component_id.reindex(base_q).to_numpy(dtype=object)
        an = analogs[analogs.qidx.isin(base_q)]
        an_by_q = {q: g.sort_values("sim", ascending=False, kind="stable").pool_id.to_numpy(np.int64) for q, g in an.groupby("qidx")}
        items = {"strict": [], "stored": []}
        for i, q in enumerate(base_q):
            a = int(a_ids[i])
            cp = comp_ids.get(comps[i], np.array([a], np.int64))
            std = _ik14(pool.output_smiles.iat[a])
            keys = frozenset(k for k in (pkey[a], std) if k)
            y_min = np.nan
            if name == "batch":
                ds = set()
                for p in cp:
                    d = refs.dois.iat[int(p)]
                    if isinstance(d, (list, np.ndarray)):
                        ds.update(x for x in d if dcount.get(x, 10 ** 9) <= MAX_DOI)
                sib = np.unique(np.concatenate([by_doi.get(x, np.empty(0, np.int64)) for x in ds])) if ds else np.empty(0, np.int64)
            else:
                sib = np.empty(0, np.int64)
                y_min = np.nanmin(year[cp]) if np.isfinite(year[cp]).any() else np.nan
            excl_strict = np.unique(np.concatenate([sib, cp]))
            excl_stored = np.unique(cp)
            par = parents.get(q, np.empty(0, np.int64))
            ana = an_by_q.get(q, np.empty(0, np.int64))
            pmq, amq = pm.get(q, set()), am.get(q, set())
            used_strict = set(par[[p not in pmq for p in par]].tolist()) | set([p for p in ana if p not in amq][:20])
            used_stored = set(par.tolist()) | set(ana[:20].tolist())
            if not listed_strict[i]:
                items["strict"].append((int(q), a, keys, excl_strict, y_min, used_strict))
            if not listed_stored[i]:
                items["stored"].append((int(q), a, keys, excl_stored, np.nan, used_stored))
        log(f"{name}: {len(base_q):,} instances; not listed strict {len(items['strict']):,}, stored {len(items['stored']):,}")
        rows = {}
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=_init) as pool_ex:
            for which in ("strict", "stored"):
                rows[which] = pd.DataFrame(list(pool_ex.imap_unordered(_task, items[which], chunksize=4)))
                log(f"{name} {which}: classified {len(rows[which]):,}")
        frame = pd.DataFrame({"qidx": base_q, "affected": aff, "listed_strict": listed_strict, "listed_stored": listed_stored,
                              "np_score": npl.reindex(pkey[a_ids]).to_numpy()})
        for which in ("strict", "stored"):
            r = rows[which].set_index("qidx")
            listed = frame[f"listed_{which}"].to_numpy()
            frame[f"class_{which}"] = np.where(listed, "listed", r["class"].reindex(base_q).fillna("?").to_numpy())
            frame[f"n_parents_{which}"] = r.n_parents.reindex(base_q).fillna(-1).to_numpy()
        frame.to_parquet(OUT / f"decomp_{name}.parquet", index=False)
        summary[name] = {"instances": int(len(frame))}
        summary[name].update(summarize(frame, res, name))
    (OUT / "decomp.json").write_text(json.dumps(summary, indent=1))
    lines = ["# C3-RECALL 第 1 步：答案不在生成列表的原因（占全部实例的份额；95% 组件自助区间）", ""]
    for name, rec in summary.items():
        lines += [f"## {name}（{rec['instances']:,} 个实例）", "", "| 类 | strict raw | strict dm | 存储 C_gen raw | 存储 dm |", "|---|---|---|---|---|"]
        for c in ("listed", "a", "b1", "b2", "c", "a+b"):
            cells = []
            for which in ("strict", "stored"):
                for w in ("raw", "dm"):
                    p, lo, hi = rec[which][w][c]
                    cells.append(f"{p:.3f}（{lo:.3f}–{hi:.3f}）")
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        lines += ["", "| NP 三分位（strict raw） | listed | a | b1 | b2 | c |", "|---|---|---|---|---|---|"]
        for band, sh in rec["np_bands"].items():
            lines.append(f"| {band} | " + " | ".join(f"{sh[c]:.3f}" for c in ("listed", "a", "b1", "b2", "c")) + " |")
        lines.append("")
    (OUT / "decomp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    _ = Chem


def summarize(frame, res, name):
    """Shares of the classes over all instances, raw and dm, with a component bootstrap (2,000 draws, seed 0)."""
    dens = pd.read_parquet(M1 / "answer_density.parquet").set_index("qidx").w_B_all
    meta = res.set_index("qidx").reindex(frame.qidx.to_numpy() + C_OFFSET)
    comp = pd.factorize(meta.component_id.to_numpy())[0]
    n_comp = comp.max() + 1
    draws = np.random.default_rng(0).integers(0, n_comp, (2000, n_comp))
    w_all = {"raw": np.ones(len(frame)), "dm": dens.reindex(frame.qidx).fillna(0.0).to_numpy()}
    out = {}
    for which in ("strict", "stored"):
        cls = frame[f"class_{which}"].to_numpy()
        out[which] = {}
        for wn, w in w_all.items():
            den = np.bincount(comp, weights=w, minlength=n_comp)
            rec = {}
            for c in ("listed", "a", "b1", "b2", "c", "a+b"):
                hit = np.isin(cls, ["a", "b1", "b2"]) if c == "a+b" else (cls == c)
                num = np.bincount(comp, weights=w * hit, minlength=n_comp)
                boot = num[draws].sum(axis=1) / np.maximum(den[draws].sum(axis=1), 1e-12)
                rec[c] = (float(num.sum() / max(den.sum(), 1e-12)), *map(float, np.quantile(boot, [0.025, 0.975])))
            out[which][wn] = rec
    npv = frame.np_score.to_numpy(np.float64)
    cuts = np.nanquantile(npv, [1 / 3, 2 / 3])
    band = np.where(np.isnan(npv), "NA", np.where(npv <= cuts[0], "low", np.where(npv <= cuts[1], "mid", "high")))
    cls = frame.class_strict.to_numpy()
    out["np_bands"] = {f"{b} (n {int((band == b).sum())})": {c: float((cls[band == b] == c).mean()) for c in ("listed", "a", "b1", "b2", "c")}
                       for b in ("low", "mid", "high", "NA") if (band == b).any()}
    out["np_cuts"] = list(map(float, cuts))
    out["unclassified"] = {w: int((frame[f"class_{w}"] == "?").sum()) for w in ("strict", "stored")}
    log(name, json.dumps({k: out[k] for k in ("strict", "stored")}))
    return out


if __name__ == "__main__":
    main()
