#!/usr/bin/env python
"""C3-RECALL2 (runs/probes/c_strict/c3_recall2_decisions.md): two-step reachability of the (c) instances' answers from the masked pool
and the two-step product explosion.

    python two_step.py backward [--workers 40]         # every (c) instance of batch and time -> recall2/backward_<name>/chunk_*.pkl
    python two_step.py forward [--workers 40]          # 300 two-step-reachable instances per mask (seed 0) -> recall2/forward_<name>/
    python two_step.py read                            # -> recall2/read.{md,json}
Resumable: finished chunks are kept and skipped.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
M1 = ROOT / "runs/m1_20261011T042236Z"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
REFS = ROOT / "runs/probes/c_strict/refs"
RECALL = ROOT / "runs/probes/c_strict/recall"
OUT = ROOT / "runs/probes/c_strict/recall2"
NP = ROOT / "artifacts/structure_prior/np_scores.parquet"
C_OFFSET = 20_000_000
PPM = 10.0
MAX_DOI = 50
BACK_LIMIT, FWD_LIMIT = 600.0, 1200.0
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
    _W["key_id"] = dict(zip(pool.official_key.to_numpy(dtype=object), range(len(pool))))
    _W["year"] = pd.read_parquet(REFS / "pool_refs.parquet", columns=["year"]).year.to_numpy(np.float64)
    _W["set3"] = EDIT_SETS[3]
    _W["sf"], _W["ik"], _W["app"] = {}, {}, {}


def sf(smiles):
    c = _W["sf"]
    if smiles not in c:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            Chem.RemoveStereochemistry(m)
        if len(c) > 200_000:
            c.clear()
        c[smiles] = Chem.MolToSmiles(m) if m is not None else None
    return c[smiles]


def ik(smiles):
    c = _W["ik"]
    if smiles not in c:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smiles)
        if len(c) > 500_000:
            c.clear()
        try:
            c[smiles] = Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:  # noqa: BLE001
            c[smiles] = None
    return c[smiles]


def app(smiles, e):
    from casmi.chem.edits import apply
    c = _W["app"]
    k = (smiles, e.name)
    if k not in c:
        if len(c) > 200_000:
            c.clear()
        c[k] = apply(smiles, e)
    return c[k]


def mol_mass(smiles):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smiles)
    return ExactMolWt(m) if m is not None else np.nan


def allowed(p, excl, y_min):
    if len(excl) and excl[min(np.searchsorted(excl, p), len(excl) - 1)] == p:
        return False
    return not (y_min == y_min and _W["year"][p] >= y_min)


def one_step_parent(target_smiles, target_key, excl, y_min, deadline, skip=-1):
    """A masked-pool structure one edit away from the target (the decomposition's rule), or -1."""
    mass = _W["mass"]
    m = mol_mass(target_smiles)
    if not np.isfinite(m):
        return -1
    tol = m * PPM * 1e-6
    for e in _W["set3"]:
        lo, hi = np.searchsorted(mass, m - e.delta - tol, "left"), np.searchsorted(mass, m - e.delta + tol, "right")
        for p in range(lo, hi):
            if p == skip or not allowed(p, excl, y_min):
                continue
            s = sf(_W["smiles"][p])
            if s is not None and any(ik(x) == target_key for x in app(s, e)):
                return p
            if time.monotonic() > deadline:
                raise TimeoutError
    return -1


def backward(item):
    qidx, a_id, keys, excl, y_min = item
    start = time.monotonic()
    deadline = start + BACK_LIMIT
    rec = {"qidx": qidx, "class": "c3", "n_inter": 0, "n_verified": 0, "inter_masked_pool": False, "anomaly_unmasked_pool": False}
    try:
        a = sf(_W["smiles"][a_id])
        M = float(_W["mass"][a_id])
        tol = M * PPM * 1e-6
        cands = {}
        for e in _W["set3"]:
            for x in app(a, e):
                k = ik(x)
                if k and k not in keys:
                    cands.setdefault(k, x)
        rec["n_inter"] = len(cands)
        verified = []
        for k, x in cands.items():
            mi = mol_mass(x)
            if not np.isfinite(mi):
                continue
            for e2 in _W["set3"]:
                if abs(mi + e2.delta - M) <= tol and any(ik(y) in keys for y in app(x, e2)):
                    verified.append((k, x))
                    break
            if time.monotonic() > deadline:
                raise TimeoutError
        rec["n_verified"] = len(verified)
        in_pool = [(k, x, _W["key_id"][k]) for k, x in verified if k in _W["key_id"]]
        new = [(k, x, -1) for k, x in verified if k not in _W["key_id"]]
        for k, x, pid in in_pool:
            if allowed(pid, excl, y_min):
                rec["anomaly_unmasked_pool"] = True   # would make the answer one-step reachable: a mismatch with step 1
            if one_step_parent(x, k, excl, y_min, deadline, skip=pid) >= 0:
                rec["class"], rec["inter_masked_pool"] = "c2-pool", not allowed(pid, excl, y_min)
                break
        if rec["class"] == "c3":
            for k, x, _ in new:
                if one_step_parent(x, k, excl, y_min, deadline) >= 0:
                    rec["class"] = "c2-new"
                    break
    except TimeoutError:
        rec["class"] = "timeout"
    rec["seconds"] = round(time.monotonic() - start, 1)
    return rec


def forward(item):
    """Every two-step product of the masked pool's two-step window at the answer's mass: distinct InChIKey first blocks."""
    qidx, a_id, keys, excl, y_min = item
    start = time.monotonic()
    mass = _W["mass"]
    M = float(mass[a_id])
    tol = M * PPM * 1e-6
    edits = _W["set3"]
    products, reached, capped, n_parents = set(), False, False, set()
    try:
        for e1 in edits:
            for e2 in edits:
                lo = np.searchsorted(mass, M - e1.delta - e2.delta - tol, "left")
                hi = np.searchsorted(mass, M - e1.delta - e2.delta + tol, "right")
                for p in range(lo, hi):
                    if not allowed(p, excl, y_min):
                        continue
                    s = sf(_W["smiles"][p])
                    if s is None:
                        continue
                    n_parents.add(p)
                    for x in app(s, e1):
                        for y in app(x, e2):
                            k = ik(y)
                            if k:
                                products.add(k)
                                reached = reached or (k in keys)
                    if time.monotonic() - start > FWD_LIMIT:
                        raise TimeoutError
    except TimeoutError:
        capped = True
    return {"qidx": qidx, "n_products": len(products), "n_window_parents": len(n_parents), "reached": reached, "capped": capped,
            "seconds": round(time.monotonic() - start, 1)}


def items_for(name, only=None):
    """(qidx, answer pool id, answer keys, excluded ids, year threshold) of the (c) instances of one mask."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    d = pd.read_parquet(RECALL / f"decomp_{name}.parquet")
    d = d[d.class_strict.eq("c")]
    if only is not None:
        d = d[d.qidx.isin(only)]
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
    out = []
    for q in d.qidx.to_numpy():
        a = int(cg.answer_pool_id.at[q])
        cp = comp_ids.get(cg.component_id.at[q], np.array([a], np.int64))
        m = Chem.MolFromSmiles(pool.output_smiles.iat[a])
        std = Chem.MolToInchiKey(m)[:14] if m is not None else None
        keys = frozenset(k for k in (pkey[a], std) if k)
        y_min = np.nan
        if name == "batch":
            ds = set()
            for p in cp:
                v = refs.dois.iat[int(p)]
                if isinstance(v, (list, np.ndarray)):
                    ds.update(x for x in v if dcount.get(x, 10 ** 9) <= MAX_DOI)
            sib = np.unique(np.concatenate([by_doi.get(x, np.empty(0, np.int64)) for x in ds])) if ds else np.empty(0, np.int64)
        else:
            sib = np.empty(0, np.int64)
            y_min = float(np.nanmin(year[cp])) if np.isfinite(year[cp]).any() else np.nan
        out.append((int(q), a, keys, np.unique(np.concatenate([sib, cp])), y_min))
    return out


def run(kind, name, items, workers, chunk=10):
    d = OUT / f"{kind}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    todo = [(k, c) for k, c in enumerate(chunks) if not (d / f"chunk_{k}.pkl").is_file()]
    log(f"{kind} {name}: {len(items):,} items, {len(chunks)} chunks, {len(todo)} to do")
    fn = backward if kind == "backward" else forward
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_init) as pool:
        for n, (k, recs) in enumerate(pool.imap_unordered(_chunk, [(fn, k, c) for k, c in todo]), 1):
            (d / f"chunk_{k}.tmp").write_bytes(pickle.dumps(recs))
            (d / f"chunk_{k}.tmp").rename(d / f"chunk_{k}.pkl")
            if n % 20 == 0 or n == len(todo):
                log(f"{kind} {name}: {n}/{len(todo)} chunks")
    return pd.DataFrame([r for f in sorted(d.glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])


def _chunk(task):
    fn, k, items = task
    return k, [fn(it) for it in items]


def boot_share(hit, comp, w, draws):
    n = comp.max() + 1
    num = np.bincount(comp, weights=w * hit, minlength=n)
    den = np.bincount(comp, weights=w, minlength=n)
    b = num[draws].sum(axis=1) / np.maximum(den[draws].sum(axis=1), 1e-12)
    return float(num.sum() / den.sum()), *map(float, np.quantile(b, [0.025, 0.975]))


def read():
    res = pd.read_parquet(HOT0 / "results.parquet").set_index("qidx")
    dens = pd.read_parquet(M1 / "answer_density.parquet").set_index("qidx").w_B_all
    result, lines = {}, ["# C3-RECALL2：(c) 实例的两步可达（占全部实例的份额；95% 组件自助区间）", ""]
    for name in ("batch", "time"):
        dec = pd.read_parquet(RECALL / f"decomp_{name}.parquet")
        back = pd.DataFrame([r for f in sorted((OUT / f"backward_{name}").glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])
        cls = dec.class_strict.to_numpy(dtype=object).copy()
        b = back.set_index("qidx")["class"]
        is_c = cls == "c"
        cls[is_c] = b.reindex(dec.qidx[is_c]).fillna("missing").to_numpy()
        comp = pd.factorize(res.component_id.reindex(dec.qidx.to_numpy() + C_OFFSET).to_numpy())[0]
        draws = np.random.default_rng(0).integers(0, comp.max() + 1, (2000, comp.max() + 1))
        w = {"raw": np.ones(len(dec)), "dm": dens.reindex(dec.qidx).fillna(0.0).to_numpy()}
        rec = {"instances": int(len(dec)), "c_instances": int(is_c.sum()), "classes": {k: int(v) for k, v in pd.Series(cls[is_c]).value_counts().items()},
               "anomaly_unmasked_pool": int(back.anomaly_unmasked_pool.sum()), "seconds_p50": float(back.seconds.median()),
               "seconds_p90": float(back.seconds.quantile(0.9)), "shares": {}}
        lines += [f"## {name}（{len(dec):,} 个实例，其中 (c) {int(is_c.sum()):,}）", "", "| 类 | raw | dm |", "|---|---|---|"]
        for c in ("c2-pool", "c2-new", "c2", "c3", "timeout"):
            hit = np.isin(cls, ["c2-pool", "c2-new"]) if c == "c2" else (cls == c)
            rr = {wn: boot_share(hit.astype(float), comp, wv, draws) for wn, wv in w.items()}
            rec["shares"][c] = rr
            lines.append(f"| {c} | {rr['raw'][0]:.3f}（{rr['raw'][1]:.3f}–{rr['raw'][2]:.3f}） | {rr['dm'][0]:.3f}（{rr['dm'][1]:.3f}–{rr['dm'][2]:.3f}） |")
        npv = dec.np_score.to_numpy(np.float64)
        cuts = np.nanquantile(npv, [1 / 3, 2 / 3])
        band = np.where(np.isnan(npv), "NA", np.where(npv <= cuts[0], "low", np.where(npv <= cuts[1], "mid", "high")))
        rec["np_bands"] = {}
        lines += ["", "| NP 三分位（raw） | n | c2 | c3 |", "|---|---:|---:|---:|"]
        for bnd in ("low", "mid", "high"):
            m = band == bnd
            c2 = float(np.isin(cls[m], ["c2-pool", "c2-new"]).mean())
            c3 = float((cls[m] == "c3").mean())
            rec["np_bands"][bnd] = {"n": int(m.sum()), "c2": c2, "c3": c3}
            lines.append(f"| {bnd} | {int(m.sum()):,} | {c2:.3f} | {c3:.3f} |")
        fdir = OUT / f"forward_{name}"
        if fdir.is_dir():
            fw = pd.DataFrame([r for f in sorted(fdir.glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])
            if len(fw):
                ok = fw[~fw.capped]
                rec["forward"] = {"n": int(len(fw)), "capped": int(fw.capped.sum()), "reached_share": float(fw.reached.mean()),
                                  "products_p50": float(fw.n_products.median()), "products_p90": float(fw.n_products.quantile(0.9)),
                                  "products_p50_uncapped": float(ok.n_products.median()) if len(ok) else None,
                                  "window_parents_p50": float(fw.n_window_parents.median()), "seconds_p50": float(fw.seconds.median())}
                f = rec["forward"]
                lines += ["", f"产物爆炸（正向枚举，两步可达样本 {f['n']} 个，超时 {f['capped']} 个按'至少'计）：每个查询不同产物中位 {f['products_p50']:,.0f}、"
                          f"p90 {f['products_p90']:,.0f}；两步母体窗口中位 {f['window_parents_p50']:,.0f} 个；正向也够到答案的比例 {f['reached_share']:.3f}。"]
        lines.append("")
        result[name] = rec
    gate = result["batch"]["shares"]["c2"]["raw"][0]
    result["rule"] = {"batch_c2_raw": gate, "passed": bool(gate >= 0.10)}
    lines.append(f"规则：batch 的 c2（raw）{gate:.3f}，门槛 .10 → **{'建议设计两步生成器' if gate >= 0.10 else '关闭：第③类 = 新化学'}**")
    (OUT / "read.json").write_text(json.dumps(result, indent=1))
    (OUT / "read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backward", "forward", "read", "smoke"])
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--sample", type=int, default=300)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "read":
        read()
        return
    for name in ("batch", "time"):
        if args.cmd == "smoke":
            items = items_for(name)[:8]
            _init()
            for it in items[:4]:
                log(name, backward(it))
            return
        if args.cmd == "backward":
            run("backward", name, items_for(name), args.workers)
        else:
            back = pd.DataFrame([r for f in sorted((OUT / f"backward_{name}").glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])
            reach = back[back["class"].isin(["c2-pool", "c2-new"])].qidx
            pick = reach.sample(min(args.sample, len(reach)), random_state=0) if len(reach) else reach
            run("forward", name, items_for(name, set(pick.tolist())), args.workers, chunk=1)


if __name__ == "__main__":
    main()
