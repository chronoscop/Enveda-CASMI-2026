#!/usr/bin/env python
"""C3-RECALL3 (runs/probes/c_strict/c3_recall3_decisions.md): can the two-step paths of the C3-RECALL2 c2 instances be found with the
production parent ordering, and how many products would a guided two-step generator emit?

    python recall3.py run [--workers 45]     # c2 + anomaly instances of batch and time -> recall3/<name>/chunk_*.pkl (resumable)
    python recall3.py read                   # -> recall3/read.{md,json}
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_step as T  # noqa: E402

ROOT = T.ROOT
OUT = ROOT / "runs/probes/c_strict/recall3"
R2 = ROOT / "runs/probes/c_strict/recall2"
MASKS = ROOT / "runs/probes/c_strict/masks"
PCX = ROOT / "runs/pcx_20261011T154602Z"
POOLDIR = ROOT / "artifacts/pool/5af2c82e445b5e69"
LIMIT = 900.0
KS, MS = (30, 100), (10, 30, None)
PSEUDO = 99


def _init():
    T._init()
    from casmi.chem.edits import EDIT_SETS
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()
    sums = sorted({round(a.delta + b.delta, 5) for a in EDIT_SETS[3] for b in EDIT_SETS[3]})
    EDIT_SETS[PSEUDO] = tuple(SimpleNamespace(delta=s, name=f"sum{s}") for s in sums)
    T._W["ecfp"] = np.load(POOLDIR / "ecfp4_2048.npy", mmap_mode="r")
    T._W["maccs"] = np.load(POOLDIR / "maccs167.npy", mmap_mode="r")
    T._W["logits"] = np.load(PCX / "logits.npy", mmap_mode="r")


def m2(smiles, logits):
    from rdkit import Chem
    from casmi.chem import structures
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.pubchem_channel import parse
    p = parse(smiles, keep_mol=True)
    if p is None:
        return -np.inf
    bits = unpack_fingerprints(p[1][None, :], np.frombuffer(structures._maccs_bytes(p[2]), np.uint8)[None, :])[0]
    _ = Chem
    return float(np.asarray(logits, np.float32)[bits.astype(bool)].sum())


def one_step_products(smiles):
    out = {}
    for e in T._W["set3"]:
        for x in T.app(smiles, e):
            out.setdefault(x, e)
    return list(out)


def task(item):
    from casmi.retrieval.generation import mass_parents
    qidx, a_id, keys, excl, y_min, masses, lrow, an_ids, an_sims = item
    start = time.monotonic()
    deadline = start + LIMIT
    W = T._W
    logits = np.asarray(W["logits"][lrow], np.float32)
    rec = {"qidx": qidx, "timeout": False}
    try:
        a = T.sf(W["smiles"][a_id])
        M = float(W["mass"][a_id])
        tol = M * T.PPM * 1e-6
        verified = {}
        for e in W["set3"]:
            for x in T.app(a, e):
                k = T.ik(x)
                if not k or k in keys or k in verified:
                    continue
                mi = T.mol_mass(x)
                for e2 in W["set3"]:
                    if np.isfinite(mi) and abs(mi + e2.delta - M) <= tol and any(T.ik(y) in keys for y in T.app(x, e2)):
                        verified[k] = (x, e2)
                        break
        # anomalies: unmasked pool intermediates, e2 applied to the pool's stored stereo-free SMILES
        anomalies = []
        for k, (x, e2) in verified.items():
            pid = W["key_id"].get(k, -1)
            if pid >= 0 and T.allowed(pid, excl, y_min):
                s_pool = T.sf(W["smiles"][pid])
                anomalies.append({"pool_id": int(pid), "pool_form_reaches": bool(any(T.ik(y) in keys for y in T.app(s_pool, e2))),
                                  "same_smiles": s_pool == x, "edit": e2.name})
        rec["anomalies"] = anomalies
        # every two-step path: the masked-pool one-step parents of each verified intermediate
        mass = W["mass"]
        paths = []
        for k, (x, _) in verified.items():
            mi = T.mol_mass(x)
            if not np.isfinite(mi):
                continue
            t = mi * T.PPM * 1e-6
            for e1 in W["set3"]:
                lo, hi = np.searchsorted(mass, mi - e1.delta - t, "left"), np.searchsorted(mass, mi - e1.delta + t, "right")
                for p in range(lo, hi):
                    if T.allowed(p, excl, y_min):
                        s = T.sf(W["smiles"][p])
                        if s is not None and any(T.ik(y) == k for y in T.app(s, e1)):
                            paths.append((p, k))
                if time.monotonic() > deadline:
                    raise TimeoutError
        rec["n_paths"], rec["n_verified"] = len(paths), len(verified)
        # the two-step window in the production order (mass_parents: M2 + G rank sum)
        ex = excl if y_min != y_min else np.union1d(excl, np.flatnonzero(W["year"] >= y_min))
        order, _ = mass_parents(np.asarray(masses, np.float64), logits, np.asarray(an_ids, np.int64), np.asarray(an_sims, np.float32), mass,
                                W["ecfp"], W["maccs"], 10 ** 9, T.PPM, ex, PSEUDO)
        rank = {int(p): r + 1 for r, p in enumerate(order)}
        rec["window"] = len(order)
        path_rank = sorted({(rank.get(p, 10 ** 9), p, k) for p, k in paths})
        rec["parent_rank"] = path_rank[0][0] if path_rank else None
        # intermediate rank among the parent's one-step products (M2), for the paths whose parent is within the top 300
        best = {}
        for r, p, k in path_rank:
            if r > 300:
                break
            prods = one_step_products(T.sf(W["smiles"][p]))
            scores = np.array([m2(y, logits) for y in prods])
            order_i = np.argsort(-scores, kind="stable")
            pos = {T.ik(prods[j]): i + 1 for i, j in enumerate(order_i)}
            best[(r, p)] = pos.get(k, 10 ** 9)
            if time.monotonic() > deadline:
                raise TimeoutError
        rec["joint"] = {f"{K}_{Mx}": bool(any(r <= K and (Mx is None or ir <= Mx) for (r, _), ir in best.items()))
                        for K in (30, 100, 300) for Mx in MS}
        # guided product counts: top-K parents, top-M intermediates (M2), second step onto an observed mass
        obs = np.asarray(masses, np.float64)
        sets = {(K, Mx): set() for K in KS for Mx in MS}
        n1 = {30: 0, 100: 0, 300: 0}
        for r, p in enumerate(order[:300], 1):
            prods = one_step_products(T.sf(W["smiles"][int(p)]))
            for K in n1:
                if r <= K:
                    n1[K] += len(prods)
            if r > max(KS):
                continue
            scores = np.array([m2(y, logits) for y in prods])
            for i, j in enumerate(np.argsort(-scores, kind="stable")):
                x = prods[j]
                mi = T.mol_mass(x)
                if not np.isfinite(mi):
                    continue
                finals = set()
                for e2 in W["set3"]:
                    if np.any(np.abs(mi + e2.delta - obs) <= obs * T.PPM * 1e-6):
                        finals.update(T.app(x, e2))
                for K in KS:
                    for Mx in MS:
                        if r <= K and (Mx is None or i < Mx):
                            sets[(K, Mx)].update(finals)
                if time.monotonic() > deadline:
                    raise TimeoutError
        rec["n1"] = n1
        rec["counts"] = {f"{K}_{Mx}": len(s) for (K, Mx), s in sets.items()}
    except TimeoutError:
        rec["timeout"] = True
    rec["seconds"] = round(time.monotonic() - start, 1)
    return rec


def _chunk(arg):
    k, items = arg
    return k, [task(it) for it in items]


def build_items(name):
    back = pd.DataFrame([r for f in sorted((R2 / f"backward_{name}").glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])
    want = set(back[back["class"].isin(["c2-pool", "c2-new"]) | back.anomaly_unmasked_pool].qidx.tolist())
    base = T.items_for(name, want)
    q = pd.read_parquet(T.M1 / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    pos = pd.Series(np.arange(len(q)), index=q.qidx.to_numpy())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_masks import observed_masses
    sub = q[q.qidx.isin(want)].reset_index(drop=True)
    masses, _ = observed_masses(sub)
    mass_of = dict(zip(sub.qidx.to_numpy(), masses))
    an = pd.read_parquet(T.M1 / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    an = an[an.qidx.isin(want)]
    am = pd.read_parquet(MASKS / f"masks_{name}.parquet")
    am = am[am.scope.eq("analog") & (am.pool_id >= 0)].groupby("qidx").pool_id.apply(set).to_dict()
    an_by = {}
    for qq, g in an.groupby("qidx"):
        g = g[~g.pool_id.isin(am.get(qq, set()))]
        an_by[qq] = (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32))
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    return [(*it, mass_of[it[0]], int(pos[it[0]]), *an_by.get(it[0], empty)) for it in base]


def run(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("batch", "time"):
        d = OUT / name
        d.mkdir(exist_ok=True)
        items = build_items(name)
        chunks = [items[i:i + 5] for i in range(0, len(items), 5)]
        todo = [(k, c) for k, c in enumerate(chunks) if not (d / f"chunk_{k}.pkl").is_file()]
        T.log(f"{name}: {len(items):,} items, {len(todo)} chunks to do")
        with multiprocessing.get_context("spawn").Pool(workers, initializer=_init) as pool:
            for n, (k, recs) in enumerate(pool.imap_unordered(_chunk, todo), 1):
                (d / f"chunk_{k}.tmp").write_bytes(pickle.dumps(recs))
                (d / f"chunk_{k}.tmp").rename(d / f"chunk_{k}.pkl")
                if n % 20 == 0 or n == len(todo):
                    T.log(f"{name}: {n}/{len(todo)} chunks")


def read():
    res = pd.read_parquet(T.HOT0 / "results.parquet").set_index("qidx")
    out, lines = {}, ["# C3-RECALL3：两步路径在生产母体排序下的名次与被引导生成的产物数", ""]
    for name in ("batch", "time"):
        recs = pd.DataFrame([r for f in sorted((OUT / name).glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())])
        back = pd.DataFrame([r for f in sorted((R2 / f"backward_{name}").glob("chunk_*.pkl")) for r in pickle.loads(f.read_bytes())]).set_index("qidx")
        dec = pd.read_parquet(T.RECALL / f"decomp_{name}.parquet")
        n_all = len(dec)
        c2q = back.index[back["class"].isin(["c2-pool", "c2-new"])]
        r = recs[recs.qidx.isin(c2q)].set_index("qidx")
        comp = pd.factorize(res.component_id.reindex(r.index.to_numpy() + T.C_OFFSET).to_numpy())[0]
        draws = np.random.default_rng(0).integers(0, comp.max() + 1, (2000, comp.max() + 1))

        def share(hit, w=None):
            w = np.ones(len(hit)) if w is None else w
            num = np.bincount(comp, weights=w * hit, minlength=comp.max() + 1)
            den = np.bincount(comp, weights=w, minlength=comp.max() + 1)
            b = num[draws].sum(axis=1) / np.maximum(den[draws].sum(axis=1), 1e-12)
            return float(num.sum() / den.sum()), *map(float, np.quantile(b, [0.025, 0.975]))
        pr = r.parent_rank.fillna(10 ** 9).to_numpy(np.float64)
        rec = {"c2_instances": int(len(c2q)), "read": int(len(r)), "timeouts": int(r.timeout.sum()), "all_instances": n_all,
               "c2_share_of_all": float(len(c2q) / n_all), "parent_rank_p50": float(np.median(pr)), "parent_rank_p75": float(np.quantile(pr, 0.75)),
               "window_p50": float(r.window.median()), "within": {K: share((pr <= K).astype(float)) for K in (30, 100, 300)}}
        joint = pd.DataFrame([j if isinstance(j, dict) else {} for j in r.joint.to_numpy()], index=r.index)
        rec["joint"] = {c: share(joint[c].fillna(False).to_numpy(float)) for c in joint.columns}
        rec["gain_share_of_all"] = {c: rec["joint"][c][0] * rec["c2_share_of_all"] for c in joint.columns}
        counts = pd.DataFrame([c if isinstance(c, dict) else {} for c in r.counts.to_numpy()], index=r.index)
        n1 = pd.DataFrame([c if isinstance(c, dict) else {} for c in r.n1.to_numpy()], index=r.index)
        rec["counts_p50"] = {c: float(counts[c].median()) for c in counts.columns}
        rec["counts_p90"] = {c: float(counts[c].quantile(0.9)) for c in counts.columns}
        rec["n1_p50"] = {str(c): float(n1[c].median()) for c in n1.columns}
        npv = dec.set_index("qidx").np_score.reindex(r.index).to_numpy(np.float64)
        cuts = np.nanquantile(npv, [1 / 3, 2 / 3])
        band = np.where(np.isnan(npv), "NA", np.where(npv <= cuts[0], "low", np.where(npv <= cuts[1], "mid", "high")))
        rec["np_bands"] = {b: {"n": int((band == b).sum()), "within100": float((pr[band == b] <= 100).mean())} for b in ("low", "mid", "high")}
        # anomalies
        an = [a for lst in recs.anomalies.dropna() for a in lst]
        rec["anomalies"] = {"instances": int(back.anomaly_unmasked_pool.sum()), "intermediates": len(an),
                            "pool_form_reaches": int(sum(a["pool_form_reaches"] for a in an)),
                            "instances_pool_form_reaches": int(sum(any(a["pool_form_reaches"] for a in lst) for lst in recs.anomalies.dropna()))}
        out[name] = rec
        w = rec["within"]
        lines += [f"## {name}（c2 {rec['c2_instances']:,} 个，占全部 {rec['c2_share_of_all']:.3f}；读到 {rec['read']:,}，超时 {rec['timeouts']}）", "",
                  f"两步窗口中位 {rec['window_p50']:,.0f} 个母体；最好母体名次中位 {rec['parent_rank_p50']:,.0f}、p75 {rec['parent_rank_p75']:,.0f}；"
                  f"前 30 / 100 / 300 内：{w[30][0]:.3f}（{w[30][1]:.3f}–{w[30][2]:.3f}）/ {w[100][0]:.3f}（{w[100][1]:.3f}–{w[100][2]:.3f}）/ {w[300][0]:.3f}", "",
                  "| K_M | 联合比例（母体 ≤ K 且中间体 ≤ M） | 增益（占全部 strict） | 产物数中位 / p90 |", "|---|---|---:|---|"]
        for c in joint.columns:
            j = rec["joint"][c]
            cnt = f"{rec['counts_p50'].get(c, float('nan')):,.0f} / {rec['counts_p90'].get(c, float('nan')):,.0f}" if c in rec["counts_p50"] else "—"
            lines.append(f"| {c} | {j[0]:.3f}（{j[1]:.3f}–{j[2]:.3f}） | {rec['gain_share_of_all'][c]:.4f} | {cnt} |")
        lines += ["", f"第一步产物数中位（K = 30 / 100 / 300）：{rec['n1_p50']}；NP 三分位前 100 内：{rec['np_bands']}",
                  f"异常：{rec['anomalies']}", ""]
    b = out["batch"]
    passed = b["within"][100][0] >= 0.5 and b["counts_p50"].get("100_30", np.inf) <= 3e4
    out["rule"] = {"within100": b["within"][100][0], "count_100_30_p50": b["counts_p50"].get("100_30"), "passed": bool(passed)}
    lines.append(f"规则：前 100 内 {b['within'][100][0]:.3f}（≥ .50），K = 100、M = 30 产物数中位 {b['counts_p50'].get('100_30')}（≤ 30,000）→ "
                 f"**{'建议设计被引导的两步生成器' if passed else '关闭：用我们的母体排序搜不到两步路径'}**")
    (OUT / "read.json").write_text(json.dumps(out, indent=1, default=str))
    (OUT / "read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "read", "smoke"])
    ap.add_argument("--workers", type=int, default=45)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.workers)
    elif args.cmd == "read":
        read()
    else:
        items = build_items("batch")[:3]
        _init()
        for it in items:
            T.log({k: v for k, v in task(it).items() if k != "anomalies"})


if __name__ == "__main__":
    main()
