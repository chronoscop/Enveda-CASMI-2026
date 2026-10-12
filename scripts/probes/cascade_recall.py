#!/usr/bin/env python
"""Probe: what would a pass-1 cascade of the PubChem channel buy (MLP forward model over the whole window, a wider cut,
the GNN on what is listed)?

    python scripts/probes/cascade_recall.py [--per-band 80] [--k-max 1000] [--workers 6]

Stage diagnostics of 2026-10-12 (docs/experiments.md): for obscure class-2 answers (maxT < 0.4) the answer is in the
PubChem window for 87% of the queries but on the pass-1 list for 54%; the current rule is top 100 by s_m2 ∪ top 100 by
s_g ∪ top 50 by the MLP forward score among the top 5,000 by s_m2. Here, for held-out fold-0 B queries of the rebuilt
PubChem CV run with the answer in the window (sampled per maxT band) and fold-0 E twins:
  A. every distinct structure of the window gets s_m2, s_g and the MLP forward log-likelihood (MACCS and formula of the
     raw structure, as pass 1 does for its top 5,000);
  B. the union of the top 100 by s_m2, the top 100 by s_g and the top --k-max by the MLP score (over the whole window
     and among the top 5,000 by s_m2) goes through pass 2 (structure records: official key, canonical-tautomer bits,
     formula), pool structures other than the answer are dropped, one row per official key;
  C. the fold's GNN forward model scores those rows.
Per list rule (now; the M2 gate with k_f 100 / 300 / 1000; the whole window with k_f 50 / 100 / 300 / 1000): the share of
answers on the list, the list length, and where the GNN alone ranks the answer within the list (MRR@25, top 1 / 25 /
100 / 300) — recall bought by a wider list is only worth what the second stage can rank. Reported per band and
weighted by the test-proxy band shares times the in-window shares. Writes runs/probes/cascade_recall.{parquet,md}.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from casmi.assets import available_cpus, read_json
from casmi.chem.structures import limit_child_threads
from casmi.models.fingerprint import N_ECFP, unpack_fingerprints
from casmi.models.forward import ForwardScorer, load_forward
from casmi.ranker.features import FWD_LL_FLOOR
from casmi.retrieval.rank import neutral_mass

PCX = "runs/pcx_20261011T154602Z"
M1_RUN = "runs/m1_20261011T042236Z"
MLP, GNN = "runs/fwd_20261011T091325Z", "runs/fwd_20261011T101809Z"   # fold-0 models of the rebuilt design
BANDS, LABELS = [0.0, 0.4, 0.5, 0.7, 1.01], ["<0.4", "0.4-0.5", "0.5-0.7", ">=0.7"]
GATE = 5000
_W = {}


def _init(index_dir, channel_config):
    from casmi.chem.pubchem_reader import PubChemBlocks
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    _W["channel"] = PubChemChannel(PubChemBlocks(index_dir), **channel_config)


def _window(task):
    """Distinct structures of one query's window in input order (pass 1's stereo-free merge): the first raw SMILES,
    packed Morgan bits, packed MACCS and RDKit formula of the raw structure, s_m2 and s_g."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from casmi.chem.structures import _maccs_bytes
    from casmi.retrieval.pubchem_channel import _FAST, analog_g
    qidx, masses, logits, analog_ecfp, analog_sim = task
    channel = _W["channel"]
    rows, _ = channel.window(masses)
    keys, raw, ecfp, maccs, formulas, seen = [], [], [], [], [], set()
    for s in channel.index.smiles(rows):
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        raw.append(s)
        ecfp.append(np.packbits(_FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little"))
        maccs.append(np.frombuffer(_maccs_bytes(mol), np.uint8))
        formulas.append(rdMolDescriptors.CalcMolFormula(mol))
    n = len(keys)
    ecfp = np.stack(ecfp) if n else np.zeros((0, N_ECFP // 8), np.uint8)
    maccs = np.stack(maccs) if n else np.zeros((0, 21), np.uint8)
    bits = np.unpackbits(ecfp, axis=1, bitorder="little")[:, :N_ECFP].astype(bool)
    weights = np.asarray(logits, np.float32)[:N_ECFP]
    s_m2 = np.array([weights[b].sum() for b in bits], np.float32)
    s_g = analog_g(ecfp, analog_ecfp, analog_sim) if analog_ecfp is not None and len(analog_ecfp) else None
    return qidx, keys, raw, ecfp, maccs, formulas, s_m2, s_g


def _records(smiles):
    """Pass 2 of a chunk of raw SMILES: the structure record fields the ranker uses, and the GNN graph of the output SMILES."""
    from casmi.chem import structures
    from casmi.models.graph import featurize
    from casmi.retrieval.pubchem_channel import RECORD_FIELDS
    out = []
    for s in smiles:
        full = structures.structure_record(s, False)
        rec = {k: full[k] for k in RECORD_FIELDS}
        rec["graph"] = featurize(rec["output_smiles"]) if rec["status"] == "ok" else None
        out.append(rec)
    return out


def ranks(scores):
    """1-based rank by score desc, ties by input position (pass 1's rule)."""
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, np.float64)))
    out = np.empty(len(order), np.int64)
    out[order] = np.arange(1, len(order) + 1)
    return out


def rules(k_max):
    """name -> (column of the forward rank, k_f); every rule also lists the top 100 by s_m2 and by s_g."""
    out = {"now (gate 5000, k_f 50)": ("gated", 50)}
    out.update({f"gate 5000, k_f {k}": ("gated", k) for k in (100, 300, 1000) if k <= k_max})
    out.update({f"whole window, k_f {k}": ("full", k) for k in (50, 100, 300, 1000) if k <= k_max})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=80)
    parser.add_argument("--e-queries", type=int, default=80)
    parser.add_argument("--k-max", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    workers = args.workers or max(1, available_cpus() - 2)
    pcx = read_json(Path(PCX) / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(Path(MLP) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    pool_keys = set(pool.official_key)
    pool_ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = pd.read_parquet(Path(PCX) / "queries.parquet")
    q = q[q.view.eq("B") & q.fold.eq(0)].copy()
    q["band"] = np.where(q.pc_only.astype(bool), "E", pd.cut(density.maxT.reindex(q.qidx).to_numpy(), BANDS, right=False, labels=LABELS).astype(str))
    q["w"] = density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    in_window = q.groupby("band").answer_rank_m2.apply(lambda r: float((r > 0).mean()))
    proxy = q[~q.pc_only.astype(bool)].groupby("band").w.sum()
    proxy = proxy / proxy.sum()
    eligible = q[q.answer_rank_m2 > 0]
    sample = pd.concat([g.sample(min(args.e_queries if b == "E" else args.per_band, len(g)), random_state=0)
                        for b, g in eligible.groupby("band")]).sort_values("mass")
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    by_analog = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    print(f"{len(sample):,} queries {sample.band.value_counts().sort_index().to_dict()}; in-window share {in_window.round(3).to_dict()}; "
          f"test-proxy band share {proxy.round(3).to_dict()}; {workers} workers", flush=True)
    from rdkit import Chem
    mlp = ForwardScorer(*load_forward(MLP, device), device)
    by_qidx = sample.set_index("qidx")
    tasks = []
    for r in sample.itertuples(index=False):
        rows = np.asarray(cv_rows[r.query_id], np.int64)
        a_ids, a_sim = by_analog.get(r.qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
        tasks.append((int(r.qidx), [neutral_mass(precursor[i], adduct[i])[0] for i in rows], np.array(logits[r.qidx], np.float32),
                      np.asarray(pool_ecfp[np.sort(a_ids)]) if len(a_ids) else None,
                      a_sim[np.argsort(a_ids, kind="stable")] if len(a_ids) else None))
    limit_child_threads()
    spectra_of, members, info = {}, {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(pcx["index_dir"], pcx["channel"])) as ex:
        for k, (qidx, keys, raw, ecfp, maccs, formulas, s_m2, s_g) in enumerate(ex.map(_window, tasks, chunksize=1), 1):
            r = by_qidx.loc[qidx]
            mol = Chem.MolFromSmiles(pool.output_smiles.iat[int(r.answer_pool_id)])
            target = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
            hit = [i for i, key in enumerate(keys) if key == target]
            spectra = []
            for row in np.asarray(cv_rows[r.query_id], np.int64):
                a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(precursor[row]), adduct[row], np.array(cond_all[row])))
            spectra_of[qidx] = spectra
            n = len(keys)
            rank_m2 = ranks(s_m2)
            rank_g = ranks(s_g) if s_g is not None else np.zeros(n, np.int64)
            ll = np.full(n, -np.inf)
            for a in range(0, n, 8192):   # the whole window through the MLP forward model
                x = torch.as_tensor(unpack_fingerprints(ecfp[a:a + 8192], maccs[a:a + 8192]), device=device).float()
                part = mlp.score_many([(x, formulas[a:a + 8192], spectra)])[0][0]
                ll[a:a + 8192] = np.where(np.isfinite(part), part, -np.inf)
            rank_full = ranks(ll)
            gate = rank_m2 <= GATE
            rank_gated = np.zeros(n, np.int64)
            rank_gated[gate] = ranks(ll[gate])
            keep = (rank_m2 <= 100) | ((rank_g > 0) & (rank_g <= 100)) | (rank_full <= args.k_max) | ((rank_gated > 0) & (rank_gated <= args.k_max))
            if hit:
                keep[hit[0]] = True   # the answer's record is needed for its key; its ranks decide whether a rule lists it
            idx = np.flatnonzero(keep)
            members[qidx] = pd.DataFrame({"raw": [raw[i] for i in idx], "m2": rank_m2[idx], "g": rank_g[idx], "full": rank_full[idx],
                                          "gated": rank_gated[idx], "is_target": [bool(hit) and i == hit[0] for i in idx]})
            info[qidx] = {"qidx": qidx, "band": r.band, "n_window": n, "found": bool(hit),
                          "run_rank_m2": int(r.answer_rank_m2), "run_rank_g": int(r.answer_rank_g), "run_rank_f": int(r.answer_rank_f),
                          "run_listed": int(r.answer_list_rank) > 0,
                          **({"rank_m2": int(rank_m2[hit[0]]), "rank_g": int(rank_g[hit[0]]), "rank_full": int(rank_full[hit[0]]),
                              "rank_gated": int(rank_gated[hit[0]])} if hit else {})}
            if k % 40 == 0 or k == len(tasks):
                print(f"windows {k}/{len(tasks)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        unique = sorted({s for m in members.values() for s in m.raw})
        print(f"pass 2 of {len(unique):,} distinct structures", flush=True)
        chunks = [unique[i:i + 100] for i in range(0, len(unique), 100)]
        records = {}
        for k, (chunk, recs) in enumerate(zip(chunks, ex.map(_records, chunks, chunksize=4)), 1):
            records.update(zip(chunk, recs))
            if k % 500 == 0 or k == len(chunks):
                print(f"pass 2 {k}/{len(chunks)} chunks; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    del mlp
    torch.cuda.empty_cache()
    gnn = ForwardScorer(*load_forward(GNN, device), device)
    rule_set = rules(args.k_max)
    out = []
    for k, (qidx, m) in enumerate(members.items(), 1):
        row = dict(info[qidx])
        answer_key = by_qidx.loc[qidx].official_key
        recs = [records[s] for s in m.raw]
        m = m.assign(status=[r["status"] for r in recs], key=[r["official_key"] for r in recs])
        ok = m.status.eq("ok").to_numpy() & np.array([key == answer_key or key not in pool_keys for key in m.key])
        m, recs = m[ok].reset_index(drop=True), [r for r, o in zip(recs, ok) if o]
        if len(m):
            m["g"] = m.g.where(m.g > 0, np.iinfo(np.int64).max)
            m["gated"] = m.gated.where(m.gated > 0, np.iinfo(np.int64).max)
            first = m.groupby("key", sort=False).m2.idxmin().to_numpy()            # one row per official key: its best-ranked member
            best = m.groupby("key", sort=False)[["m2", "g", "full", "gated"]].min()   # listed if any member is picked
            ll = np.full(len(first), FWD_LL_FLOOR)
            for a in range(0, len(first), 512):
                part = gnn.score_many([([recs[i]["graph"] for i in first[a:a + 512]], [recs[i]["formula"] for i in first[a:a + 512]],
                                        spectra_of[qidx])])[0][0]
                ll[a:a + 512] = np.where(np.isfinite(part), part, FWD_LL_FLOOR)
            keys = m.key.to_numpy()[first]
            target = np.flatnonzero(keys == answer_key)
            base = (best.m2.to_numpy() <= 100) | (best.g.to_numpy() <= 100)
            for name, (column, k_f) in rule_set.items():
                listed = base | (best[column].to_numpy() <= k_f)
                row[f"n|{name}"] = int(listed.sum())
                row[f"gnn|{name}"] = (1 + int((ll[listed] > ll[target[0]]).sum())) if len(target) and listed[target[0]] else 0
        out.append(row)
        if k % 40 == 0 or k == len(members):
            print(f"GNN {k}/{len(members)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = pd.DataFrame(out)
    probes = Path("runs/probes")
    probes.mkdir(parents=True, exist_ok=True)
    res.to_parquet(probes / "cascade_recall.parquet", index=False)
    f = res[res.found]
    lines = ["# Pass-1 cascade probe — fold 0, MLP forward over the whole PubChem window, GNN on the listed structures", "",
             f"{len(res):,} sampled queries with the answer in the window by the run's diagnostics ({PCX}); answer found again "
             f"{int(res.found.sum()):,}; s_m2 rank equal to the run's {float((f.rank_m2 == f.run_rank_m2).mean()):.3f}; gated forward rank "
             f"equal to the run's {float((f.rank_gated == f.run_rank_f).mean()):.3f}; listed by the run {float(f.run_listed.mean()):.3f}. "
             f"Window structures per query: median {res.n_window.median():.0f}. GNN columns: the answer's rank by the GNN forward "
             "log-likelihood alone among the listed official keys (unlisted counts as a miss).", ""]
    summary = {}
    for band in [*LABELS, "E"]:
        g = f[f.band == band]
        if not len(g):
            continue
        lines += [f"## {band} (n {len(g)}; in-window share {in_window.get(band, float('nan')):.3f}; median MLP rank of the answer: whole "
                  f"window {g.rank_full.median():.0f}, gated {g.rank_gated[g.rank_gated > 0].median():.0f}, "
                  f"outside the gate {float((g.rank_gated == 0).mean()):.3f})", "",
                  "| list rule | listed | median list length | GNN MRR@25 | top 1 | top 25 | top 100 | top 300 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in rule_set:
            rank = g[f"gnn|{name}"].fillna(0).to_numpy()
            rr = np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)
            cells = [float((rank > 0).mean()), float(g[f"n|{name}"].median()), float(rr.mean())] + [float(((rank > 0) & (rank <= t)).mean()) for t in (1, 25, 100, 300)]
            summary[(band, name)] = cells
            lines.append(f"| {name} | {cells[0]:.3f} | {cells[1]:.0f} | {cells[2]:.3f} | {cells[3]:.3f} | {cells[4]:.3f} | {cells[5]:.3f} | {cells[6]:.3f} |")
        lines.append("")
    lines += ["## Test-proxy weighted (band share × in-window share × the band's value; class-2 B queries)", "",
              "| list rule | listed | GNN MRR@25 | top 25 | top 300 |", "|---|---:|---:|---:|---:|"]
    for name in rule_set:
        total = [sum(proxy.get(b, 0.0) * in_window.get(b, 0.0) * summary[(b, name)][i] for b in LABELS if (b, name) in summary) for i in (0, 2, 4, 6)]
        lines.append(f"| {name} | {total[0]:.3f} | {total[1]:.3f} | {total[2]:.3f} | {total[3]:.3f} |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (probes / "cascade_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
