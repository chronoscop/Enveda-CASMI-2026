#!/usr/bin/env python
"""Score a GLACIER probe (scripts/probes/glacier_inputs.py) with a GLACIER checkpoint. Runs in the ms-pred environment
(coleygroup/ms-pred, MIT; not the casmi venv):

    /root/ext/ms-pred/.venv/bin/python scripts/glacier/score_probe.py runs/glprobe_<UTC> \
        --checkpoint /root/ext/weights/glacier_msg/x/best.ckpt [--workers 4] [--max-queries 0]

Each candidate gets GLACIER's predicted spectrum (top --sparse-k fragments) for every condition (adduct, collision
energy, instrument) of its query's positive-mode spectra with an adduct GLACIER knows; timsTOF and Q-TOF map to its
QTOF embedding, Orbitrap to Orbitrap, others to Unknown; a missing collision energy becomes 40 eV. Similarities to each
spectrum, as ms-pred's retrieval (0.1 Da bins up to 1,500, square-root intensities): entropy similarity 1 - (2 H(m) -
H(p) - H(q)) / ln 4 and cosine, with and without the precursor region (peaks above precursor m/z - 1 dropped from both),
averaged over the query's scored spectra. Output scores.parquet (qidx, pc_id, gl_ent, gl_cos, gl_ent_np, gl_cos_np, n_spec).
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from rdkit import Chem

from ms_pred.common import chem_utils
from ms_pred.glacier import dataset as glacier_dataset
from ms_pred.glacier.joint_model import JointModel
from ms_pred.glacier.predict_smis_joint import GraphormerFeatDataset, collate_predict, _batch_to_device

BIN, UPPER = 0.1, 1500.0
INSTRUMENT = {"timstof": "QTOF", "qtof": "QTOF", "orbitrap_ft": "Orbitrap"}


def canonical(smi):
    """ms-pred's prepare_entry filter: parseable, known elements, at most 100 heavy atoms."""
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None or any(a.GetAtomicNum() not in chem_utils.VALID_ATOM_NUM for a in mol.GetAtoms()):
        return None
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol) if mol.GetNumAtoms() <= 100 else None


def binned(mz, inten, limit):
    """{bin: summed sqrt intensity} normalized to sum 1, peaks below limit only."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    keep = (mz < limit) & (inten > 0) & (mz < UPPER)
    if not keep.any():
        return None
    b = np.floor(mz[keep] / BIN).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    v = np.bincount(inv, weights=np.sqrt(inten[keep]))
    return u, v / v.sum()


def similarities(p, q):
    """(entropy similarity, cosine) of two binned spectra."""
    if p is None or q is None:
        return np.nan, np.nan
    keys = np.union1d(p[0], q[0])
    pv = np.zeros(len(keys)); pv[np.searchsorted(keys, p[0])] = p[1]
    qv = np.zeros(len(keys)); qv[np.searchsorted(keys, q[0])] = q[1]
    h = lambda x: -np.sum(x[x > 0] * np.log(x[x > 0]))  # noqa: E731
    ent = 1.0 - (2 * h((pv + qv) / 2) - h(pv) - h(qv)) / math.log(4)
    cos = float(pv @ qv / (np.linalg.norm(pv) * np.linalg.norm(qv) + 1e-12))
    return float(ent), cos


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probe")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sparse-k", type=int, default=100)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--cache", type=int, default=64,
                        help="featurized molecules kept per loader worker (entries are sorted, so a molecule's conditions are adjacent)")
    args = parser.parse_args()
    started = time.monotonic()
    probe = Path(args.probe)
    queries = pd.read_parquet(probe / "queries.parquet")
    if args.max_queries:
        queries = queries.groupby(["band", "in_msg"], group_keys=False).head(max(1, args.max_queries // 6))
    cand = pd.read_parquet(probe / "candidates.parquet", columns=["qidx", "pc_id", "smiles"])
    cand = cand[cand.qidx.isin(queries.qidx)]
    spectra = pd.read_parquet(probe / "spectra.parquet")
    spectra = spectra[spectra.qidx.isin(queries.qidx) & spectra["mode"].eq("positive") & spectra.adduct.isin(chem_utils.ion2onehot_pos)]
    spectra = spectra.assign(ce=spectra.ce.fillna(40.0), instrument=spectra.instrument.map(INSTRUMENT).fillna("Unknown"))
    conditions = spectra.groupby("qidx")[["adduct", "ce", "instrument"]].apply(lambda g: sorted(set(map(tuple, g.to_numpy()))))
    canon = {s: canonical(s) for s in cand.smiles.unique()}
    entries = []
    for r in cand.itertuples(index=False):
        smi = canon.get(r.smiles)
        if smi is None or r.qidx not in conditions.index:
            continue
        for adduct, ce, instrument in conditions[r.qidx]:
            entries.append((smi, f"{r.qidx}|{r.pc_id}|{adduct}|{ce}|{instrument}", float(ce), adduct, instrument, ""))
    print(f"{len(queries)} queries, {len(cand):,} candidates ({sum(v is None for v in canon.values())} SMILES rejected), "
          f"{len(spectra):,} scorable spectra, {len(entries):,} prediction entries", flush=True)
    model = JointModel.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.eval()
    model.freeze()
    device = torch.device("cuda")
    model = model.to(device)
    tree = glacier_dataset.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer",
                                         embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
    data = GraphormerFeatDataset(entries, tree_processor=tree, sort_for_batching=True,
                                 feat_cache_size=args.cache)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_predict, num_workers=args.workers,
                        **({"multiprocessing_context": "fork", "prefetch_factor": 4} if args.workers else {}))
    preds = {}
    t = time.monotonic()
    with torch.inference_mode():
        for k, batch in enumerate(loader):
            batch = _batch_to_device(batch, device)
            res = model.predict_inten_frag_batch_sparse(batch, args.sparse_k)
            masses, intens, counts = res["masses"], res["intens"], res["counts"]
            masses = masses.cpu().numpy() if torch.is_tensor(masses) else np.asarray(masses)
            intens = intens.cpu().numpy() if torch.is_tensor(intens) else np.asarray(intens)
            for i, name in enumerate(batch["pred_names"]):
                c = int(counts[i])
                preds[name] = (masses[i, :c], intens[i, :c])
            if k % 50 == 0:
                print(f"batch {k}/{len(loader)}; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    print(f"{len(preds):,} predictions in {(time.monotonic() - t) / 60:.1f} min "
          f"({len(preds) / max(time.monotonic() - t, 1e-9):.1f} entries/s)", flush=True)
    rows = []
    by_q = dict(tuple(spectra.groupby("qidx")))
    for qidx, g in cand.groupby("qidx"):
        spec = by_q.get(qidx)
        if spec is None:
            continue
        obs = [(binned(s.mz, s.intensity, np.inf), binned(s.mz, s.intensity, s.precursor_mz - 1.0), s.adduct, s.ce, s.instrument,
                s.precursor_mz) for s in spec.itertuples(index=False)]
        for r in g.itertuples(index=False):
            vals = []
            for full, nopre, adduct, ce, instrument, prec in obs:
                pr = preds.get(f"{qidx}|{r.pc_id}|{adduct}|{ce}|{instrument}")
                if pr is None:
                    continue
                e1, c1 = similarities(binned(pr[0], pr[1], np.inf), full)
                e2, c2 = similarities(binned(pr[0], pr[1], prec - 1.0), nopre)
                vals.append((e1, c1, e2, c2))
            if vals:
                v = np.nanmean(np.array(vals, np.float64), axis=0)
                rows.append({"qidx": qidx, "pc_id": r.pc_id, "gl_ent": v[0], "gl_cos": v[1], "gl_ent_np": v[2], "gl_cos_np": v[3],
                             "n_spec": len(vals)})
    scores = pd.DataFrame(rows)
    scores.to_parquet(probe / "scores.parquet", index=False)
    print(f"{len(scores):,} candidate scores; total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
