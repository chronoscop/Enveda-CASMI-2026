#!/usr/bin/env python
"""Score a probe (scripts/probes/glacier_top40.py inputs) with ICEBERG (MassSpecGym-trained gen + intensity models, coleygroup/
ms-pred, MIT; host-approved, no NIST lineage). Runs in the ms-pred environment (not the casmi venv):

    /root/ext/ms-pred/.venv/bin/python scripts/iceberg/score_probe.py runs/glprobe40_<UTC> \
        --gen /root/ext/weights/iceberg_msg_all/x/gen/best.ckpt --inten /root/ext/weights/iceberg_msg_all/x/inten_contr/best.ckpt

As scripts/glacier/score_probe.py: each candidate gets ICEBERG's predicted spectrum for every condition (adduct, collision
energy, instrument, precursor m/z) of its query's positive-mode spectra with an adduct ICEBERG knows (timsTOF and Q-TOF ->
QTOF, Orbitrap -> Orbitrap, others -> Unknown; a missing collision energy -> 40 eV), and its entropy similarity and cosine
to each spectrum (0.1 Da bins up to 1,500, square-root intensities), with and without the precursor region, averaged over
the query's scored spectra. Output <probe>/scores_iceberg.parquet (qidx, pc_id, ic_ent, ic_cos, ic_ent_np, ic_cos_np, n_spec).
"""
import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

import ms_pred.common as common
from ms_pred.iceberg import gen_model, inten_model, joint_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "glacier"))
from score_probe import binned, similarities  # noqa: E402  (the GLACIER probe's spectrum similarity, same bins)

INSTRUMENT = {"timstof": "QTOF", "qtof": "QTOF", "orbitrap_ft": "Orbitrap"}


def canonical(smi):
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None or any(a.GetSymbol() not in common.VALID_ELEMENTS for a in mol.GetAtoms()):
        return None
    out = Chem.MolToSmiles(mol)
    return out if "." not in out and mol.GetNumHeavyAtoms() <= 100 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probe")
    parser.add_argument("--gen", required=True)
    parser.add_argument("--inten", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-candidates", type=int, default=0, help="smoke test")
    args = parser.parse_args()
    started = time.monotonic()
    probe = Path(args.probe)
    cand = pd.read_parquet(probe / "candidates.parquet", columns=["qidx", "pc_id", "smiles"])
    if args.max_candidates:
        cand = cand.head(args.max_candidates)
    spectra = pd.read_parquet(probe / "spectra.parquet")
    spectra = spectra[spectra.qidx.isin(cand.qidx) & spectra["mode"].eq("positive") & spectra.adduct.isin(common.ion2onehot_pos)]
    spectra = spectra.assign(ce=spectra.ce.fillna(40.0), instrument=spectra.instrument.map(INSTRUMENT).fillna("Unknown"))
    conditions = spectra.groupby("qidx")[["adduct", "ce", "instrument", "precursor_mz"]].apply(
        lambda g: sorted(set((a, float(c), i, round(float(p), 4)) for a, c, i, p in g.to_numpy())))
    canon = {s: canonical(s) for s in cand.smiles.unique()}
    entries = []
    for r in cand.itertuples(index=False):
        smi = canon.get(r.smiles)
        if smi is None or r.qidx not in conditions.index:
            continue
        for adduct, ce, instrument, prec in conditions[r.qidx]:
            entries.append((smi, f"{r.qidx}|{r.pc_id}|{adduct}|{ce}|{instrument}|{prec}", ce, adduct, instrument, prec))
    entries.sort(key=lambda e: e[0])   # a molecule's conditions next to each other
    print(f"{cand.qidx.nunique():,} queries, {len(cand):,} candidates ({sum(v is None for v in canon.values())} SMILES rejected), "
          f"{len(spectra):,} scorable spectra, {len(entries):,} prediction entries", flush=True)
    device = torch.device("cuda")
    import pathlib
    torch.serialization.add_safe_globals([pathlib.PosixPath])   # the released checkpoints keep paths in their hyperparameters
    model = joint_model.JointModel(gen_model_obj=gen_model.FragGNN.load_from_checkpoint(args.gen, map_location="cpu"),
                                   inten_model_obj=inten_model.IntenGNN.load_from_checkpoint(args.inten, map_location="cpu"))
    model.eval()
    model.freeze()
    model = model.to(device)
    preds = {}
    t = time.monotonic()
    n_batches = math.ceil(len(entries) / args.batch_size)
    with torch.inference_mode():
        for k in range(n_batches):
            batch = entries[k * args.batch_size:(k + 1) * args.batch_size]
            smis, names, ces, adducts, instruments, precs = map(list, zip(*batch))
            try:
                out = model.predict_mol(smis, precursor_mz=precs, collision_eng=ces, adduct=adducts, instrument=instruments,
                                        threshold=0.0, device=device, max_nodes=100, adduct_shift=False, canonical_root_smi=True,
                                        binned_out=False)
            except Exception as exc:   # noqa: BLE001  (one odd molecule must not stop the probe)
                print(f"batch {k} failed ({type(exc).__name__}: {exc}); skipped", flush=True)
                continue
            for name, spec in zip(names, out["spec"]):
                s = spec.cpu().numpy() if torch.is_tensor(spec) else np.asarray(spec)
                preds[name] = (s[:, 0], s[:, 1]) if len(s) else (np.empty(0), np.empty(0))
            if k % 100 == 0:
                print(f"batch {k}/{n_batches}; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    by_q = dict(tuple(spectra.groupby("qidx")))
    rows = []
    for qidx, g in cand.groupby("qidx"):
        spec = by_q.get(qidx)
        if spec is None:
            continue
        obs = [(binned(s.mz, s.intensity, np.inf), binned(s.mz, s.intensity, s.precursor_mz - 1.0), s.adduct, float(s.ce), s.instrument,
                round(float(s.precursor_mz), 4)) for s in spec.itertuples(index=False)]
        for r in g.itertuples(index=False):
            vals = []
            for full, nopre, adduct, ce, instrument, prec in obs:
                pr = preds.get(f"{qidx}|{r.pc_id}|{adduct}|{ce}|{instrument}|{prec}")
                if pr is None or not len(pr[0]):
                    continue
                vals.append(similarities(binned(pr[0], pr[1], np.inf), full) + similarities(binned(pr[0], pr[1], prec - 1.0), nopre))
            if vals:
                v = np.nanmean(np.array(vals, np.float64), axis=0)
                rows.append({"qidx": qidx, "pc_id": r.pc_id, "ic_ent": v[0], "ic_cos": v[1], "ic_ent_np": v[2], "ic_cos_np": v[3],
                             "n_spec": len(vals)})
    out = pd.DataFrame(rows)
    out.to_parquet(probe / ("scores_iceberg.parquet" if not args.max_candidates else "scores_iceberg_smoke.parquet"), index=False)
    print(f"{len(out):,} scored candidates; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
