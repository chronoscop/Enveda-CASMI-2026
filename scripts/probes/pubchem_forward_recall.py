#!/usr/bin/env python
"""Probe: would ranking the whole PubChem window with the forward model (in pass 1) raise the answer's recall?

    python scripts/probes/pubchem_forward_recall.py runs/fwd_<UTC> [--per-band 120] [--workers 6]

The PubChem list of a query is the union of the top k_m2 window structures by s_m2 and the top k_g by s_g (pass 1 of
retrieval/pubchem_channel.py); for obscure answers (maxT < 0.5) only 30-53% get onto it. Here, for B queries of the
forward model's held-out fold in the PubChem CV run (runs/pcx_20261009T151827Z, M2 = M5 base) whose answer is among
the window's structures (answer_rank_m2 > 0), sampled per answer-density band, every distinct structure of the window
(pass 1's stereo-free SMILES deduplication, Morgan bits of the raw SMILES) also gets MACCS keys and an RDKit formula of
the raw structure (no tautomer canonicalization: what a pass-1 screen could afford) and forward-model scores (ll and
matched cosine, models.forward.ForwardScorer, averaged over the bundle's spectra). The answer is the structure whose
stereo-free SMILES equals the answer's (pass 1's diagnostic rule). s_m2 is recomputed and its answer rank checked
against the run's answer_rank_m2; s_g ranks are taken from the run (answer_rank_g).
Reported per band: median answer rank by s_m2 / ll / cos / z(s_m2)+z(ll); recall of the current rule (top 100 s_m2 ∪
top 100 s_g), of the same budget given to s_m2 (top 200 s_m2 ∪ top 100 s_g), and of the current rule plus the top k_f
by ll or by z(s_m2)+z(ll); and the same recalls weighted by the test-proxy band shares (scripts/loss_by_density.py) and
multiplied by the band's in-window share (all fold queries).
Outputs <fwd_run>/probe_pubchem_recall.{parquet,md}.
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

PCX = "runs/pcx_20261009T151827Z"
M1_RUN = "runs/m1_20261008T190411Z"
BANDS = [0.0, 0.4, 0.5, 0.6, 0.7, 1.01]
LABELS = ["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">=0.7"]
TEST_PROXY_SHARE = {"<0.4": 0.246, "0.4-0.5": 0.204, "0.5-0.6": 0.188, "0.6-0.7": 0.140, ">=0.7": 0.222}
_W = {}


def _init(index_dir, channel_config):
    from casmi.chem.pubchem_reader import PubChemBlocks
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    _W["channel"] = PubChemChannel(PubChemBlocks(index_dir), **channel_config)


def _window(task):
    """Distinct structures of one query's window in input order: stereo-free SMILES, packed Morgan bits (raw SMILES,
    as pass 1), packed MACCS and RDKit formula of the raw structure."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from casmi.chem.structures import _maccs_bytes
    from casmi.retrieval.pubchem_channel import _FAST
    qidx, masses = task
    channel = _W["channel"]
    rows, _ = channel.window(masses)
    keys, ecfp, maccs, formulas, seen = [], [], [], [], set()
    for s in channel.index.smiles(rows):
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        ecfp.append(np.packbits(_FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little"))
        maccs.append(np.frombuffer(_maccs_bytes(mol), np.uint8))
        formulas.append(rdMolDescriptors.CalcMolFormula(mol))
    n = len(keys)
    return (qidx, keys, np.stack(ecfp) if n else np.zeros((0, N_ECFP // 8), np.uint8),
            np.stack(maccs) if n else np.zeros((0, 21), np.uint8), formulas)


def rank_of(scores, answer):
    """1-based rank of the answer, ties broken by input order (pass 1's rule)."""
    return int((scores > scores[answer]).sum() + (scores[:answer] == scores[answer]).sum()) + 1


def z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fwd_run")
    parser.add_argument("--per-band", type=int, default=120)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    fwd = Path(args.fwd_run)
    config = read_json(fwd / "config.json")
    fold = int(config["fold"])
    model, vocab = load_forward(fwd, device)
    if model.encoder_kind != "mlp":
        raise SystemExit("MLP forward models only (fingerprint inputs)")
    scorer = ForwardScorer(model, vocab, device)
    pcx = read_json(Path(PCX) / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(config["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    m1q = pd.read_parquet(Path(M1_RUN) / "queries.parquet", columns=["qidx"]).sort_values("qidx").reset_index(drop=True)
    logits = np.load(Path(PCX) / "logits.npy")
    assert len(logits) == len(m1q) and (m1q.qidx.to_numpy() == np.arange(len(m1q))).all()
    pool_smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx").maxT
    q = pd.read_parquet(Path(PCX) / "queries.parquet")
    q = q[q.view.eq("B") & q.fold.eq(fold)].copy()
    q["band"] = pd.cut(density.reindex(q.qidx).to_numpy(), BANDS, right=False, labels=LABELS)
    in_window = q.groupby("band", observed=True).answer_rank_m2.apply(lambda r: float((r > 0).mean()))
    eligible = q[q.answer_rank_m2 > 0]
    sample = eligible.groupby("band", observed=True, group_keys=False)[eligible.columns].apply(
        lambda g: g.sample(min(args.per_band, len(g)), random_state=0)).sort_values("mass")
    print(f"fold {fold}: {len(sample):,} queries {sample.band.value_counts().sort_index().to_dict()}; "
          f"in-window share {in_window.round(3).to_dict()}", flush=True)
    from rdkit import Chem
    by_qidx = sample.set_index("qidx")
    tasks = []
    for r in sample.itertuples(index=False):
        rows = np.asarray(cv_rows[r.query_id], np.int64)
        tasks.append((int(r.qidx), [neutral_mass(precursor[i], adduct[i])[0] for i in rows]))
    limit_child_threads()
    out = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 1),
                                                mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(pcx["index_dir"], pcx["channel"])) as ex:
        for k, (qidx, keys, ecfp, maccs, formulas) in enumerate(ex.map(_window, tasks, chunksize=1), 1):
            r = by_qidx.loc[qidx]
            mol = Chem.MolFromSmiles(pool_smiles[int(r.answer_pool_id)])
            target = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
            hit = [i for i, key in enumerate(keys) if key == target]
            if not hit:
                out.append({"qidx": qidx, "band": r.band, "n": len(keys), "found": False})
                continue
            answer = hit[0]
            bits = np.unpackbits(ecfp, axis=1, bitorder="little")[:, :N_ECFP].astype(bool)
            s_m2 = np.array([logits[qidx][:N_ECFP][b].sum() for b in bits], np.float32)
            spectra = []
            for row in np.asarray(cv_rows[r.query_id], np.int64):
                a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(precursor[row]), adduct[row], cond_all[row]))
            x = torch.as_tensor(unpack_fingerprints(ecfp, maccs), device=device).float()
            ll, cos = scorer.score_many([(x, formulas, spectra)])[0]
            ll = np.where(np.isfinite(ll), ll, FWD_LL_FLOOR).astype(np.float64)
            cos = np.where(np.isfinite(cos), cos, 0.0).astype(np.float64)
            out.append({"qidx": qidx, "band": r.band, "n": len(keys), "found": True, "answer_formula_ok": bool(np.isfinite(ll[answer]) and ll[answer] > FWD_LL_FLOOR),
                        "rank_m2": rank_of(s_m2, answer), "run_rank_m2": int(r.answer_rank_m2), "rank_g": int(r.answer_rank_g),
                        "rank_ll": rank_of(ll, answer), "rank_cos": rank_of(cos, answer),
                        "rank_m2ll": rank_of(z(s_m2.astype(np.float64)) + z(ll), answer),
                        "listed": int(r.answer_list_rank) > 0})
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = pd.DataFrame(out)
    res.to_parquet(fwd / "probe_pubchem_recall.parquet")
    f = res[res.found].copy()
    g_in = (f.rank_g > 0) & (f.rank_g <= 100)
    rules = {"now (m2≤100 ∪ g≤100)": (f.rank_m2 <= 100) | g_in,
             "m2≤200 ∪ g≤100": (f.rank_m2 <= 200) | g_in,
             "m2≤300 ∪ g≤100": (f.rank_m2 <= 300) | g_in}
    for kf in (50, 100, 200):
        rules[f"now ∪ ll≤{kf}"] = (f.rank_m2 <= 100) | g_in | (f.rank_ll <= kf)
        rules[f"now ∪ z≤{kf}"] = (f.rank_m2 <= 100) | g_in | (f.rank_m2ll <= kf)
    lines = [f"# PubChem pass-1 recall with the forward model — {fwd.name} (fold {fold}, MLP)", "",
             f"{len(res):,} sampled B queries with the answer among the window's structures by the run's diagnostics; "
             f"answer found again by stereo-free SMILES: {int(res.found.sum()):,}; s_m2 rank equal to the run's: "
             f"{float((f.rank_m2 == f.run_rank_m2).mean()):.3f}; answer formula scorable: {float(f.answer_formula_ok.mean()):.3f}. "
             f"Window structures per query: median {res.n.median():.0f}.", "",
             "| band | n | in-window share (fold) | median rank s_m2 | ll | cos | z = z(m2)+z(ll) | " + " | ".join(rules) + " |",
             "|---|---:|---:|---:|---:|---:|---:|" + "---:|" * len(rules)]
    weighted = {name: 0.0 for name in rules}
    for band in LABELS:
        m = (f.band == band).to_numpy()
        if not m.any():
            continue
        cells = [band, f"{int(m.sum())}", f"{in_window.get(band, float('nan')):.3f}"]
        cells += [f"{f[c][m].median():.0f}" for c in ("rank_m2", "rank_ll", "rank_cos", "rank_m2ll")]
        for name, sel in rules.items():
            share = float(sel[m].mean())
            weighted[name] += TEST_PROXY_SHARE[band] * in_window.get(band, 0.0) * share
            cells.append(f"{share:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Test-proxy weighted recall (band share × in-window share × selected share; the run's current rule should "
              "match loss_by_density's pc_recall up to pass-2 losses):", ""]
    lines += [f"- {name}: {value:.3f}" for name, value in weighted.items()]
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (fwd / "probe_pubchem_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
