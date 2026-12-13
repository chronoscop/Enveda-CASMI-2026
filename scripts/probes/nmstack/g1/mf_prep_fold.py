"""FWDARCH / MassFormer step 1 (CPU): the GNN fold-0 model's training and dev spectra (runs/fwd_20261011T101809Z, built by
scripts/train_forward.py: annot_full_20261010T012540Z, m1_20261011T042236Z, fold 0, library_mask under both role seeds, pool
structure, explained >= .5, packable ion, vocabulary share >= .3, dev components out; dev = 5,000 rows of the dev components, rng 0),
rebuilt with the same code path; the rebuilt vocabulary must equal the GNN run's vocab.npz.
Writes <out>/prep.npz: per spectrum (train then dev) its annot index, library row, pool id, precursor m/z, peak CSR (mz, intensity
of the annotated peaks = curated peaks >= 1% of base, below precursor - .5), and the structures (pool ids) with their output_smiles.

    PYTHONPATH=/root/Enveda-CASMI-2026/src:/root/Enveda-CASMI-2026/scripts python mf_prep.py --out <dir>
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.assets import read_json  # noqa: E402
from casmi.chem.decompose import pack  # noqa: E402
from casmi.cv.design import library_mask  # noqa: E402
from casmi.models.forward import Vocabulary  # noqa: E402
from train_m2 import dev_components  # noqa: E402

GNN = None   # MFG1: the GNN fold-k run is an argument (--gnn); fold 0 was runs/fwd_20261011T101809Z
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gnn", required=True, help="the GNN fold-k forward run (runs/fwd_<UTC>) whose training rows are rebuilt")
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    global GNN
    GNN = ROOT / a.gnn
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(GNN / "config.json")
    assert cfg["fold"] == a.fold and cfg["encoder"] == "gnn"
    dirs = {k: Path(v) for k, v in read_json(ROOT / cfg["m1_run"] / "stage1.json")["dirs"].items()}
    annot = ROOT / cfg["annot"]
    spec = pd.read_parquet(annot / "spectra.parquet")
    peaks = dict(np.load(annot / "peaks.npz"))
    product = np.load(annot / "ann.npz")["product"]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash", "precursor_mz", "adduct"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    allowed = np.ones(len(meta), bool)
    for seed in (0, 1):
        keep, _ = library_mask(meta, structures, cfg["fold"], seed)
        allowed &= keep
    dev_flag = dev_components(meta, structures)
    rows = spec.row.to_numpy()
    ion = spec[[f"ion_{j}" for j in range(15)]].to_numpy(np.int64)
    ion_code = pack(ion)
    usable = allowed[rows] & (lib_pool[rows] >= 0) & (spec.explained.to_numpy() >= cfg["min_explained"]) & (ion_code >= 0)
    spec_of_ann = np.repeat(np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy()), np.diff(peaks["ann_start"]))
    train_spec = usable & ~dev_flag[rows]
    in_train = train_spec[spec_of_ann]
    weight = peaks["intensity"][np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))]
    loss_codes = ion_code[spec_of_ann] - product
    vocab = Vocabulary.build(product[in_train], loss_codes[in_train], weight[in_train], cfg["k"])
    v0 = np.load(GNN / "vocab.npz")
    if not (np.array_equal(vocab.product, v0["product"]) and np.array_equal(vocab.loss, v0["loss"])):
        raise SystemExit("the rebuilt vocabulary differs from the GNN fold-0 run's")
    ann_p = vocab.index(product, 0).astype(np.int32)
    ann_l = vocab.index(loss_codes, 1).astype(np.int32)
    whole = (product == ion_code[spec_of_ann]) | (ion_code[spec_of_ann] < 0)
    ann_p[whole], ann_l[whole] = -1, -1
    peak_has = np.zeros(len(peaks["intensity"]), bool)
    peak_of_ann = np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))
    peak_has[peak_of_ann[(ann_p >= 0) | (ann_l >= 0)]] = True
    spec_of_peak = np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy())
    share = np.bincount(spec_of_peak, weights=peaks["intensity"] * peak_has, minlength=len(spec))
    ok = share >= cfg["min_vocab_share"]
    train_idx = np.flatnonzero(train_spec & ok)
    dev_idx = np.flatnonzero(usable & dev_flag[rows] & ok)
    dev_idx = np.sort(np.random.default_rng(0).permutation(dev_idx)[:cfg["dev_max"]])
    log(f"train {len(train_idx):,} spectra ({len(np.unique(lib_pool[rows[train_idx]])):,} structures), dev {len(dev_idx):,}; "
        f"vocabulary {vocab.n_product:,} + {len(vocab.loss):,} (= the GNN fold-0 run's)")
    del product, loss_codes, spec_of_ann, weight, peak_of_ann, ann_p, ann_l
    idx = np.concatenate([train_idx, dev_idx])
    n_train = len(train_idx)
    lib_row = rows[idx]
    pid = lib_pool[lib_row]
    starts = spec.peak_start.to_numpy()[idx]
    counts = spec.n_peaks.to_numpy()[idx]
    sel = np.repeat(starts, counts) + (np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts))
    pk_mz = peaks["mz"][sel].astype(np.float32)
    pk_int = peaks["intensity"][sel].astype(np.float32)
    pk_off = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    prec = meta.precursor_mz.to_numpy()[lib_row].astype(np.float64)
    used = np.unique(pid)
    smiles = pool.output_smiles.to_numpy(object)[used]
    # leakage check: no training / dev structure may be a fold-0 held-out structure (library_mask already excludes them)
    np.savez(out / "prep.npz", annot_idx=idx, n_train=n_train, lib_row=lib_row, pool_id=pid, prec_mz=prec, pk_off=pk_off,
             pk_mz=pk_mz, pk_int=pk_int, struct_pool_id=used, struct_smiles=np.asarray(smiles, dtype=str))
    maxmz = np.maximum.reduceat(pk_mz, pk_off[:-1]) if len(pk_mz) else np.zeros(0)
    stats = {"n_train": int(n_train), "n_dev": int(len(dev_idx)), "n_structures": int(len(used)),
             "n_train_structures": int(len(np.unique(pid[:n_train]))),
             "prec_mz_quantiles": {str(q): float(np.quantile(prec, q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
             "max_peak_mz_quantiles": {str(q): float(np.quantile(maxmz, q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
             "share_prec_ge_1000": float((prec >= 1000).mean()), "share_prec_ge_1500": float((prec >= 1500).mean()),
             "peaks": int(len(pk_mz))}
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps(stats))


if __name__ == "__main__":
    main()
