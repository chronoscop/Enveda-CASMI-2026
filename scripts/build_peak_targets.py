#!/usr/bin/env python
"""Per-peak fragment-formula targets for the transformer's auxiliary head (TrainParams.peak_aux_weight).

    python scripts/build_peak_targets.py --vocab runs/fwd_<UTC> [--max-peaks 64] [--floor 0.01]

For every library row, the peak slots the transformer sees (models/transformer.peak_arrays with the same
max_peaks and floor: the most intense peaks above the floor, in m/z order) are decomposed into sub-formulas of
the row's precursor ion (structure formula from the pool under the row's adduct; monomer adducts only) at
10 ppm / 2 mDa (chem/decompose.py). A slot's class is the vocabulary index of its closest explanation among the
product-ion formulas of a forward-model vocabulary (vocab.npz of a train_forward.py run), else n_product + the index of
its neutral loss among the vocabulary's losses, else -1 (no explanation, not in the vocabulary, the precursor itself,
dimer or unparseable rows). Labels come from the row's own
structure: training targets only (the model never sees them at inference).
Outputs runs/peaktargets_<UTC>/: targets.npy (int16 [n_rows, max_peaks]), meta.json (classes, coverage).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.structures import limit_child_threads

M1_RUN = "runs/m1_20261008T190411Z"
_W = {}


def _init(mz_path, product_codes, loss_codes):
    _W["mz"] = np.load(mz_path, mmap_mode="r")
    _W["codes"] = np.asarray(product_codes, np.int64)
    _W["loss"] = np.asarray(loss_codes, np.int64)


def _lookup(table, codes):
    pos = np.clip(np.searchsorted(table, codes), 0, len(table) - 1)
    return pos, table[pos] == codes


def _chunk(task):
    from casmi.chem.decompose import decompose_peaks, pack, precursor_ion
    start, rows, counts, formulas, adducts = task
    out = np.full((len(rows), _W["mz"].shape[1]), -1, np.int16)
    codes = _W["codes"]
    for i, (row, n, formula, adduct) in enumerate(zip(rows, counts, formulas, adducts)):
        if n <= 0 or not isinstance(formula, str):
            continue
        parsed = precursor_ion(formula, adduct)
        if parsed is None:
            continue
        ion, z = parsed
        mz = np.asarray(_W["mz"][row, :n], np.float64)
        peak, counts_f, err, _ = decompose_peaks(mz, ion, z, 10.0, 0.002, max_hits=32)
        if not len(peak):
            continue
        order = np.lexsort((np.abs(err), peak))
        first = order[np.r_[True, peak[order][1:] != peak[order][:-1]]]
        best = pack(counts_f[first])
        ion_code = pack(ion)
        ok = (best >= 0) & (best != ion_code) & (ion_code >= 0)
        pos_p, hit_p = _lookup(codes, best)                       # class: the fragment formula ...
        pos_l, hit_l = _lookup(_W["loss"], ion_code - best)       # ... or else its neutral loss
        cls = np.where(hit_p, pos_p, np.where(hit_l, len(codes) + pos_l, -1))
        cls = np.where(ok, cls, -1)
        out[i, peak[first]] = cls.astype(np.int16)
    return start, out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab", required=True, help="train_forward.py run whose vocab.npz products are the classes")
    parser.add_argument("--max-peaks", type=int, default=64)
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--chunk", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0, help="first N library rows only (smoke test)")
    args = parser.parse_args()
    started = time.monotonic()
    from casmi.models.transformer import peak_arrays
    out = paths.new_run_dir("peaktargets")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    vocab = np.load(Path(args.vocab) / "vocab.npz")
    product, loss = np.sort(vocab["product"]), np.sort(vocab["loss"])
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct", "adduct_n"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula"]).drop_duplicates("official_key")
    formula = pool.set_index("official_key").formula.reindex(meta.official_key).to_numpy()
    formula = np.where(meta.adduct_n.to_numpy() == 1, formula, None)
    mz, _, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                               np.load(dirs["library"] / "offsets.npy"), args.max_peaks, args.floor)
    np.save(out / "_slots_mz.npy", mz)
    del mz
    n = min(len(meta), args.max_rows) if args.max_rows else len(meta)
    tasks = [(s, np.arange(s, min(s + args.chunk, n)), count[s:s + args.chunk].astype(np.int64), formula[s:s + args.chunk].tolist(),
              meta.adduct.to_numpy()[s:s + args.chunk].tolist()) for s in range(0, n, args.chunk)]
    targets = np.full((n, args.max_peaks), -1, np.int16)
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 1), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init, initargs=(str(out / "_slots_mz.npy"), product, loss)) as ex:
        for k, (s, block) in enumerate(ex.map(_chunk, tasks), 1):
            targets[s:s + len(block)] = block
            if k % 20 == 0 or k == len(tasks):
                print(f"chunk {k}/{len(tasks)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    (out / "_slots_mz.npy").unlink()
    np.save(out / "targets.npy", targets)
    slots = int(count[:n].astype(np.int64).sum())
    labelled = int((targets >= 0).sum())
    stats = {"rows": n, "slots": slots, "labelled_slots": labelled, "labelled_share": round(labelled / max(slots, 1), 4),
             "rows_with_labels": int(((targets >= 0).any(axis=1)).sum()), "classes": int(len(product) + len(loss)),
             "product_classes": int(len(product)), "loss_slots": int((targets >= len(product)).sum())}
    write_json_atomic(out / "meta.json", {**vars(args), **stats, "library": str(dirs["library"]), **run_cv.git_state()})
    print(stats, f"total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
