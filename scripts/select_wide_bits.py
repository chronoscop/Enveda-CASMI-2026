#!/usr/bin/env python
"""Model C's target bits: which raw wide-fingerprint bits a C model predicts, chosen on that model's own training structures.

    python scripts/select_wide_bits.py --wide runs/widefp_<UTC> --m1-run runs/m1_<UTC> --base-run runs/m2_<UTC> --fold 0   # ... --fold 4
    python scripts/select_wide_bits.py --wide runs/widefp_<UTC> --m1-run runs/m1_<UTC> --base-run runs/m2_<UTC> --final

Rule: keep the raw bits (casmi.chem.wide_fp layout, 16,551 positions) whose frequency over the unique structures of the model's
training rows lies in [0.005, 0.995]. Bits that are almost always off or almost always on in training carry next to no information
for telling candidates apart and only widen the output layer; the thresholds are fixed, not tuned, and the rule sees training
structures only: never a CV query's answer of the model's own fold, never a test structure. The training rows are those of
scripts/train_c.py for the same model (train_m2.fold_rows: fold k's model uses the rows usable in fold k under both role seeds;
the final model every usable row; in both, rows of the nested dev components are left out).

Writes, in the --wide directory: selection<tag>.json (rule, counts per family), selected<tag>.npy (int64 raw positions, ascending)
and pool_sel<tag>.npy (the pool's selected bits, little-endian packed, one row per pool id), with tag "" for fold 0, "_f<k>" for
fold k >= 1 and "_final" for the final model. scripts/train_c.py copies the first two into its run directory.
"""
import argparse
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":   # thread defaults of a run; an import leaves the environment alone
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "2")

import numpy as np  # noqa: E402

from casmi.chem.wide_fp import BLOCKS, N_RAW  # noqa: E402
from train_c import fold_data, selection_tag  # noqa: E402

LO, HI = 0.005, 0.995


def freq_of(raw, ids, chunk=50_000):
    """Frequency of every raw bit over the rows `ids` of a packed raw array."""
    counts = np.zeros(N_RAW, np.int64)
    ids = np.sort(ids)
    for s in range(0, len(ids), chunk):
        counts += np.unpackbits(np.asarray(raw[ids[s:s + chunk]]), axis=1, bitorder="little")[:, :N_RAW].sum(axis=0, dtype=np.int64)
    return counts / max(len(ids), 1)


def write_selected_rows(raw, sel, path, chunk=50_000):
    """The selected bits of every row of a packed raw array, little-endian packed, written atomically to path."""
    n_bytes = (len(sel) + 7) // 8
    tmp = path.with_name(path.stem + ".tmp.npy")
    target = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(raw), n_bytes))
    for s in range(0, len(raw), chunk):
        bits = np.unpackbits(np.asarray(raw[s:s + chunk]), axis=1, bitorder="little")[:, :N_RAW]
        target[s:s + chunk] = np.packbits(bits[:, sel], axis=1, bitorder="little")
    target.flush()
    del target
    os.replace(tmp, path)
    return n_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wide", required=True, help="scripts/wide_fingerprints.py output (pool_raw.npy, pool_ids.npy, pool_ok.npy)")
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--base-run", required=True, help="the production M2 run: binned features (usable rows) and its fold row counts")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--fold", type=int, choices=range(5), help="the CV fold whose model the bits are for")
    which.add_argument("--final", action="store_true", help="the final model (all folds)")
    args = parser.parse_args()
    started = time.monotonic()
    wide = Path(args.wide)
    fold = None if args.final else args.fold
    tag = selection_tag(fold)
    raw = np.load(wide / "pool_raw.npy", mmap_mode="r")
    if not (np.load(wide / "pool_ids.npy") == np.arange(len(raw))).all() or not np.load(wide / "pool_ok.npy").all():
        raise SystemExit("pool_raw.npy is not the whole pool in id order with every row ok")
    data = fold_data(args.m1_run, args.base_run, fold)
    lib_pool, usable, dev_flag, train_rows = data["lib_pool"], data["usable"], data["dev_flag"], data["train_rows"]
    train_structures = np.unique(lib_pool[train_rows])
    all_lib = np.unique(lib_pool[lib_pool >= 0])
    freq = freq_of(raw, train_structures)
    sel = np.flatnonzero((freq >= LO) & (freq <= HI))
    start = np.cumsum([0] + [n for _, n in BLOCKS])
    family = {name: int(((sel >= start[i]) & (sel < start[i + 1])).sum()) for i, (name, _) in enumerate(BLOCKS)}
    if fold is None:
        rule = (f"frequency in [{LO}, {HI}] over the {len(train_structures):,} unique structures of the final model's training rows "
                "(all usable rows outside the dev components; no CV mask)")
    else:
        rule = f"frequency in [{LO}, {HI}] over the {len(train_structures):,} unique structures of the fold-{fold} model's training rows"
    info = {"rule": rule, "n_bits": int(len(sel)), "per_family": family, "fold": -1 if fold is None else fold, "n_train_rows": int(len(train_rows)),
            "n_usable_rows": int(usable.sum()), "n_dev_component_rows": int((usable & dev_flag).sum()), "n_train_structures": int(len(train_structures)),
            "n_all_library_structures": int(len(all_lib))}
    if fold is None:   # how far the final model's bits are from the fold models' (those selections that exist)
        folds = {}
        for k in range(5):
            path = wide / f"selected{selection_tag(k)}.npy"
            if path.is_file():
                other = np.load(path)
                folds[str(k)] = {"n_bits": int(len(other)), "shared_with_final": int(len(np.intersect1d(other, sel)))}
        info["fold_models"] = folds
    info.update({"constant_in_training": int(((freq == 0) | (freq == 1)).sum()), "mean_bits_on_per_structure_selected": float(freq[sel].sum()),
                 "blocks": [list(b) for b in BLOCKS]})
    np.save(wide / f"selected{tag}.npy", sel)
    (wide / f"selection{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)
    n_bytes = write_selected_rows(raw, sel, wide / f"pool_sel{tag}.npy")
    print(f"pool: {len(raw):,} rows, {n_bytes} bytes each; done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
