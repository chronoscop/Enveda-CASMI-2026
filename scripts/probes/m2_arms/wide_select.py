#!/usr/bin/env python
"""Bit selection of the wide target, from the training fold's structures only (fold-0 model of G1), and the selected-bit arrays.

Rule: frequency in [0.005, 0.995] over the unique structures of the fold-0 model's training rows. The lineage's FPNet rule is not published (16,551 raw -> 10,226 bits; its fp_bits.npy is a released array); the nearest documented rule is
train_fp.py's bit_lo 0.005, bit_hi 0.995 of the second engine. This script also counts how many bits that rule keeps over all training structures, per layout, against the lineage's 10,226 (seven families) and 6,930 (ECFP4, ECFP6, RDK, MACCS), a check of the guess.

    python scripts/probes/m2_arms/wide_select.py [--sources pool,pc,gen]
Writes runs/probes/m2_arms/wide/selection.json, selected.npy, <source>_sel.npy (little-endian packed selected bits).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from m2_rank_eval import load_all  # noqa: E402
from wide_fp import BLOCKS, N_RAW  # noqa: E402

LO, HI = 0.005, 0.995


def freq_of(raw, ids, chunk=50_000):
    counts = np.zeros(N_RAW, np.int64)
    ids = np.sort(ids)
    for s in range(0, len(ids), chunk):
        counts += np.unpackbits(np.asarray(raw[ids[s:s + chunk]]), axis=1, bitorder="little")[:, :N_RAW].sum(axis=0, dtype=np.int64)
    return counts / max(len(ids), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", default="pool")
    parser.add_argument("--fold", type=int, default=0, help="the fold model whose training structures choose the bits (G2-C: one selection per fold)")
    args = parser.parse_args()
    started = time.monotonic()
    out = C.WIDE
    raw = np.load(out / "pool_raw.npy", mmap_mode="r")
    tag = "" if args.fold == 0 else f"_f{args.fold}"
    selection = out / f"selection{tag}.json"
    if not selection.is_file():
        data = load_all(C.M1_RUN, torch.device("cpu")) if args.fold == 0 else C.load_fold(args.fold, torch.device("cpu"))
        lib_pool, train_rows = data["lib_pool"], data["train_rows"]
        train_structures = np.unique(lib_pool[train_rows])
        all_train = np.unique(lib_pool[lib_pool >= 0])
        freq = freq_of(raw, train_structures)
        sel = np.flatnonzero((freq >= LO) & (freq <= HI))
        freq_all = freq_of(raw, all_train)
        start = np.cumsum([0] + [n for _, n in BLOCKS])
        family = {name: int(((sel >= start[i]) & (sel < start[i + 1])).sum()) for i, (name, _) in enumerate(BLOCKS)}
        keep_all = (freq_all >= LO) & (freq_all <= HI)
        second_engine = np.zeros(N_RAW, bool)
        for i, (name, _) in enumerate(BLOCKS):
            if name in ("ecfp4", "ecfp6", "rdk6", "maccs"):
                second_engine[start[i]:start[i + 1]] = True
        np.save(out / f"selected{tag}.npy", sel)
        info = {"rule": f"frequency in [{LO}, {HI}] over the {len(train_structures):,} unique structures of the fold-{args.fold} model's training rows", "n_bits": int(len(sel)), "per_family": family, "fold": args.fold,
                "n_train_structures": int(len(train_structures)), "n_all_train_structures": int(len(all_train)),
                "guess_check": {"all_train_seven_families": int(keep_all.sum()), "lineage_seven_families": 10226, "all_train_second_engine_layout": int((keep_all & second_engine).sum()), "lineage_second_engine": 6930,
                                "constant_in_training": int(((freq == 0) | (freq == 1)).sum())},
                "mean_bits_on_per_structure_selected": float(freq[sel].sum()), "blocks": [list(b) for b in BLOCKS]}
        selection.write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1), flush=True)
    sel = np.load(out / f"selected{tag}.npy")
    for name in [x for x in args.sources.split(",") if x]:
        t = time.monotonic()
        src = np.load(out / f"{name}_raw.npy", mmap_mode="r")
        n_bytes = (len(sel) + 7) // 8
        target = np.lib.format.open_memmap(out / f"{name}_sel{tag}.npy.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(src), n_bytes))
        for s in range(0, len(src), 50_000):
            bits = np.unpackbits(np.asarray(src[s:s + 50_000]), axis=1, bitorder="little")[:, :N_RAW]
            target[s:s + 50_000] = np.packbits(bits[:, sel], axis=1, bitorder="little")
        target.flush()
        del target
        os.replace(out / f"{name}_sel{tag}.npy.tmp.npy", out / f"{name}_sel{tag}.npy")
        print(f"{name}: {len(src):,} rows, {n_bytes} bytes each; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
