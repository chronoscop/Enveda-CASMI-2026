#!/usr/bin/env python
"""Wide-target bit selection of the final C (trained on all CV folds, no CV mask), and the pool's selected bits.

Production final convention (scripts/train_m2.py --final, fold_rows(..., None)): every usable library row is allowed and the training rows are
those outside the dev components (5% of the leakage components, DEV_SEED); the dev set is built from the dev components' rows with seed
DEV_SEED + 99. Rule of scripts/probes/m2_arms/wide_select.py: frequency in [0.005, 0.995] over the unique structures of the training rows.

    python scripts/probes/c_cold/wide_select_final.py
Writes runs/probes/c_cold/wide_final/{selection.json, selected.npy, pool_sel.npy} (little-endian packed selected bits of the 709,867 pool rows).
"""
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "m2_arms"))
import common as C  # noqa: E402  (puts scripts/ and scripts/probes/ on the path)
import train_m2 as T2  # noqa: E402
from m2_rank_eval import load_all  # noqa: E402
from wide_fp import BLOCKS, N_RAW  # noqa: E402
from wide_select import HI, LO, freq_of  # noqa: E402

OUT = Path("runs/probes/c_cold/wide_final")


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.load(C.WIDE / "pool_raw.npy", mmap_mode="r")
    if not (np.load(C.WIDE / "pool_ids.npy") == np.arange(len(raw))).all() or not np.load(C.WIDE / "pool_ok.npy").all():
        raise SystemExit("pool_raw.npy is not the whole pool in id order with every row ok")
    data = load_all(C.M1_RUN, torch.device("cpu"))
    lib_pool, usable, dev_flag = data["lib_pool"], data["usable"], data["dev_flag"]
    allowed, train_rows = T2.fold_rows(data["dirs"], data["structures"], usable, dev_flag, None)
    if not (allowed == usable).all() or len(train_rows) != int((usable & ~dev_flag).sum()):
        raise SystemExit("fold_rows(None) is not 'usable rows outside the dev components'")
    train_structures = np.unique(lib_pool[train_rows])
    all_lib = np.unique(lib_pool[lib_pool >= 0])
    freq = freq_of(raw, train_structures)
    sel = np.flatnonzero((freq >= LO) & (freq <= HI))
    start = np.cumsum([0] + [n for _, n in BLOCKS])
    family = {name: int(((sel >= start[i]) & (sel < start[i + 1])).sum()) for i, (name, _) in enumerate(BLOCKS)}
    folds = {}
    for k in range(5):
        other = np.load(C.WIDE / ("selected.npy" if k == 0 else f"selected_f{k}.npy"))
        folds[str(k)] = {"n_bits": int(len(other)), "shared_with_final": int(len(np.intersect1d(other, sel)))}
    np.save(OUT / "selected.npy", sel)
    info = {"rule": f"frequency in [{LO}, {HI}] over the {len(train_structures):,} unique structures of the final model's training rows "
                    "(all usable rows outside the dev components; no CV mask)",
            "n_bits": int(len(sel)), "per_family": family, "fold": -1, "n_train_rows": int(len(train_rows)), "n_usable_rows": int(usable.sum()),
            "n_dev_component_rows": int((usable & dev_flag).sum()), "n_train_structures": int(len(train_structures)),
            "n_all_library_structures": int(len(all_lib)), "fold_models": folds, "constant_in_training": int(((freq == 0) | (freq == 1)).sum()),
            "mean_bits_on_per_structure_selected": float(freq[sel].sum()), "blocks": [list(b) for b in BLOCKS]}
    (OUT / "selection.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)
    n_bytes = (len(sel) + 7) // 8
    tmp = OUT / "pool_sel.tmp.npy"
    target = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(raw), n_bytes))
    for s in range(0, len(raw), 50_000):
        bits = np.unpackbits(np.asarray(raw[s:s + 50_000]), axis=1, bitorder="little")[:, :N_RAW]
        target[s:s + 50_000] = np.packbits(bits[:, sel], axis=1, bitorder="little")
    target.flush()
    del target
    os.replace(tmp, OUT / "pool_sel.npy")
    print(f"pool: {len(raw):,} rows, {n_bytes} bytes each; done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
