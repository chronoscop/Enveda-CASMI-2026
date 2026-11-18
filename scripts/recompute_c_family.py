#!/usr/bin/env python
"""Recompute model C's M2-family columns of the CV's per-fold C ranker dumps with the submission's code, for every row of a fold.

    python scripts/recompute_c_family.py --folds 0,1,2,3,4 --precision bf16 --out <dir>   # check: must reproduce the dumps
    python scripts/recompute_c_family.py --folds 0,1,2,3,4 --precision fp32 --out <dir>   # the float32 C features
    (cwd: the main repository, whose runs/ and artifacts/ hold the CV inputs; read only)

Why: under bfloat16 autocast the C logits of a merged input depend on the shape of its inference batch (rows, padded length), so a
test molecule's C features differ from the CV's in the last bf16 digit and rank features flip among near-ties
(scripts/check_c_equivalence.py); in float32 they do not (3.8e-6 across batch shapes). Rankers trained on float32 C features and a
bundle with m2c precision fp32 (scripts/export_bundle.py --c-precision fp32) make test-time features equal the CV's.

Per fold k: logits of every fold-k base query in qidx order (models.fpnet.query_logits, fold k's C model, train.parquet rows as
test rows), the CV's stored selected wide bits of every candidate structure (--wide; scripts/check_c_equivalence.py
checks that the submission computes the same bits), scores ranker.inference.c_scores_from_bits, columns
ranker.features.replace_m2_family over each view instance's rows (row identity: runs/m3_20261025T083525Z/oof.parquet, row-aligned with
the dumps). Writes <out>/c_family_f<k>.parquet (qidx, is_answer, M2_FAMILY; the dump's row order) and report.json; with
--precision bf16 the report compares every column with the dump.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_c_equivalence as CE  # noqa: E402
from check_c_equivalence import C_RUNS, ROW_SOURCE, TRAIN_COLUMNS, dump_path, read_train_rows  # noqa: E402
from casmi.assets import read_json  # noqa: E402
from casmi.chem.wide_fp import N_RAW  # noqa: E402
from casmi.data.library import curate_lists  # noqa: E402
from casmi.models.fpnet import Spectra, load_fpnet, query_logits  # noqa: E402
from casmi.ranker.features import M2_FAMILY, replace_m2_family  # noqa: E402
from casmi.ranker.inference import c_scores_from_bits  # noqa: E402


def stored_selected_bits(name, ids, selected, fold, device, chunk=50_000):
    """Packed selected wide bits of structures `ids` (sorted, unique) of one source from the CV's stored arrays."""
    if name == "pool":
        pool = np.load(CE.WIDE / ("pool_sel.npy" if fold == 0 else f"pool_sel_f{fold}.npy"), mmap_mode="r")
        return np.asarray(pool[ids])
    out = np.zeros((len(ids), (len(selected) + 7) // 8), np.uint8)
    found = np.zeros(len(ids), bool)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    sel_t = torch.as_tensor(selected, device=device)
    weights = torch.as_tensor([1 << b for b in range(8)], device=device, dtype=torch.uint8)
    for suffix in ("", "_rest"):
        if not (CE.WIDE / f"{name}{suffix}_ids.npy").is_file():
            continue
        known = np.load(CE.WIDE / f"{name}{suffix}_ids.npy")
        raw = np.load(CE.WIDE / f"{name}{suffix}_raw.npy", mmap_mode="r")
        at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
        hit = np.flatnonzero((known[at] == ids) & ~found)
        for a in range(0, len(hit), chunk):
            part = hit[a:a + chunk]
            rows = torch.as_tensor(np.asarray(raw[at[part]]), device=device)
            bits = ((rows.unsqueeze(-1) >> shifts) & 1).reshape(len(rows), -1)[:, :N_RAW][:, sel_t]
            pad = (-bits.shape[1]) % 8
            bits = torch.nn.functional.pad(bits, (0, pad)).reshape(len(rows), -1, 8)
            out[part] = (bits * weights).sum(dim=2).to(torch.uint8).cpu().numpy()
        found[hit] = True
    if not found.all():
        raise SystemExit(f"{int((~found).sum())} {name} structures without stored wide bits")
    return out


def recompute_fold(fold, precision, args, log):
    started = time.monotonic()
    m1 = Path(args.m1_run)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    run = Path(C_RUNS[fold])
    selected = np.load(CE.WIDE / ("selected.npy" if fold == 0 else f"selected_f{fold}.npy"))
    q = pd.read_parquet(m1 / "queries.parquet").sort_values("qidx")
    q0 = q[q.fold.eq(fold)].reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows_of = [np.asarray(cv_rows[i], np.int64) for i in q0.query_id]
    table = read_train_rows(args.train, np.concatenate(rows_of), TRAIN_COLUMNS)
    precursor = pd.to_numeric(table.precursor_mz, errors="coerce").to_numpy(np.float64)
    mz, intensity, offsets, _, _ = curate_lists(table.ms2_mzs.tolist(), table.ms2_normalized_intensities.tolist(), precursor)
    spectra = Spectra.from_table(table, (mz, intensity, offsets, precursor))
    position = np.cumsum([0] + [len(r) for r in rows_of])
    device = torch.device("cuda")
    c = load_fpnet(run / "final.pt", device)
    logits = query_logits(c, spectra, [list(range(position[i], position[i + 1])) for i in range(len(rows_of))], precision=precision)
    del c, table
    torch.cuda.empty_cache()
    report = {"fold": fold, "precision": precision, "queries": int(len(q0))}
    if precision == "bf16":
        stored = np.asarray(np.load(run / f"logits_fold{fold}.npy", mmap_mode="r"))
        report["logits_max_abs_vs_stored"] = float(np.abs(logits - stored).max())
    log(f"fold {fold}: logits {logits.shape} ({precision}) in {(time.monotonic() - started) / 60:.1f} min")
    oof = pq.read_table(Path(ROW_SOURCE) / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"],
                        filters=[("fold", "=", fold)]).to_pandas()
    base_pos = pd.Series(np.arange(len(q0)), index=q0.qidx.to_numpy()).reindex(oof.qidx_base.to_numpy())
    if base_pos.isna().any():
        raise SystemExit(f"fold {fold}: rows whose base query is not a fold-{fold} M1 query")
    base_pos = base_pos.to_numpy(np.int64)
    source, ids = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    packed_parts, inverse = [], np.empty(len(oof), np.int64)
    offset = 0
    for code, name in ((0, "pool"), (1, "pc"), (2, "gen")):
        mask = source == code
        uniq, inv = np.unique(ids[mask], return_inverse=True)
        packed_parts.append(stored_selected_bits(name, uniq, selected, fold, device))
        inverse[mask] = inv + offset
        offset += len(uniq)
        log(f"fold {fold}: {name} {len(uniq):,} structures, {int(mask.sum()):,} rows")
    packed = np.concatenate(packed_parts)
    scores = c_scores_from_bits(logits, base_pos, packed, inverse, device)
    f = pd.DataFrame({"qidx": oof.qidx.to_numpy(), "pubchem": (source == 1).astype(np.int8), "generated": (source == 2).astype(np.int8)})
    f = replace_m2_family(f, scores)
    out = pd.DataFrame({"qidx": oof.qidx.to_numpy(), "is_answer": oof.is_answer.to_numpy(bool)})
    for name in M2_FAMILY:
        out[name] = f[name].to_numpy(np.float32)
    dump = pq.read_table(dump_path(fold), columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
    if not (dump.qidx.to_numpy() == out.qidx.to_numpy()).all() or not (dump.is_answer.to_numpy() == out.is_answer.to_numpy()).all():
        raise SystemExit(f"fold {fold}: rows not aligned with the dump")
    for name in M2_FAMILY:
        if dump[name].dtype != out[name].dtype:
            raise SystemExit(f"fold {fold}: {name} dtype {out[name].dtype}, dump {dump[name].dtype}")
        d = np.abs(out[name].to_numpy(np.float64) - dump[name].to_numpy(np.float64))
        report[name] = {"max_abs_vs_dump": float(d.max()), "rows_differ": int((d > 0).sum())}
    answer = out.is_answer.to_numpy(bool)
    report["answer_m2_rank_differs"] = int((out.m2_rank.to_numpy()[answer] != dump.m2_rank.to_numpy()[answer]).sum())
    report["rows"] = int(len(out))
    report["answers"] = int(answer.sum())
    target = Path(args.out) / f"c_family_f{fold}.parquet"
    out.to_parquet(target.with_suffix(".tmp.parquet"), index=False)
    target.with_suffix(".tmp.parquet").rename(target)
    report["minutes"] = round((time.monotonic() - started) / 60, 1)
    log(f"fold {fold}: " + json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--precision", choices=["bf16", "fp32"], required=True)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--train", default="data/raw/train.parquet")
    parser.add_argument("--wide", help="wide-fingerprint directory with the folds' selections (default runs/probes/m2_arms/wide)")
    parser.add_argument("--dumps", help="the C dumps, a path with {fold} (default: the stored CV layout)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    CE.WIDE = Path(args.wide) if args.wide else CE.WIDE
    CE.DUMPS = args.dumps or CE.DUMPS
    Path(args.out).mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    reports = {}
    path = Path(args.out) / "report.json"
    if path.is_file():
        reports = json.loads(path.read_text())
    for fold in [int(x) for x in args.folds.split(",")]:
        reports[str(fold)] = recompute_fold(fold, args.precision, args, log)
        path.write_text(json.dumps(reports, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
