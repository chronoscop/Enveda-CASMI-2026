#!/usr/bin/env python
"""GNN-long five-fold arm, stage 2 (registration runs/probes/gnnlong/registration_5fold.md, sha256 622f7cae..., section 1; appendix C):
the ranker inputs of the new construction S, fold by fold, and gate G-b.

S's inputs are the production ranker-input dumps runs/repro_x17c/base_f<k>/inputs.parquet (the inputs of A'_NL's four groups; the C
table = this dump with the six M2-family columns of runs/repro_x17c/C_f<k>/inputs.parquet, unchanged) with only the six gfwd_* columns
(gfwd_ll, gfwd_cos, gfwd_gap, gfwd_rank, gfwd_gap_src, gfwd_rank_src) replaced: derived exactly as production derives them
(casmi.ranker.features.add_forward_features, prefix gfwd; scripts/train_m3.py's lookup key (qidx_base << 26 | source << 24 | id), a row
without a score gets NaN; whole-query rows in the dump's order) from the L24 fold models' raw scores
runs/fwdcv_gnnlong24_20261203/scores.parquet instead of the production scores runs/fwdcv_20261020T132042Z_2/scores.parquet.
Rows: the dump's (= runs/m3_20261025T063530Z/oof.parquet's fold-k rows in order; qidx, is_answer checked).

Gate G-b, per fold (the swapped dump is written only when the first three pass; exit 1 on any failure):
  b1  the six columns derived from the archived production scores equal the production dump's bit for bit (NaN positions included)
  b2  L24 coverage: rows with a score = the production's rows with a score (missing 0, extra 0); gfwd_ll NaN positions equal; dtypes equal
  b3  after writing, the swapped dump re-read: same schema (names, order, types), same row count; each of the 73 other columns
      bit-identical to the production dump's; each gfwd column bit-identical to the L24 derivation
  report only: per gfwd column the rows that differ from production, and the -50 floor (-inf) rows of both

    .venv/bin/python -I scripts/probes/gnnlong5f/s2_swap_inputs.py --fold K [--l24-scores <scores.parquet>] [--out-root <dir>]
Writes runs/probes/gnnlong/5fold/s2/inputs/base_f<K>/inputs.parquet and runs/probes/gnnlong/5fold/s2/gates/b_f<K>.json (defaults; the
checkout is CASMI_REPO, else the one holding this file).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_n] = "4"
# the checkout: CASMI_REPO, else the one holding this file (was "/root/Enveda-CASMI-2026" written in; 2026-12-04, clean-clone rebuild)
ROOT = Path(os.environ.get("CASMI_REPO") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from casmi.ranker.features import add_forward_features  # noqa: E402

pa.set_cpu_count(4)
pa.set_io_thread_count(4)
S2 = ROOT / "runs/probes/gnnlong/5fold/s2"
PROD_DUMP = ROOT / "runs/repro_x17c/base_f{k}/inputs.parquet"
TEMPLATE = ROOT / "runs/m3_20261025T063530Z/oof.parquet"
PROD_SCORES = ROOT / "runs/fwdcv_20261020T132042Z_2/scores.parquet"
PROD_SCORES_SHA = "be4e28dda6ad9ab77348a3199e22b7d86ad6cdb656bd4935c9ab2febc218f43f"
L24_SCORES = ROOT / "runs/fwdcv_gnnlong24_20261203/scores.parquet"
COLS = ["gfwd_ll", "gfwd_cos", "gfwd_gap", "gfwd_rank", "gfwd_gap_src", "gfwd_rank_src"]
ROW_GROUP = 1048576
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def bits(a):
    a = np.ascontiguousarray(np.asarray(a))
    return a.view(np.uint8) if a.dtype.kind == "f" else a


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(bits(a), bits(b)))


def derive(frame, keys, scores_path):
    """The six gfwd columns of the dump's rows from one score file (train_m3's lookup; NaN where no score row)."""
    bases = np.unique(keys.qidx_base.to_numpy())
    sc = ds.dataset(str(scores_path)).to_table(columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"],
                                                filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    if sc.duplicated(["qidx", "source", "id"]).any():
        raise SystemExit(f"{scores_path}: duplicated score rows")
    if int(sc.id.max()) >= (1 << 24):
        raise SystemExit("ids >= 2^24: the bit key would collide")
    pos = pd.Index(key(sc.qidx, sc.source, sc.id)).get_indexer(key(keys.qidx_base, keys.source, keys.id))
    found = pos >= 0
    ll = np.where(found, sc.fwd_ll.to_numpy()[np.maximum(pos, 0)], np.nan)
    cos = np.where(found, sc.fwd_cos.to_numpy()[np.maximum(pos, 0)], np.nan)
    f = frame[["qidx", "pubchem", "generated"]].copy()
    add_forward_features(f, ll, cos, "gfwd")
    return f, found, int(len(sc))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--l24-scores", default=str(L24_SCORES), help="the five-fold GNN-long CV scores (default: the registered run's)")
    ap.add_argument("--out-root", default=str(S2), help="writes <out-root>/inputs/base_f<K>/inputs.parquet and <out-root>/gates/b_f<K>.json")
    args = ap.parse_args()
    k = args.fold
    l24_scores, s2 = Path(args.l24_scores), Path(args.out_root)
    out_dir = s2 / "inputs" / f"base_f{k}"
    out = out_dir / "inputs.parquet"
    rec_path = s2 / "gates" / f"b_f{k}.json"
    rec_path.parent.mkdir(parents=True, exist_ok=True)   # 2026-12-04: a fresh output root has no gates/ yet (the original's had)
    if rec_path.is_file() and json.loads(rec_path.read_text()).get("pass"):
        raise SystemExit(f"{rec_path} already passed (one swapped dump per fold)")
    rec = {"gate": "G-b", "fold": k, "script_sha256": sha256(__file__), "production_dump": str(PROD_DUMP).format(k=k),
           "production_scores": str(PROD_SCORES), "l24_scores": str(l24_scores), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["production_dump_sha256"] = sha256(str(PROD_DUMP).format(k=k))
    rec["production_scores_sha256"] = sha256(PROD_SCORES)
    rec["l24_scores_sha256"] = sha256(l24_scores)
    if rec["production_scores_sha256"] != PROD_SCORES_SHA:
        raise SystemExit("the production score archive differs from its recorded sha256")
    prod = pq.read_table(str(PROD_DUMP).format(k=k))
    schema = prod.schema
    log(f"fold {k}: production dump {prod.num_rows:,} rows x {prod.num_columns} columns")
    keys = pq.read_table(TEMPLATE, columns=["qidx", "qidx_base", "source", "id", "is_answer"], filters=[("fold", "=", k)]).to_pandas()
    if not (np.array_equal(keys.qidx.to_numpy(), prod["qidx"].to_numpy())
            and np.array_equal(keys.is_answer.to_numpy(bool), prod["is_answer"].to_numpy(zero_copy_only=False).astype(bool))):
        raise SystemExit(f"fold {k}: the dump's rows are not the template's fold-k rows")
    frame = pd.DataFrame({c: prod[c].to_numpy(zero_copy_only=False) for c in ["qidx", "pubchem", "generated"] + COLS})
    # b1: production scores -> production columns, bit for bit
    fp, found_p, n_p = derive(frame, keys, PROD_SCORES)
    b1 = {c: {"bit_equal": bit_equal(fp[c].to_numpy(), frame[c].to_numpy()), "dtype": str(fp[c].dtype)} for c in COLS}
    rec["b1"] = {"columns": b1, "score_rows_read": n_p, "rows_with_score": int(found_p.sum()), "rows": int(len(frame)),
                 "pass": all(v["bit_equal"] for v in b1.values())}
    log(f"b1 {rec['b1']['pass']}: " + ", ".join(f"{c} {v['bit_equal']}" for c, v in b1.items()))
    # b2: L24 coverage
    fl, found_l, n_l = derive(frame, keys, l24_scores)
    b2 = {"score_rows_read": n_l, "rows_with_score": int(found_l.sum()), "missing_vs_production": int((found_p & ~found_l).sum()),
          "extra_vs_production": int((~found_p & found_l).sum()),
          "gfwd_ll_nan_positions_equal": bool(np.array_equal(np.isnan(fl.gfwd_ll.to_numpy()), np.isnan(frame.gfwd_ll.to_numpy()))),
          "gfwd_cos_nan_positions_equal": bool(np.array_equal(np.isnan(fl.gfwd_cos.to_numpy()), np.isnan(frame.gfwd_cos.to_numpy()))),
          "dtypes_equal": all(fl[c].dtype == frame[c].dtype for c in COLS)}
    b2["pass"] = bool(b2["missing_vs_production"] == 0 and b2["extra_vs_production"] == 0 and b2["gfwd_ll_nan_positions_equal"]
                      and b2["dtypes_equal"])
    rep = {}
    for c in COLS:
        a, b = fl[c].to_numpy(), frame[c].to_numpy()
        rep[c] = {"rows_differing_from_production": int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())}
    rep["floor_rows_l24"] = int((fl.gfwd_ll.to_numpy() == -50.0).sum())
    rep["floor_rows_production"] = int((frame.gfwd_ll.to_numpy() == -50.0).sum())
    rec["b2"] = b2
    rec["report_only"] = rep
    log(f"b2 {b2['pass']}: {b2}")
    if not (rec["b1"]["pass"] and b2["pass"]):
        rec["pass"] = False
        rec_path.write_text(json.dumps(rec, indent=1))
        raise SystemExit(f"fold {k}: gate G-b failed before writing (see {rec_path})")
    # the swapped table: the production table with the six columns replaced, same schema, same row groups
    new = prod
    for c in COLS:
        i = new.schema.get_field_index(c)
        new = new.set_column(i, schema.field(c), pa.array(fl[c].to_numpy().astype(frame[c].dtype, copy=False), type=schema.field(c).type))
    if not new.schema.equals(schema, check_metadata=True):
        raise SystemExit("schema changed")
    del frame, fp
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "inputs.parquet.tmp"
    pq.write_table(new, tmp, row_group_size=ROW_GROUP, compression="snappy")
    os.replace(tmp, out)
    del new
    log(f"written {out} ({out.stat().st_size / 1e9:.2f} GB)")
    # b3: re-read and compare column by column
    back = pq.read_table(out)
    b3 = {"schema_equal": bool(back.schema.equals(schema, check_metadata=True)), "rows_equal": back.num_rows == prod.num_rows, "columns": {}}
    for name in schema.names:
        a = back[name].to_numpy(zero_copy_only=False)
        if name in COLS:
            ok = bit_equal(a, fl[name].to_numpy().astype(a.dtype, copy=False))
            b3["columns"][name] = {"swapped": True, "bit_equal_l24_derivation": ok}
        else:
            ok = bit_equal(a, prod[name].to_numpy(zero_copy_only=False))
            b3["columns"][name] = {"swapped": False, "bit_equal_production": ok}
        b3["columns"][name]["pass"] = bool(ok)
    b3["unchanged_columns_identical"] = [int(sum(v["pass"] for v in b3["columns"].values() if not v["swapped"])), len(schema.names) - len(COLS)]
    b3["swapped_columns_identical_to_l24"] = [int(sum(v["pass"] for v in b3["columns"].values() if v["swapped"])), len(COLS)]
    b3["pass"] = bool(b3["schema_equal"] and b3["rows_equal"] and all(v["pass"] for v in b3["columns"].values()))
    rec["b3"] = b3
    rec["swapped_dump"] = str(out)
    rec["swapped_dump_sha256"] = sha256(out)
    rec["swapped_dump_bytes"] = out.stat().st_size
    rec["pass"] = bool(rec["b1"]["pass"] and b2["pass"] and b3["pass"])
    rec["minutes"] = round((time.monotonic() - T0) / 60, 2)
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec_path.write_text(json.dumps(rec, indent=1))
    log(f"fold {k}: G-b {'PASS' if rec['pass'] else 'FAIL'} (b3 unchanged {b3['unchanged_columns_identical']}, swapped "
        f"{b3['swapped_columns_identical_to_l24']}); {rec['minutes']} min")
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
