#!/usr/bin/env python
"""XENC P3b step 2 (TUNE registration appendix R21): the 89-feature ranker input tables and the hot89 views.

  hot89 views (once): S_g6''s hot85 views (runs/probes/ffadd/s2/hot85/<run>: the hot_runs of S_g6''s twelve member configs) with the four
     XENC names appended to "features"; results.parquet a link to the hot run's own; every other key equal -> gates/hot89.json
  table of fold k: S_g6''s input table (its disk snapshot runs/probes/sg6/shm_snapshot/inputs/base_f<k>; gate E6: sha256 = S_g6''s record
     runs/probes/sg6/s2/gates/inputs6_f<k>.json table_sha256) + xenc_e, xenc_s, xenc_rank, xenc_gap appended as float32 (NaN on every row
     that is not a movable row of a P2 main list; values = runs/probes/xenc/p3/b/xenc/<mode>/main_f<k>.parquet cast to float32, its 'row'
     = the row's index in the fold's template order); same row groups (1,048,576), snappy (s7_inputs.py's rule).
  Gate G-c3 (re-read after writing): the first 91 fields = S_g6''s schema (names, types); the appended fields = the four XENC names, float;
     rows equal; every S_g6' column bit-identical to S_g6''s table (the 85 features among them); the XENC columns bit-identical to their
     derivation; 95 columns; the non-NaN rows of each XENC column = the movable list rows (no other row carries a value); the template rows
     (qidx, is_answer) = P2's W rows (= runs/m3_20261025T063530Z/oof.parquet's fold-k rows, checked by P2's lists stage).
  A table whose sha256 equals its passed record is kept; a missing one (RAM cleared) is rebuilt and must reproduce the recorded sha256.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_inputs.py --stage hot89
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_inputs.py --fold K [--mode real]
Writes /dev/shm/casmi_p3b/inputs/base_f<k>/inputs.parquet, runs/probes/xenc/p3/b/gates/inputs_f<k>.json, runs/probes/xenc/p3/b/hot89/.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROW_GROUP = 1048576


def sg6_features():
    """S_g6''s 85 features and hot runs, from its twelve member configs (they must agree)."""
    feats, hots = set(), set()
    for d in [P.SG6_MODELS / "rankers" / f"hot_{a}_s{s}" for a in ("base", "C") for s in range(3)] + \
             [P.SG6_MODELS / "nets" / f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]:
        c = P.read_json(d / "config.json")
        feats.add(tuple(c["features"]))
        hots.add(tuple(c["hot_runs"]))
    if len(feats) != 1 or len(hots) != 1:
        raise SystemExit("S_g6''s member configs disagree on features / hot_runs")
    f, h = list(next(iter(feats))), list(next(iter(hots)))
    if len(f) != 85 or h != P.HOT85_RUNS or any(c in f for c in P.XENC_COLS):
        raise SystemExit("S_g6''s features / hot runs are not the expected 85 / hot85 views")
    return f


def make_hot89():
    feats = sg6_features()
    rec = {}
    for h, v in zip(P.HOT85_RUNS, P.hot89_runs()):
        src, dst = P.ROOT / h, P.ROOT / v
        cfg = json.loads((src / "config.json").read_text())
        if cfg["features"] != feats:
            raise SystemExit(f"{src}: its features are not S_g6''s 85")
        dst.mkdir(parents=True, exist_ok=True)
        new = dict(cfg)
        new["features"] = list(cfg["features"]) + P.XENC_COLS
        text = json.dumps(new, indent=1)
        if (dst / "config.json").is_file() and (dst / "config.json").read_text() != text:
            raise SystemExit(f"{dst / 'config.json'} exists with other content")
        (dst / "config.json").write_text(text)
        link = dst / "results.parquet"
        if not link.is_symlink():
            link.symlink_to((src / "results.parquet").resolve())
        if link.resolve() != (src / "results.parquet").resolve():
            raise SystemExit(f"{link} does not point to {src / 'results.parquet'}")
        back = json.loads((dst / "config.json").read_text())
        rec[v] = {"source_hot85": h, "source_config_sha256": P.sha256(src / "config.json"),
                  "keys_equal_except_features": bool(set(back) == set(cfg) and all(back[x] == cfg[x] for x in cfg if x != "features")),
                  "features": [len(cfg["features"]), len(back["features"])], "first_85_equal_sg6": back["features"][:85] == feats,
                  "appended": back["features"][85:], "config_sha256": P.sha256(dst / "config.json"), "results_link": str(link.resolve())}
        rec[v]["pass"] = bool(rec[v]["keys_equal_except_features"] and rec[v]["first_85_equal_sg6"] and rec[v]["appended"] == P.XENC_COLS
                              and rec[v]["features"] == [85, 89])
    out = {"runs": rec, "pass": all(x["pass"] for x in rec.values()), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    P.write_json(P.GATES / "hot89.json", out)
    if not out["pass"]:
        raise SystemExit("hot89 views failed")
    return out


def hot89_ok():
    p = P.GATES / "hot89.json"
    if not P.ok_json(p):
        return False
    r = P.read_json(p)
    return list(r["runs"]) == P.hot89_runs() and all(P.sha256(P.ROOT / v / "config.json") == x["config_sha256"] for v, x in r["runs"].items())


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        u = {2: np.uint16, 4: np.uint32, 8: np.uint64}[a.itemsize]
        return bool(np.array_equal(a.view(u), b.view(u)))
    return bool(np.array_equal(a, b))


def xenc_arrays(k, mode, n):
    """The four float32 columns of fold k's table (NaN off the movable list rows) and the source record."""
    d = P.XCOLS / mode
    summ = d / "xenc.json"
    if not P.ok_json(summ):
        raise SystemExit(f"{summ}: the XENC columns' five-fold record is missing or did not pass")
    src = d / f"main_f{k}.parquet"
    rec = P.read_json(summ)
    if P.sha256(src) != rec["files_sha256"][src.name]:
        raise SystemExit(f"{src} differs from its record")
    x = pd.read_parquet(src)
    mv = ~x.pinned.to_numpy(bool)
    row = x.row.to_numpy(np.int64)
    if len(np.unique(row)) != len(row) or row.min() < 0 or row.max() >= n:
        raise SystemExit(f"fold {k}: list rows map to duplicate / out-of-range table rows")
    cols = {}
    for c in P.XENC_COLS:
        v = np.full(n, np.nan, np.float32)
        vals = x[c].to_numpy()
        v[row[mv]] = vals[mv].astype(np.float32)
        cols[c] = v
    info = {"source": str(src), "source_sha256": P.sha256(src), "xenc_json_sha256": P.sha256(summ), "list_rows": int(len(x)),
            "movable_rows": int(mv.sum()), "instances_listed": int(x.qidx.nunique())}
    return cols, info, row[mv]


def build(k, mode, rec_path, out, expect_sha=None):
    t0 = time.monotonic()
    rec = {"gate": "P3b inputs E6 / G-c3", "fold": k, "mode": mode, "script_sha256": P.sha256(__file__), "p3b_c_sha256": P.sha256(HERE / "p3b_c.py"),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid()}
    src = Path(str(P.SG6_TABLE).format(k=k))
    r6 = P.read_json(P.SG6_GATES / f"inputs6_f{k}.json")
    got = P.sha256(src)
    e6 = {"table": str(src), "sha256": got, "s6_record_table_sha256": r6.get("table_sha256"), "s6_record_pass": r6.get("pass")}
    e6["pass"] = bool(got == r6.get("table_sha256") and r6.get("pass") is True)
    rec["E6 S_g6' table = S_g6''s record"] = e6
    if not e6["pass"]:
        rec["pass"] = False
        P.write_json(rec_path, rec)
        raise SystemExit(f"fold {k}: gate E6 failed")
    s6 = pq.read_table(src)
    schema = s6.schema
    feats = sg6_features()
    if len(schema.names) != 91 or schema.names[6:] != feats or any(c in schema.names for c in P.XENC_COLS):
        raise SystemExit(f"fold {k}: S_g6''s table is not the 6 + 85 column layout")
    n = s6.num_rows
    w = pd.read_parquet(P.P2 / "w" / f"main_f{k}.parquet", columns=["qidx", "is_answer"])
    rows_ok = bool(n == len(w) == P.FOLD_ROWS[k] and np.array_equal(w.qidx.to_numpy(), s6["qidx"].to_numpy())
                   and np.array_equal(w.is_answer.to_numpy(bool), s6["is_answer"].to_numpy(zero_copy_only=False).astype(bool)))
    rec["rows_equal_W_template"] = rows_ok
    if not rows_ok:
        rec["pass"] = False
        P.write_json(rec_path, rec)
        raise SystemExit(f"fold {k}: the table's rows are not W's (template) rows")
    del w
    cols, info, filled = xenc_arrays(k, mode, n)
    rec["xenc"] = info
    new = s6
    for c in P.XENC_COLS:
        new = new.append_column(pa.field(c, pa.float32()), pa.array(cols[c], type=pa.float32()))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pq.write_table(new, tmp, row_group_size=ROW_GROUP, compression="snappy")
    os.replace(tmp, out)
    del new
    back = pq.read_table(out)
    g = {"schema_prefix_equal": bool(pa.schema(list(back.schema)[:len(schema)]).equals(pa.schema(list(schema)))),
         "first_names_equal": back.schema.names[:len(schema)] == schema.names,
         "appended_fields": [[f.name, str(f.type)] for f in list(back.schema)[len(schema):]], "rows_equal": back.num_rows == n,
         "row_groups": pq.ParquetFile(out).metadata.num_row_groups, "columns": len(back.schema.names)}
    same = {c: bit_equal(back[c].to_numpy(zero_copy_only=False), s6[c].to_numpy(zero_copy_only=False)) for c in schema.names}
    xb = {c: bit_equal(back[c].to_numpy(zero_copy_only=False), cols[c]) for c in P.XENC_COLS}
    nn = {c: int(np.isfinite(back[c].to_numpy(zero_copy_only=False)).sum()) for c in P.XENC_COLS}
    mask = np.zeros(n, bool)
    mask[filled] = True
    only_list = {c: bool(np.array_equal(np.isfinite(back[c].to_numpy(zero_copy_only=False)), mask)) for c in P.XENC_COLS}
    g["s6_columns_bit_identical"] = [int(sum(same.values())), len(same)]
    g["s6_85_features_bit_identical"] = [int(sum(same[c] for c in feats)), len(feats)]
    g["xenc_columns_bit_identical"] = [int(sum(xb.values())), len(xb)]
    g["xenc_non_nan_rows"] = nn
    g["xenc_values_exactly_on_movable_list_rows"] = only_list
    g["pass"] = bool(g["schema_prefix_equal"] and g["first_names_equal"] and g["appended_fields"] == [[c, "float"] for c in P.XENC_COLS]
                     and g["rows_equal"] and all(same.values()) and len(same) == 91 and all(xb.values()) and g["columns"] == 95
                     and g["s6_85_features_bit_identical"] == [85, 85] and all(only_list.values())
                     and all(v == info["movable_rows"] for v in nn.values()))
    del back, s6
    rec["G-c3 table"] = g
    rec["table"] = str(out)
    rec["table_sha256"] = P.sha256(out)
    rec["table_bytes"] = out.stat().st_size
    if expect_sha is not None:
        rec["rebuilt_sha256_equals_record"] = rec["table_sha256"] == expect_sha
    rec["pass"] = bool(e6["pass"] and rows_ok and g["pass"] and rec.get("rebuilt_sha256_equals_record", True))
    rec["minutes"] = round((time.monotonic() - t0) / 60, 2)
    rec["cgroup_gb_at_end"] = P.cgroup_gb()
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    P.log(f"fold {k}: E6 {e6['pass']}; G-c3 {g['pass']} (S_g6' columns {g['s6_columns_bit_identical']}, xenc {g['xenc_columns_bit_identical']}, "
          f"non-NaN {nn}); table {rec['table_sha256'][:16]} ({rec['table_bytes'] / 1e9:.2f} GB, {rec['minutes']} min)")
    if expect_sha is not None:
        old = P.read_json(rec_path)
        old.setdefault("rebuilds", []).append(rec)
        old["pass"] = bool(old["pass"] and rec["pass"])
        P.write_json(rec_path, old)
    else:
        P.write_json(rec_path, rec)
    if not rec["pass"]:
        raise SystemExit(f"fold {k}: P3b input gate failed (see {rec_path})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["table", "hot89"], default="table")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--mode", default="real", help="real | standin_random | standin_zero (the XENC columns' source folder)")
    ap.add_argument("--out", help="the table path (default /dev/shm/casmi_p3b/inputs/base_f<k>/inputs.parquet; other paths: rehearsal only)")
    args = ap.parse_args()
    P.GATES.mkdir(parents=True, exist_ok=True)
    if args.stage == "hot89":
        make_hot89()
        P.log(f"hot89 views ok: {P.hot89_runs()}")
        return
    if not hot89_ok():
        make_hot89()
    k = args.fold
    if k is None:
        raise SystemExit("--fold")
    if args.out:
        out = Path(args.out)
        rec_path = out.parent / f"inputs_f{k}.json"
        build(k, args.mode, rec_path, out)
        return
    if args.mode != "real":
        raise SystemExit("the real tables come from --mode real; rehearsals need --out")
    rec_path = P.GATES / f"inputs_f{k}.json"
    out = P.input_path(k)
    if rec_path.is_file():
        rec = P.read_json(rec_path)
        if not rec.get("pass"):
            raise SystemExit(f"{rec_path} exists and did not pass: no rerun (inspect it)")
        if out.is_file() and P.sha256(out) == rec["table_sha256"]:
            P.log(f"fold {k}: table present, sha256 = record ({rec['table_sha256'][:16]})")
            return
        P.log(f"fold {k}: table missing or changed: rebuilding (must reproduce {rec['table_sha256'][:16]})")
        if out.exists():
            out.unlink()
        build(k, args.mode, rec_path, out, expect_sha=rec["table_sha256"])
        return
    build(k, args.mode, rec_path, out)


if __name__ == "__main__":
    main()
