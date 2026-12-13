#!/usr/bin/env python
"""C_STRICT step 1: the empty-mask run (name eq0) against the stored C_gen results (decisions section 5).

    python eqcheck.py [--name eq0]     -> runs/probes/c_strict/work/<name>/eqcheck.json, printed

Checks, on the sample's base queries / C_gen instances:
  gen      the regenerated lists (low: GEN3; high: GEN15) against the stored runs: per query the same official keys in the same order,
           the same generation columns; family.parquet / known.parquet counts
  inputs   the C_gen rows of the ranker inputs against the stored fold-0 inputs (runs/repro_x17c/{base,C}_f0/inputs.parquet, rows
           identified through runs/m3_20261025T063530Z/oof.parquet's fold-0 rows), matched on (qidx, source, official key): the row
           sets and every feature
  ranks    final A / final B answer ranks against the stored constructions (nn_retest/blend/four, c_cold_prod/blend/x17_C_g16)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
WORK = ROOT / "runs/probes/c_strict/work"
GEN3, GEN15 = ROOT / "runs/gen_20261020T084817Z", ROOT / "runs/gen_20261015T043315Z"
PCK = ROOT / "runs/pcx_20261014T172314Z"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
STORED_A = ROOT / "runs/probes/nn_retest/blend/four/results.parquet"
STORED_B = ROOT / "runs/probes/c_cold_prod/blend/x17_C_g16/results.parquet"
GEN_COLS = ["m2", "mass_ppm", "gen_edit", "gen_rank", "gen_sim", "gen_parents", "in_answer_component", "is_answer", "list_rank"]


def keyed(gen, qidx):
    c = pd.read_parquet(gen / "candidates.parquet")
    c = c[c.qidx.isin(qidx)]
    key = pd.read_parquet(gen / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id").official_key.to_numpy(dtype=object)
    return c.assign(official_key=key[c.gen_id.to_numpy(np.int64)]).sort_values(["qidx", "list_rank"]).reset_index(drop=True)


def check_gen(mine_run, ref_run, qidx):
    a, b = keyed(mine_run, qidx), keyed(ref_run, qidx)
    out = {"queries": int(len(qidx)), "rows_mine": int(len(a)), "rows_stored": int(len(b))}
    if len(a) == len(b):
        same_key = (a.qidx.to_numpy() == b.qidx.to_numpy()) & (a.official_key.to_numpy() == b.official_key.to_numpy())
        out["rows_same_key_and_position"] = int(same_key.sum())
        cols = {}
        for c in GEN_COLS:
            if c in a and c in b:
                x, y = a[c].to_numpy(), b[c].to_numpy()
                eq = (x == y) | (pd.isna(x) & pd.isna(y)) if x.dtype.kind == "f" else (x == y)
                cols[c] = int((~eq).sum())
        out["column_differences"] = cols
    for f in ("family.parquet", "known.parquet"):
        if (mine_run / f).is_file() and (ref_run / f).is_file():
            x = pd.read_parquet(mine_run / f)
            y = pd.read_parquet(ref_run / f)
            x, y = x[x.qidx.isin(qidx)].sort_values(["qidx", "official_key"]).reset_index(drop=True), y[y.qidx.isin(qidx)].sort_values(["qidx", "official_key"]).reset_index(drop=True)
            out[f] = {"rows_mine": int(len(x)), "rows_stored": int(len(y)), "equal": bool(len(x) == len(y) and x.equals(y))}
    return out


def stored_frame_fold0():
    """(qidx, source, id, official_key) of the stored fold-0 dump rows (oof row order)."""
    t = pq.read_table(HOT0 / "oof.parquet", columns=["qidx", "source", "id", "fold", "is_answer"]).to_pandas()
    t = t[t.fold.to_numpy() == 0].reset_index(drop=True)
    pool_key = pd.read_parquet(POOL, columns=["official_key"]).official_key.to_numpy(dtype=object)
    pc_key = pd.read_parquet(PCK / "structures.parquet", columns=["pc_id", "official_key"]).sort_values("pc_id").official_key.to_numpy(dtype=object)
    gen_key = pd.read_parquet(GEN3 / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id").official_key.to_numpy(dtype=object)
    src, ids = t.source.to_numpy(), t.id.to_numpy(np.int64)
    key = np.empty(len(t), dtype=object)
    for s, table in ((0, pool_key), (1, pc_key), (2, gen_key)):
        key[src == s] = table[ids[src == s]]
    return t.assign(official_key=key)


def check_inputs(w, frame):
    out = {}
    for arm in ("base", "C"):
        mine = pd.read_parquet(w / f"cgen_{arm}_f0.parquet")
        stored_path = ROOT / f"runs/repro_x17c/{arm}_f0/inputs.parquet"
        feats = [c for c in mine.columns if c not in ("qidx", "is_answer", "fold", "dev", "weight", "has_answer", "qidx_base", "source", "id",
                                                       "official_key")]
        st = pq.read_table(stored_path, columns=["qidx", "is_answer"] + feats).to_pandas()
        if len(st) != len(frame) or not np.array_equal(st.qidx.to_numpy(), frame.qidx.to_numpy()):
            raise SystemExit(f"{stored_path}: rows differ from the oof frame")
        sel = np.isin(st.qidx.to_numpy(), mine.qidx.unique())
        st = st[sel].assign(source=frame.source.to_numpy()[sel], official_key=frame.official_key.to_numpy()[sel]).reset_index(drop=True)
        k = lambda f: list(zip(f.qidx.to_numpy(), f.source.to_numpy().astype(int), f.official_key.to_numpy()))  # noqa: E731
        km, ks = k(mine), k(st)
        pos = pd.Index(ks).get_indexer(km) if len(set(ks)) == len(ks) else None
        rec = {"rows_mine": int(len(mine)), "rows_stored": int(len(st)), "instances": int(mine.qidx.nunique())}
        if pos is None:
            rec["stored_keys_unique"] = False
        else:
            rec["mine_rows_found"] = int((pos >= 0).sum())
            ok = pos >= 0
            diffs = {}
            for f in feats:
                x = mine[f].to_numpy()[ok].astype(np.float64)
                y = st[f].to_numpy()[pos[ok]].astype(np.float64)
                bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
                if bad.any():
                    diffs[f] = {"rows": int(bad.sum()), "max_abs": float(np.nanmax(np.abs(x[bad] - y[bad]))) if np.isfinite(x[bad] - y[bad]).any() else None,
                                "instances": int(len(np.unique(mine.qidx.to_numpy()[ok][bad])))}
            rec["feature_differences"] = diffs
            rec["is_answer_equal"] = bool(np.array_equal(mine.is_answer.to_numpy()[ok], st.is_answer.to_numpy()[pos[ok]]))
        out[arm] = rec
    return out


def check_ranks(w):
    r = pd.read_parquet(w / "ranks.parquet")
    a = pd.read_parquet(STORED_A, columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(r.qidx).to_numpy()
    b = pd.read_parquet(STORED_B, columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(r.qidx).to_numpy()
    diff_a, diff_b = r.rank_A.to_numpy() != a, r.rank_B.to_numpy() != b
    return {"instances": int(len(r)), "A_equal": int((~diff_a).sum()), "B_equal": int((~diff_b).sum()),
            "A_diff": r[diff_a].assign(stored=a[diff_a])[["qidx", "rank_A", "stored"]].values.tolist(),
            "B_diff": r[diff_b].assign(stored=b[diff_b])[["qidx", "rank_B", "stored", "s_star_new"]].values.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="eq0")
    args = ap.parse_args()
    w = WORK / args.name
    out = {}
    low = Path((w / "gen_low.txt").read_text().strip())
    q = pd.read_parquet(low / "queries.parquet", columns=["qidx"]).qidx.to_numpy()
    out["gen_low"] = check_gen(low, GEN3, q)
    if (w / "gen_hi.txt").is_file():
        hi = Path((w / "gen_hi.txt").read_text().strip())
        out["gen_hi"] = check_gen(hi, GEN15, pd.read_parquet(hi / "queries.parquet", columns=["qidx"]).qidx.to_numpy())
    print(json.dumps(out, indent=1), flush=True)
    out["inputs"] = check_inputs(w, stored_frame_fold0())
    print(json.dumps(out["inputs"], indent=1), flush=True)
    if (w / "ranks.parquet").is_file():
        out["ranks"] = check_ranks(w)
        print(json.dumps(out["ranks"], indent=1), flush=True)
    (w / "eqcheck.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
