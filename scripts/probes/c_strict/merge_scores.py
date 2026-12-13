#!/usr/bin/env python
"""C_STRICT: candidate evidence of a masked generation run, reusing the production run's scores by (query, official key).

A forward-model or fragment score is a function of the query's spectra and the candidate structure only (the official key fixes the
structure: fingerprints and graphs are computed from its canonical tautomer). So a generated row of the masked run whose (base query,
official key) the production generation run (--ref-gen) also listed takes the production score of that row; only the other rows
(the residual) are scored, by the production fold models through scripts/forward_cv.py / scripts/fragment_cv.py --base.

    python merge_scores.py residual --gen <masked gen run> --ref-gen <production gen run> --out <dir>
        -> <dir>: candidates.parquet (the residual rows), structures.parquet / queries.parquet / config.json / family / known (links)
    python merge_scores.py merge --gen <masked gen run> --ref-gen <production gen run> --ref-scores <production score run>
        [--residual-scores <score run of the residual>] --out <dir>
        -> <dir>/scores.parquet: the production pool / PubChem rows of the masked run's queries, and every generated row of the masked
           run (ids of the masked run) with its production or residual score; config.json
    python merge_scores.py wide --gen <masked gen run> --ref-gen <production gen run> --ref-wide <widefp dir> --fold k --out <dir>
        [--workers N] -> a wide-fingerprint directory for scripts/c_features.py: gen_{ids,raw,ok}.npy for the masked run's structures
           listed for fold k's queries (rows copied from the production arrays by official key, the others computed as
           scripts/wide_fingerprints.py does), the production pool / PubChem arrays and bit selections linked
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
KEYCOLS = ["qidx", "source", "id"]


def keyed_rows(gen):
    """(qidx, gen_id, official_key) of a generation run's candidate rows."""
    gen = Path(gen)
    c = pd.read_parquet(gen / "candidates.parquet", columns=["qidx", "gen_id"])
    s = pd.read_parquet(gen / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id")
    key = s.official_key.to_numpy(dtype=object)
    if not np.array_equal(s.gen_id.to_numpy(), np.arange(len(s))):
        raise SystemExit(f"{gen}: gen ids are not 0..n-1")
    return c.assign(official_key=key[c.gen_id.to_numpy(np.int64)])


def match(gen, ref_gen):
    """Rows of the masked run with the production gen_id of the same (qidx, official key), -1 when the production run did not list it."""
    mine, ref = keyed_rows(gen), keyed_rows(ref_gen)
    ref = ref[ref.qidx.isin(mine.qidx.unique())]
    codes = pd.Index(pd.unique(np.concatenate([mine.official_key.to_numpy(dtype=object), ref.official_key.to_numpy(dtype=object)])))
    pk = lambda q, k: (np.asarray(q, np.int64) << 32) | codes.get_indexer(k).astype(np.int64)  # noqa: E731
    pos = pd.Index(pk(ref.qidx, ref.official_key)).get_indexer(pk(mine.qidx, mine.official_key))
    mine["ref_id"] = np.where(pos >= 0, ref.gen_id.to_numpy(np.int64)[np.maximum(pos, 0)], -1)
    return mine


def link_all(src, dst, skip):
    for f in Path(src).iterdir():
        if f.name in skip or f.is_dir():
            continue
        target = Path(dst) / f.name
        if not target.exists():
            target.symlink_to(f.resolve())


def cmd_residual(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = match(args.gen, args.ref_gen)
    cand = pd.read_parquet(Path(args.gen) / "candidates.parquet")
    if len(cand) != len(m) or not np.array_equal(cand.gen_id.to_numpy(), m.gen_id.to_numpy()):
        raise SystemExit("row order changed")
    res = cand[m.ref_id.to_numpy() < 0].reset_index(drop=True)
    res.to_parquet(out / "candidates.parquet", index=False)
    link_all(args.gen, out, {"candidates.parquet"})
    info = {"rows": int(len(cand)), "residual_rows": int(len(res)), "residual_queries": int(res.qidx.nunique()),
            "queries": int(cand.qidx.nunique())}
    (out / "residual.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def cmd_merge(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = match(args.gen, args.ref_gen)
    queries = m.qidx.unique() if len(m) else pd.read_parquet(Path(args.gen) / "queries.parquet", columns=["qidx"]).qidx.unique()
    queries = np.union1d(queries, pd.read_parquet(Path(args.gen) / "queries.parquet", columns=["qidx"]).qidx.to_numpy())
    ref = pd.read_parquet(Path(args.ref_scores) / "scores.parquet")
    ref = ref[ref.qidx.isin(queries)]
    values = [c for c in ref.columns if c not in KEYCOLS]
    base = ref[ref.source.isin([0, 1])]
    rg = ref[ref.source.eq(2)]
    pos = pd.Index((rg.qidx.to_numpy(np.int64) << 32) | rg.id.to_numpy(np.int64)).get_indexer(
        (m.qidx.to_numpy(np.int64) << 32) | m.ref_id.to_numpy(np.int64))
    found = (m.ref_id.to_numpy() >= 0) & (pos >= 0)
    if ((m.ref_id.to_numpy() >= 0) & (pos < 0)).any():
        raise SystemExit(f"{int(((m.ref_id.to_numpy() >= 0) & (pos < 0)).sum()):,} listed production rows without a production score")
    gen_rows = pd.DataFrame({"qidx": m.qidx.to_numpy()[found], "source": np.int8(2), "id": m.gen_id.to_numpy()[found]})
    for c in values:
        gen_rows[c] = rg[c].to_numpy()[pos[found]]
    parts = [base, gen_rows]
    n_res = 0
    if (~found).any():
        if not args.residual_scores:
            raise SystemExit(f"{int((~found).sum()):,} rows need --residual-scores")
        rs = pd.read_parquet(Path(args.residual_scores) / "scores.parquet")
        rs = rs[rs.source.eq(2)]
        want = m[~found]
        p2 = pd.Index((rs.qidx.to_numpy(np.int64) << 32) | rs.id.to_numpy(np.int64)).get_indexer(
            (want.qidx.to_numpy(np.int64) << 32) | want.gen_id.to_numpy(np.int64))
        if (p2 < 0).any():
            raise SystemExit(f"{int((p2 < 0).sum()):,} residual rows without a residual score")
        r_rows = pd.DataFrame({"qidx": want.qidx.to_numpy(), "source": np.int8(2), "id": want.gen_id.to_numpy()})
        for c in values:
            r_rows[c] = rs[c].to_numpy()[p2]
        parts.append(r_rows)
        n_res = len(r_rows)
    scores = pd.concat(parts, ignore_index=True)
    scores["source"] = scores.source.astype(ref.source.dtype)
    scores.to_parquet(out / "scores.parquet", index=False)
    info = {"gen_run": str(args.gen), "ref_gen": str(args.ref_gen), "ref_scores": str(args.ref_scores), "residual_scores": args.residual_scores,
            "pool_pubchem_rows": int(len(base)), "generated_rows_reused": int(found.sum()), "generated_rows_residual": int(n_res)}
    (out / "config.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def cmd_wide(args):
    sys.path.insert(0, str(ROOT / "scripts"))
    import wide_fingerprints as W
    t0 = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_wide = Path(args.ref_wide)
    q = pd.read_parquet(ROOT / "runs/m1_20261011T042236Z/queries.parquet", columns=["qidx", "fold"])
    mine = keyed_rows(args.gen)
    mine = mine[mine.qidx.isin(q.qidx[q.fold.eq(args.fold)])]
    ids = np.unique(mine.gen_id.to_numpy(np.int64))
    st = pd.read_parquet(Path(args.gen) / "structures.parquet", columns=["gen_id", "official_key", "output_smiles", "ecfp"]).set_index("gen_id").reindex(ids)
    ref_s = pd.read_parquet(Path(args.ref_gen) / "structures.parquet", columns=["gen_id", "official_key"])
    ref_id = pd.Series(ref_s.gen_id.to_numpy(), index=ref_s.official_key.to_numpy()).reindex(st.official_key.to_numpy()).to_numpy()
    ref_ids_arr = np.load(ref_wide / "gen_ids.npy")
    ref_raw = np.load(ref_wide / "gen_raw.npy", mmap_mode="r")
    ref_ok = np.load(ref_wide / "gen_ok.npy")
    at = np.full(len(ids), -1, np.int64)
    have = ~np.isnan(ref_id.astype(float))
    loc = np.searchsorted(ref_ids_arr, ref_id[have].astype(np.int64))
    loc = np.minimum(loc, len(ref_ids_arr) - 1)
    hit = ref_ids_arr[loc] == ref_id[have].astype(np.int64)
    at[np.flatnonzero(have)[hit]] = loc[hit]
    raw = np.zeros((len(ids), ref_raw.shape[1]), np.uint8)
    ok = np.zeros(len(ids), bool)
    copy = at >= 0
    order = np.argsort(at[copy], kind="stable")
    rows_c = np.flatnonzero(copy)[order]
    raw[rows_c] = ref_raw[at[copy][order]]
    ok[rows_c] = ref_ok[at[copy][order]]
    todo = np.flatnonzero(~copy)
    counts = {}
    if len(todo):
        stored = np.frombuffer(b"".join(st.ecfp.to_numpy()[todo].tolist()), np.uint8).reshape(len(todo), -1)
        smiles = st.output_smiles.to_numpy(dtype=object)[todo]
        keys = st.official_key.to_numpy(dtype=object)[todo]
        tmp = out / "chunks"
        tmp.mkdir(exist_ok=True)
        step = 2000
        tasks = [("gen", k, smiles[s:s + step], True, stored[s:s + step], keys[s:s + step], tmp / f"gen_{k}.npz")
                 for k, s in enumerate(range(0, len(todo), step))]
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=W._init) as pool:
            for name, k, c in pool.imap_unordered(W._chunk, tasks):
                for key, v in c.items():
                    counts[key] = counts.get(key, 0) + v
        for k, s in enumerate(range(0, len(todo), step)):
            z = np.load(tmp / f"gen_{k}.npz")
            raw[todo[s:s + step]] = z["bits"]
            ok[todo[s:s + step]] = z["ok"]
            os.unlink(tmp / f"gen_{k}.npz")
            os.unlink(str(tmp / f"gen_{k}.npz") + ".json")
        tmp.rmdir()
    np.save(out / "gen_raw.npy", raw)
    np.save(out / "gen_ids.npy", ids)
    np.save(out / "gen_ok.npy", ok)
    for f in ref_wide.iterdir():
        if f.name.startswith(("pool_", "pc_", "selected", "selection")) and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    info = {"fold": args.fold, "structures": int(len(ids)), "copied": int(copy.sum()), "computed": int(len(todo)), "counts": counts,
            "minutes": round((time.monotonic() - t0) / 60, 1)}
    (out / "wide.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def cmd_align(args):
    """Structure records of the keys the production run also generated, taken from the production run (its first occurrence chose
    the SMILES; a masked run over fewer queries may pick another representation of the same official key, which changes the
    SMILES-based NP-likeness feature). New keys keep their own record. The original table is kept as structures_own.parquet."""
    gen = Path(args.gen)
    own_path = gen / "structures_own.parquet"
    if not own_path.is_file():
        os.replace(gen / "structures.parquet", own_path)
    own = pd.read_parquet(own_path)
    ref = pd.read_parquet(Path(args.ref_gen) / "structures.parquet").drop(columns=["gen_id"]).drop_duplicates("official_key")
    pos = pd.Index(ref.official_key.to_numpy(dtype=object)).get_indexer(own.official_key.to_numpy(dtype=object))
    hit = pos >= 0
    out = own.copy()
    changed = {}
    for c in ref.columns:
        if c == "official_key" or c not in out:
            continue
        new = out[c].to_numpy(dtype=object if out[c].dtype == object else None).copy()
        refv = ref[c].to_numpy(dtype=object if ref[c].dtype == object else None)[pos[hit]]
        before = new[hit]
        changed[c] = int(sum(1 for a, b in zip(before, refv) if not (a == b if not isinstance(a, float) else (a == b or (a != a and b != b)))))
        new[hit] = refv
        out[c] = pd.Series(new, index=out.index).astype(own[c].dtype)
    out.to_parquet(gen / "structures.parquet", index=False)
    info = {"structures": int(len(own)), "shared_with_production": int(hit.sum()), "records_changed": changed}
    (gen / "align.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def cmd_cfix(args):
    """Model C's score of generated rows the production C tables already scored (same fold model, same query logits, same bits):
    the production value, so GPU summation order (it follows the table's chunking) cannot differ in the last bits."""
    table = Path(args.out) / "candidates.parquet"
    mine = pd.read_parquet(table)
    key = pd.read_parquet(Path(args.gen) / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id").official_key.to_numpy(dtype=object)
    ref = pd.read_parquet(Path(args.ref_scores) / "candidates.parquet", columns=["qidx", "gen_id", "m2"])
    rkey = pd.read_parquet(Path(args.ref_gen) / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id").official_key.to_numpy(dtype=object)
    ref = ref[ref.qidx.isin(mine.qidx.unique())]
    mk, rk = key[mine.gen_id.to_numpy(np.int64)], rkey[ref.gen_id.to_numpy(np.int64)]
    codes = pd.Index(pd.unique(np.concatenate([mk, rk])))
    pk = lambda q, k: (np.asarray(q, np.int64) << 32) | codes.get_indexer(k).astype(np.int64)  # noqa: E731
    pos = pd.Index(pk(ref.qidx, rk)).get_indexer(pk(mine.qidx, mk))
    hit = pos >= 0
    old = mine.m2.to_numpy().copy()
    new = old.copy()
    new[hit] = ref.m2.to_numpy()[pos[hit]].astype(old.dtype)
    mine["m2"] = new
    mine.to_parquet(table, index=False)
    info = {"rows": int(len(mine)), "production_rows": int(hit.sum()), "values_changed": int((old[hit] != new[hit]).sum()),
            "max_abs_change": float(np.max(np.abs(old[hit] - new[hit]))) if hit.any() else 0.0}
    (Path(args.out) / "cfix.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["residual", "merge", "wide", "align", "cfix"])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--ref-gen", required=True)
    ap.add_argument("--ref-scores")
    ap.add_argument("--residual-scores")
    ap.add_argument("--ref-wide")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    {"residual": cmd_residual, "merge": cmd_merge, "wide": cmd_wide, "align": cmd_align, "cfix": cmd_cfix}[args.cmd](args)


if __name__ == "__main__":
    main()
