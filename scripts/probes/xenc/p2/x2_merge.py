#!/usr/bin/env python
"""XENC P2: one export per fold for the P2 lists (main and C_strict), merged from P1's export and the two P2 increments, in P1's file
layout (xenc_feats.FoldInputs and xenc_export.recompute_ll read it unchanged).

Sources per fold k (a triple's evidence does not depend on the list it sits in; R20-b's scoring in all three):
  0  P1's export        runs/probes/xenc/p1/export/f<k>       (keys (base, 0|1|2, id))
  1  p2/inc/export/f<k>                                        (keys (base, 0|1|2, id); triples missing from P1's export)
  2  p2/inc_res/export/f<k>                                    (C_strict residual generated rows: exported as (base, 2, res_low id),
                                                                 merged as (base, 3, res_low id))
--sources placebo (the five-fold shuffled-spectra control): sources p2/sh_inc/export/f<k> (keys (base, 0|1|2, id)) and
p2/sh_res/export/f<k> (residual rows, exported as (base, 2, res_low id), merged as (base, 3, res_low id)), both prepared with P1's L-e rule
(--shuffle-spectra --donor-rule pairlab: PAIRLAB's placebo of the base instance, observed peaks only); merged into p2/export_sh/f<k> with
a prep.json carrying donor_rule pairlab (xenc_export.placebo_check reads it).
Merged = the triples of p2/base/triples_f<k> and p2/base_cs/triples_f<k> (sorted by base, source, id), each taken from the first source
holding it (0, then 1, then 2; every triple must be found). Spectra are per base query: the base's spectrum rows, curated peaks and
condition rows are taken from the first source holding the base and must be equal (bit for bit) in every other source holding it.
Pairs = per base, used spectrum (the base's order) x candidate (P1's layout: pair0 + ordinal x n_cand + candidate), each pair's per-pair
and per-peak arrays gathered from its candidate's source (the source pair's candidate, spectrum j and peak count are checked).

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_merge.py --fold 0
"""
import argparse
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402
import xenc_export as XE  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPEC_COLS = ["j", "lib_row", "peak_row", "precursor_mz", "adduct", "used", "n_peaks"]


SOURCES = {"real": (lambda k: [x2c.P1_EXPORT / f"f{k}", x2c.INC / "export" / f"f{k}", x2c.INC_RES / "export" / f"f{k}"], 2),
           "placebo": (lambda k: [x2c.SH_INC / "export" / f"f{k}", x2c.SH_RES / "export" / f"f{k}"], 1)}


def source_dirs(k, sources="real"):
    return SOURCES[sources][0](k)


def prep_kind(d):
    """(shuffle_spectra, donor_rule) of an export directory's prep.json (P1's export: its own prep.json)."""
    p = d / "prep.json"
    if not p.is_file():
        return None
    r = x2c.read_json(p)
    return bool(r.get("shuffle_spectra")), r.get("donor_rule")


def load(d, remap_src=None):
    if not (d / "SCORED.json").is_file():
        return None
    e = {"dir": d, "cands": pd.read_parquet(d / "cands.parquet"), "bases": pd.read_parquet(d / "bases.parquet"),
         "specs": pd.read_parquet(d / "specs.parquet"), "pairs": pd.read_parquet(d / "pairs.parquet"),
         "spec_mz": np.load(d / "spec_mz.npy"), "spec_y": np.load(d / "spec_y.npy"), "spec_cond": np.load(d / "spec_cond.npy"),
         "scored": x2c.read_json(d / "SCORED.json"), "scored_sha256": x2c.sha256(d / "SCORED.json")}
    if "peak_row" not in e["specs"]:
        e["specs"]["peak_row"] = e["specs"]["lib_row"]
    if remap_src is not None:
        s = e["cands"].source.to_numpy().copy()
        s[s == remap_src[0]] = remap_src[1]
        e["cands"]["source"] = s.astype(np.int8)
    e["key"] = pd.Index(x2c.key3(e["cands"].qidx_base, e["cands"].source, e["cands"].id))
    e["base_index"] = pd.Index(e["bases"].qidx_base.to_numpy(np.int64))
    return e


def merge_fold(k, out_root, sources="real"):
    t0 = time.monotonic()
    d = out_root / f"f{k}"
    d.mkdir(parents=True, exist_ok=True)
    srcs = []
    res_i = SOURCES[sources][1]
    kinds = []
    for i, sd in enumerate(source_dirs(k, sources)):
        srcs.append(load(sd, remap_src=(2, x2c.SRC_RES) if i == res_i else None))
        kinds.append(prep_kind(sd) if srcs[-1] is not None else None)
    if srcs[0] is None:
        raise SystemExit(f"fold {k}: the first source ({source_dirs(k, sources)[0]}) is missing")
    want = (True, "pairlab") if sources == "placebo" else (False, None)
    if any(kd is not None and kd != want for kd in kinds):
        raise SystemExit(f"fold {k}: source exports of another kind than {sources}: {kinds}")
    need = pd.concat([pd.read_parquet(x2c.BASE / f"triples_f{k}.parquet"), pd.read_parquet(x2c.BASE_CS / f"triples_f{k}.parquet")],
                     ignore_index=True).drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
    nk = x2c.key3(need.qidx_base, need.source, need.id)
    c_src = np.full(len(need), -1, np.int64)
    c_idx = np.full(len(need), -1, np.int64)
    for i, e in enumerate(srcs):
        if e is None:
            continue
        pos = e["key"].get_indexer(nk)
        take = (c_src < 0) & (pos >= 0)
        c_src[take], c_idx[take] = i, pos[take]
    if (c_src < 0).any():
        miss = need[c_src < 0]
        raise SystemExit(f"fold {k}: {len(miss):,} triples in no source (e.g. {miss.head(3).to_dict('records')})")
    # ---- candidates
    cand_parts = []
    for i, e in enumerate(srcs):
        if e is None:
            continue
        m = c_src == i
        cand_parts.append((np.flatnonzero(m), e["cands"].iloc[c_idx[m]][["qidx_base", "source", "id", "formula", "smiles"]].reset_index(drop=True)))
    cands = pd.concat([p for _, p in cand_parts], ignore_index=True)
    order = np.concatenate([ix for ix, _ in cand_parts])
    cands = cands.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)
    if not np.array_equal(x2c.key3(cands.qidx_base, cands.source, cands.id), nk):
        raise SystemExit(f"fold {k}: merged candidate order")
    # ---- bases and spectra (from the first source holding the base; equal in every other)
    bases = np.unique(need.qidx_base.to_numpy(np.int64))
    b_src = np.full(len(bases), -1, np.int64)
    b_row = np.full(len(bases), -1, np.int64)
    spec_check = {}
    for i, e in enumerate(srcs):
        if e is None:
            continue
        pos = e["base_index"].get_indexer(bases)
        take = (b_src < 0) & (pos >= 0)
        b_src[take], b_row[take] = i, pos[take]
    if (b_src < 0).any():
        raise SystemExit(f"fold {k}: bases in no source")
    spec_rows, base_rows = [], []
    for bi, b in enumerate(bases):
        e = srcs[b_src[bi]]
        r = e["bases"].iloc[b_row[bi]]
        spec_rows.append((b_src[bi], int(r.spec0), int(r.n_spec)))
        base_rows.append(r)
    # vectorised gather of spectra rows and their peaks by source
    tot_specs = sum(ns for _, _, ns in spec_rows)
    specs_out = []
    for (si, s0, ns) in spec_rows:
        specs_out.append(srcs[si]["specs"].iloc[s0:s0 + ns])
    specs = pd.concat(specs_out, ignore_index=True)
    if len(specs) != tot_specs:
        raise SystemExit("spectra count")
    used = specs.used.to_numpy(bool)
    npk_spec = specs.n_peaks.to_numpy(np.int64)
    new_peak0 = np.where(used, np.cumsum(np.where(used, npk_spec, 0)) - np.where(used, npk_spec, 0), -1)
    # peaks and condition rows
    src_of_spec = np.repeat([si for si, _, _ in spec_rows], [ns for _, _, ns in spec_rows])
    old_peak0 = specs.peak0.to_numpy(np.int64)
    spec_global = np.concatenate([np.arange(s0, s0 + ns) for _, s0, ns in spec_rows]) if spec_rows else np.zeros(0, np.int64)
    spec_cond = np.empty((len(specs), srcs[0]["spec_cond"].shape[1]), np.float32)
    n_pk_total = int(npk_spec[used].sum())
    spec_mz = np.empty(n_pk_total, srcs[0]["spec_mz"].dtype)
    spec_y = np.empty(n_pk_total, srcs[0]["spec_y"].dtype)
    for i, e in enumerate(srcs):
        if e is None:
            continue
        m = src_of_spec == i
        spec_cond[m] = e["spec_cond"][spec_global[m]]
        mu = m & used
        idx, _ = _ranges(old_peak0[mu], npk_spec[mu])
        dst, _ = _ranges(new_peak0[mu], npk_spec[mu])
        spec_mz[dst] = e["spec_mz"][idx]
        spec_y[dst] = e["spec_y"][idx]
    # every other source holding a base: same spectra, peaks and condition rows
    for i, e in enumerate(srcs):
        if e is None:
            continue
        pos = e["base_index"].get_indexer(bases)
        other = (pos >= 0) & (b_src != i)
        n_cmp, n_bad = 0, 0
        for bi in np.flatnonzero(other):
            r = e["bases"].iloc[pos[bi]]
            sp_o = e["specs"].iloc[int(r.spec0):int(r.spec0) + int(r.n_spec)]
            ch = srcs[b_src[bi]]
            rr = ch["bases"].iloc[b_row[bi]]
            sp_c = ch["specs"].iloc[int(rr.spec0):int(rr.spec0) + int(rr.n_spec)]
            ok = len(sp_o) == len(sp_c) and all(np.array_equal(sp_o[c].to_numpy(), sp_c[c].to_numpy()) for c in SPEC_COLS)
            if ok:
                uo, uc = sp_o.used.to_numpy(bool), sp_c.used.to_numpy(bool)
                io, _ = _ranges(sp_o.peak0.to_numpy(np.int64)[uo], sp_o.n_peaks.to_numpy(np.int64)[uo])
                ic, _ = _ranges(sp_c.peak0.to_numpy(np.int64)[uc], sp_c.n_peaks.to_numpy(np.int64)[uc])
                ok = (np.array_equal(e["spec_mz"][io], ch["spec_mz"][ic]) and np.array_equal(e["spec_y"][io], ch["spec_y"][ic])
                      and np.array_equal(e["spec_cond"][int(r.spec0):int(r.spec0) + int(r.n_spec)], ch["spec_cond"][int(rr.spec0):int(rr.spec0) + int(rr.n_spec)]))
            n_cmp += 1
            n_bad += int(not ok)
        spec_check[f"source{i}"] = {"bases_compared": n_cmp, "bases_differing": n_bad}
    if any(v["bases_differing"] for v in spec_check.values()):
        raise SystemExit(f"fold {k}: spectra differ between sources {spec_check}")
    specs = specs.assign(qidx_base=specs.qidx_base.to_numpy(np.int64), peak0=new_peak0)
    # ---- merged bases
    cb = cands.qidx_base.to_numpy(np.int64)
    cand0 = np.searchsorted(cb, bases)
    n_cand = np.searchsorted(cb, bases, side="right") - cand0
    sb = specs.qidx_base.to_numpy(np.int64)
    spec0 = np.searchsorted(sb, bases)
    n_spec = np.searchsorted(sb, bases, side="right") - spec0
    n_used = np.add.reduceat(used.astype(np.int64), spec0) if len(specs) else np.zeros(len(bases), np.int64)
    n_used = np.where(n_spec > 0, n_used, 0)
    n_pairs = n_used * n_cand
    pair0 = np.cumsum(n_pairs) - n_pairs
    bt = pd.DataFrame({"qidx_base": bases, "query_id": [r.query_id for r in base_rows], "donor_query_id": [r.donor_query_id for r in base_rows],
                       "cand0": cand0, "n_cand": n_cand, "spec0": spec0, "n_spec": n_spec, "n_used": n_used, "pair0": pair0, "n_pairs": n_pairs})
    # ---- pairs: base, used ordinal u, candidate c
    P = int(n_pairs.sum())
    pb = np.repeat(np.arange(len(bases)), n_pairs)
    within = np.arange(P, dtype=np.int64) - np.repeat(pair0, n_pairs)
    ncb = np.repeat(n_cand, n_pairs)
    u, cl = within // np.maximum(ncb, 1), within % np.maximum(ncb, 1)
    cand = np.repeat(cand0, n_pairs) + cl
    used_idx = np.flatnonzero(used)
    used0 = np.cumsum(n_used) - n_used
    # the u-th used spectrum of base b: used rows are in base order (specs sorted by base); first used row of base b = used0[b]
    spec = used_idx[np.repeat(used0, n_pairs) + u]
    npk = npk_spec[spec]
    pk0 = np.cumsum(npk) - npk
    pairs = pd.DataFrame({"cand": cand.astype(np.int32), "spec": spec.astype(np.int32), "pk0": pk0.astype(np.int64), "npk": npk.astype(np.int16)})
    # source pair of each merged pair
    psrc = c_src[cand]
    src_pair = np.full(P, -1, np.int64)
    for i, e in enumerate(srcs):
        if e is None:
            continue
        m = psrc == i
        if not m.any():
            continue
        sbr = e["base_index"].get_indexer(bases[pb[m]])
        if (sbr < 0).any():
            raise SystemExit(f"fold {k}: source {i} misses a base of its candidates")
        eb = e["bases"]
        sp = (eb.pair0.to_numpy(np.int64)[sbr] + u[m] * eb.n_cand.to_numpy(np.int64)[sbr]
              + (c_idx[cand[m]] - eb.cand0.to_numpy(np.int64)[sbr]))
        if not (np.array_equal(e["pairs"].cand.to_numpy(np.int64)[sp], c_idx[cand[m]])
                and np.array_equal(e["specs"].j.to_numpy()[e["pairs"].spec.to_numpy(np.int64)[sp]], specs.j.to_numpy()[spec[m]])
                and np.array_equal(e["pairs"].npk.to_numpy(np.int64)[sp], npk[m])):
            raise SystemExit(f"fold {k}: source {i} pair layout mismatch")
        src_pair[m] = sp
    # ---- arrays
    arrays_rec = {}
    pp_total = int(npk.sum())
    for fam in xc.FAMILIES:
        for name, (shape_kind, dt) in XE.arrays_of(fam).items():
            shape = {"pair": (P,), "pair8": (P, XE.N_MISS), "peak": (pp_total,)}[shape_kind]
            out = np.empty(shape, dt)
            for i, e in enumerate(srcs):
                if e is None:
                    continue
                m = psrc == i
                if not m.any():
                    continue
                a = np.load(e["dir"] / f"{fam}_{name}.npy", mmap_mode="r")
                if shape_kind in ("pair", "pair8"):
                    out[m] = a[src_pair[m]]
                else:
                    sidx, _ = _ranges(e["pairs"].pk0.to_numpy(np.int64)[src_pair[m]], npk[m])
                    didx, _ = _ranges(pk0[m], npk[m])
                    out[didx] = a[sidx]
            np.save(d / f"{fam}_{name}.npy", out)
            arrays_rec[f"{fam}_{name}.npy"] = x2c.sha256(d / f"{fam}_{name}.npy")
            del out
    cands.to_parquet(d / "cands.parquet", index=False)
    specs.to_parquet(d / "specs.parquet", index=False)
    pairs.to_parquet(d / "pairs.parquet", index=False)
    bt.to_parquet(d / "bases.parquet", index=False)
    np.save(d / "spec_cond.npy", spec_cond)
    np.save(d / "spec_mz.npy", spec_mz)
    np.save(d / "spec_y.npy", spec_y)
    devices = sorted({dev for e in srcs if e is not None for dev in e["scored"]["devices"]})
    if sources == "placebo":
        x2c.write_json(d / "prep.json", {"shuffle_spectra": True, "donor_rule": "pairlab", "merged_by": "x2_merge.py --sources placebo",
                                         "sources_prep_sha256": [x2c.sha256(e["dir"] / "prep.json") if e is not None else None for e in srcs]})
    rep = {"fold": k, "sources_kind": sources, "candidates": int(len(cands)), "candidates_by_source_export": [int((c_src == i).sum()) for i in range(len(srcs))],
           "candidates_by_key_source": [int((cands.source == s).sum()) for s in (0, 1, 2, 3)], "bases": int(len(bases)),
           "bases_by_source_export": [int((b_src == i).sum()) for i in range(len(srcs))], "spectra": int(len(specs)), "used_spectra": int(used.sum()),
           "pairs": P, "pair_peaks": pp_total, "spectra_equal_across_sources": spec_check,
           "sources": [None if e is None else {"dir": str(e["dir"]), "SCORED_sha256": e["scored_sha256"], "devices": e["scored"]["devices"],
                                               "models": e["scored"]["models"]} for e in srcs],
           "devices": devices, "arrays_sha256": arrays_rec,
           "files_sha256": {f: x2c.sha256(d / f) for f in ("cands.parquet", "specs.parquet", "pairs.parquet", "bases.parquet", "spec_cond.npy",
                                                            "spec_mz.npy", "spec_y.npy")},
           "triples_sha256": {"base": x2c.sha256(x2c.BASE / f"triples_f{k}.parquet"), "base_cs": x2c.sha256(x2c.BASE_CS / f"triples_f{k}.parquet")},
           "script_sha256": {"x2_merge.py": x2c.sha256(__file__), "x2c.py": x2c.sha256(x2c.HERE / "x2c.py")},
           "seconds": round(time.monotonic() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(d / "SCORED.json", rep)
    x2c.log(f"fold {k} merged: {rep['candidates']:,} candidates by export {rep['candidates_by_source_export']} / key source "
            f"{rep['candidates_by_key_source']}, {P:,} pairs, {pp_total:,} pair-peaks; spectra checks {spec_check}; {rep['seconds']} s")
    return rep


def _ranges(starts, counts):
    counts = np.asarray(counts, np.int64)
    tot = int(counts.sum())
    within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(np.asarray(starts, np.int64), counts) + within, within


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", default=None, help="default: p2/export (real), p2/export_sh (placebo)")
    ap.add_argument("--sources", choices=("real", "placebo"), default="real")
    args = ap.parse_args()
    out = Path(args.out) if args.out else (x2c.EXPORT if args.sources == "real" else x2c.EXPORT_SH)
    for k in [int(f) for f in args.fold.split(",") if f != ""]:
        merge_fold(k, out, args.sources)


if __name__ == "__main__":
    main()
