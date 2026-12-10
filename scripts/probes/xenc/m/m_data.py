#!/usr/bin/env python
"""XENC-M data units (implementer A; registration appendix R22-b / R22-c, R22 supplement 1 item 2; design runs/probes/xenc/m/design_m.md 4.5).

A unit = one list set (P2's names / pins) on one export (P2's per-peak evidence), aligned with P1's xenc_feats.FoldInputs(k, export,
base_dir, build_tokens=False) (lists, rows, the (row, used spectrum) LP layout and the pair / pair-peak indices: the alignment P1 / P2's
known answers proved). Units (CONTRACT.md section 1): main_f<k>, cs_f<k>, sh_f<k>, shcs_f<k> (k 0..4), ext_b<b> (b 0..4).
Written under runs/probes/xenc/m/data/<unit>/ (unit.json + .npy); the per-export derived arrays (PEAK38 per observed peak, REL bit sets
per spectrum, missed-peak consensus, COND13) under data/xp_<cv|sh|ext>_f<k>/ (shared by the units on one export). The per-peak evidence
EV9 (float32) and the missed-peak entries are read from the P2 export at load time (m_feats.ev9_block: float64 -> float32; file sizes and
mtimes checked against the record of the build, full sha256 in the KAT): the export is P2's registered asset and is never written.

Per list: qidx, qidx_base, view, fold, row0, n_rows, ans (answer row offset, -1 none), ans_pinned, n_mov, n_spec, active (n_spec >= 1
and n_mov >= 2; inactive lists keep X = W: e = 0), dev (S_g6''s 'dev' column via x2_train.dev_flags_p2; main / sh units only),
w_hot (x2_train.w_hot_p2; main / sh only), s_star (CV main: p2/base/inst_f<k>; C_strict: s_star_new of runs/probes/c_strict/work/batch/
ranks.parquet, the high-branch variable; ext: p2/ext_export/base/inst_f<b>; NaN = missing), phi_raw (m_feats PHI4), leader (W's movable
leader, index among the movable rows), ans_mov (answer index among the movable rows, -1).
Per row: row_list, pos, pinned, is_answer, a_lin (names.a), a_u (m_feats.z_by_list of u), u (CV: names.w1; ext: rows_f<b>.unshifted),
final (names.w1), source, id, row_lp0. Per LP entry (row, used spectrum j): lp_pair (export pair), lp_spec (export spectrum), lp_cls
(CLS22, float32).

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_data.py build [--units main_f0,...|all] [--workers 4]
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_data.py kat [--lists 500 --spectra 300]
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc  # noqa: E402
import m_feats as F  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

UNIT_VERSION = "m_data_v1"
EXPORT_FILES = ([f"{f}_q.npy" for f in F.VOCAB] + [f"{f}_{x}.npy" for f in F.FFAM for x in ("expl", "logq", "hit")]
                + [f"{f}_bad.npy" for f in F.FAMILIES] + [f"{f}_miss_{x}.npy" for f in F.VOCAB for x in ("p", "mz", "loss")]
                + [f"{f}_{x}.npy" for f in F.VOCAB for x in ("cos", "unm", "ll")] + [f"{f}_{x}.npy" for f in F.FFAM for x in ("pnull", "matched", "ll")]
                + ["spec_mz.npy", "spec_y.npy", "spec_cond.npy", "pairs.parquet", "specs.parquet", "bases.parquet", "cands.parquet"])


# ---------------------------------------------------------------------------------------------------------------------------------
def unit_spec(name):
    """Sources of a unit (CONTRACT.md section 1)."""
    kind, _, idx = name.rpartition("_")
    if not idx[1:].isdigit() or kind not in ("main", "cs", "sh", "shcs", "ext"):
        raise ValueError(f"unknown unit {name}")
    k = int(idx[1:])
    if kind == "ext":
        if idx[0] != "b" or not 0 <= k < len(mc.EXT_BATCHES):
            raise ValueError(name)
        return {"name": name, "kind": kind, "k": k, "export_dir": mc.EXT_ROOT / "export", "base_dir": mc.EXT_ROOT / "base", "xp": f"xp_ext_f{k}",
                "dev": False, "cs": False}
    if idx[0] != "f" or k not in mc.FOLDS:
        raise ValueError(name)
    export = mc.P2_EXPORT_SH if kind in ("sh", "shcs") else mc.P2_EXPORT
    base = mc.P2_BASE_CS if kind in ("cs", "shcs") else mc.P2_BASE
    return {"name": name, "kind": kind, "k": k, "export_dir": export, "base_dir": base, "xp": f"xp_{'sh' if kind in ('sh', 'shcs') else 'cv'}_f{k}",
            "dev": kind in ("main", "sh"), "cs": kind in ("cs", "shcs")}


ALL_UNITS = tuple([f"{p}_f{k}" for p in ("main", "cs", "sh", "shcs") for k in mc.FOLDS] + [f"ext_b{b}" for b in range(len(mc.EXT_BATCHES))])


def unit_for(export_dir, base_dir, k):
    """The unit of an x2_ranks D's FoldInputs (export root or export/f<k>, base directory, fold / batch)."""
    e = Path(export_dir).resolve()
    if e.name == f"f{k}":
        e = e.parent
    b = Path(base_dir).resolve()
    for name in ALL_UNITS:
        s = unit_spec(name)
        if s["k"] == int(k) and Path(s["export_dir"]).resolve() == e and Path(s["base_dir"]).resolve() == b:
            return name
    raise SystemExit(f"no XENC-M unit for export {e}, base {b}, k {k}")


def export_record(d):
    """size and mtime of every export file a unit reads (checked at load)."""
    return {f: [os.path.getsize(d / f), int(os.path.getmtime(d / f))] for f in EXPORT_FILES if (d / f).is_file()}


def export_sha(d):
    return {f: mc.sha256(d / f) for f in EXPORT_FILES if (d / f).is_file()}


# ---------------------------------------------------------------------------------------------------------------------------------
def build_xp(tag_dir, export_fold_dir, log=mc.log):
    """Per-export derived arrays: PEAK38 (used spectra's curated peaks), REL bit sets (flattened n x n per used spectrum), COND13,
    missed-peak consensus. Re-entrant (xp.json)."""
    out = Path(tag_dir)
    if (out / "xp.json").is_file():
        return mc.read_json(out / "xp.json")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    d = Path(export_fold_dir)
    specs = pd.read_parquet(d / "specs.parquet")
    mz, y = np.load(d / "spec_mz.npy"), np.load(d / "spec_y.npy")
    n = specs.n_peaks.to_numpy(np.int64)
    p0 = specs.peak0.to_numpy(np.int64)
    used = specs.used.to_numpy(bool)
    prec = specs.precursor_mz.to_numpy(np.float64)
    adduct = specs.adduct.astype(str).to_numpy()
    peak = np.zeros((len(mz), F.N_PEAK), np.float32)
    rel0 = np.full(len(specs), -1, np.int64)
    sizes = np.where(used & (n > 0), n * n, 0)
    rel0[used & (n > 0)] = (np.cumsum(sizes) - sizes)[used & (n > 0)]
    rel = np.zeros(int(sizes.sum()), np.uint32)
    covered = np.zeros(len(mz), bool)
    for s in np.flatnonzero(used & (n > 0)):
        a, m = p0[s], n[s]
        if covered[a:a + m].any():
            raise SystemExit(f"{d}: spectrum {s}'s peaks overlap another's")
        covered[a:a + m] = True
        if not (np.diff(mz[a:a + m]) > 0).all():
            raise SystemExit(f"{d}: spectrum {s}'s peaks are not in strictly ascending m/z order")
        peak[a:a + m] = F.peak_block(mz[a:a + m], y[a:a + m], prec[s]).astype(np.float32)
        rel[rel0[s]:rel0[s] + m * m] = F.relation_bits(mz[a:a + m], prec[s], adduct[s]).reshape(-1)
    cond = np.load(d / "spec_cond.npy")
    if cond.shape[1] != 23:
        raise SystemExit(f"{d}: condition vector width {cond.shape[1]}")
    cond13 = np.ascontiguousarray(cond[:, list(F.COND_KEEP)], np.float32)
    # missed-peak consensus per pair (vocabulary families x 8 slots)
    pairs_n = len(pd.read_parquet(d / "pairs.parquet", columns=["npk"]))
    mp = np.stack([np.load(d / f"{f}_miss_p.npy", mmap_mode="r") for f in F.VOCAB], axis=1)
    mm = np.stack([np.load(d / f"{f}_miss_mz.npy", mmap_mode="r") for f in F.VOCAB], axis=1)
    bad = np.stack([np.load(d / f"{f}_bad.npy", mmap_mode="r") for f in F.VOCAB], axis=1)
    if mp.shape != (pairs_n, 3, F.N_MISS):
        raise SystemExit(f"{d}: miss arrays {mp.shape}")
    valid = (mp > 0) & ~bad[:, :, None]
    cons = np.zeros(mp.shape, np.uint8)
    for a in range(0, pairs_n, 200_000):
        cons[a:a + 200_000] = F.miss_consensus(mm[a:a + 200_000], valid[a:a + 200_000])
    np.save(out / "peak38.npy", peak)
    np.save(out / "rel.npy", rel)
    np.save(out / "rel0.npy", rel0)
    np.save(out / "cond13.npy", cond13)
    np.save(out / "miss_cons.npy", cons)
    rec = {"export": str(d), "export_files": export_record(d), "spectra": int(len(specs)), "used_spectra": int(used.sum()),
           "peaks": int(len(mz)), "peaks_covered": int(covered.sum()), "rel_entries": int(len(rel)), "pairs": int(pairs_n),
           "valid_miss_slots": int(valid.sum()), "feature_version": F.FEATURE_VERSION, "code_sha256": mc.code_sha(),
           "files_sha256": {f: mc.sha256(out / f) for f in ("peak38.npy", "rel.npy", "rel0.npy", "cond13.npy", "miss_cons.npy")},
           "seconds": round(time.monotonic() - t0, 1), "made_utc": mc.utc()}
    if covered.sum() != sum(int(n[s]) for s in np.flatnonzero(used & (n > 0))):
        raise SystemExit(f"{d}: peak coverage")
    mc.write_json(out / "xp.json", rec)
    log(f"xp {out.name}: {rec['used_spectra']:,} spectra, {rec['peaks']:,} peaks, {rec['rel_entries']:,} pair bits, {rec['valid_miss_slots']:,} "
        f"valid missed slots; {rec['seconds']} s")
    return rec


def _sstar(spec, qidx):
    if spec["kind"] == "ext":
        t = pd.read_parquet(spec["base_dir"] / f"inst_f{spec['k']}.parquet", columns=["qidx", "s_star"]).set_index("qidx").s_star
    elif spec["cs"]:
        t = pd.read_parquet(mc.CS_SSTAR, columns=["qidx", "fold", "s_star_new"])
        t = t[t.fold == spec["k"]].set_index("qidx").s_star_new
    else:
        t = pd.read_parquet(spec["base_dir"] / f"inst_f{spec['k']}.parquet", columns=["qidx", "s_star"]).set_index("qidx").s_star
    return t.reindex(qidx).to_numpy(np.float64)


def build_unit(name, log=mc.log):
    """One unit (re-entrant: unit.json). FoldInputs gives the alignment; everything else from the export and the list files."""
    import xenc_feats as XF
    spec = unit_spec(name)
    out = mc.DATA / name
    if (out / "unit.json").is_file():
        return mc.read_json(out / "unit.json")
    t0 = time.monotonic()
    k = spec["k"]
    ed = Path(spec["export_dir"]) / f"f{k}"
    xp = build_xp(mc.DATA / spec["xp"], ed, log)
    p = XF.FoldInputs(k, spec["export_dir"], base_dir=spec["base_dir"], build_tokens=False, log=log)
    names = pd.read_parquet(spec["base_dir"] / f"names_f{k}.parquet")
    pins = pd.read_parquet(spec["base_dir"] / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"])
    if not (np.array_equal(names.pos.to_numpy(np.int64), p.row_pos) and np.array_equal(names.a.to_numpy(np.float64), p.row_a)
            and np.array_equal(pins.pinned.to_numpy(bool), p.row_pinned)):
        raise SystemExit(f"{name}: FoldInputs rows differ from names / pins")
    I, R = p.n_inst, p.n_rows
    row_list = p.inst_of_row.astype(np.int64)
    qidx_row = names.qidx.to_numpy(np.int64)
    final = names.w1.to_numpy(np.float64)
    if spec["kind"] == "ext":
        rows = pd.read_parquet(spec["base_dir"] / f"rows_f{k}.parquet", columns=["qidx", "pos", "unshifted", "final"])
        if not (np.array_equal(rows.qidx.to_numpy(np.int64), qidx_row) and np.array_equal(rows.pos.to_numpy(np.int64), p.row_pos)
                and np.array_equal(rows.final.to_numpy(np.float64), final)):
            raise SystemExit(f"{name}: rows_f{k} not aligned with names_f{k} (qidx, pos, final = w1)")
        u = rows.unshifted.to_numpy(np.float64)
    else:
        u = final.copy()
    a_u, sd_k = F.z_by_list(u, u, qidx_row)
    a_lin = p.row_a.copy()
    if spec["kind"] != "ext" and not np.array_equal(a_u, a_lin):
        raise SystemExit(f"{name}: a^u differs from names.a on a CV unit (no source shift in CV)")
    a_check = F.z_by_list(u, final, qidx_row)[0]
    shift_rows = final != u
    pinned = p.row_pinned.copy()
    mv = ~pinned
    n_mov = np.bincount(row_list, weights=mv, minlength=I).astype(np.int64)
    # per-list LP layout: all rows of a list share the used spectra (checked)
    n_spec = p.row_n_lp[p.inst_row0].astype(np.int64)
    if not np.array_equal(p.row_n_lp, n_spec[row_list]):
        raise SystemExit(f"{name}: rows of one list differ in their used spectra")
    first_lp = p.row_lp0[p.inst_row0]
    maxs = int(n_spec.max()) if I else 0
    lspec = np.full((I, max(maxs, 1)), -1, np.int64)
    for j in range(maxs):
        has = n_spec > j
        lspec[has, j] = p.lp_spec[first_lp[has] + j]
    lp_row = p.lp_row.astype(np.int64)
    lp_j = np.arange(p.n_lp) - p.row_lp0[lp_row]
    if not np.array_equal(p.lp_spec, lspec[row_list[lp_row], lp_j]):
        raise SystemExit(f"{name}: an LP entry's spectrum differs from its list's j-th used spectrum")
    specs = pd.read_parquet(ed / "specs.parquet", columns=["n_peaks", "used"])
    npk_spec = specs.n_peaks.to_numpy(np.int64)
    if not np.array_equal(p.lp_npk, npk_spec[p.lp_spec]) or not specs.used.to_numpy(bool)[p.lp_spec].all():
        raise SystemExit(f"{name}: LP peak counts / used flags differ from the spectra")
    active = (n_spec >= 1) & (n_mov >= 2)
    # W's movable leader (largest u, ties: smallest position) and the lead gap over the movable rows; answer index among movable rows
    leader = np.zeros(I, np.int64)
    lead_gap = np.zeros(I)
    ans_mov = np.full(I, -1, np.int64)
    mov_rank = np.cumsum(mv) - 1 - np.repeat(np.r_[0, np.cumsum(n_mov)[:-1]], p.inst_n_rows) if R else np.zeros(0, np.int64)
    ok_sd = sd_k[p.inst_row0] > 0
    for i in range(I):
        r0, nr = p.inst_row0[i], p.inst_n_rows[i]
        m = mv[r0:r0 + nr]
        if m.sum() >= 1:
            uu = u[r0:r0 + nr][m]
            order = np.lexsort((np.arange(len(uu)), -uu))
            leader[i] = order[0]
            if len(uu) >= 2 and ok_sd[i]:
                lead_gap[i] = (uu[order[0]] - uu[order[1]]) / sd_k[r0]
    has_ans = p.inst_ans >= 0
    ar = p.inst_row0 + np.maximum(p.inst_ans, 0)
    ans_mov[has_ans & mv[ar]] = mov_rank[ar[has_ans & mv[ar]]]
    s_star = _sstar(spec, p.inst_qidx)
    npk_l = np.where(lspec >= 0, npk_spec[np.maximum(lspec, 0)], 0)
    mean_npk = np.where(n_spec > 0, npk_l.sum(axis=1) / np.maximum(n_spec, 1), 0.0) / 64.0
    phi = np.stack([np.log(np.maximum(sd_k[p.inst_row0], 1e-6)), lead_gap, np.where(np.isfinite(s_star), s_star, 0.0), mean_npk], axis=1)
    # CLS22 per LP entry
    L = p.n_lp
    pair = p.lp_pair.astype(np.int64)
    sc = {}
    for f in F.FAMILIES:
        sc[f"{f}_ll"] = np.load(ed / f"{f}_ll.npy", mmap_mode="r")[pair].astype(np.float64)
        sc[f"{f}_bad"] = np.load(ed / f"{f}_bad.npy", mmap_mode="r")[pair].astype(bool)
    cls = np.zeros((L, F.N_CLS), np.float32)
    lp_mv = mv[lp_row]
    grp = row_list[lp_row] * 32 + lp_j
    cls[:, 0] = a_u[lp_row]
    for j, f in enumerate(F.FAMILIES):
        good = lp_mv & ~sc[f"{f}_bad"]
        z = F.z_within(sc[f"{f}_ll"], pd.factorize(grp)[0], good)
        cls[:, 1 + j] = np.where(lp_mv & sc[f"{f}_bad"], F.FLOOR, z)
    for j, f in enumerate(F.VOCAB):
        cls[:, 6 + j] = np.load(ed / f"{f}_cos.npy", mmap_mode="r")[pair]
        cls[:, 9 + j] = np.load(ed / f"{f}_unm.npy", mmap_mode="r")[pair]
    for j, f in enumerate(F.FFAM):
        cls[:, 12 + j] = np.load(ed / f"{f}_pnull.npy", mmap_mode="r")[pair]
        cls[:, 14 + j] = np.load(ed / f"{f}_matched.npy", mmap_mode="r")[pair]
    for j, f in enumerate(F.FAMILIES):
        cls[:, 16 + j] = sc[f"{f}_bad"]
    cls[:, 21] = p.lp_npk / 64.0
    if not np.isfinite(cls).all():
        raise SystemExit(f"{name}: non-finite CLS features")
    # dev / w_hot (main and placebo-main lists)
    dev = np.zeros(I, bool)
    w_hot = np.full(I, np.nan)
    wrec = None
    if spec["dev"]:
        import x2_train as X2T
        dev = X2T.dev_flags_p2(k, p.inst_qidx)
        wh, wrec = X2T.w_hot_p2()
        w_hot = wh.reindex(p.inst_qidx).to_numpy(np.float64)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"qidx": p.inst_qidx.astype(np.int64), "qidx_base": p.inst_qidx_base.astype(np.int64), "view": p.inst_view.astype(str),
              "row0": p.inst_row0.astype(np.int64), "n_rows": p.inst_n_rows.astype(np.int64), "ans": p.inst_ans.astype(np.int64),
              "ans_pinned": p.inst_ans_pinned.astype(bool), "n_mov": n_mov, "n_spec": n_spec, "active": active, "dev": dev, "w_hot": w_hot,
              "s_star": s_star, "phi_raw": phi, "leader": leader, "ans_mov": ans_mov, "lspec": lspec,
              "row_list": row_list, "pos": p.row_pos.astype(np.int64), "pinned": pinned, "is_answer": p.row_ans.astype(bool), "a_lin": a_lin,
              "a_u": a_u, "u": u, "final": final, "source": names.source.to_numpy(np.int64), "id": names.id.to_numpy(np.int64),
              "row_lp0": p.row_lp0.astype(np.int64), "lp_pair": pair, "lp_spec": p.lp_spec.astype(np.int64), "lp_cls": cls}
    for n_, v in arrays.items():
        np.save(out / f"{n_}.npy", v, allow_pickle=False)
    ext_shift = None
    if spec["kind"] == "ext":
        lists_shift = np.bincount(row_list, weights=shift_rows, minlength=I) > 0
        ext_shift = {"rows_with_shift": int(shift_rows.sum()), "lists_with_shift": int(lists_shift.sum()),
                     "a_u_equals_a_lin_on_unshifted_lists": bool(np.array_equal(a_u[~lists_shift[row_list]], a_lin[~lists_shift[row_list]])),
                     "rows_a_u_ne_a_lin": int((a_u != a_lin).sum()),
                     "a_lin_equals_pandas_route_of_final": bool(np.array_equal(a_check, a_lin)),
                     "rows_a_u_ne_a_lin_among_shift_rows": int((a_u != a_lin)[shift_rows].sum()),
                     "rows_a_u_ne_a_lin_outside_shift_lists": int((a_u != a_lin)[~lists_shift[row_list]].sum())}
    rec = {"unit": name, "version": UNIT_VERSION, "feature_version": F.FEATURE_VERSION, "spec": {k_: str(v) for k_, v in spec.items()},
           "lists": int(I), "rows": int(R), "lp": int(L), "tokens": int(p.n_tok), "rows_pinned": int(pinned.sum()),
           "active_lists": int(active.sum()), "lists_without_spectrum": int((n_spec == 0).sum()), "lists_with_lt2_movable": int((n_mov < 2).sum()),
           "lists_with_answer": int(has_ans.sum()), "answers_movable": int((ans_mov >= 0).sum()),
           "s_star_missing": int((~np.isfinite(s_star)).sum()), "dev_lists": int(dev.sum()),
           "w_hot_record": wrec, "ext_shift": ext_shift, "max_spectra_per_list": int(maxs), "max_peaks": int(npk_spec.max()) if len(npk_spec) else 0,
           "names_sha256": mc.sha256(spec["base_dir"] / f"names_f{k}.parquet"), "pins_sha256": mc.sha256(spec["base_dir"] / f"pins_f{k}.parquet"),
           "export_files": export_record(ed), "xp": spec["xp"], "xp_files_sha256": xp["files_sha256"],
           "files_sha256": {f"{n_}.npy": mc.sha256(out / f"{n_}.npy") for n_ in arrays}, "code_sha256": mc.code_sha(),
           "seconds": round(time.monotonic() - t0, 1), "made_utc": mc.utc()}
    mc.write_json(out / "unit.json", rec)
    log(f"unit {name}: {I:,} lists ({rec['active_lists']:,} active), {R:,} rows ({rec['rows_pinned']:,} pinned), {L:,} LP, {p.n_tok:,} tokens; "
        f"{rec['seconds']} s" + (f"; shift {ext_shift}" if ext_shift else ""))
    return rec


# ---------------------------------------------------------------------------------------------------------------------------------
LIST_KEYS = ("qidx", "qidx_base", "view", "row0", "n_rows", "ans", "ans_pinned", "n_mov", "n_spec", "active", "dev", "w_hot", "s_star",
             "phi_raw", "leader", "ans_mov", "lspec")
ROW_KEYS = ("row_list", "pos", "pinned", "is_answer", "a_lin", "a_u", "u", "final", "source", "id", "row_lp0")
LP_KEYS = ("lp_pair", "lp_spec", "lp_cls")


class _Export:
    """The arrays of one export fold the model reads (EV9, pair layout, missed-peak entries) + its derived xp arrays."""

    def __init__(self, ed, xpd, check=True):
        ed, xpd = Path(ed), Path(xpd)
        rec = mc.read_json(xpd / "xp.json")
        if check and rec["export_files"] != export_record(ed):
            raise SystemExit(f"{ed}: export files changed since the xp build (size / mtime)")
        pairs = pd.read_parquet(ed / "pairs.parquet", columns=["pk0", "npk"])
        self.pair_pk0 = pairs.pk0.to_numpy(np.int64)
        self.pair_npk = pairs.npk.to_numpy(np.int64)
        n_pp = len(np.load(ed / "mlp8_q.npy", mmap_mode="r"))
        bad = np.stack([np.load(ed / f"{f}_bad.npy") for f in F.FAMILIES], axis=1)
        # pair of every pair-peak (pairs partition the per-peak arrays; checked)
        order = np.argsort(self.pair_pk0, kind="stable")
        starts, cnt = self.pair_pk0[order], self.pair_npk[order]
        if not (np.array_equal(starts[1:], starts[:-1] + cnt[:-1]) and starts[0] == 0 and starts[-1] + cnt[-1] == n_pp):
            raise SystemExit(f"{ed}: pairs do not partition the per-peak arrays")
        pp_pair = np.repeat(order, cnt)
        q3 = np.stack([np.load(ed / f"{f}_q.npy") for f in F.VOCAB], axis=1)
        e2 = np.stack([np.load(ed / f"{f}_expl.npy") for f in F.FFAM], axis=1)
        l2 = np.stack([np.load(ed / f"{f}_logq.npy") for f in F.FFAM], axis=1)
        h2 = np.stack([np.load(ed / f"{f}_hit.npy") for f in F.FFAM], axis=1)
        self.ev9 = np.empty((n_pp, F.N_EV9), np.float32)
        for a in range(0, n_pp, 4_000_000):
            sl = slice(a, a + 4_000_000)
            self.ev9[sl] = F.ev9_block(q3[sl], e2[sl], l2[sl], h2[sl], bad[pp_pair[sl]])
        del q3, e2, l2, h2, pp_pair
        self.miss_p = np.stack([np.load(ed / f"{f}_miss_p.npy") for f in F.VOCAB], axis=1).reshape(len(bad), 3 * F.N_MISS)
        self.miss_mz = np.stack([np.load(ed / f"{f}_miss_mz.npy") for f in F.VOCAB], axis=1).reshape(len(bad), 3 * F.N_MISS)
        self.miss_loss = np.stack([np.load(ed / f"{f}_miss_loss.npy") for f in F.VOCAB], axis=1).reshape(len(bad), 3 * F.N_MISS)
        self.miss_valid = ((self.miss_p.reshape(len(bad), 3, F.N_MISS) > 0) & ~bad[:, :3, None]).reshape(len(bad), 3 * F.N_MISS)
        self.miss_cons = np.load(xpd / "miss_cons.npy").reshape(len(bad), 3 * F.N_MISS)
        specs = pd.read_parquet(ed / "specs.parquet", columns=["precursor_mz", "n_peaks", "peak0"])
        self.spec_prec = specs.precursor_mz.to_numpy(np.float64)
        self.spec_npk = specs.n_peaks.to_numpy(np.int64)
        self.spec_peak0 = specs.peak0.to_numpy(np.int64)
        self.spec_rel0 = np.load(xpd / "rel0.npy")
        self.spec_cond = np.load(xpd / "cond13.npy")
        self.peak38 = np.load(xpd / "peak38.npy")
        self.peak_y = np.load(ed / "spec_y.npy").astype(np.float32)
        self.rel = np.load(xpd / "rel.npy")
        self.n_pairs, self.n_pp = len(bad), n_pp


class MData:
    """One or more units, lists / rows / LP entries concatenated in the given order; exports concatenated with offsets (CONTRACT.md)."""

    def __init__(self, names, check=True, log=mc.log):
        names = [names] if isinstance(names, str) else list(names)
        self.names = names
        self.recs = {}
        exports, xoff = {}, {}
        parts = []
        for n_ in names:
            spec = unit_spec(n_)
            d = mc.DATA / n_
            rec = mc.read_json(d / "unit.json")
            self.recs[n_] = rec
            ed = Path(spec["export_dir"]) / f"f{spec['k']}"
            if check and rec["export_files"] != export_record(ed):
                raise SystemExit(f"{n_}: export files changed since the unit build (size / mtime)")
            key = str(ed)
            if key not in exports:
                exports[key] = _Export(ed, mc.DATA / spec["xp"], check)
            a = {kk: np.load(d / f"{kk}.npy", allow_pickle=False) for kk in LIST_KEYS + ROW_KEYS + LP_KEYS}
            a["fold"] = np.full(rec["lists"], spec["k"], np.int64)
            a["unit"] = np.full(rec["lists"], len(parts), np.int64)
            parts.append((key, a))
        # concatenate exports
        keys = list(exports)
        off = {"pair": 0, "pp": 0, "spec": 0, "peak": 0, "rel": 0}
        cat = {n_: [] for n_ in ("pair_pk0", "pair_npk", "ev9", "miss_p", "miss_mz", "miss_loss", "miss_valid", "miss_cons", "spec_prec",
                                 "spec_npk", "spec_peak0", "spec_rel0", "spec_cond", "peak38", "peak_y", "rel")}
        for key in keys:
            X = exports[key]
            xoff[key] = dict(off)
            cat["pair_pk0"].append(X.pair_pk0 + off["pp"])
            cat["pair_npk"].append(X.pair_npk)
            cat["ev9"].append(X.ev9)
            for n_ in ("miss_p", "miss_mz", "miss_loss", "miss_valid", "miss_cons"):
                cat[n_].append(getattr(X, n_))
            cat["spec_prec"].append(X.spec_prec)
            cat["spec_npk"].append(X.spec_npk)
            cat["spec_peak0"].append(X.spec_peak0 + off["peak"])
            cat["spec_rel0"].append(np.where(X.spec_rel0 >= 0, X.spec_rel0 + off["rel"], -1))
            cat["spec_cond"].append(X.spec_cond)
            cat["peak38"].append(X.peak38)
            cat["peak_y"].append(X.peak_y)
            cat["rel"].append(X.rel)
            off = {"pair": off["pair"] + X.n_pairs, "pp": off["pp"] + X.n_pp, "spec": off["spec"] + len(X.spec_prec),
                   "peak": off["peak"] + len(X.peak_y), "rel": off["rel"] + len(X.rel)}
        for n_, v in cat.items():
            setattr(self, n_, np.concatenate(v) if len(v) > 1 else v[0])
        del exports, cat
        # concatenate lists / rows / LP entries
        L = {kk: [] for kk in LIST_KEYS + ("fold", "unit")}
        Rw = {kk: [] for kk in ROW_KEYS}
        Lp = {kk: [] for kk in LP_KEYS}
        ri = li = lpi = 0
        width = max(a["lspec"].shape[1] for _, a in parts)
        for key, a in parts:
            o = xoff[key]
            for kk in LIST_KEYS + ("fold", "unit"):
                v = a[kk]
                if kk == "row0":
                    v = v + ri
                elif kk == "lspec":
                    w = np.full((len(v), width), -1, np.int64)
                    w[:, :v.shape[1]] = np.where(v >= 0, v + o["spec"], -1)
                    v = w
                L[kk].append(v)
            for kk in ROW_KEYS:
                v = a[kk]
                if kk == "row_list":
                    v = v + li
                elif kk == "row_lp0":
                    v = v + lpi
                Rw[kk].append(v)
            Lp["lp_pair"].append(a["lp_pair"] + o["pair"])
            Lp["lp_spec"].append(a["lp_spec"] + o["spec"])
            Lp["lp_cls"].append(a["lp_cls"])
            ri, li, lpi = ri + len(a["pos"]), li + len(a["qidx"]), lpi + len(a["lp_pair"])
        for kk, v in L.items():
            setattr(self, kk, np.concatenate(v))
        for kk, v in Rw.items():
            setattr(self, kk, np.concatenate(v))
        for kk, v in Lp.items():
            setattr(self, kk, np.concatenate(v))
        self.n, self.n_rows_total = len(self.qidx), len(self.pos)
        # training weight per list (R22 supplement 2: m_train sets w_hot x c; default w_hot); the population keeps the w_hot > 0 rule
        self.w_train = self.w_hot.copy()
        # movable rows per list (pos order)
        mvr = np.flatnonzero(~self.pinned)
        self.mov_rows = mvr
        self.mov0 = np.r_[0, np.cumsum(self.n_mov)[:-1]].astype(np.int64)
        if not np.array_equal(np.bincount(self.row_list[mvr], minlength=self.n), self.n_mov):
            raise SystemExit("movable-row counts")
        npk_l = np.where(self.lspec >= 0, self.spec_npk[np.maximum(self.lspec, 0)], 0)
        self.pmax = npk_l.max(axis=1) if self.n else np.zeros(0, np.int64)
        log(f"MData {names}: {self.n:,} lists ({int(self.active.sum()):,} active), {self.n_rows_total:,} rows, {len(self.lp_pair):,} LP, "
            f"{self.n_pp_total():,} pair-peaks; cgroup {mc.cgroup_used_gb():.1f} GB")

    def n_pp_total(self):
        return len(self.ev9)

    def rows_of(self, lists):
        lists = np.asarray(lists, np.int64)
        if len(lists) == 0:
            return np.zeros(0, np.int64)
        r0, nr = self.row0[lists], self.n_rows[lists]
        return np.repeat(r0 - np.r_[0, np.cumsum(nr)[:-1]], nr) + np.arange(int(nr.sum()))

    def population(self):
        """(train, dev) list masks: answer listed and movable, w_hot > 0, active; train = not dev."""
        has = (self.ans_mov >= 0) & self.active & np.isfinite(self.w_hot) & (np.nan_to_num(self.w_hot) > 0)
        return has & ~self.dev, has & self.dev


def load_unit(name, check=True, log=mc.log):
    return MData([name], check=check, log=log)


def load_units(names, check=True, log=mc.log):
    return MData(names, check=check, log=log)


def mdata_for(D, check=True):
    """The MData of an x2_ranks / xenc_train D built from one FoldInputs carrying _m_export_dir, _m_base_dir, _m_fold; rows checked
    against D (qidx per row, pos, pinned, a); cached on D."""
    MD = getattr(D, "_m_mdata", None)
    if MD is not None:
        return MD
    if len(D.parts) != 1:
        raise SystemExit("mdata_for: D must hold one FoldInputs")
    p = D.parts[0]
    name = unit_for(p._m_export_dir, p._m_base_dir, p._m_fold)
    MD = load_unit(name, check=check)
    check_aligned(MD, D)
    D._m_mdata = MD
    return MD


def check_aligned(MD, D):
    q_row = D.inst["qidx"][D.rows["inst"]]
    ok = (MD.n == D.n and np.array_equal(MD.qidx, D.inst["qidx"]) and np.array_equal(MD.qidx[MD.row_list], q_row)
          and np.array_equal(MD.pos, np.asarray(D.rows["pos"], np.int64)) and np.array_equal(MD.pinned, np.asarray(D.rows["pinned"], bool))
          and np.array_equal(MD.a_lin, np.asarray(D.rows["a"], np.float64)) and np.array_equal(MD.row0, D.inst["row0"])
          and np.array_equal(MD.n_rows, D.inst["n_rows"]))
    if not ok:
        raise SystemExit(f"MData {MD.names} is not aligned with D (lists / rows / pos / pinned / a)")
    return True


# ---------------------------------------------------------------------------------------------------------------------------------
def make_batch(MD, lists, labels=None, miss=True, n_miss=F.N_MISS, loss_flags=True):
    """Host arrays of a batch of lists (numpy). Lists without units (inactive) still get their rows (a_lin; e = 0 in the model).
    labels: per MD list the answer index among the movable rows (shuffled-label self-check); default MD.ans_mov.
    Grid: units u = (active list, used spectrum j) x Km movable-row slots x Pm peaks (+ M missed slots)."""
    lists = np.asarray(lists, np.int64)
    Lb = len(lists)
    act = MD.active[lists]
    nmov = MD.n_mov[lists]
    Km = int(max(2, nmov.max() if Lb else 2))
    rg = np.full((Lb, Km), -1, np.int64)
    tot = int(nmov.sum())
    if tot:
        within = np.arange(tot) - np.repeat(np.cumsum(nmov) - nmov, nmov)
        rg[np.repeat(np.arange(Lb), nmov), within] = MD.mov_rows[np.repeat(MD.mov0[lists], nmov) + within]
    rvalid = rg >= 0
    b = {"n_lists": Lb, "Km": Km, "row_idx": rg, "row_valid": rvalid,
         "a_lin": np.where(rvalid, MD.a_lin[np.maximum(rg, 0)], 0.0), "phi_raw": MD.phi_raw[lists].astype(np.float64),
         "active": act, "w": np.nan_to_num(MD.w_train[lists], nan=0.0),
         "ans": (labels if labels is not None else MD.ans_mov)[lists].astype(np.int64), "n_spec": np.where(act, MD.n_spec[lists], 0)}
    nsp = b["n_spec"]
    ul = np.repeat(np.arange(Lb), nsp)
    uj = np.arange(int(nsp.sum())) - np.repeat(np.cumsum(nsp) - nsp, nsp)
    U = len(ul)
    spec_u = MD.lspec[lists[ul], uj] if U else np.zeros(0, np.int64)
    npk = MD.spec_npk[spec_u] if U else np.zeros(0, np.int64)
    Pm = int(max(1, npk.max() if U else 1))
    ii = np.arange(Pm)
    pvalid = ii[None, :] < npk[:, None]                                         # [U, Pm]
    urow = rg[ul]                                                               # [U, Km]
    uvalid = urow >= 0
    lp = np.where(uvalid, MD.row_lp0[np.maximum(urow, 0)] + uj[:, None], 0)
    pair = MD.lp_pair[lp]                                                       # [U, Km]
    cvalid = uvalid[:, :, None] & pvalid[:, None, :]                            # [U, Km, Pm]
    evi = np.where(cvalid, MD.pair_pk0[pair][:, :, None] + ii[None, None, :], 0)
    ev9 = MD.ev9[evi]
    ev9[~cvalid] = 0.0
    pki = np.where(pvalid, MD.spec_peak0[spec_u][:, None] + ii[None, :], 0)
    peak = MD.peak38[pki]
    peak[~pvalid] = 0.0
    if not loss_flags:
        peak[..., list(F.PEAK_LOSS_COLS)] = 0.0
    y = np.where(pvalid, MD.peak_y[pki], 0.0).astype(np.float32)
    reli = np.where(pvalid[:, :, None] & pvalid[:, None, :],
                    MD.spec_rel0[spec_u][:, None, None] + ii[None, :, None] * npk[:, None, None] + ii[None, None, :], 0)
    rel = np.where(pvalid[:, :, None] & pvalid[:, None, :], MD.rel[reli], 0).astype(np.int32)
    cls = MD.lp_cls[lp]
    cls[~uvalid] = 0.0
    leader_u = MD.leader[lists[ul]] if U else np.zeros(0, np.int64)
    ev35 = F.ev35_block(ev9, uvalid, leader_u) if U else np.zeros((0, Km, Pm, F.N_EV), np.float32)
    b.update({"U": U, "Pm": Pm, "unit_list": ul, "unit_j": uj, "npk": npk, "peak_valid": pvalid, "cell_valid": cvalid, "ev35": ev35,
              "peak38": peak, "y": y, "rel": rel, "cls": cls, "cond": MD.spec_cond[spec_u] if U else np.zeros((0, F.N_COND), np.float32),
              "gs": (npk / 64.0).astype(np.float32), "unit_row_valid": uvalid})
    if miss:
        sel = np.concatenate([np.arange(f * F.N_MISS, f * F.N_MISS + n_miss) for f in range(3)])
        mp = MD.miss_p[pair][:, :, sel]
        mvalid = MD.miss_valid[pair][:, :, sel] & uvalid[:, :, None]
        mm = MD.miss_mz[pair][:, :, sel]
        ml = MD.miss_loss[pair][:, :, sel]
        mcn = MD.miss_cons[pair][:, :, sel]
        prec = MD.spec_prec[spec_u] if U else np.zeros(0)
        mf = F.miss_block(mp, mm, ml, mcn, prec[:, None, None]).astype(np.float32) if U else np.zeros((0, Km, 3 * n_miss, F.N_MISSF), np.float32)
        mf[~mvalid] = 0.0
        b.update({"miss": mf, "miss_valid": mvalid, "M": 3 * n_miss})
    else:
        b.update({"miss": np.zeros((U, Km, 0, F.N_MISSF), np.float32), "miss_valid": np.zeros((U, Km, 0), bool), "M": 0})
    return b


# ---------------------------------------------------------------------------------------------------------------------------------
def kat_data(n_lists=500, n_spectra=300, fold=1, log=mc.log):
    """KAT-Mdata (500 fold-1 lists: evidence gathered through the unit = the export arrays bit for bit; EV9 vs FoldInputs' float16 token
    columns 30-38 within float16 rounding; rows / LP / token counts = FoldInputs') and KAT-Mrel (300 spectra: vectorised REL = the
    independent double loop, bit for bit). X-free: no model, no list statistic."""
    import xenc_feats as XF
    name = f"main_f{fold}"
    spec = unit_spec(name)
    MD = load_unit(name)
    ed = Path(spec["export_dir"]) / f"f{fold}"
    sub = MD.qidx[:n_lists]
    p = XF.FoldInputs(fold, spec["export_dir"], base_dir=spec["base_dir"], inst_subset=sub, build_tokens=True, log=log)
    lists = np.arange(len(sub))
    rows = MD.rows_of(lists)
    res = {"fold": fold, "lists": int(len(sub))}
    res["rows_equal"] = bool(p.n_rows == len(rows) and np.array_equal(p.row_pos, MD.pos[rows]) and np.array_equal(p.row_pinned, MD.pinned[rows])
                             and np.array_equal(p.row_a, MD.a_lin[rows]))
    n_lp = int(MD.n_spec[MD.row_list[rows]].sum())
    res["lp_equal"] = bool(p.n_lp == n_lp)
    # tokens: every (row, used spectrum, peak) of the lists, in FoldInputs' order
    lp_idx = np.concatenate([MD.row_lp0[r] + np.arange(MD.n_spec[MD.row_list[r]]) for r in rows])
    pairs = MD.lp_pair[lp_idx]
    npk = MD.pair_npk[pairs]
    res["tokens_equal"] = bool(p.n_tok == int(npk.sum()) and np.array_equal(p.lp_npk, npk) and np.array_equal(p.lp_pair, pairs))
    within_t = np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk)
    tok_pp = np.repeat(MD.pair_pk0[pairs], npk) + within_t
    pk0_file = pd.read_parquet(ed / "pairs.parquet", columns=["pk0"]).pk0.to_numpy(np.int64)
    fi_pp = np.repeat(pk0_file[p.lp_pair], p.lp_npk) + within_t                     # FoldInputs' own pair-peak index (pairs.pk0 + within)
    res["pair_peak_index_equal_foldinputs"] = bool(np.array_equal(tok_pp, fi_pp))
    ev = MD.ev9[tok_pp]
    raw_eq = {}
    for f in F.VOCAB:
        a = np.load(ed / f"{f}_q.npy", mmap_mode="r")
        raw_eq[f"{f}_q"] = bool(np.array_equal(a[tok_pp], a[fi_pp]))
    res["raw_q_equal"] = raw_eq
    x = p.X[:, 30:39].astype(np.float32)
    d = np.abs(ev - x)
    sp = np.abs(np.spacing(np.abs(x).astype(np.float16)).astype(np.float32))       # float16 spacing at each value
    res["ev9_vs_fp16_tokens"] = {"max_abs": float(d.max()), "within_half_fp16_spacing": bool((d <= 0.5 * sp + 1e-7).all()),
                                 "equal_after_fp16_cast": int((ev.astype(np.float16) == p.X[:, 30:39]).sum()), "values": int(ev.size)}
    # the transformed evidence = m_feats.ev9_block of the raw export arrays (recomputed independently here in float64)
    bad = np.stack([np.load(ed / f"{f}_bad.npy", mmap_mode="r")[np.repeat(pairs, npk)] for f in F.FAMILIES], axis=1)
    chk = np.empty_like(ev)
    for j, f in enumerate(F.VOCAB):
        chk[:, j] = np.where(bad[:, j], -4.0, np.log10(np.load(ed / f"{f}_q.npy", mmap_mode="r")[tok_pp].astype(np.float64) + 1e-4))
    for j, f in enumerate(F.FFAM):
        b_ = bad[:, 3 + j]
        chk[:, 3 + 3 * j] = np.where(b_, -4.0, np.log10(np.load(ed / f"{f}_expl.npy", mmap_mode="r")[tok_pp].astype(np.float64) + 1e-4))
        chk[:, 4 + 3 * j] = np.where(b_, -4.0, np.load(ed / f"{f}_logq.npy", mmap_mode="r")[tok_pp].astype(np.float64) / np.log(10.0))
        chk[:, 5 + 3 * j] = np.load(ed / f"{f}_hit.npy", mmap_mode="r")[tok_pp] & ~b_
    res["ev9_equals_independent_transform"] = bool(np.array_equal(ev, chk))
    # peak block columns 0-6 vs FoldInputs' token columns 0-6 (float16)
    spec_tok = np.repeat(MD.lp_spec[lp_idx], npk)
    within = np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk)
    pk = MD.peak38[MD.spec_peak0[spec_tok] + within]
    dp = np.abs(pk[:, :7] - p.X[:, :7].astype(np.float32))
    spp = np.abs(np.spacing(np.abs(p.X[:, :7]))).astype(np.float32)
    res["peak7_vs_fp16_tokens"] = {"max_abs": float(dp.max()), "within_fp16_spacing": bool((dp <= spp + 1e-6).all())}
    res["y_equal"] = bool(np.array_equal(MD.peak_y[MD.spec_peak0[spec_tok] + within], p.tok_y))
    xc13 = p.X[:, 7:30][:, list(F.COND_KEEP)]                                         # FoldInputs' condition columns (float16)
    dc = np.abs(MD.spec_cond[spec_tok] - xc13.astype(np.float32))
    spc = np.abs(np.spacing(np.abs(xc13))).astype(np.float32)
    res["cond13_vs_fp16_tokens"] = {"max_abs": float(dc.max()), "one_hot_and_polarity_equal": bool((dc[:, :12] == 0).all())}
    res["cond13_equal"] = bool((dc[:, :12] == 0).all() and (dc <= 0.5 * spc + 1e-7).all())
    # KAT-Mrel
    rng = np.random.default_rng(20261209)
    used = np.flatnonzero(MD.spec_rel0 >= 0)
    pick = rng.choice(used, min(n_spectra, len(used)), replace=False)
    specs = pd.read_parquet(ed / "specs.parquet", columns=["precursor_mz", "adduct"])
    mzs = np.load(ed / "spec_mz.npy")
    n_eq, n_bits = 0, 0
    for s in pick:
        m = MD.spec_npk[s]
        a = MD.spec_peak0[s]
        vec = MD.rel[MD.spec_rel0[s]:MD.spec_rel0[s] + m * m].reshape(m, m)
        ref = F.relation_bits_reference(mzs[a:a + m], specs.precursor_mz.iat[s], specs.adduct.iat[s])
        n_eq += int(np.array_equal(vec, ref))
        n_bits += int((vec != 0).sum())
    res["KAT_Mrel"] = {"spectra": int(len(pick)), "equal": n_eq, "nonzero_pairs": n_bits, "pass": bool(n_eq == len(pick))}
    res["KAT_Mdata_pass"] = bool(res["rows_equal"] and res["lp_equal"] and res["tokens_equal"] and res["pair_peak_index_equal_foldinputs"]
                                 and all(raw_eq.values()) and res["ev9_vs_fp16_tokens"]["within_half_fp16_spacing"]
                                 and res["ev9_equals_independent_transform"] and res["peak7_vs_fp16_tokens"]["within_fp16_spacing"]
                                 and res["y_equal"] and res["cond13_equal"])
    res["export_sha256"] = export_sha(ed)
    res["made_utc"] = mc.utc()
    return res


# ---------------------------------------------------------------------------------------------------------------------------------
def _build_one(name):
    try:
        rec = build_unit(name)
        return name, True, rec.get("seconds")
    except BaseException as e:
        import traceback
        return name, False, traceback.format_exc() + repr(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("build", "kat"))
    ap.add_argument("--units", default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lists", type=int, default=500)
    ap.add_argument("--spectra", type=int, default=300)
    ap.add_argument("--mem-need-gb", type=float, default=6.0, help="per worker (admission)")
    args = ap.parse_args()
    if args.stage == "build":
        units = list(ALL_UNITS) if args.units == "all" else [u for u in args.units.split(",") if u]
        todo = [u for u in units if not (mc.DATA / u / "unit.json").is_file()]
        mc.need_disk(10.0, "m_data build")
        mc.admit(args.mem_need_gb * max(1, args.workers), what="m_data build")
        # xp directories first (one per export), serially per tag so that units never race on them
        xps = {}
        for u in todo:
            s = unit_spec(u)
            xps.setdefault(s["xp"], Path(s["export_dir"]) / f"f{s['k']}")
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=multiprocessing.get_context("fork")) as ex:
            list(ex.map(build_xp, [mc.DATA / t for t in xps], list(xps.values())))
            for name, ok, info in ex.map(_build_one, todo):
                mc.log(f"{name}: {'ok' if ok else 'FAILED'} {info if ok else ''}")
                if not ok:
                    print(info, flush=True)
        bad = [u for u in units if not (mc.DATA / u / "unit.json").is_file()]
        if bad:
            raise SystemExit(f"units not built: {bad}")
        mc.log(f"all {len(units)} units built")
    else:
        code_start = mc.code_sha()
        res = kat_data(args.lists, args.spectra)
        res["code_sha256_at_start"] = code_start
        res["code_unchanged_since_start"] = mc.code_sha() == code_start
        mc.write_json(mc.KAT / "kat_mdata.json", res)
        mc.log(f"KAT-Mdata {res['KAT_Mdata_pass']}; KAT-Mrel {res['KAT_Mrel']}")
        if not (res["KAT_Mdata_pass"] and res["KAT_Mrel"]["pass"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
