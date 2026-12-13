#!/usr/bin/env python
"""XENC P2' KAT-mask (TUNE registration appendix R23): on the five CV folds' tokens (main and C_strict lists), the placebo tokens
(p2/export_sh) and the external tokens (p2/ext_export), token columns 19-28 are constant 0 and the other 49 columns are P2's FoldInputs
bit for bit. Two parts, X-free (no matcher, no rank, no answer):
  paths   independent double builds through every entry the P2' code uses (each module's own xenc_feats reference, after
          p2n_c.install_mask()): x2_train's (XF.FoldInputs on p2/export + p2/base), x2_ranks' lists (p2/export + p2/base_cs) and placebo
          (p2/export_sh + p2/base) builds, and the external re-ordering's xenc_train.Data([b], p2/ext_export/export) with xc.OUT at the
          external root; each against P2's own class (unpatched, the same arguments): columns 19-28 of the masked build all 0 while P2's
          have non-zeros, the other 49 columns equal bit for bit (uint16 view), every other array (lists, rows, LP, scalars, y) equal.
          Subsets: the first --lists lists of each source (the list context is per instance, so a subset's tokens are the full build's).
  collect the full-coverage audits written by the P2' runs (p2n_c.MaskAudit on every FoldInputs they built; before / after the mask:
          the 49 columns' SHA256 equal, max |columns 19-28| = 0): training (p2n/models: main lists of folds 0-4), the stand-in X' builds
          (p2n/dry/standin_zero_sh and standin_random_sh: main, C_strict, placebo main, placebo C_strict of folds 0-4) and the external
          gate (p2n/ext_gate: batches 0-4); every source must be covered at least once and every record pass.
-> runs/probes/xenc/p2n/kat/kat_mask_paths.json, runs/probes/xenc/p2n/kat/kat_mask.json (pass = both parts).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_kat_mask.py paths [--lists 400]
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_kat_mask.py collect
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2n_c  # noqa: E402

import x2c  # noqa: E402
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXT_ROOT = x2c.P2 / "ext_export"
ARRAYS = ("inst_qidx", "inst_qidx_base", "inst_view", "inst_n_rows", "inst_row0", "inst_ans", "inst_ans_pinned", "row_a", "row_pos", "row_ans",
          "row_w1", "row_pinned", "row_n_lp", "row_lp0", "lp_row", "lp_pair", "lp_spec", "lp_npk", "lp_tok0", "lp_scalars", "lp_any_bad",
          "tok_lp", "tok_y")


def compare(masked_X, orig):
    """masked token matrix vs P2's FoldInputs object: columns 19-28 zero (P2's non-zero somewhere), the other 49 equal bit for bit."""
    a, b = masked_X.view(np.uint16), orig.X.view(np.uint16)
    keep = np.r_[0:p2n_c.MASK_LO, p2n_c.MASK_HI:59]
    rec = {"tokens": int(len(a)), "shape_equal": a.shape == b.shape,
           "masked_columns_all_zero": bool(not masked_X[:, p2n_c.MASK_LO:p2n_c.MASK_HI].any()),
           "p2_nonzero_in_masked_columns": {n: int(np.count_nonzero(orig.X[:, j])) for n, j in zip(p2n_c.MASK_NAMES, p2n_c.MASK_COLS)}}
    rec["keep49_bit_equal"] = bool(rec["shape_equal"] and np.array_equal(a[:, keep], b[:, keep]))
    rec["pass"] = bool(rec["shape_equal"] and rec["masked_columns_all_zero"] and rec["keep49_bit_equal"]
                       and sum(rec["p2_nonzero_in_masked_columns"].values()) > 0)
    return rec


def same_arrays(p, q):
    bad = [n for n in ARRAYS if not np.array_equal(np.asarray(getattr(p, n)), np.asarray(getattr(q, n)))]
    return {"arrays_compared": len(ARRAYS), "arrays_differing": bad, "pass": not bad}


def subset(base_dir, k, n):
    return pd.read_parquet(Path(base_dir) / f"names_f{k}.parquet", columns=["qidx"]).qidx.unique()[:n]


def paths(n_lists):
    masked_cls, orig_cls = p2n_c.install_mask()
    import xenc_feats as XF
    import xenc_train as XT
    x2c.point_p1_at(x2c.P2)
    import x2_train as X2T
    import x2_ranks as X2R
    rec = {"identity": {"x2_train.XF is xenc_feats": X2T.XF is XF, "x2_ranks.XF is xenc_feats": X2R.XF is XF, "xenc_train.XF is xenc_feats": XT.XF is XF,
                        "xenc_feats.FoldInputs is the masked class": XF.FoldInputs is masked_cls, "P2's class is the masked class's base": masked_cls.__bases__ == (orig_cls,)},
           "sources": {}}
    cases = []
    for k in (0, 3):
        cases.append((f"x2_train path: fold {k} main (p2/export + p2/base)", lambda k=k: X2T.XF.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log,
                                                                                                         inst_subset=subset(x2c.BASE, k, n_lists)),
                      lambda k=k: orig_cls(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log, inst_subset=subset(x2c.BASE, k, n_lists))))
    for k in (1, 4):
        cases.append((f"x2_ranks path: fold {k} C_strict lists (p2/export + p2/base_cs)",
                      lambda k=k: X2R.XF.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE_CS, build_tokens=True, log=x2c.log, inst_subset=subset(x2c.BASE_CS, k, n_lists)),
                      lambda k=k: orig_cls(k, x2c.EXPORT, base_dir=x2c.BASE_CS, build_tokens=True, log=x2c.log, inst_subset=subset(x2c.BASE_CS, k, n_lists))))
    for k, bd in ((2, x2c.BASE), (0, x2c.BASE_CS)):
        cases.append((f"x2_ranks placebo path: fold {k} (p2/export_sh + {bd.name})",
                      lambda k=k, bd=bd: X2R.XF.FoldInputs(k, x2c.EXPORT_SH, base_dir=bd, build_tokens=True, log=x2c.log, inst_subset=subset(bd, k, n_lists)),
                      lambda k=k, bd=bd: orig_cls(k, x2c.EXPORT_SH, base_dir=bd, build_tokens=True, log=x2c.log, inst_subset=subset(bd, k, n_lists))))
    for name, build_masked, build_orig in cases:
        pm = build_masked()
        po = build_orig()
        r = {"masked_class": type(pm).__qualname__, "orig_class": type(po).__qualname__, "lists": int(pm.n_inst), **compare(pm.X, po), "arrays": same_arrays(pm, po)}
        r["pass"] = bool(r["pass"] and r["arrays"]["pass"] and getattr(pm, "_p2n_masked", False) and not getattr(po, "_p2n_masked", False))
        rec["sources"][name] = r
        x2c.log(f"KAT-mask {name}: {r['pass']} ({r['tokens']:,} tokens)")
        del pm, po
    # the external path: xenc_train.Data([b]) with xc.OUT at the external root (x2_ext_rerank's), against P2's FoldInputs on the same lists
    saved = XT.dev_flags
    XT.dev_flags = lambda kk, qq: np.zeros(len(qq), bool)
    try:
        for b in (0, 1, 2, 3, 4):
            x2c.point_p1_at(EXT_ROOT)
            q = subset(EXT_ROOT / "base", b, n_lists)
            D = XT.Data([b], EXT_ROOT / "export", build_tokens=True, w_hot=None, log=xc.log, inst_subset=q)
            po = orig_cls(b, EXT_ROOT / "export", build_tokens=True, log=x2c.log, inst_subset=q)
            r = {"lists": int(D.n), **compare(D.Xs[0], po),
                 "rows_equal": bool(np.array_equal(D.rows["pos"], po.row_pos) and np.array_equal(D.rows["pinned"], po.row_pinned)
                                    and np.array_equal(D.rows["a"], po.row_a) and np.array_equal(D.tok_y, po.tok_y))}
            r["pass"] = bool(r["pass"] and r["rows_equal"] and getattr(D.parts[0], "_p2n_masked", False))
            rec["sources"][f"external path (xenc_train.Data): batch {b}"] = r
            x2c.log(f"KAT-mask external batch {b}: {r['pass']} ({r['tokens']:,} tokens)")
            del D, po
    finally:
        XT.dev_flags = saved
        x2c.point_p1_at(x2c.P2)
    rec["lists_per_source"] = n_lists
    rec["audit"] = p2n_c.audit_summary()
    rec["pass"] = bool(all(rec["identity"].values()) and all(v["pass"] for v in rec["sources"].values()) and len(rec["sources"]) == 11
                       and rec["audit"]["all_pass"])
    rec["script_sha256"] = {"p2n_kat_mask.py": p2n_c.sha256(__file__), "p2n_c.py": p2n_c.sha256(p2n_c.HERE / "p2n_c.py")}
    rec["made_utc"] = p2n_c.utc()
    p2n_c.KAT.mkdir(parents=True, exist_ok=True)
    x2c.write_json(p2n_c.KAT / "kat_mask_paths.json", rec)
    x2c.log(f"KAT-mask paths -> {'PASS' if rec['pass'] else 'FAIL'}")
    return rec["pass"]


def source_key(r):
    s = r.get("source") or {}
    ed, bd = str(s.get("export_dir", "")), str(s.get("base_dir") or "")
    ed_name = Path(ed).name if Path(ed).name != "export" or "ext_export" not in ed else "ext_export"
    if "ext_export" in ed:
        return f"external batch {r['fold']}"
    kind = {"export": "lists", "export_sh": "placebo"}.get(ed_name, ed_name)
    part = "C_strict" if bd.endswith("base_cs") else "main"
    return f"{kind} {part} fold {r['fold']}"


def collect():
    want = ([f"lists main fold {k}" for k in p2n_c.FOLDS] + [f"lists C_strict fold {k}" for k in p2n_c.FOLDS]
            + [f"placebo main fold {k}" for k in p2n_c.FOLDS] + [f"placebo C_strict fold {k}" for k in p2n_c.FOLDS]
            + [f"external batch {b}" for b in range(5)])
    files = []
    for d, what in ((p2n_c.MODELS, "train"), (p2n_c.DRY / "standin_zero_sh", "ranks"), (p2n_c.DRY / "standin_random_sh", "ranks"),
                    (p2n_c.EXT_GATE, "ext")):
        files += sorted(Path(d).glob(f"mask_audit_{what}_*.json"))
    cover, bad = {w: [] for w in want}, []
    for f in files:
        a = x2c.read_json(f)
        for r in a["records"]:
            if not r.get("tokens_built"):
                continue
            key = source_key(r)
            ok = bool(r.get("pass") and r.get("keep49_unchanged") is True and r.get("max_abs_masked_after") == 0.0
                      and sum(r["nonzero_before_mask_per_column"].values()) > 0)
            full_build = (r.get("source") or {}).get("inst_subset") is None
            if key in cover and full_build:
                cover[key].append([f.name, r["n_tok"], ok])
            if not ok:
                bad.append([f.name, key, "subset" if not full_build else "full"])
    full = {w: bool(v) and all(x[2] for x in v) for w, v in cover.items()}
    pp = p2n_c.KAT / "kat_mask_paths.json"
    paths_ok = pp.is_file() and x2c.read_json(pp).get("pass") is True
    rec = {"full_coverage (every token of the source, audit before / after the mask)": {w: {"covered_by": cover[w], "pass": full[w]} for w in want},
           "audit_files": {f.name: p2n_c.sha256(f) for f in files}, "failed_records": bad,
           "paths (independent double builds)": {"file": str(pp), "sha256": p2n_c.sha256(pp) if pp.is_file() else None, "pass": paths_ok},
           "mask": p2n_c.mask_record(), "script_sha256": p2n_c.sha256(__file__), "made_utc": p2n_c.utc()}
    rec["pass"] = bool(all(full.values()) and not bad and paths_ok)
    x2c.write_json(p2n_c.KAT / "kat_mask.json", rec)
    x2c.log(f"KAT-mask: coverage {sum(full.values())} / {len(full)}, paths {paths_ok} -> {'PASS' if rec['pass'] else 'FAIL'}")
    return rec["pass"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("paths", "collect"))
    ap.add_argument("--lists", type=int, default=400)
    a = ap.parse_args()
    ok = paths(a.lists) if a.part == "paths" else collect()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
