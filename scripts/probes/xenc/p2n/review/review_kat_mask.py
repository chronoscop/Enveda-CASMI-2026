#!/usr/bin/env python
"""Reviewer's independent KAT-mask for XENC P2' (TUNE registration appendix R23). X-free: no real matcher, no rank against an
answer, no statistic of X_P2'. Written by the reviewer, not by the implementer; it imports the P2' modules only to reach the entry
points they install (p2n_train.install, p2n_ranks.install, p2n_ext_rerank's path) and compares against P2's own class captured
BEFORE any P2' module is imported.

Checks (random list subsets, seed 20261210, different from the implementer's "first N lists"):
  T  training path (x2_train's XF.FoldInputs on p2/export + p2/base) folds 0-4: columns 19-28 all 0; the other 49 columns bit-equal to
     P2's build; every other array equal; P2's columns 19-28 carry the information (semantic layout check below); norm_stats of the
     masked build keeps (0, 1) for the ten columns and equals P2's for the other 49 on the same lists.
  R  CV scoring path (x2_ranks' XF.FoldInputs + x2_train.data_from_parts + xenc_train.predict_rows) on main / C_strict lists and on the
     placebo export, folds 0-4: with P2's random S0r stand-ins (x2_ranks.standin, the matchers_p2n contract), the logits of the P2'
     build equal, bit for bit, the logits of P2's build with columns 19-28 zeroed by the reviewer (and differ from P2's unmasked
     build: the mask reaches the scorer); x_ranks' rank_A_X / single seeds equal on both.
  E  external path (xenc_train.Data([b]) on p2/ext_export with xc.OUT at the external root, p2n_ext_rerank.standins): the same
     equality for zero and random stand-ins; with the zero stand-in the reviewer's re-ordering (mean logit, reorder_positions) equals
     the implementer's E1 rows (p2n/ext_gate/zero/rows_f<b>.parquet) bit for bit (the random stand-in's hidden layers are drawn from the
     unseeded global torch RNG, so E2's rows are not reproducible: its properties are checked on a fresh draw).
  L  layout semantics on P2's unmasked tokens: adduct one-hot (7-17) sums to 1, polarity (18) in {-1, +1}, instrument family one-hot
     (19-24) sums to 1, CE count>1 (25) and present (28) binary, CE min / max (26, 27) >= 0, 0 when absent, max >= min; precursor /
     1000 (29) = column 6 (the peak block's precursor / 1000) within float16 rounding -> columns 19-28 are exactly instrument + CE.
  C  checkpoints (static): the 15 P2' fold matchers + 5 shuffled-label runs: sha256 = DONE.json, fold / seed / shuffle flags, token
     names, norm (0, 1) for the ten columns, the other 49 and the scalars = DONE.json's norm, P2's architecture and hyperparameters.
-> runs/probes/xenc/p2n/review_rerun/review_kat_mask.json

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/review/review_kat_mask.py
"""
import os
import sys

for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_n] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

XENC = Path("/root/wt-xenc/scripts/probes/xenc")
for _p in (str(XENC / "p2n"), str(XENC / "p2"), str(XENC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import x2c  # noqa: E402

x2c.check_p1_files()
x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402

ORIG = XF.FoldInputs                     # P2's class, captured before any P2' import
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(8)
ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p2n/review_rerun"
P2N = ROOT / "runs/probes/xenc/p2n"
EXT_ROOT = x2c.P2 / "ext_export"
LO, HI = 19, 29
KEEP = np.r_[0:LO, HI:59]
SEED = 20261210
N_SUB = 300
ARRAYS = ("inst_qidx", "inst_qidx_base", "inst_view", "inst_n_rows", "inst_row0", "inst_ans", "inst_ans_pinned", "row_a", "row_pos", "row_ans",
          "row_w1", "row_pinned", "row_n_lp", "row_lp0", "lp_row", "lp_pair", "lp_spec", "lp_npk", "lp_tok0", "lp_scalars", "lp_any_bad",
          "tok_lp", "tok_y")
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def quiet(*a, **k):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cgroup_gb():
    st = {}
    for line in open("/sys/fs/cgroup/memory/memory.stat"):
        k, v = line.split()
        st[k] = int(v)
    return (st["total_rss"] + st["total_shmem"]) / 1e9


def admit(need):
    while cgroup_gb() + need > 110:
        log(f"waiting for memory ({cgroup_gb():.1f} GB + {need} GB > 110)")
        time.sleep(30)


def subset(base_dir, k, n=N_SUB, salt=0):
    q = pd.read_parquet(Path(base_dir) / f"names_f{k}.parquet", columns=["qidx"]).qidx.unique()
    rng = np.random.default_rng(SEED + 97 * k + salt)
    return np.sort(rng.choice(q, size=min(n, len(q)), replace=False))


def layout(X):
    """Semantic layout of P2's unmasked tokens (L)."""
    x = X.astype(np.float32)
    add, pol, fam = x[:, 7:18], x[:, 18], x[:, 19:25]
    cnt, cmin, cmax, pres = x[:, 25], x[:, 26], x[:, 27], x[:, 28]
    absent = pres == 0
    r = {"tokens": int(len(x)),
         "adduct one-hot 7-17: values in {0,1}, row sum 1": bool(np.isin(add, (0.0, 1.0)).all() and (add.sum(1) == 1).all()),
         "polarity 18 in {-1, +1}": bool(np.isin(pol, (-1.0, 1.0)).all()),
         "family one-hot 19-24: values in {0,1}, row sum 1": bool(np.isin(fam, (0.0, 1.0)).all() and (fam.sum(1) == 1).all()),
         "family counts (timstof, orbitrap_ft, qtof, qqq, iontrap, other)": [int(v) for v in fam.sum(0)],
         "CE count>1 (25) binary": bool(np.isin(cnt, (0.0, 1.0)).all()),
         "CE present (28) binary": bool(np.isin(pres, (0.0, 1.0)).all()),
         "CE min / max (26, 27) >= 0": bool((cmin >= 0).all() and (cmax >= 0).all()),
         "CE min / max = 0 where absent": bool((cmin[absent] == 0).all() and (cmax[absent] == 0).all()),
         "CE max >= min where present": bool((cmax[~absent] >= cmin[~absent]).all()),
         "CE present share": float(pres.mean()) if len(x) else None,
         "max |col 29 - col 6| (both precursor / 1000)": float(np.abs(x[:, 29] - x[:, 6]).max()) if len(x) else 0.0}
    r["precursor columns agree (<= 2e-3)"] = bool(r["max |col 29 - col 6| (both precursor / 1000)"] <= 2e-3)
    r["pass"] = bool(all(v for k, v in r.items() if isinstance(v, bool)))
    return r


def compare_builds(pm, po):
    a, b = pm.X.view(np.uint16), po.X.view(np.uint16)
    bad = [n for n in ARRAYS if not np.array_equal(np.asarray(getattr(pm, n)), np.asarray(getattr(po, n)))]
    nz = [int(np.count_nonzero(po.X[:, j])) for j in range(LO, HI)]
    r = {"tokens": int(len(a)), "masked flag": bool(getattr(pm, "_p2n_masked", False)), "P2 build unmasked": not getattr(po, "_p2n_masked", False),
         "columns 19-28 all 0": bool(not pm.X[:, LO:HI].any()), "other 49 bit-equal": bool(a.shape == b.shape and np.array_equal(a[:, KEEP], b[:, KEEP])),
         "P2's non-zeros in columns 19-28": nz, "arrays differing": bad}
    r["pass"] = bool(r["masked flag"] and r["P2 build unmasked"] and r["columns 19-28 all 0"] and r["other 49 bit-equal"] and not bad
                     and sum(nz) > 0)
    return r


def manual_zero(po):
    X = po.X.copy()
    X[:, LO:HI] = 0
    return X


def data_with(parts_X, D_template):
    """A shallow copy of a Data object whose token matrices are replaced."""
    import copy
    D = copy.copy(D_template)
    D.Xs = parts_X
    return D


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"script": str(Path(__file__)), "script_sha256": sha256(__file__), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "seed": SEED, "lists_per_subset": N_SUB}
    # ---- the P2' entry points (imported after P2's class was captured)
    import p2n_c
    import p2n_train
    inst_t = p2n_train.install()                     # mask + strict GPU gate + x2c.MODELS etc. (this process only)
    import p2n_ranks
    inst_r = p2n_ranks.install()
    import p2n_ext_rerank as PER
    import x2_train as X2T
    import x2_ranks as X2R
    import xenc_train as XT
    masked_cls = XF.FoldInputs
    rec["install"] = {"p2n_train": inst_t, "p2n_ranks": inst_r,
                      "identity": {"x2_train.XF is xenc_feats": X2T.XF is XF, "x2_ranks.XF is xenc_feats": X2R.XF is XF,
                                   "xenc_train.XF is xenc_feats": XT.XF is XF, "masked class != P2's": masked_cls is not ORIG,
                                   "masked class subclasses P2's": masked_cls.__bases__ == (ORIG,),
                                   "x2_ranks.matchers is p2n's": X2R.matchers is p2n_ranks.matchers_p2n}}
    dev = torch.device("cpu")
    # ---- T and L: training path, folds 0-4
    rec["T"], rec["L"] = {}, {}
    for k in x2c.FOLDS:
        admit(8)
        q = subset(x2c.BASE, k)
        pm = X2T.XF.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=quiet, inst_subset=q)
        po = ORIG(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=quiet, inst_subset=q)
        r = compare_builds(pm, po)
        rec["L"][f"main fold {k}"] = layout(po.X)
        # norm_stats on the masked vs P2's build of these lists (all lists as "training")
        Dm = X2T.data_from_parts({k: pm}, [k], w_hot=None, with_dev=False)
        Do = X2T.data_from_parts({k: po}, [k], w_hot=None, with_dev=False)
        _, nm = XT.norm_stats(Dm, np.arange(Dm.n), dev)
        _, no = XT.norm_stats(Do, np.arange(Do.n), dev)
        r["norm: ten columns (mean 0, sd 1, binary)"] = bool(all(nm["token_mean"][j] == 0.0 and nm["token_sd"][j] == 1.0 and nm["token_binary"][j]
                                                                 for j in range(LO, HI)))
        r["norm: other 49 = P2's"] = bool(all(nm["token_mean"][j] == no["token_mean"][j] and nm["token_sd"][j] == no["token_sd"][j] for j in KEEP))
        r["norm: scalars = P2's"] = bool(nm["scalar_mean"] == no["scalar_mean"] and nm["scalar_sd"] == no["scalar_sd"])
        r["norm: P2's ten columns not all (0, 1)"] = bool(any(no["token_sd"][j] != 1.0 or no["token_mean"][j] != 0.0 for j in range(LO, HI)))
        r["pass"] = bool(r["pass"] and r["norm: ten columns (mean 0, sd 1, binary)"] and r["norm: other 49 = P2's"] and r["norm: scalars = P2's"])
        rec["T"][f"fold {k}"] = r
        log(f"T fold {k}: {r['pass']} ({r['tokens']:,} tokens); L {rec['L'][f'main fold {k}']['pass']}")
        del pm, po, Dm, Do
    # ---- R: CV scoring path (lists main / C_strict, placebo main / C_strict) with P2's random stand-ins
    rec["R"] = {}
    for k in x2c.FOLDS:
        models = X2R.matchers("random", k, dev)          # = matchers_p2n("random"): P2's own S0r stand-ins
        for tag, export, base in (("lists main", x2c.EXPORT, x2c.BASE), ("lists C_strict", x2c.EXPORT, x2c.BASE_CS),
                                  ("placebo main", x2c.EXPORT_SH, x2c.BASE), ("placebo C_strict", x2c.EXPORT_SH, x2c.BASE_CS)):
            admit(8)
            q = subset(base, k, salt=len(tag))
            pm = X2R.XF.FoldInputs(k, export, base_dir=base, build_tokens=True, log=quiet, inst_subset=q)
            po = ORIG(k, export, base_dir=base, build_tokens=True, log=quiet, inst_subset=q)
            r = compare_builds(pm, po)
            if tag.startswith("lists C_strict") or tag.startswith("placebo"):
                rec["L"][f"{tag} fold {k}"] = layout(po.X)
            Dm = X2T.data_from_parts({k: pm}, [k], w_hot=None, with_dev=False)
            Do = X2T.data_from_parts({k: po}, [k], w_hot=None, with_dev=False)
            Dz = data_with([manual_zero(po)], Do)
            lists = np.arange(Dm.n)
            same, differ = [], []
            lm_all, lz_all = [], []
            for m, norm, _ in models:
                lm = XT.predict_rows(m, norm, Dm, lists, dev)[0]
                lz = XT.predict_rows(m, norm, Dz, lists, dev)[0]
                lo = XT.predict_rows(m, norm, Do, lists, dev)[0]
                same.append(bool(np.array_equal(lm, lz)))
                differ.append(int((lm != lo).sum()))
                lm_all.append(lm)
                lz_all.append(lz)
            pm_pos = XT.reorder_positions(np.mean(lm_all, axis=0), Dm.rows["inst"], Dm.rows["pos"], Dm.rows["pinned"])
            pz_pos = XT.reorder_positions(np.mean(lz_all, axis=0), Dz.rows["inst"], Dz.rows["pos"], Dz.rows["pinned"])
            r.update({"random stand-ins: logits P2' path = P2 build zeroed by the reviewer (per stand-in)": same,
                      "random stand-ins: rows whose logit differs from P2's unmasked build (per stand-in)": differ,
                      "positions (mean logit) equal": bool(np.array_equal(pm_pos, pz_pos)),
                      "pinned rows moved": int((pm_pos[Dm.rows["pinned"]] != Dm.rows["pos"][Dm.rows["pinned"]]).sum()),
                      "rows": int(len(pm_pos))})
            r["pass"] = bool(r["pass"] and all(same) and all(d > 0 for d in differ) and r["positions (mean logit) equal"] and r["pinned rows moved"] == 0)
            rec["R"][f"{tag} fold {k}"] = r
            log(f"R {tag} fold {k}: {r['pass']} ({r['tokens']:,} tokens; logits differ from unmasked on {differ} rows)")
            del pm, po, Dm, Do, Dz
    # ---- E: external path (xenc_train.Data at the external root), zero and random stand-ins; = the implementer's E1 / E2 rows
    rec["E"] = {}
    saved = XT.dev_flags
    XT.dev_flags = lambda kk, qq: np.zeros(len(qq), bool)
    try:
        st = {kind: PER.standins(kind, dev) for kind in ("zero", "random")}
        for b in range(5):
            admit(8)
            x2c.point_p1_at(EXT_ROOT)
            Dm = XT.Data([b], EXT_ROOT / "export", build_tokens=True, w_hot=None, log=quiet)
            XF.FoldInputs = ORIG
            try:
                Do = XT.Data([b], EXT_ROOT / "export", build_tokens=True, w_hot=None, log=quiet)
            finally:
                XF.FoldInputs = masked_cls
            x2c.point_p1_at(x2c.P2)
            Xo = Do.Xs[0]
            Dz = data_with([manual_zero(type("P", (), {"X": Xo})())], Do)
            r = {"tokens": int(len(Xo)), "masked flag": bool(all(getattr(p, "_p2n_masked", False) for p in Dm.parts)),
                 "columns 19-28 all 0": bool(not Dm.Xs[0][:, LO:HI].any()),
                 "other 49 bit-equal": bool(np.array_equal(Dm.Xs[0].view(np.uint16)[:, KEEP], Xo.view(np.uint16)[:, KEEP])),
                 "rows equal": bool(np.array_equal(Dm.rows["pos"], Do.rows["pos"]) and np.array_equal(Dm.rows["pinned"], Do.rows["pinned"])
                                    and np.array_equal(Dm.rows["a"], Do.rows["a"]) and np.array_equal(Dm.tok_y, Do.tok_y)),
                 "P2's non-zeros in columns 19-28": [int(np.count_nonzero(Xo[:, j])) for j in range(LO, HI)]}
            rec["L"][f"external batch {b}"] = layout(Xo)
            names = pd.read_parquet(EXT_ROOT / "base" / f"names_f{b}.parquet", columns=["qidx", "id", "pos", "a"])
            r["Data rows = names_f<b> (pos, a)"] = bool(np.array_equal(names.pos.to_numpy(), Dm.rows["pos"]) and np.array_equal(names.a.to_numpy(), Dm.rows["a"]))
            lists = np.arange(Dm.n)
            for kind, models in st.items():
                s_m, e_m, l_m = PER.score_lists(models, Dm, lists, dev)
                s_z, e_z, l_z = PER.score_lists(models, Dz, lists, dev)
                s_o, _, _ = PER.score_lists(models, Do, lists, dev)
                new = XT.reorder_positions(s_m, Dm.rows["inst"], Dm.rows["pos"], Dm.rows["pinned"])
                theirs = pd.read_parquet(P2N / "ext_gate" / kind / f"rows_f{b}.parquet")
                rk = {"logits P2' path = P2 zeroed (per stand-in)": [bool(np.array_equal(a, z)) for a, z in zip(l_m, l_z)],
                      "mean e equal": bool(np.array_equal(e_m, e_z)),
                      "rows whose mean logit differs from P2's unmasked build": int((s_m != s_o).sum()),
                      "implementer's rows_f<b>: s / e / pos_x / pos_w / pinned / qidx / pool_id bit-equal": bool(
                          len(theirs) == len(new) and np.array_equal(theirs.s.to_numpy(), s_m) and np.array_equal(theirs.e.to_numpy(), e_m)
                          and np.array_equal(theirs.pos_x.to_numpy().astype(np.int64), new) and np.array_equal(theirs.pos_w.to_numpy().astype(np.int64), Dm.rows["pos"])
                          and np.array_equal(theirs.pinned.to_numpy(), Dm.rows["pinned"]) and np.array_equal(theirs.qidx.to_numpy(), names.qidx.to_numpy())
                          and np.array_equal(theirs.pool_id.to_numpy(), names.id.to_numpy())),
                      "rows moved": int((new != Dm.rows["pos"]).sum()), "pinned rows moved": int((new[Dm.rows["pinned"]] != Dm.rows["pos"][Dm.rows["pinned"]]).sum()),
                      "non-finite": int((~np.isfinite(s_m)).sum())}
                if kind == "zero":
                    rk["pass"] = bool(all(rk["logits P2' path = P2 zeroed (per stand-in)"]) and rk["rows moved"] == 0 and rk["non-finite"] == 0
                                      and rk["implementer's rows_f<b>: s / e / pos_x / pos_w / pinned / qidx / pool_id bit-equal"])
                else:
                    # P2's random stand-in (x2_ranks.standin) seeds only its output layers; its hidden layers take PyTorch's default
                    # initialisation from the global RNG, which torch 2.11 seeds non-deterministically per process: a re-run cannot
                    # reproduce the implementer's E2 rows bit for bit (reported, not required); the properties are checked on this draw.
                    rk["note"] = "random stand-in hidden layers come from the unseeded global torch RNG: bit-equality with E2 not expected"
                    rk["pass"] = bool(all(rk["logits P2' path = P2 zeroed (per stand-in)"]) and rk["mean e equal"] and rk["pinned rows moved"] == 0
                                      and rk["non-finite"] == 0 and rk["rows whose mean logit differs from P2's unmasked build"] > 0)
                r[kind] = rk
            r["pass"] = bool(r["masked flag"] and r["columns 19-28 all 0"] and r["other 49 bit-equal"] and r["rows equal"]
                             and r["Data rows = names_f<b> (pos, a)"] and r["zero"]["pass"] and r["random"]["pass"]
                             and sum(r["P2's non-zeros in columns 19-28"]) > 0)
            rec["E"][f"batch {b}"] = r
            log(f"E batch {b}: {r['pass']} ({r['tokens']:,} tokens)")
            del Dm, Do, Dz
    finally:
        XT.dev_flags = saved
        x2c.point_p1_at(x2c.P2)
    # ---- C: checkpoints (static)
    rec["C"] = {}
    for k in x2c.FOLDS:
        for n in [f"f{k}_s{s}" for s in range(3)] + [f"f{k}_s0_shufflelabels"]:
            d = json.loads((P2N / "models" / n / "DONE.json").read_text())
            p = P2N / "models" / n / "model.pt"
            ck = torch.load(p, map_location="cpu", weights_only=False)
            p2 = torch.load(x2c.P2 / "models" / n / "model.pt", map_location="cpu", weights_only=False)
            nm = ck["norm"]
            r = {"sha256 = DONE.json": sha256(p) == d["model_sha256"], "fold / seed / shuffle": [ck["fold_k"], ck["seed"], ck["shuffle_labels"]],
                 "fold / seed / shuffle as named": bool(ck["fold_k"] == k and ck["seed"] == (0 if "shuffle" in n else int(n[-1]))
                                                         and bool(ck["shuffle_labels"]) == ("shuffle" in n)),
                 "train_folds exclude k": k not in ck["train_folds"], "token names = P2's": list(ck["token_names"]) == list(XF.TOKEN_NAMES),
                 "norm ten columns (0, 1)": bool(all(nm["token_mean"][j] == 0.0 and nm["token_sd"][j] == 1.0 for j in range(LO, HI))),
                 "norm = DONE.json's": nm == d["norm"],
                 "architecture / hp = P2's checkpoint": bool(ck["arch"] == p2["arch"] and ck["mode"] == p2["mode"] and ck["hp"] == p2["hp"]
                                                            and {a: tuple(v.shape) for a, v in ck["state_dict"].items()} == {a: tuple(v.shape) for a, v in p2["state_dict"].items()}),
                 "pins = P2's checkpoint": ck["pins"] == p2["pins"], "alpha = DONE.json": ck.get("alpha") == d.get("alpha_selected")}
            r["pass"] = bool(all(v for v in r.values() if isinstance(v, bool)))
            rec["C"][n] = r
    rec["summary"] = {part: bool(all(v["pass"] for v in rec[part].values())) for part in ("T", "R", "E", "L", "C")}
    rec["summary"]["identity"] = bool(all(rec["install"]["identity"].values()))
    rec["pass"] = bool(all(rec["summary"].values()))
    rec["mask_audit_of_this_process"] = p2n_c.audit_summary()
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "review_kat_mask.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"summary {rec['summary']} -> {'PASS' if rec['pass'] else 'FAIL'}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
