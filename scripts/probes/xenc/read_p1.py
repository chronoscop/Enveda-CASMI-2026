#!/usr/bin/env python
"""XENC P1 reading (TUNE registration appendix R20-d / R20-e / R20-f, with R20 supplement 1: XENC-U): D1 = HMkappa[X - W1] on fold 0,
lines L-a .. L-c, the known answer KAT-U in place of L-d, L-e (--shuffle), L-f; report-only items; dry runs N0 / N1 / N1-U, the kappa check,
the mask known answers. Each look runs once, behind an O_EXCL start marker created BEFORE any fold-0 X quantity (the matcher is loaded and
fold 0 is scored only after the marker exists).

XENC-U: X = W1 with every list's movable rows (pin flag of base/pins_f0.parquet False) re-ordered among the list's movable positions by
alpha a_c + e_c (ties: W1 order); pinned rows keep their W1 positions (xenc_train.reorder_positions). e = 0 -> X = W1 row by row.
Statistic (R20-d): HMkappa = .16 A_e180 (raw) + mean over {dm, cold} of (.26 B + .26 B_pc + .32 kappa (the main-list difference on the
C_strict mask)); the reader machinery is scripts/probes/gnnlong5f/s2_read.py's Reader (sha256 a1eb1f10...; imported unchanged: masks,
weights raw / dm / dpm / cold = dpm_rowkey, components, the 2,000 component-bootstrap draws, mean / hm / cell / cell_dm_cold), its
infrastructure set up as S_g7's read_s7.Reader7 does, restricted to fold 0 by the instance subset. kappa = A'_P's strict-list RR / its
main-list RR on the C_strict qualifying instances (s2_read.py line 702's definition), which must equal S_g7's read.json .6280405
(|d| <= 1e-6). RR = RR@25, rank 0 -> 0. W1 = rank_Aoff_S7 (rebuilt: KAT-1).
se_boot = max((q97.5 - q2.5) / 3.92, SD); SE_P1 = sqrt(se_boot^2 + sigma^2), sigma = .0011 sqrt(2/3).
Lines: L-a D1 >= +.0030; L-b D1 - z SE_P1 > 0 (look 1: z 1.645, look 2: 1.96); L-c dm and cold halves >= 0;
KAT-U (replaces L-d, supplement 1): on fold 0 every pinned row keeps its W1 position, every pinned answer its W1 rank, and X - W1 is
exactly 0 on A, A_e180, A_np, A_np^seen (the 235 A_np guard instances: P1 has no seen rows, their main-list rows stand in), A_x
(raw / dm / cold); not exactly 0 = a bug, no line is read;
L-e (--shuffle, after L-a .. L-c and KAT-U pass; critique N5): the same matcher on fold 0 re-exported with PAIRLAB's placebo spectra
(xenc_export.py prep --shuffle-spectra --donor-rule pairlab: the candidates' predictions under the real query conditions, only the observed
peaks replaced by the donor's), D1(shuffled) <= max(+.0010, D1 / 3); L-f every look before 2026-12-10 08:00 AZ.

    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --dry null        (X := W1: every number exactly 0)
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --dry oracle      (N1: answers in the top K -> 1; oracle_check.py --mode n1)
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --dry oracle_u    (N1-U: movable answers -> the list's first movable position)
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --kat-mask        (a random nonzero e, no matcher: the mask's known answers)
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --rehearse zero|random --model runs/probes/xenc/p1/models/s0r_seed0
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --look 1 --model runs/probes/xenc/p1/models/s0r_seed0
    .venv/bin/python -I -B scripts/probes/xenc/read_p1.py --shuffle --look-ref 1 --model runs/probes/xenc/p1/models/s0r_seed0
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "8"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402
from xenc_pairlab import pairlab_report  # noqa: E402

S2_READ = xc.ROOT / "scripts/probes/gnnlong5f/s2_read.py"
S2_READ_SHA = "a1eb1f1076d38c8e631a1b3f12a2110d03faa7312bc83207addfb5e6dbeffb62"
if xc.sha256(S2_READ) != S2_READ_SHA:
    raise SystemExit("s2_read.py differs from its pinned sha256")
sys.path.insert(0, str(S2_READ.parent))
import s2_read as SR  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C, F, W = SR.C, SR.F, SR.W
E180, EPB = SR.E180, SR.EPB
SIGMA = 0.0011 * math.sqrt(2 / 3)
KAPPA_REF = 0.6280405078343637
LINE_A, LINE_E_FLOOR = 0.0030, 0.0010
Z = {1: 1.645, 2: 1.96}
DEADLINE_UTC = "2026-12-10T15:00:00Z"            # 2026-12-10 08:00 AZ (L-f)
SPEC = {"X": 1.0, "W1": -1.0}
CELL_VIEWS = ["B", "B_pc", "C_gen", "C_strict", "A_x", E180, "timsTOF panel", EPB]
KAT_U_MASKS = ("A", E180, "A_np", "A_np_guard", "A_x")
READ_DIR = xc.OUT / "read"


class ReaderP1(SR.Reader):
    """s2_read.Reader's infrastructure (as read_s7.Reader7 sets it up) with the constructions W1 / X (and A'_P for kappa)."""

    def __init__(self, ranks):
        self.res = pd.read_parquet(C.RESULTS)
        self.q = self.res.qidx.to_numpy()
        self.n = len(self.q)
        data = F.Data(reps=2000, guards=True)
        if not np.array_equal(data.qidx, self.q):
            raise SystemExit("Data rows differ from results")
        self.data = data
        st = data.stick
        self.comp, self.draws, self.nc = st.component, st.draws, st.n_component
        bins = W.popularity_bins(F.Data(reps=10, guards=False))
        self.bins = bins
        self.w = {"raw": st.weights["raw"], "dm": st.weights["dm"], "dpm": st.weights["dpm"], "cold": W.weights(data, "dpm_rowkey", bins)}
        self.masks = dict(st.masks)
        guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
        self.anp_guard = ((self.res.view == "A") & self.res.is_np & self.res.qidx_base.isin(guard_bases)).to_numpy()
        self.masks["A_np_guard"] = self.masks["A_np"] & self.anp_guard
        view, twin = self.res.view.to_numpy(), self.res.pc_only.to_numpy(bool)
        self.masks["E_B"] = (view == "B") & twin
        self.masks[EPB] = self.masks["E_pc"] | self.masks["E_B"]
        self.masks["A"] = view == "A"                                  # the whole A view (A_e180 + A_np): KAT-U
        self.fold = self.res.fold.to_numpy()
        self.L1 = self.fold != 0
        self.checks = {}
        if SR.sha256(SR.TRR_COPY / "trr_common.py") != SR.TRR_SHA:
            raise SystemExit("the pinned copy of trr_common.py differs from its sha256")
        sys.path.insert(0, str(SR.TRR_COPY))
        import trr_common as T
        sys.path.remove(str(SR.TRR_COPY))
        self.trr_sha256 = SR.sha256(SR.TRR_COPY / "trr_common.py")
        tdata, tm, _ = T.load()
        if not (np.array_equal(tdata.qidx, self.q) and np.array_equal(tdata.stick.component, self.comp)
                and np.array_equal(tdata.stick.draws, self.draws)):
            raise SystemExit("trr_common's rows / components / draws differ from the reader's")
        for k, m in tm.items():
            self.masks[f"P:{k}"] = m
        del tdata
        self.checks["denominators_registered"] = [int(sum(int(self.masks[v].sum()) == n for v, n in SR.DENOM.items())), len(SR.DENOM)]
        # A'_P (NMSTACK's archived tables): kappa's numerator and denominator
        main = SR.read_part(SR.NMREAD, "main", ["A_P"])
        cs = SR.read_part(SR.NMREAD, "cs", ["A_P"], ("high_branch",))
        regen = cs.index.to_numpy()
        pos = pd.Index(self.q).get_indexer(regen)
        if (pos < 0).any() or not data.P[pos].all():
            raise SystemExit("C_strict lists outside the qualifying instances")
        self.RR, self.ST, self.RK = {}, {}, {}
        r = SR.rr25(main.rank_A_P.reindex(self.q).to_numpy())
        s = r.copy()
        s[pos] = SR.rr25(cs.rank_A_P.to_numpy())
        self.RR["A_P"], self.ST["A_P"] = r, s
        for nm, rk in ranks.items():
            rk = np.asarray(rk)
            if rk.shape != (self.n,):
                raise SystemExit(f"ranks {nm}: shape {rk.shape}")
            self.RR[nm] = SR.rr25(rk)
            self.ST[nm] = self.RR[nm]
            self.RK[nm] = rk
        self.f0 = self.fold == 0

    def kappa(self):
        qual = self.data.P
        return float(self.ST["A_P"][qual].mean() / max(self.RR["A_P"][qual].mean(), 1e-12))


def base_ranks():
    """(W1 = rank_Aoff_S7 in results order (rebuilt = archived, KAT-1), the instance frame of all folds)."""
    res = pd.read_parquet(xc.RESULTS, columns=["qidx", "fold"])
    inst = pd.concat([pd.read_parquet(xc.OUT / "base" / f"inst_f{k}.parquet") for k in range(5)], ignore_index=True).set_index("qidx")
    if not (inst.rank_w1 == inst.rank_arch).all():
        raise SystemExit("KAT-1: rebuilt W1 ranks differ from rank_Aoff_S7")
    inst = inst.reindex(res.qidx.to_numpy())
    if inst.rank_w1.isna().any():
        raise SystemExit("instances without a W1 rank")
    return inst.rank_arch.to_numpy(np.int64), inst


def oracle_ranks(w1, inst):
    """N1: every fold-0 answer listed in the top K of a named instance -> rank 1 (inst in results order)."""
    x = w1.copy()
    f0 = pd.read_parquet(xc.RESULTS, columns=["fold"]).fold.to_numpy() == 0
    x[inst.named.to_numpy(bool) & (inst.ans_pos.to_numpy() > 0) & f0] = 1
    return x


def x_from_scores(score, D, b, w1):
    """X's ranks (results order) from per-row scores of fold-0 lists under the XENC-U mask, and per-list details (counts only)."""
    import xenc_train as XT
    new_pos = XT.reorder_positions(score, b["row_list"], b["pos"], b["pinned"])
    has = D.inst["ans"] >= 0
    ar = np.where(has, b["ans_row"], 0)
    ans_new = np.where(has, new_pos[ar], 0)
    res_q = pd.read_parquet(xc.RESULTS, columns=["qidx"]).qidx.to_numpy()
    pos = pd.Index(res_q).get_indexer(D.inst["qidx"])
    if (pos < 0).any():
        raise SystemExit("list instances missing from results")
    old = w1[pos]
    if not np.array_equal(np.where(has, old, 0), np.where(has, D.inst["ans"] + 1, 0)):
        raise SystemExit("W1's answer positions differ from the lists' answer rows")
    x = w1.copy()
    x[pos] = np.where(has, ans_new, old)
    moved = new_pos != b["pos"]
    changed = np.bincount(b["row_list"], weights=moved, minlength=D.n) > 0
    first = np.flatnonzero(new_pos == 1)
    if len(first) != D.n or not np.array_equal(np.sort(b["row_list"][first]), np.arange(D.n)):
        raise SystemExit("X positions are not a permutation within every list")
    top_row = np.empty(D.n, np.int64)
    top_row[b["row_list"][first]] = first - b["row0"][b["row_list"][first]]
    ans_pinned = D.inst["ans_pinned"]
    view = D.inst["view"]
    detail = {"lists": int(D.n), "lists_with_answer": int(has.sum()), "lists_changed": int(changed.sum()), "rows_moved": int(moved.sum()),
              "pinned_rows": int(b["pinned"].sum()), "pinned_rows_moved": int((moved & b["pinned"]).sum()),
              "answers_pinned": int((has & ans_pinned).sum()), "pinned_answers_moved": int((has & ans_pinned & (ans_new != old)).sum()),
              "answer_up": int((has & (ans_new < old)).sum()), "answer_down": int((has & (ans_new > old)).sum()),
              "answer_same": int((has & (ans_new == old)).sum()),
              "by_view": {v: {"lists": int((view == v).sum()), "up": int((has & (ans_new < old) & (view == v)).sum()),
                              "down": int((has & (ans_new > old) & (view == v)).sum())} for v in xc.VIEWS},
              "_top_row": top_row, "_new_pos": new_pos}
    return x, detail


def matcher_scores(model_dir, export_dir, device):
    """(score per row, e per row, D, b, checkpoint) of a trained matcher on fold 0's lists (built here: fold 0's tokens)."""
    import xenc_train as XT
    D = XT.Data((0,), export_dir, build_tokens=True, w_hot=XT.w_hot_table()[0])
    lists = np.arange(D.n)
    if xc.read_json(Path(model_dir) / "DONE.json").get("arch", "s0") == "t1r":
        import xenc_t1r as T1
        model, norm, mnorm, ck = T1.load_model(Path(model_dir) / "model.pt", device)
        logit, e = T1.predict_rows(model, norm, mnorm, T1.T1Data(D, export_dir), lists, device)
    else:
        model, norm, ck = XT.load_model(Path(model_dir) / "model.pt", device)
        logit, e = XT.predict_rows(model, norm, D, lists, device)
    b = D.batch(lists, tokens=False)
    if ck["mode"] == "standalone":
        dj = xc.read_json(Path(model_dir) / "DONE.json")
        score = b["a"] + dj["fusion_w"] * XT.zk(e, b["row_list"], b["n_lists"])
    else:
        score = logit
    return score, e, D, b, ck


def x_ranks(model_dir, w1, inst, export_dir, device):
    """X's ranks (results order) from a trained matcher on fold 0's lists, plus per-list details. Called only after the start marker
    (and by the rehearsals with stand-in matchers)."""
    score, e, D, b, ck = matcher_scores(model_dir, export_dir, device)
    x, detail = x_from_scores(score, D, b, w1)
    detail.update({"model": str(model_dir), "model_mode": ck["mode"], "alpha": ck.get("alpha"), "fusion_w": ck.get("fusion_w")})
    return x, detail, (D, b, e)


def d1_record(R, look=None, kappa=None):
    f0 = R.f0
    p, b, halves = R.hm(SPEC, sub=f0, strict_mode="kappa", kappa=kappa)
    lo, hi = np.quantile(b, [0.025, 0.975])
    se_w, se_sd = float((hi - lo) / 3.92), float(np.std(b, ddof=1))
    se = max(se_w, se_sd)
    se_p1 = math.sqrt(se ** 2 + SIGMA ** 2)
    rec = {"D1": p, "boot95": [float(lo), float(hi)], "se_boot": se, "se_boot_width": se_w, "se_boot_sd": se_sd, "sigma": SIGMA,
           "SE_P1": se_p1, "halves_dm_cold": halves, "kappa": kappa}
    if look is not None:
        rec["z"] = Z[look]
        rec["lower"] = p - Z[look] * se_p1
    return rec


def cells(R, kappa):
    f0 = R.f0
    out = {}
    for v in CELL_VIEWS:
        if v not in R.masks:
            continue
        rec = {"n_fold0": int((R.masks[v] & f0).sum())}
        for w in ("raw", "dm", "cold"):
            if float(R.w[w][R.masks[v] & f0].sum()) > 0:
                rec[w] = R.cell(SPEC, v, w, sub=f0)
        if v not in (E180,):
            rec["dm_cold"] = R.cell_dm_cold(SPEC, v, sub=f0)
        out[v] = rec
    out["C_strict kappa x main-list (dm_cold)"] = [kappa * x for x in out["C_strict"]["dm_cold"]] if "C_strict" in out else None
    return out


def kat_u(R, x, w1, det):
    """KAT-U (supplement 1; replaces L-d): pinned rows and pinned answers unmoved; X - W1 exactly 0 on the class-1 masks of fold 0."""
    f0 = R.f0
    rec = {"pinned_rows_moved": det["pinned_rows_moved"], "pinned_answers_moved": det["pinned_answers_moved"], "instances_differ": {}, "cells": {}}
    for v in KAT_U_MASKS:
        m = R.masks[v] & f0
        rec["instances_differ"][v] = int((x[m] != w1[m]).sum())
        c = {"n_fold0": int(m.sum())}
        for w in ("raw", "dm", "cold"):
            if float(R.w[w][m].sum()) > 0:
                c[w] = R.cell(SPEC, v, w, sub=f0)
        rec["cells"][v] = c
    nz = all_zero(rec["cells"])
    rec["nonzero_cells"] = [list(t) for t in nz]
    rec["pass"] = bool(not nz and rec["pinned_rows_moved"] == 0 and rec["pinned_answers_moved"] == 0
                       and all(v == 0 for v in rec["instances_differ"].values()))
    return rec


def all_zero(o, path=""):
    bad = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("n_fold0", "kappa", "sigma", "SE_P1", "z", "lower", "kappa_check"):   # lower = -z SE_P1 with sigma > 0
                continue
            bad += all_zero(v, f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            bad += all_zero(v, f"{path}[{i}]")
    elif isinstance(o, float) and o != 0.0:
        bad.append((path, o))
    return bad


def timstof_part(R, kappa):
    """Report (critique N4): HMkappa[X - W1] restricted to fold-0 instances whose query instrument is timsTOF, with the denominators."""
    tims = R.res.query_instrument.to_numpy() == "timstof"
    sub = R.f0 & tims
    p, b, halves = R.hm(SPEC, sub=sub, strict_mode="kappa", kappa=kappa)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"point": p, "boot95": [float(lo), float(hi)], "halves_dm_cold": halves,
            "n": {v: int((R.masks[v] & sub).sum()) for v in ("B", "B_pc", "C_strict", E180)}}


def top1_sources(D, b, det):
    """Report (critique S9): share of fold-0 lists whose first row is a pool / PubChem / generated candidate, under W1 and under X."""
    names = pd.read_parquet(xc.OUT / "base" / f"names_f{D.parts[0].k}.parquet", columns=["qidx", "pos", "source"])
    src = names.source.to_numpy()
    first_w1 = src[b["row0"]]
    first_x = src[b["row0"] + det["_top_row"]]
    return {"W1": [float((first_w1 == s).mean()) for s in (0, 1, 2)], "X": [float((first_x == s).mean()) for s in (0, 1, 2)],
            "order": "pool, PubChem, generated", "lists": int(len(first_w1))}


def kappa_check(R):
    k = R.kappa()
    return {"kappa": k, "reference": KAPPA_REF, "abs_diff": abs(k - KAPPA_REF), "pass": bool(abs(k - KAPPA_REF) <= 1e-6)}


def claim(path, payload):
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as f:
        f.write(payload)


def registration_carries(shas):
    text = xc.REGISTRATION.read_text()
    return {name: (sha in text) for name, sha in shas.items()}


def pins_counts_fold0():
    """X-free counts of the mask on fold 0 (base/pins_f0.json): pinned rows per list and answers pinned, by view."""
    r = xc.read_json(xc.OUT / "base" / "pins_f0.json")
    return {"rows": r["rows"], "rows_pinned": r["rows_pinned"],
            "by_view": {v: {k: r["by_view"][v][k] for k in ("lists", "answers_in_lists", "answers_pinned", "pinned_rows_per_list")}
                        for v in xc.VIEWS}}


# ---------------------------------------------------------------------------------------------------------------------------------
def diagnostics(D, b, e_s0, export_dir):
    """Model-level in-list RR@25 on fold 0's lists whose answer is movable (report only; XENC-U: pinned rows fixed, movable rows re-ordered
    by each score): each family's ll alone, fuse5 (sum of the five families' in-list z), the matcher's e alone, fuse5 + z(e), W1 (a)."""
    import xenc_train as XT
    p = D.parts[0]
    d = Path(export_dir) / f"f{p.k}"
    has = (D.inst["ans"] >= 0) & ~D.inst["ans_pinned"]
    ll = {}
    for f in xc.FAMILIES:
        v = np.load(d / f"{f}_ll.npy", mmap_mode="r")[p.lp_pair].astype(np.float64)
        bad = np.load(d / f"{f}_bad.npy", mmap_mode="r")[p.lp_pair]
        s = np.bincount(p.lp_row, weights=v, minlength=p.n_rows)
        nb = np.bincount(p.lp_row, weights=bad, minlength=p.n_rows) > 0
        r = np.where(p.row_n_lp > 0, s / np.maximum(p.row_n_lp, 1), 0.0)
        ll[f] = np.where(nb, -np.inf, r)
    out = {}
    rl, pos, ar = b["row_list"], b["pos"], np.where(has, b["ans_row"], 0)

    def rr(score):
        score = np.where(np.isfinite(score), score, -1e30)
        r = XT.answer_pos(score, rl, pos, ar, D.n, b["pinned"])
        v = np.where(r <= 25, 1.0 / r, 0.0)
        return {"all": float(v[has].mean()), **{vw: float(v[has & (D.inst["view"] == vw)].mean()) for vw in xc.VIEWS
                                                if (has & (D.inst["view"] == vw)).any()}}
    for f in xc.FAMILIES:
        out[f"ll {f}"] = rr(ll[f])
    zsum = sum(XT.zk(np.where(np.isfinite(ll[f]), ll[f], np.nan_to_num(ll[f], neginf=-1e3)), rl, D.n) for f in xc.FAMILIES)
    out["fuse5"] = rr(zsum)
    out["matcher e alone"] = rr(e_s0)
    out["fuse5 + z(e)"] = rr(zsum + XT.zk(e_s0, rl, D.n))
    out["W1 (a)"] = rr(b["a"])
    out["population"] = {"lists_answer_movable": int(has.sum())}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
def stand_in(rd, model_dir, kind):
    """A stand-in S0r (alpha 1; the token / scalar standardisation of a finished run: training-fold statistics only): kind 'zero' = output
    layers zero (e = 0), 'random' = output layers drawn N(0, .5^2) with seed 20261209 (a nonzero e that carries no information)."""
    import torch
    import xenc_train as XT
    rd.mkdir(parents=True, exist_ok=True)
    src = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(20261209)                         # the hidden layers' default init: reproducible stand-ins
    m = XT.make_s0(True, math.log(math.expm1(1.0)), 0.2)
    if kind == "random":
        g = torch.Generator().manual_seed(20261209)
        with torch.no_grad():
            for lin in (m.tok[-1], m.sc[-1]):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.5)
                lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * 0.5)
    torch.save({"state_dict": m.state_dict(), "mode": "residual", "arch": "s0", "seed": -1, "norm": src["norm"], "alpha": 1.0, "xenc_u": True,
                "fusion_w": None, "token_names": src["token_names"], "scalar_names": src["scalar_names"], "hp": src["hp"]}, rd / "model.pt")
    xc.write_json(rd / "DONE.json", {"arch": "s0", "mode": "residual", "seed": -1, "rehearsal_standin": kind, "norm_from": str(model_dir)})


def rehearse(args, w1, inst, device, code):
    """Known-answer rehearsals of the look path with stand-in matchers. zero: e = 0 -> X = W1 on every fold-0 list, D1 and every cell exactly
    0, no list changed. random: a nonzero random e -> the mask's known answers (KAT-U: pinned rows / answers unmoved, X - W1 exactly 0 on
    A, A_e180, A_np, A_np^seen, A_x) and the e's non-vacuity (lists changed); no D1 and no other cell is computed."""
    kind = args.rehearse
    rd = Path(args.out) / f"rehearsal_{kind}"
    stand_in(rd, args.model, kind)
    x, det, (D, b, e) = x_ranks(rd, w1, inst, args.export, device)
    R = ReaderP1({"W1": w1, "X": x})
    kc = kappa_check(R)
    ku = kat_u(R, x, w1, det)
    rec = {"rehearsal": kind, "KAT_U": ku, "kappa_check": kc, "code_sha256": code, "max_abs_e": float(np.abs(e).max()),
           "lists": det["lists"], "lists_changed": det["lists_changed"], "rows_moved": det["rows_moved"], "pinned_rows": det["pinned_rows"],
           "answers_pinned": det["answers_pinned"], "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if kind == "zero":
        d1 = d1_record(R, look=1, kappa=kc["kappa"])
        rec.update({"D1": d1, "cells": cells(R, kc["kappa"]), "D1_timsTOF_queries_fold0": timstof_part(R, kc["kappa"]),
                    "top1_source_share_fold0": top1_sources(D, b, det), "matcher": {k: v for k, v in det.items() if not k.startswith("_")}})
        nz = all_zero({"D1": rec["D1"], "cells": rec["cells"], "tims": rec["D1_timsTOF_queries_fold0"]["point"]})
        rec["nonzero"] = [list(t) for t in nz]
        rec["pass"] = bool(not nz and det["lists_changed"] == 0 and det["answer_up"] == 0 and det["answer_down"] == 0 and rec["max_abs_e"] == 0.0
                           and rec["top1_source_share_fold0"]["W1"] == rec["top1_source_share_fold0"]["X"] and kc["pass"] and ku["pass"])
    else:
        rec["pass"] = bool(ku["pass"] and det["lists_changed"] > 0 and rec["max_abs_e"] > 0 and kc["pass"])
    xc.write_json(rd / "rehearsal.json", rec)
    xc.log(f"rehearsal {kind}: lists changed {det['lists_changed']:,} / {det['lists']:,}, KAT-U {ku['pass']}, pass {rec['pass']}")


def kat_mask(args, w1, inst):
    """The mask's known answers with a nonzero random e and no matcher (folds 0-4 at the rank level; fold 0 also through the reader's
    class-1 cells): e = 0 leaves every list as W1; a random e moves no pinned row and no pinned answer; every A / A_x answer keeps its W1 rank;
    on fold 0 X - W1 is exactly 0 on A, A_e180, A_np, A_np^seen, A_x. Only counts are written (no B-view difference)."""
    import xenc_train as XT
    out = {"folds": {}}
    rng = np.random.default_rng(20261209)
    x_all = w1.copy()
    for k in range(5):
        D = XT.Data((k,), args.export, build_tokens=False)
        b = D.batch(np.arange(D.n), tokens=False)
        zero = XT.reorder_positions(1.0 * b["a"], b["row_list"], b["pos"], b["pinned"])
        e = rng.normal(0.0, 3.0, len(b["a"]))
        x, det = x_from_scores(b["a"] + e, D, b, w1)
        view = D.inst["view"]
        has = D.inst["ans"] >= 0
        res_q = pd.read_parquet(xc.RESULTS, columns=["qidx"]).qidx.to_numpy()
        pos = pd.Index(res_q).get_indexer(D.inst["qidx"])
        cls1 = np.isin(view, ["A", "A_x"]) & has
        rec = {"lists": det["lists"], "e_zero_rows_moved": int((zero != b["pos"]).sum()), "random_e_lists_changed": det["lists_changed"],
               "random_e_rows_moved": det["rows_moved"], "pinned_rows": det["pinned_rows"], "pinned_rows_moved": det["pinned_rows_moved"],
               "answers_pinned": det["answers_pinned"], "pinned_answers_moved": det["pinned_answers_moved"],
               "A_A_x_answers": int(cls1.sum()), "A_A_x_answers_rank_changed": int((x[pos][cls1] != w1[pos][cls1]).sum())}
        rec["pass"] = bool(rec["e_zero_rows_moved"] == 0 and rec["pinned_rows_moved"] == 0 and rec["pinned_answers_moved"] == 0
                           and rec["A_A_x_answers_rank_changed"] == 0 and rec["random_e_lists_changed"] > 0)
        out["folds"][str(k)] = rec
        if k == 0:
            x_all = x
            det0 = det
        xc.log(f"KAT mask fold {k}: {rec}")
    R = ReaderP1({"W1": w1, "X": x_all})
    out["fold0_reader_class1"] = kat_u(R, x_all, w1, det0)
    out["pass"] = bool(all(r["pass"] for r in out["folds"].values()) and out["fold0_reader_class1"]["pass"])
    out["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(Path(args.out) / "kat_mask.json", out)
    xc.log(f"KAT mask: pass {out['pass']}")


def oracle_u_ranks(w1, args):
    """N1-U: on fold 0, every movable answer in the top K moves to its list's first movable position; pinned answers stay (XENC-U's ceiling)."""
    import xenc_train as XT
    D = XT.Data((0,), args.export, build_tokens=False)
    b = D.batch(np.arange(D.n), tokens=False)
    has = D.inst["ans"] >= 0
    is_ans = np.zeros(len(b["a"]), bool)
    is_ans[b["ans_row"][has]] = True
    x, det = x_from_scores(np.where(is_ans, 1e9, -b["pos"].astype(np.float64)), D, b, w1)
    return x, {k: v for k, v in det.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------------------------------------------
def fmt(v, d=4, sign=True):
    if v is None:
        return "—"
    if isinstance(v, (list, tuple)):
        return "（" + " / ".join(fmt(x, d, sign) for x in v) + "）"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def write_md(path, out):
    """read.md for a look (registration R20-d / supplement 1; critique N3, N4, N6, N1): the numbers, the lines, the report-only items and
    the fixed disclosures."""
    d1, lines, rep = out["D1"], out.get("lines", {}), out.get("report", {})
    md = out["matcher_done"]
    L = [f"# XENC P1 {out['tag']} 读数记录（read_p1.py 自动生成，{out.get('finished_utc', '')}）", "",
         f"- 起始标记：`{out['started_marker']}`（sha256 {out['started_marker_sha256'][:16]}…）；登记文件此刻 sha256 {out['registration_sha256_now'][:16]}…",
         f"- 匹配器：`{out['matcher']['model']}`（{md.get('mode')}，种子 {md.get('seed')}，选中轮 {md.get('selected_epoch')}，"
         f"α {fmt(md.get('alpha_selected'), 4, False)}；XENC-U 掩码 pins.json {out['pins']['pins_json_sha256'][:16]}…）",
         "- 代码 sha256：" + "；".join(f"{k} {v[:16]}…" for k, v in out["code_sha256"].items()), "",
         "## 统计量与线（R20-d / R20-e；补记 1：XENC-U，KAT-U 取代 L-d）", "",
         "| 项 | 值 | 线 | 过 |", "|---|---|---|---|",
         f"| D1 = HMκ[X − W₁]（第 0 折 18,718 个主视图实例） | {fmt(d1['D1'])}（自助 95% {fmt(d1['boot95'][0])}..{fmt(d1['boot95'][1])}） | "
         f"L-a ≥ +.0030 | {lines.get('L-a', {}).get('pass', '—')} |",
         f"| 下界 D1 − z·SE_P1（SE_P1 {fmt(d1['SE_P1'], 5, False)}，z {d1.get('z')}） | {fmt(d1.get('lower'))} | L-b > 0 | {lines.get('L-b', {}).get('pass', '—')} |",
         f"| 两半 dm / cold | {fmt(d1['halves_dm_cold'])} | L-c 都 ≥ 0 | {lines.get('L-c', {}).get('pass', '—')} |",
         f"| KAT-U：被钉行 / 被钉答案移动数；A、A_e180、A_np、A_np^seen 守卫、A_x 上 X − W₁ | {out['KAT_U']['pinned_rows_moved']} / "
         f"{out['KAT_U']['pinned_answers_moved']}；非零格 {len(out['KAT_U']['nonzero_cells'])} | 恰为 0（非 0 即 bug） | {out['KAT_U']['pass']} |",
         f"| L-f | {lines.get('L-f', {}).get('now_utc', '')} | 2026-12-10 08:00 AZ 前 | {lines.get('L-f', {}).get('pass', '—')} |", "",
         f"**L-a..L-c 与 KAT-U 全过：{out.get('pass_lines')}；下一步：{out.get('next')}**", "",
         "## 只报告（不进线；不得用于重开、改线或挑臂）", ""]
    t = rep.get("D1_timsTOF_queries_fold0")
    if t:
        L += [f"- **timsTOF 面板（N4）**：本前提只报告 timsTOF 查询上的 HMκ 分量（{fmt(t['point'])}，95% {fmt(t['boot95'][0])}..{fmt(t['boot95'][1])}；"
              f"分母 B {t['n']['B']}、B_pc {t['n']['B_pc']}、C_strict {t['n']['C_strict']}、A_e180 {t['n'][E180]}），不设线。"
              "P1 对隐藏测试的域（timsTOF 天然产物）没有分辨力：XENC-U 的训练列表全是 B / B_pc / C_gen（41,498 个），底座排错的 9,929 个里 timsTOF 384（3.9%）、"
              "NP 33（0.3%，全是 timsTOF）；"
              "token 的 23 维条件向量含 6 维仪器族 one-hot（登记 R20-c 原样，未去掉）。这一格只能靠 P2 的 M4 与公榜否决线兜。"]
    c = rep.get("cells_fold0", {})
    if c:
        L += ["- 各视图格（raw / dm / cold；第 0 折）：" + "；".join(
            f"{v} n {c[v]['n_fold0']}: " + " / ".join(fmt(c[v][w][0]) for w in ("raw", "dm", "cold") if w in c[v]) for v in CELL_VIEWS if v in c)]
    m = out.get("matcher", {})
    L += [f"- 名单有变 {m.get('lists_changed')} / {m.get('lists')}；答案上移 {m.get('answer_up')}、下移 {m.get('answer_down')}、不变 {m.get('answer_same')}；"
          f"被钉行 {m.get('pinned_rows')}（移动 {m.get('pinned_rows_moved')}），答案被钉 {m.get('answers_pinned')}（移动 {m.get('pinned_answers_moved')}）"]
    pl = rep.get("pairlab_N1")
    if pl:
        L += ["- **PAIRLAB 口径（N1）**：换位人群（final B 的第 1 / 2 名同分子式、答案是其一）上 d = e(第 2) − e(第 1)：", "",
              "| 人群 · 格 · 子集 | n（正例） | AUC | AUC\\|边际 | LR₂（d>0；95%） | LR₂ 前 10%（95%） |", "|---|---|---|---|---|---|"]
        for k, v in pl["cells"].items():
            if "auc" in v:
                lr = v["lr"]
                L.append(f"| {k.replace('|', ' · ')} | {v['n_scored']}（{v['n_pos']}） | {fmt(v['auc'], 3, False)} | {fmt(v['auc_given_margin'], 3, False)} | "
                         f"{lr['d>0']['lr_top2']:.2f}（{lr['d>0']['lr_top2_ci'][0]:.2f}–{lr['d>0']['lr_top2_ci'][1]:.2f}） | "
                         f"{lr['top10%']['lr_top2']:.2f}（{lr['top10%']['lr_top2_ci'][0]:.2f}–{lr['top10%']['lr_top2_ci'][1]:.2f}） |")
            else:
                L.append(f"| {k.replace('|', ' · ')} | {v['n_scored']}（{v['n_pos']}） | — | — | — | — |")
        L += ["", "  参照（台账 / QUICKEV）：规则版最好 LR₂ 1.51，换位要 9–27。"]
    ts = rep.get("top1_source_share_fold0")
    if ts:
        L += [f"- 第一名来源构成（S9；池 / PubChem / 生成）：W₁ {fmt(ts['W1'], 3, False)}，X {fmt(ts['X'], 3, False)}"]
    pc = rep.get("pins_fold0")
    if pc:
        L += ["- 被钉计数（与 X 无关）：" + "；".join(f"{v} 答案被钉 {pc['by_view'][v]['answers_pinned']} / {pc['by_view'][v]['answers_in_lists']}，"
                                              f"每单被钉行均值 {pc['by_view'][v]['pinned_rows_per_list']['mean']:.2f}" for v in xc.VIEWS)]
    if rep.get("look1_same_scale"):
        s = rep["look1_same_scale"]
        L += [f"- 第一次看（同一尺度，N6）：D1 {fmt(s['D1'])}，SE_P1 {fmt(s['SE_P1'], 5, False)}，下界 {fmt(s['lower'])}"]
    L += ["", "## 披露（事先写定）", "",
          "- **XENC-U（F1）**：被该实例的正向折模型训练过的、在该实例库视图下有参考谱的（含 A_x 恢复的参考谱）、或结构在该实例参考库里的候选一律钉在原位；"
          "只在其余候选之间重排。第①类答案（A、A_x、A_np^seen）名次逐位不变（KAT-U）。代价：赢家是有谱候选的那部分排错救不到第 1 名"
          "（第 1–4 折答案在 W₁ 第 2–50 名的列表里，第 1 位被钉住的 B 16.0%、B_pc 13.4%、C_gen 13.2%）；"
          "CV 里 A 视图答案 651 / 651 被钉（审稿估的 4–18% 可移动不成立；按登记原式只看 ref_n_same + ref_n_cross 时有 2 个 A 答案可移动，"
          "已由'在库视图内'一条补上，见实现交回）。",
          "- **第 0 折被探索过，两个方向（N3）**：(保守) 底座的排序器超参、R3、NNRARCH 都在第 0 折上挑过，底座在第 0 折上略占便宜，对新臂偏保守；"
          "(乐观) 这一族想法（只重排名单头部、底座不动的峰层 / 晚交互重排）在第 0 折的列表层至少读过三次（10-14 二段精排、11-05 只排第 2–25 名、11-19 J1），"
          "'只重排头部、底座不动'这个用法本身是从这些读数里筛出来的，实现者还在第 0 折上预演过底座重建并数过名单。量级 [推断] 小于 SE_P1；线不动。",
          "- **两臂同一尺度（N6）**：NNRARCH 已关（R19，12-09 10:46），R20-g 的'点估计 ÷ SE 取大者'没有第二个前提可比，代码里不用任何比值；"
          "P1 内的取舍只有 S0r → T1r 的登记次序，两次看都读同一个 HMκ D1、同一组 draws、同一个 σ 与 SE_P1 定义（第二次看用 z 1.96）。",
          "- **只报告的项**不得用于重开、改线或挑臂（审稿 S6）：S0 独立版的 D1、timsTOF 面板、PAIRLAB 指标、各视图格。",
          "- 其他：P1 底座是 S_g7 的 alias 关构造，不是上线构造（B 的 RR 关比开低 .009），增益可能偏乐观；C_strict 用 κ 近似，κ 口径比列表口径高约 19%；"
          "'P1 不过'只说明没有 ≥ +.004 的大效应，不说明完全没用（审稿 6.2）。", ""]
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", choices=("null", "oracle", "oracle_u"))
    ap.add_argument("--rehearse", choices=("zero", "random"), help="the look path with a stand-in matcher (no registration check, no marker)")
    ap.add_argument("--kat-mask", action="store_true", help="the mask's known answers with a random e and no matcher")
    ap.add_argument("--look", type=int, choices=(1, 2))
    ap.add_argument("--shuffle", action="store_true", help="L-e: the placebo-spectra control of an earlier look's matcher")
    ap.add_argument("--look-ref", type=int, choices=(1, 2), help="--shuffle: the look whose matcher and D1 are controlled")
    ap.add_argument("--model", help="the matcher's run directory (model.pt, DONE.json)")
    ap.add_argument("--standalone", help="report only: the standalone S0's run directory")
    ap.add_argument("--export", default=str(xc.OUT / "export"))
    ap.add_argument("--export-shuffle", default=str(xc.OUT / "export_shuffle"))
    ap.add_argument("--out", default=str(READ_DIR))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    modes = (args.dry, args.look, args.shuffle or None, args.rehearse, args.kat_mask or None)
    if sum(x is not None for x in modes) != 1:
        raise SystemExit("one of --dry, --look, --shuffle, --rehearse, --kat-mask")
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    code = {"read_p1.py": xc.sha256(__file__), "xenc_train.py": xc.sha256(xc.HERE / "xenc_train.py"),
            "xenc_feats.py": xc.sha256(xc.HERE / "xenc_feats.py"), "xc.py": xc.sha256(xc.HERE / "xc.py"),
            "xenc_t1r.py": xc.sha256(xc.HERE / "xenc_t1r.py"), "xenc_pins.py": xc.sha256(xc.HERE / "xenc_pins.py"),
            "s2_read.py (pinned)": S2_READ_SHA}
    import xenc_train as XT
    pins = XT.pins_record()
    t0 = time.monotonic()
    w1, inst = base_ranks()
    import torch
    device = torch.device(args.device)
    if args.dry:
        if args.dry == "null":
            x, extra = w1.copy(), {}
        elif args.dry == "oracle":
            x, extra = oracle_ranks(w1, inst), {}
        else:
            x, extra = oracle_u_ranks(w1, args)
        R = ReaderP1({"W1": w1, "X": x})
        kc = kappa_check(R)
        rec = {"dry": args.dry, "kappa_check": kc, "D1": d1_record(R, look=1, kappa=kc["kappa"]), "cells": cells(R, kc["kappa"]),
               "D1_kappa1": d1_record(R, kappa=1.0)["D1"], "checks": R.checks, "code_sha256": code, "pins": pins,
               "instances_changed_fold0": int(((x != w1) & R.f0).sum()), "instances_changed": int((x != w1).sum()),
               "lists": extra, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if args.dry == "null":
            nz = all_zero({"D1": rec["D1"], "cells": rec["cells"], "D1_kappa1": rec["D1_kappa1"]})
            rec["nonzero"] = [list(t) for t in nz]
            rec["pass"] = bool(not nz and kc["pass"] and rec["instances_changed"] == 0
                               and rec["checks"]["denominators_registered"][0] == rec["checks"]["denominators_registered"][1])
        else:
            rec["pass_kappa"] = kc["pass"]
            rec["oracle_instances_fold0"] = rec["instances_changed_fold0"]
            if args.dry == "oracle_u":
                rec["KAT_U_on_oracle_u"] = kat_u(R, x, w1, {"pinned_rows_moved": extra["pinned_rows_moved"],
                                                            "pinned_answers_moved": extra["pinned_answers_moved"]})
        xc.write_json(od / f"dry_{args.dry}.json", rec)
        xc.log(f"dry {args.dry}: D1 {rec['D1']['D1']!r}, kappa {kc['kappa']:.7f} ({'pass' if kc['pass'] else 'FAIL'}); fold-0 instances changed "
               f"{rec['instances_changed_fold0']}" + (f", pass {rec['pass']}" if args.dry == "null" else ""))
        return
    if args.rehearse:
        if not args.model:
            raise SystemExit("--rehearse needs --model (the run whose standardisation the stand-in borrows)")
        rehearse(args, w1, inst, device, code)
        return
    if args.kat_mask:
        kat_mask(args, w1, inst)
        return
    # ---- a look (or the L-e control): registration, deadline, marker, then fold 0
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if now >= DEADLINE_UTC:
        raise SystemExit(f"L-f: {now} is past 2026-12-10 08:00 AZ: P1 is closed without a reading")
    need = {k: v for k, v in code.items() if k != "s2_read.py (pinned)"}
    need["pins.json"] = pins["pins_json_sha256"]
    if args.shuffle:
        need["xenc_export.py"] = xc.sha256(xc.HERE / "xenc_export.py")
    reg = registration_carries(need)
    if not all(reg.values()):
        raise SystemExit(f"the registration does not carry these sha256 yet: {[k for k, v in reg.items() if not v]} (the R20 supplement comes first)")
    if not args.model:
        raise SystemExit("--model")
    done = xc.read_json(Path(args.model) / "DONE.json")
    if done.get("shuffle_labels") or done["mode"] != "residual" or done["epochs"] != 30 or done["seed"] != 0 or not done.get("xenc_u"):
        raise SystemExit("the matcher is not a registered run (XENC-U, residual, seed 0, 30 epochs, unshuffled labels)")
    trained_pins = (done.get("pins") or done.get("inputs", {}).get("pins") or {}).get("pins_json_sha256")
    if trained_pins != pins["pins_json_sha256"]:
        raise SystemExit("the matcher was trained with another pin file than base/pins.json")
    if args.look == 1 and done.get("arch", "s0") != "s0" or args.look == 2 and done.get("arch") != "t1r":
        raise SystemExit("look 1 reads S0r, look 2 reads T1r")
    ref = None
    if args.shuffle:
        ref = xc.read_json(od / f"look{args.look_ref}.json")
        if not ref.get("pass_lines"):
            raise SystemExit("L-e runs only when L-a .. L-c and KAT-U pass")
        if Path(ref["matcher"]["model"]).resolve() != Path(args.model).resolve():
            raise SystemExit("L-e uses the controlled look's matcher")
        sp = xc.read_json(Path(args.export_shuffle) / "f0" / "prep.json")
        if not (sp.get("shuffle_spectra") and sp.get("donor_rule") == "pairlab"):
            raise SystemExit("L-e needs the PAIRLAB-placebo export (prep --shuffle-spectra --donor-rule pairlab)")
        pc = Path(args.export_shuffle) / "f0" / "placebo_check.json"
        if not (pc.is_file() and xc.read_json(pc).get("pass")):
            raise SystemExit("L-e needs the placebo export's check (xenc_export.py placebo_check --fold 0) to pass")
        tag = f"shuffle_look{args.look_ref}"
    else:
        tag = f"look{args.look}"
        if args.look == 2:
            l1 = xc.read_json(od / "look1.json")
            if not (l1.get("KAT_U", {}).get("pass") and 0.0 <= l1["D1"]["D1"] and not l1["pass_lines"]):
                raise SystemExit("look 2 only when look 1 had KAT-U passing, 0 <= D1 and did not pass")
    started = od / f"{tag}.started"
    claim(started, f"{now} pid {os.getpid()} model {args.model} model_sha256 {done.get('model_sha256')} pins {pins['pins_json_sha256']} code {code}\n")
    xc.log(f"{tag}: start marker {started} created")
    export_dir = args.export_shuffle if args.shuffle else args.export
    x, det, (D, b, e) = x_ranks(args.model, w1, inst, export_dir, device)
    R = ReaderP1({"W1": w1, "X": x})
    kc = kappa_check(R)
    if not kc["pass"]:
        raise SystemExit(f"kappa check failed: {kc}")
    ku = kat_u(R, x, w1, det)
    det_json = {k: v for k, v in det.items() if not k.startswith("_")}
    out = {"tag": tag, "started_marker": str(started), "started_marker_sha256": xc.sha256(started), "code_sha256": code, "pins": pins,
           "registration_sha256_now": xc.sha256(xc.REGISTRATION), "kappa_check": kc, "KAT_U": ku, "matcher": det_json,
           "matcher_done": {k: done.get(k) for k in ("mode", "seed", "selected_epoch", "selected_dev", "alpha0", "alpha_selected", "model_sha256",
                                                     "history", "selfcheck", "train_lists", "dev_lists", "dev_paired_selected_vs_epoch0")},
           "checks": R.checks}
    if not ku["pass"]:
        out["next"] = "KAT-U failed (a pinned row / answer moved or X - W1 != 0 on a class-1 mask): a bug; no line is read; stop and find the cause"
        xc.write_json(od / f"{tag}.json", out)
        xc.log(f"{tag}: KAT-U FAILED: {ku}")
        raise SystemExit(3)
    look = args.look_ref if args.shuffle else args.look
    d1 = d1_record(R, look=look, kappa=kc["kappa"])
    out["D1"] = d1
    if args.shuffle:
        ref_d1 = ref["D1"]["D1"]
        line = max(LINE_E_FLOOR, ref_d1 / 3.0)
        out["L-e"] = {"D1_shuffled": d1["D1"], "D1_look": ref_d1, "line": line, "pass": bool(d1["D1"] <= line),
                      "export_prep_sha256": xc.sha256(Path(args.export_shuffle) / "f0" / "prep.json")}
        out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        xc.write_json(od / f"{tag}.json", out)
        xc.log(f"L-e: D1(placebo spectra) {d1['D1']:+.5f} <= {line:+.5f}: {'pass' if out['L-e']['pass'] else 'FAIL'}")
        return
    lines = {"L-a": {"D1": d1["D1"], "line": LINE_A, "pass": bool(d1["D1"] >= LINE_A)},
             "L-b": {"lower": d1["lower"], "z": d1["z"], "SE_P1": d1["SE_P1"], "pass": bool(d1["lower"] > 0)},
             "L-c": {"halves_dm_cold": d1["halves_dm_cold"], "pass": bool(all(h >= 0 for h in d1["halves_dm_cold"]))},
             "L-d (replaced by KAT-U, supplement 1)": {"KAT_U_pass": ku["pass"]},
             "L-f": {"now_utc": now, "deadline_utc": DEADLINE_UTC, "pass": True}}
    out["lines"] = lines
    out["pass_lines"] = bool(all(lines[k]["pass"] for k in ("L-a", "L-b", "L-c")) and ku["pass"])
    if d1["D1"] < 0:
        nxt = "D1 < 0: P1 closed"
    elif out["pass_lines"]:
        nxt = "L-a .. L-c and KAT-U pass: run L-e (the placebo-spectra control) once; P1 passes only if L-e passes"
    else:
        nxt = "0 <= D1 and not passed: train T1r and look a second time" if look == 1 else "look 2 did not pass: P1 closed"
    out["next"] = nxt
    out["report"] = {"cells_fold0": cells(R, kc["kappa"]), "D1_kappa1": d1_record(R, kappa=1.0)["D1"],
                     "diagnostics_in_list_rr25": diagnostics(D, b, e, export_dir),
                     "D1_timsTOF_queries_fold0": timstof_part(R, kc["kappa"]), "top1_source_share_fold0": top1_sources(D, b, det),
                     "pairlab_N1": pairlab_report(D, b, e), "pins_fold0": pins_counts_fold0()}
    if args.look == 2:
        l1 = xc.read_json(od / "look1.json")
        out["report"]["look1_same_scale"] = {"D1": l1["D1"]["D1"], "SE_P1": l1["D1"]["SE_P1"], "lower": l1["D1"]["lower"], "z": l1["D1"]["z"]}
    if args.standalone:
        xs, dets, (Ds, bs, es) = x_ranks(args.standalone, w1, inst, export_dir, device)
        Rs = ReaderP1({"W1": w1, "X": xs})
        out["report"]["standalone_S0"] = {"D1": d1_record(Rs, kappa=kc["kappa"]), "matcher": {k: v for k, v in dets.items() if not k.startswith("_")},
                                          "KAT_U": kat_u(Rs, xs, w1, dets), "diagnostics_in_list_rr25": diagnostics(Ds, bs, es, export_dir)}
    out["minutes"] = round((time.monotonic() - t0) / 60, 2)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(od / f"{tag}.json", out)
    write_md(od / f"{tag}.md", out)
    xc.log(f"{tag}: D1 {d1['D1']:+.5f} (SE_P1 {d1['SE_P1']:.5f}, lower {d1['lower']:+.5f}); halves {d1['halves_dm_cold']}; KAT-U {ku['pass']}; "
           f"L-a..L-c + KAT-U {'pass' if out['pass_lines'] else 'not passed'}; next: {nxt}")


if __name__ == "__main__":
    main()
