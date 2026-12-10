#!/usr/bin/env python
"""XENC-M selection-time gates on M_0's nested dev (TUNE registration appendix R22-d item 2 = the rank-scale placebo gate; R22-d item 3
as rewritten by R22 supplement 1 item 1 = the hopeless line against S0r and the lower bound against W). Run only after the main session's
supplement registers this file's sha256 (the real modes refuse otherwise); --kat runs the known answers on stand-ins (X-free).

Population (m_wrapc.m0_dev, X-free): M_0 = the fold-0 matchers (trained on folds 1-4, not dev; early-stopped on dev). Its nested dev = the
lists of p2/base folds 1-4 whose answer is listed and movable, w_hot > 0 and dev = True (x2_train.data_from_parts + xenc_train.Data.
population, the training code's own rule): 4,232 lists, 1,715 base queries. Per list: W's position of the answer (= its rank in W),
w = w_hot, the base query (qidx_base), query_lib (results.parquet; it only splits the population, it never enters a model).
Re-ordering (every arm): the movable rows of a list take the list's movable positions by descending score, pinned rows keep their W
position, ties by W position (xenc_train.reorder_positions, unchanged); RR@25 = 1 / position (0 beyond 25).
Statistics: G = sum_l w_l (RR_a(l) - RR_b(l)) / sum_l w_l and its SE clustered by base query (xenc_train.paired_dev's se_base_clustered:
sqrt(sum_g (sum_{l in g} w_l (d_l - G))^2) / sum_l w_l).

Gate 1, rank-scale placebo gate (R22-d item 2; critique F1 (a)): X_pl = W (+) C*, C* = the mean logit of C*'s two M_0 runs, scored on the
placebo evidence p2/export_sh (PAIRLAB donors' peaks, real conditions); a = G(X_pl - W) on the 4,232 lists; FAIL iff G - 1.645 SE > 0
(the matcher gains rank without reading the spectrum). Report only: the same function with the real evidence (= C*'s dev RR gain), CE
paired differences (placebo - real; placebo - base-only at the runs' alpha0 when their records carry it).
Gate 2, the hopeless line and the lower bound (R22 supplement 1 item 1): population = the 4,232 minus the lists with query_lib =
enveda-180 (4,024 lists, 1,539 base queries). X_M = W (+) C* (real evidence); X_S0r = W (+) the mean logit of P2's p2/models/f0_s0 and
f0_s1 (S0r, sha256 of R20 supplement 8). G_S1 = G(X_M - X_S0r), SE_S1; G_S1 < -SE_S1 -> XENC-M CLOSES; -SE_S1 <= G_S1 <= 0 -> continues,
the selection supplement notes "对 S0r 未见优势"; G_W = G(X_M - W), SE_W; G_W < -SE_W -> XENC-M CLOSES. Report only: the full dev
(4,232) version of both, the enveda-180 cell (208 lists), the hard-list cell (W's answer not the first movable row; 865 without e180),
CE paired differences (X_M - X_S0r).
Known answers (--kat; stand-ins only, nothing of a real XENC-M or S0r model is computed): the population counts (4,232 / 4,024 / 1,539 /
208); zero stand-in C*: G(X_pl - W) = 0 and G_W = 0 exactly (every list); random stand-in: the placebo function with the evidence root
swapped back to p2/export gives exactly the dev RR gain of the real path (same per-list RR, same G); X_M := X_S0r (the same S0r
stand-ins on both sides) -> G_S1 = 0 exactly; X_M := W (zero stand-in) -> G_W = 0 exactly; the S0r path's tokens / alignment run.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_gate.py --kat [--path wrapper|a] [--device cpu]
    .venv/bin/python -I -B .../m_gate.py --placebo-gate --runs <M_0 run dir s0>,<M_0 run dir s1> --tag <config> [--device cuda]
    .venv/bin/python -I -B .../m_gate.py --hopeless --runs <M_0 run dir s0>,<M_0 run dir s1> --tag <config> [--device cuda]
    .venv/bin/python -I -B .../m_gate.py --final-config --runs <the same two dirs> --tag <config>   (-> select/final_config.json)
Outputs runs/probes/xenc/m/gate/{kat[_a]/kat.json, <tag>/placebo.started + placebo_gate.json, <tag>/hopeless.started + hopeless.json}.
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
import m_wrapc as MC  # noqa: E402

import x2c  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_train as XT  # noqa: E402

import numpy as np  # noqa: E402

Z = 1.645
GATE = MC.OUT / "gate"


# ---------------------------------------------------------------------------------------------------------------------------------
class DevSet:
    """The rows of the nested-dev lists of one Data object (xenc_train layout) in list order: local list id, W position, pin flag, answer."""

    def __init__(self, D, lists):
        self.D, self.lists = D, np.asarray(lists, np.int64)
        I = D.inst
        nr = I["n_rows"][self.lists]
        self.rows = MC.rows_of(D, self.lists)
        self.row_list = np.repeat(np.arange(len(self.lists)), nr)
        self.pos = D.rows["pos"][self.rows].astype(np.int64)
        self.pinned = D.rows["pinned"][self.rows].astype(bool)
        self.a = D.rows["a"][self.rows].astype(np.float64)
        rb = np.cumsum(nr) - nr
        if (I["ans"][self.lists] < 0).any():
            raise SystemExit("a dev list without its answer")
        self.ans = rb + I["ans"][self.lists]
        if self.pinned[self.ans].any():
            raise SystemExit("a dev list whose answer is pinned")
        self.qidx = I["qidx"][self.lists]

    def same_layout(self, other):
        return bool(np.array_equal(self.qidx, other.qidx) and np.array_equal(self.pos, other.pos) and np.array_equal(self.pinned, other.pinned)
                    and np.array_equal(self.ans, other.ans) and np.array_equal(self.row_list, other.row_list))

    def rr_w(self):
        return MC.rr25(self.pos[self.ans])

    def rr_of(self, s):
        s = np.asarray(s, np.float64)
        if len(s) != len(self.rows) or not np.isfinite(s).all():
            raise SystemExit("scores: wrong length or non-finite")
        new = XT.reorder_positions(s, self.row_list, self.pos, self.pinned)
        if (new[self.pinned] != self.pos[self.pinned]).any():
            raise SystemExit("a pinned row moved")
        return MC.rr25(new[self.ans])

    def ce_of(self, s):
        """Per-list softmax cross entropy over the movable rows (float64): logsumexp(s_movable) - s_answer."""
        s = np.asarray(s, np.float64)
        n = len(self.lists)
        z = np.where(self.pinned, -np.inf, s)
        m = np.full(n, -np.inf)
        np.maximum.at(m, self.row_list, z)
        tot = np.bincount(self.row_list, weights=np.exp(z - m[self.row_list]), minlength=n)
        return m + np.log(tot) - s[self.ans]


def paired(va, vb, w, groups, mask=None):
    """G = weighted mean of (va - vb) and its base-query-clustered SE (xenc_train.paired_dev: its 'selected - epoch0' := va - vb)."""
    va, vb, w, groups = (np.asarray(x) for x in (va, vb, w, groups))
    if mask is not None:
        va, vb, w, groups = va[mask], vb[mask], w[mask], groups[mask]
    p = XT.paired_dev(vb, va, w, groups)
    d = np.asarray(va, np.float64) - np.asarray(vb, np.float64)
    return {"G": p["mean_diff_selected_minus_epoch0"], "SE": p["se_base_clustered"], "SE_lists_independent (report)": p["se_lists_independent"],
            "lists": p["lists"], "bases": p["bases"], "lists_differing": int((d != 0).sum()), "lists_up": int((d > 0).sum()),
            "lists_down": int((d < 0).sum()), "weight_sum": float(w.sum())}


# ---------------------------------------------------------------------------------------------------------------------------------
def score(models, D, lists, device, block):
    """Mean logit over the models per row of these lists (D's row order). A model is a wrapper stand-in (m_wrapc.StandinM), one of A's
    XENC-M matchers (through A's predict_rows on A's data unit of the same lists) or an S0r tuple (xenc_train.predict_rows, P1).
    A's matchers on a several-fold D are scored fold by fold (a one-fold Data object per part, A's own MDM.mdata_for on it, the unit
    freed after the fold): one data unit in memory at a time; the rows come back in D's order (lists ascending, so grouped by part)."""
    lists = np.asarray(lists, np.int64)
    out = [None] * len(models)
    a_idx = [i for i, (m, _, _) in enumerate(models) if not isinstance(m, MC.StandinM) and MC.have_a() and MC.ai().is_matcher(m)]
    for i, (m, norm, _) in enumerate(models):
        if i in a_idx:
            continue
        if isinstance(m, MC.StandinM):
            lo, _e = m.predict_rows(D, lists)
        else:
            lo, _e = block.run(XT.predict_rows, m, norm, D, lists, device)
        out[i] = np.asarray(lo, np.float64)
    if a_idx:
        if len(D.parts) == 1:
            for i in a_idx:
                out[i] = MC.ai().predict_on(models[i][0], models[i][1], D, lists, device, block)[0]
        else:
            import x2_train as X2T
            if not (np.diff(lists) > 0).all():
                raise SystemExit("score: lists must be ascending")
            part = D.inst["part"][lists]
            pieces = {i: [] for i in a_idx}
            for j, p in enumerate(D.parts):
                sel = lists[part == j]
                if len(sel) == 0:
                    continue
                first = int(np.flatnonzero(D.inst["part"] == j)[0])
                Dk = X2T.data_from_parts({p._m_fold: p}, [p._m_fold], w_hot=None, with_dev=False)
                loc = sel - first
                if not np.array_equal(Dk.inst["qidx"][loc], D.inst["qidx"][sel]):
                    raise SystemExit("score: per-fold lists do not line up")
                for i in a_idx:
                    pieces[i].append(MC.ai().predict_on(models[i][0], models[i][1], Dk, loc, device, block)[0])
                del Dk
            for i in a_idx:
                out[i] = np.concatenate(pieces[i])
    for o in out:
        if o is None or len(o) != len(MC.rows_of(D, lists)):
            raise SystemExit("score: a model's rows do not line up")
    return np.mean(out, axis=0)


def s0r_models(kind, device):
    """P2's S0r M_{0,0}, M_{0,1} (kind 'real': p2/models/f0_s0, f0_s1, sha256 of R20 supplement 8 and their training records) or S0r
    stand-ins of P2's x2_ranks.standin (zero / random output layers; kind 'zero' / 'random')."""
    import x2_ranks as X2R
    if kind in ("zero", "random"):
        return [X2R.standin(kind, device, seed=MC.SEED0 + 100 + s) + ({"kind": f"s0r_standin_{kind}", "seed": s},) for s in range(2)]
    out = []
    for s in (0, 1):
        rd = MC.P2_MODELS / f"f0_s{s}"
        h = MC.sha256(rd / "model.pt")
        done = MC.read_json(rd / "DONE.json")
        if (h != MC.P2_S0R_SHA[f"f0_s{s}"] or done["model_sha256"] != h or done["fold_k"] != 0 or sorted(done["train_folds"]) != [1, 2, 3, 4]
                or done["shuffle_labels"] or done["seed"] != s):
            raise SystemExit(f"{rd}: not P2's registered M_0,{s}")
        m, norm, ck = XT.load_model(rd / "model.pt", device)
        out.append((m, norm, {"kind": "s0r_real", "path": str(rd / "model.pt"), "sha256": h, "seed": s}))
    return out


def m_models(spec, device):
    """C*'s two M_0 runs: 'zero' / 'random' -> wrapper stand-ins (m_wrapc.StandinM); 'a:zero' / 'a:random' -> A's architecture with zero /
    random output layers; otherwise a comma-separated pair of A's run directories (checked as M_0 runs by A's interface)."""
    if spec in ("zero", "random"):
        return MC.standins(spec)[:2]
    if spec in ("a:zero", "a:random"):
        return MC.ai().standins(spec.split(":")[1], device)[:2]
    if spec == "select":                                    # select/select.json's C* (CONTRACT.md section 4: c_star_runs)
        sel = MC.read_json(MC.OUT / "select" / "select.json")
        spec = ",".join(str(x) for x in sel["c_star_runs"])
    dirs = [Path(x) for x in spec.split(",") if x]
    if len(dirs) != 2:
        raise SystemExit("--runs needs exactly two M_0 run directories (C*'s seeds 0 and 1)")
    return [MC.ai().load_m0_run(d, device) for d in dirs]


class Inputs:
    """D (real evidence) and D_sh (placebo evidence) over folds 1-4, the nested-dev lists, and the token D for S0r (built on demand)."""

    def __init__(self, sh_root=None):
        D, lists, info = MC.m0_dev()
        self.D, self.lists, self.info = D, lists, info
        self.counts = MC.m0_counts(info)
        self.dev = DevSet(D, lists)
        self.sh_root = Path(sh_root) if sh_root is not None else x2c.EXPORT_SH
        self._sh = None
        self._tok = None

    def placebo(self):
        """Folds 1-4 on the placebo export (same names / pins: p2/base); the same lists and rows (checked)."""
        if self._sh is None:
            import x2_train as X2T
            parts = {k: MC.fold_inputs(k, self.sh_root, x2c.BASE) for k in (1, 2, 3, 4)}
            Dp = X2T.data_from_parts(parts, [1, 2, 3, 4], w_hot=None, with_dev=False)
            ds = DevSet(Dp, self.lists)
            if not ds.same_layout(self.dev) or not np.array_equal(Dp.rows["a"][ds.rows], self.dev.a):
                raise SystemExit("placebo lists differ from the real lists")
            self._sh = (Dp, ds)
        return self._sh

    def tokens(self):
        """Folds 1-4 with P1's S0r token matrix for the dev instances only (FoldInputs' inst_subset; list context is per instance, so a
        subset's tokens equal the full build's); its lists are the dev lists in the same order (checked)."""
        if self._tok is None:
            import x2_train as X2T
            q = self.info["qidx"]
            parts = {k: MC.fold_inputs(k, x2c.EXPORT, x2c.BASE, inst_subset=q[self.info["fold"] == k], tokens=True) for k in (1, 2, 3, 4)}
            Dt = X2T.data_from_parts(parts, [1, 2, 3, 4], w_hot=None, with_dev=False)
            tl = np.arange(Dt.n)
            ds = DevSet(Dt, tl)
            if not ds.same_layout(self.dev) or not np.array_equal(Dt.rows["a"][ds.rows], self.dev.a):
                raise SystemExit("token lists differ from the dev lists")
            self._tok = (Dt, tl)
        return self._tok


def placebo_gate(inp, models, device, block, evidence="placebo"):
    """Gate 1. evidence 'placebo': X_pl on D_sh; 'real': the same function on the real evidence (the known answer / the report)."""
    if evidence == "placebo":
        Dp, ds = inp.placebo()
        s = score(models, Dp, inp.lists, device, block)
    else:
        ds = inp.dev
        s = score(models, inp.D, inp.lists, device, block)
    rr_x, rr_w = ds.rr_of(s), inp.dev.rr_w()
    g = paired(rr_x, rr_w, inp.info["w"], inp.info["qidx_base"])
    g["G - 1.645 SE"] = g["G"] - Z * g["SE"]
    g["fail (G - 1.645 SE > 0)"] = bool(g["G - 1.645 SE"] > 0)
    return g, rr_x, s


def hopeless(inp, xm, xs, device, block):
    """Gate 2 from per-row logits of X_M (A's runs) and X_S0r (P2's S0r), both on the real evidence of the dev lists."""
    rr_m, rr_s, rr_w = inp.dev.rr_of(xm), inp.dev.rr_of(xs), inp.dev.rr_w()
    w, g = inp.info["w"], inp.info["qidx_base"]
    pop = ~inp.info["e180"]
    s1 = paired(rr_m, rr_s, w, g, pop)
    gw = paired(rr_m, rr_w, w, g, pop)
    close_s1 = bool(s1["G"] < -s1["SE"])
    close_w = bool(gw["G"] < -gw["SE"])
    note = "对 S0r 未见优势" if (not close_s1 and s1["G"] <= 0) else None
    cells = {}
    for name, mask in (("full dev (4,232; report)", None), ("enveda-180 (208; report)", inp.info["e180"]),
                       ("hard lists without e180 (W's answer not the first movable row; report)", inp.info["hard"] & pop),
                       ("hard lists, full dev (report)", inp.info["hard"])):
        cells[name] = {"G_S1 (X_M - X_S0r)": paired(rr_m, rr_s, w, g, mask), "G_W (X_M - W)": paired(rr_m, rr_w, w, g, mask)}
    ce_m, ce_s = inp.dev.ce_of(xm), inp.dev.ce_of(xs)
    ce = {"CE(X_M) - CE(X_S0r), population (report)": paired(ce_m, ce_s, w, g, pop),
          "CE(X_M) - CE(X_S0r), full dev (report)": paired(ce_m, ce_s, w, g)}
    return {"population": "M_0 nested dev without query_lib = enveda-180", "G_S1 (X_M - X_S0r)": s1, "G_W (X_M - W)": gw,
            "close: G_S1 < -SE_S1": close_s1, "close: G_W < -SE_W": close_w, "note": note,
            "decision": "close" if (close_s1 or close_w) else "continue", "report_only": {**cells, **ce}}, rr_m, rr_s


# ---------------------------------------------------------------------------------------------------------------------------------
def claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{path} exists: this gate has been run once already")
    os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} m_gate {MC.sha256(__file__)}\n".encode())
    os.close(fd)
    return path


def kat(args, device, block):
    """Known answers on stand-ins (X-free)."""
    path = args.path
    inp = Inputs()
    rec = {"population": inp.counts, "population_ok (R22 supplement 1 item 1: 4,232 / 4,024 / 1,539 / 208)": MC.m0_counts_ok(inp.counts),
           "standin_path": path}
    zero, rand = ("zero", "random") if path == "wrapper" else ("a:zero", "a:random")
    # (1) zero stand-in C*: G(X_pl - W) = 0 and G_W = 0 exactly on every list
    mz = m_models(zero, device)
    g0, rr0, _ = placebo_gate(inp, mz, device, block, "placebo")
    gr0, rrr0, sz = placebo_gate(inp, mz, device, block, "real")
    rec["KAT zero: G(X_pl - W) = 0 (every list)"] = {"G": g0["G"], "lists_differing": g0["lists_differing"],
                                                       "pass": bool(g0["G"] == 0.0 and g0["lists_differing"] == 0 and np.array_equal(rr0, inp.dev.rr_w()))}
    rec["KAT zero: G_W (real evidence, X_M := W) = 0 (every list)"] = {"G": gr0["G"], "lists_differing": gr0["lists_differing"],
                                                                         "pass": bool(gr0["G"] == 0.0 and gr0["lists_differing"] == 0)}
    # (2) random stand-in: the placebo function on the real evidence = the dev RR gain of the real path (same per-list RR, same G)
    mr = m_models(rand, device)
    inp_back = Inputs(sh_root=x2c.EXPORT)
    gb, rrb, _ = placebo_gate(inp_back, mr, device, block, "placebo")
    gr, rrr, sr = placebo_gate(inp, mr, device, block, "real")
    rec["KAT random: placebo path with the evidence swapped back = the real dev RR gain"] = {
        "G_placebo_path_real_evidence": gb["G"], "G_real_path": gr["G"], "per_list_rr_identical": bool(np.array_equal(rrb, rrr)),
        "pass": bool(gb["G"] == gr["G"] and np.array_equal(rrb, rrr) and gr["lists_differing"] > 0)}
    gp, _, _ = placebo_gate(inp, mr, device, block, "placebo")
    rec["random stand-in on the placebo evidence (stand-in property, report)"] = {"G": gp["G"], "SE": gp["SE"], "lists_differing": gp["lists_differing"]}
    # (3) X_M := X_S0r -> G_S1 = 0 exactly; (4) X_M := W -> G_W = 0 exactly (zero stand-in); the S0r path on tokens runs
    Dt, tl = inp.tokens()
    xs = score(s0r_models("random", device), Dt, tl, device, block)
    h_same, _, _ = hopeless(inp, xs, xs, device, block)
    rec["KAT X_M := X_S0r: G_S1 = 0"] = {"G_S1": h_same["G_S1 (X_M - X_S0r)"]["G"], "lists_differing": h_same["G_S1 (X_M - X_S0r)"]["lists_differing"],
                                         "pass": bool(h_same["G_S1 (X_M - X_S0r)"]["G"] == 0.0 and h_same["G_S1 (X_M - X_S0r)"]["lists_differing"] == 0)}
    h_w, _, _ = hopeless(inp, sz, xs, device, block)
    rec["KAT X_M := W: G_W = 0"] = {"G_W": h_w["G_W (X_M - W)"]["G"], "lists_differing": h_w["G_W (X_M - W)"]["lists_differing"],
                                    "pass": bool(h_w["G_W (X_M - W)"]["G"] == 0.0 and h_w["G_W (X_M - W)"]["lists_differing"] == 0)}
    xs0 = score(s0r_models("zero", device), Dt, tl, device, block)
    rec["KAT S0r zero stand-in: X_S0r = W on every list"] = {"pass": bool(np.array_equal(inp.dev.rr_of(xs0), inp.dev.rr_w()))}
    h_r, _, _ = hopeless(inp, sr, xs, device, block)
    rec["random stand-ins (stand-in property, report): hopeless-line outputs"] = {
        "G_S1": h_r["G_S1 (X_M - X_S0r)"], "G_W": h_r["G_W (X_M - W)"], "decision": h_r["decision"]}
    rec["pass"] = bool(rec["population_ok (R22 supplement 1 item 1: 4,232 / 4,024 / 1,539 / 208)"]
                       and all(v["pass"] for k_, v in rec.items() if k_.startswith("KAT")))
    rec["script_sha256"] = MC.code_sha("gate")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = GATE / ("kat" + ("_a" if path == "a" else ""))
    out.mkdir(parents=True, exist_ok=True)
    MC.write_json(out / "kat.json", rec)
    MC.log(f"m_gate KAT ({path}): " + "; ".join(f"{k_} {v['pass']}" for k_, v in rec.items() if k_.startswith("KAT")) + f" -> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


def run_real(args, device, block):
    if not MC.registered(__file__):
        raise SystemExit(f"registration.md does not carry m_gate.py's sha256 {MC.sha256(__file__)}: the gates run after the main session's "
                         "supplement registers the code")
    if args.runs == "select" and not args.tag:
        args.tag = MC.read_json(MC.OUT / "select" / "select.json")["c_star"]
    if not args.runs or not args.tag:
        raise SystemExit("--runs and --tag are required (--runs select: select.json's C* runs, tag = C*)")
    out = GATE / args.tag
    inp = Inputs()
    if not MC.m0_counts_ok(inp.counts):
        raise SystemExit(f"M_0 nested dev counts {inp.counts} differ from R22 supplement 1 item 1")
    models = m_models(args.runs, device)
    rec = {"tag": args.tag, "runs": [m[2] for m in models], "population": inp.counts, "device": str(device), "script_sha256": MC.code_sha("gate")}
    if args.placebo_gate:
        started = claim(out / "placebo.started")
        g, _, s_pl = placebo_gate(inp, models, device, block, "placebo")
        gr, _, s_re = placebo_gate(inp, models, device, block, "real")
        ce_pl, ce_re = inp.dev.ce_of(s_pl), inp.dev.ce_of(s_re)
        rep = {"G(X_M - W), real evidence (= C*'s dev RR gain, same function)": gr,
               "CE(X_pl) - CE(X_M) (report)": paired(ce_pl, ce_re, inp.info["w"], inp.info["qidx_base"])}
        a0 = MC.ai().run_alpha0([m[2] for m in models]) if MC.have_a() else None
        if a0 is not None:
            ce_b = inp.dev.ce_of(a0 * inp.dev.a)
            rep[f"CE(X_pl) - CE(base only, alpha0 {a0:.6g}) (report)"] = paired(ce_pl, ce_b, inp.info["w"], inp.info["qidx_base"])
        rec.update({"started": str(started), "gate": "rank-scale placebo gate (R22-d item 2)", "G(X_pl - W)": g,
                    "pass": not g["fail (G - 1.645 SE > 0)"], "report_only": rep})
        MC.write_json(out / "placebo_gate.json", rec)
        MC.log(f"placebo gate ({args.tag}): G {g['G']:+.6f}, SE {g['SE']:.6f}, G - 1.645 SE {g['G - 1.645 SE']:+.6f} -> "
               f"{'FAIL' if g['fail (G - 1.645 SE > 0)'] else 'pass'}")
        return
    started = claim(out / "hopeless.started")
    xm = score(models, inp.D, inp.lists, device, block)
    Dt, tl = inp.tokens()
    s0 = s0r_models("real", device)
    xs = score(s0, Dt, tl, device, block)
    h, _, _ = hopeless(inp, xm, xs, device, block)
    rec.update({"started": str(started), "gate": "hopeless line vs S0r + lower bound vs W (R22 supplement 1 item 1)", "S0r": [m[2] for m in s0], **h})
    MC.write_json(out / "hopeless.json", rec)
    MC.log(f"hopeless line ({args.tag}): G_S1 {h['G_S1 (X_M - X_S0r)']['G']:+.6f} (SE {h['G_S1 (X_M - X_S0r)']['SE']:.6f}); G_W "
           f"{h['G_W (X_M - W)']['G']:+.6f} (SE {h['G_W (X_M - W)']['SE']:.6f}) -> {h['decision']}" + (f" ({h['note']})" if h["note"] else ""))


def final_config(args):
    """select/final_config.json for m_train.py folds (CONTRACT.md section 4), written only when this tag's gates ran with these runs and
    allow it: the rank-scale placebo gate passed (R22-d item 2) and the hopeless line / lower bound decided 'continue' (R22 supplement 1
    item 1). The choice of the tag itself (C*, or 'C* without missed-peak tokens' after a failed gate) follows R22-d's rules and the main
    session's selection supplement; this helper only refuses inconsistent inputs and records the gate files' sha256."""
    if not MC.registered(__file__):
        raise SystemExit("registration.md does not carry m_gate.py's sha256")
    if args.runs == "select" and not args.tag:
        args.tag = MC.read_json(MC.OUT / "select" / "select.json")["c_star"]
    if not args.runs or not args.tag:
        raise SystemExit("--runs and --tag are required")
    d = GATE / args.tag
    pg, hp = d / "placebo_gate.json", d / "hopeless.json"
    if not (pg.is_file() and hp.is_file()):
        raise SystemExit(f"{d}: placebo_gate.json and hopeless.json are both needed")
    P, H = MC.read_json(pg), MC.read_json(hp)
    spec = args.runs
    if spec == "select":
        sel = MC.read_json(MC.OUT / "select" / "select.json")
        spec = ",".join(str(x) for x in sel["c_star_runs"])
    runs = [str(Path(x).resolve()) for x in spec.split(",") if x]
    got = [str(Path(r["path"]).parent.resolve()) for r in P["runs"]]
    goth = [str(Path(r["path"]).parent.resolve()) for r in H["runs"]]
    if not (runs == got == goth and len(runs) == 2):
        raise SystemExit(f"the gates of {args.tag} ran with other runs: {got} / {goth}")
    if P.get("pass") is not True or H.get("decision") != "continue":
        raise SystemExit(f"{args.tag}: placebo gate pass {P.get('pass')}, hopeless decision {H.get('decision')}: no final configuration")
    configs = {r.get("config") for r in P["runs"]}
    if len(configs) != 1:
        raise SystemExit(f"the two runs differ in configuration: {configs}")
    sel = MC.OUT / "select" / "select.json"
    fc = {"config": configs.pop(), "m0_runs": runs, "select_json_sha256": MC.sha256(sel) if sel.is_file() else None,
          "gates": {"placebo_gate.json": MC.sha256(pg), "hopeless.json": MC.sha256(hp), "hopeless_note": H.get("note")},
          "decided_by": "m_gate.py --final-config (R22-d items 2-3, R22 supplement 1 item 1; tag chosen by the main session)",
          "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = MC.OUT / "select" / "final_config.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    MC.write_json(out, fc)
    MC.log(f"final configuration {fc['config']} -> {out}")


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kat", action="store_true")
    g.add_argument("--placebo-gate", action="store_true")
    g.add_argument("--hopeless", action="store_true")
    g.add_argument("--final-config", action="store_true", help="write select/final_config.json from this tag's passed gates")
    ap.add_argument("--path", choices=("wrapper", "a"), default="wrapper", help="--kat: wrapper stand-ins (no A code) or A's architecture")
    ap.add_argument("--runs", help="C*'s two M_0 run directories, comma separated, or 'select' (select/select.json's c_star_runs)")
    ap.add_argument("--tag", help="the configuration name (output directory m/gate/<tag>)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    device = torch.device(args.device)
    block = MC.GpuBlock(device)
    if args.kat:
        kat(args, device, block)
    elif args.final_config:
        final_config(args)
    else:
        run_real(args, device, block)


if __name__ == "__main__":
    main()
