#!/usr/bin/env python
"""S_g7: the rank tables (registration runs/probes/tune1206/registration.md appendix R14 and supplements 1-2).

Code path = S_g5's build, FFADD's scripts/probes/ffadd/build_s5.py (this branch's byte copy, sha256 4791d989... = S_g5's pins5, checked by
g6c at import; imported unchanged; it imports GNN768-ADD's build_s4.py and S_g's s2_build.py with the b9cf63d snapshot's nm_core /
nm_build), extended by one more column block exactly as build_s5 added the ffl block:
  - the feature matrix X = the hot runs' 73 features, then eighteen slots in nm_core's g1 slot: gfwd768_* (73-78), ffwdl_* (79-84) and
    fwd48_* (85-90) (C.G1F / C.COLS / C.CI rebound once more before any table is built); groups flagged "g1" read 73 + 18 columns
    (trees: the booster's 91 names are checked; networks: X[:, :91]); S_g's groups read the first 73 as before;
  - the f48 block = the MLP family's six forward columns (nm_core.derive's rule, the fwd_* columns of C.derive with the MLP raw scores
    taken from ML48; every other family as S_g's L block - only the six MLP columns are kept), per part:
      main rows   S_g6's assembled five-fold ML48 run (g7c.ML48_CV, pinned)        -> gate G-F48 (six columns = S_g7's table bit for bit)
      C_strict    nm_build.cstrict_raw with the ML48 run and ML48's C_strict residual run (S_g6's gate res_mlp, pinned) -> gate r3-48
      A_np^seen   L = P_seen + (ML48 - P) for the MLP family (s2_build.SeenFold's rule, verbatim, as build_s6's L6 and build_s5's ffl;
                  P = the production MLP CV scores, P_seen = M-1's seen MLP scores), Lu = the unseen ML48 score (report only) -> G-s48
    and it switches with the forward block (L / Lu), as the gfwd768 and ffl blocks do;
  - the build's table paths (s2_build.SWAPPED, g4c.INPUT, g5c.INPUT) point to S_g7's tables: s2_build's G-L (18 forward columns of the
    L block = S_g7's table: fwd_* stay production, nothing may differ), G-L768 and G-FFL read S_g7's columns (= S_g5's).
Groups: S_g's HS, HCS, NMS, NCS (runs/probes/gnnlong/5fold/s2/{rankers,nets}) and S_g7's (RAM: <ctx.shm>/models)
  H7   tree hot, base table   rankers/hot_base_s{0,1,2}   (91 features)       HC7  tree hot, C table   rankers/hot_C_s{0,1,2}
  NM7  net, base table        nets/M2_s{0,1,2}                                NC7  net, C table        nets/C_s{0,1,2}
Constructions (fused = .25 x four groups' query z, veto -1e6, CV ranks without G1, as S_g / S_g5):
  A_S, A_S_s<s> (L_on), Aoff_S (L_off) of S_g's groups   -> gate G-a' against S_g's archived build tables (every instance)
  A_S7, A_S7_s<s> (L_on), Aoff_S7 (L_off) of S_g7's groups; seen rows: A_S (L_on), A_Su (Lu_on) -> G-a'; A_S7 (L_on), A_S7u (Lu_on)
Gates per fold, before any S_g7 rank of the fold: G-c7 (each S_g7 model's config.json against S_g5's counterpart's model record: only
dumps, features (= S_g5's 85 + fwd48_*), hot_runs (the hot91 views; S_g5's = hot85) and, networks, flag_columns (S_g5's kept, extra
columns >= 85 only) may differ (and git_*); dumps = S_g7's tables (C dumps unchanged; NC7's base tables on the driver's command line);
trees: weights.parquet byte-identical to S_g5's; fold k trained), G-L, G-L768, G-FFL, G-F48, G-d (the 24 S_g / S_g7 fold-k models'
predictions on the fold's main rows under L_off = their training-time oof_f<k>.npy; TUNE appendix R13 item 1: trees bit-equal,
networks bit-equal or equal rows / NaN / +-inf positions and max |d| <= 1e-3), G-a', r3 / r3-768 / r3-ffl (as S_g5), r3-48 (C_strict
rows without an ML48 score row 0; NaN / -inf positions as the MLP family's P), G-s / G-s4 / G-s5 (as S_g5), G-s48 (the unseen P / ML48
pair of every seen row; the rule with ML48 := P gives P_seen bit for bit).

Stages:
  --stage build --fold k [--smoke] [--sg-only] [--trees-only] [--standin DIR]  -> <run>/build/ranks_{main,cs,seen}_f<k>.parquet, build_f<k>.json
        --smoke: 25 query bases and 25 C_strict instances of fold k, output in <run>/smoke_build; --sg-only / --trees-only as build_s5;
        --standin DIR (smoke only): S_g7's groups := the models in DIR/{rankers,nets} (smoke_standin7.py: synthetic 91-feature models
        whose oof_f<k>.npy were predicted from S_g7's table by their own code), G-c7 not run
  --stage gates   G-a' on the five folds, G-c7, G-d (120 / 120), G-L, G-L768, G-FFL, G-F48, r3, r3-768, r3-ffl, r3-48, G-s, G-s4, G-s5,
                  G-s48, rebuild flags, tables unchanged since their build, S_g's archived tables unchanged -> gates/build_gates.json

    S7_BUILD_THREADS=12 .venv/bin/python -I /root/wt-sg7/scripts/probes/sg7/build_s7.py --tag s2 --stage build --fold 0
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

MAX_THREADS = int(os.environ.get("S7_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    for _n in ("S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS"):
        os.environ[_n] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g7c as Q  # noqa: E402

Q6 = Q.Q6
BS5_PATH = Q6.FFADD_DIR / "build_s5.py"
if Q.sha256(BS5_PATH) != Q6.S5_PINS["build_s5.py"]:
    raise SystemExit("build_s5.py differs from S_g5's pinned sha256")
import build_s5 as BS5  # noqa: E402   (imports build_s4 (pinned) -> s2_build (pinned) -> nm_core / nm_build (b9cf63d snapshot))

if Path(BS5.__file__).resolve() != BS5_PATH.resolve() or BS5.Q is not Q.G5:
    raise SystemExit(f"imported another build_s5 / g5c: {BS5.__file__}")
BS4, SB, C, B = BS5.BS4, BS5.SB, BS5.C, BS5.B
log = C.log

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# ---- the eighteen slots (nm_core's g1 slot: S_g4's gfwd768 six, S_g5's ffwdl six, then fwd48 six)
if C.G1F != list(Q.NEW12) or C.COLS != C.FEAT + list(Q.NEW12) or len(C.FEAT) != 73:
    raise SystemExit("nm_core's column layout is not build_s5's (73 + gfwd768 + ffwdl)")
C.G1F = list(Q.NEW18)
C.COLS = C.FEAT + C.G1F
C.CI = {c: i for i, c in enumerate(C.COLS)}
if ([C.CI[c] for c in Q.G5.G768F] != list(range(73, 79)) or [C.CI[c] for c in Q.G5.FFLF] != list(range(79, 85))
        or [C.CI[c] for c in Q.FWD48] != list(range(85, 91))):
    raise SystemExit("column positions")
_hot85 = json.loads((Q.ROOT / Q.HOT85_RUNS[0] / "config.json").read_text())["features"]
if C.FEAT + list(Q.NEW12) != _hot85 or C.COLS != _hot85 + list(Q.FWD48):
    raise SystemExit("nm_core's feature order is not the hot85 views' + fwd48_*")
MLP_FWD_IDX = [C.FORWARD.index(c) for c in Q.FWD]         # the MLP family's six columns among derive's 18
if Path(C.PROD["mlp"]).resolve() != Q6.FAMILIES["mlp"]["prod"].resolve():
    raise SystemExit("nm_core's production MLP run is not the one fwd_* were derived from")
S4 = SB.S4                                         # S_g's HS, HCS, NMS, NCS
S77 = ("H7", "HC7", "NM7", "NC7")
REF7_S5 = {"H7": "hot_base", "HC7": "hot_C", "NM7": "M2", "NC7": "C"}
PLAN_SG, SEEN_SG = BS4.PLAN_SG, BS4.SEEN_SG
PLAN_S7 = [("L_on", "all", {"A_S7": S77})] + [("L_on", s, {f"A_S7_s{s}": S77}) for s in range(3)] + [("L_off", "all", {"Aoff_S7": S77})]
SEEN_S7 = [("L_on", "all", {"A_S7": S77}), ("Lu_on", "all", {"A_S7u": S77})]
SG_COLS = BS4.SG_COLS
S7_COLS = {"main": ["A_S7", "A_S7_s0", "A_S7_s1", "A_S7_s2", "Aoff_S7"], "cs": ["A_S7", "A_S7_s0", "A_S7_s1", "A_S7_s2", "Aoff_S7"],
           "seen": ["A_S7", "A_S7u"]}
N_INST = BS4.N_INST
SG_BUILD = BS4.SG_BUILD
CTX = None
GD_NET_TOL = 1e-3   # TUNE appendix R13 item 1 (fixed before any 5090 measurement; build_s6.py's GD_NET_TOL)


def setup(ctx, standin=None):
    """Rebind the build's table paths to S_g7's and register S_g7's groups (the stand-in models' folder for --standin)."""
    global CTX
    CTX = ctx
    Q.G5.INPUT = ctx.input                         # build_s5.Fold5's G-FFL
    Q.G5.Q4.INPUT = ctx.input                      # build_s4.Fold4's G-L768
    SB.SWAPPED = Path(str(ctx.input))              # s2_build.Fold's G-L
    root = Path(standin) if standin else ctx.models
    C.GROUPS["H7"] = ("tree", [root / "rankers" / f"hot_base_s{s}" for s in range(3)], "base", True)
    C.GROUPS["HC7"] = ("tree", [root / "rankers" / f"hot_C_s{s}" for s in range(3)], "C", True)
    C.GROUPS["NM7"] = ("net", [root / "nets" / f"M2_s{s}" for s in range(3)], "base", True)
    C.GROUPS["NC7"] = ("net", [root / "nets" / f"C_s{s}" for s in range(3)], "C", True)


def code_sha():
    return {"build_s7.py": Q.sha256(__file__), "g7c.py": Q.sha256(Q.HERE / "g7c.py"), "g6c.py (pinned)": Q.sha256(Q.SG6_DIR / "g6c.py"),
            **{f"{k} (pinned)": v for k, v in BS5.code_sha().items()}}


def inputs_ok(k):
    p = CTX.gates / f"inputs7_f{k}.json"
    if not p.is_file():
        return False
    r = Q.read_json(p)
    t = CTX.input_path(k)
    return bool(r.get("pass") and t.is_file() and Q.sha256(t) == r["table_sha256"])


def f48_of(q, pub, gen, raw_other, ll, cos):
    """The six fwd48 columns (float32 [n, 6]): nm_core.derive with the MLP family's raw scores := (ll, cos), its six MLP columns."""
    raw = dict(raw_other)
    raw["mlp"] = (ll, cos)
    return np.ascontiguousarray(C.derive(q, pub, gen, raw)[:, MLP_FWD_IDX])


def add_f48(blocks, data):
    blocks.ix["f48"] = [C.CI[c] for c in Q.FWD48]
    for name, v in data.items():
        blocks.add("f48", name, v)
    blocks.set(f48=next(iter(data)))


# ---------------------------------------------------------------------------------------------------------------------------------
def gate_c7(k=None):
    """G-c7: each S_g7 model's config.json against S_g5's counterpart's model record (runs/probes/ffadd/s2/model_records): only dumps,
    features, hot_runs, flag_columns (networks) and git_* may differ; features = S_g5's 85 + fwd48_*; hot_runs = the hot91 views (S_g5's =
    the hot85 views); dumps = S_g7's tables (S_g5's = its RAM table strings; C dumps unchanged; NC7: S_g7's base tables on the driver's
    command line); trees: weights.parquet byte-identical to S_g5's; networks: S_g5's flag columns kept, extra flag columns >= 85 only;
    fold k (or every fold) trained."""
    out, ok = {}, True
    mine_base = [str(CTX.input_path(j)) for j in range(5)]
    s5_base = [f"/dev/shm/casmi_ffadd/inputs/base_f{j}/inputs.parquet" for j in range(5)]      # S_g5's driver's --base-dumps strings
    folds = [k] if k is not None else list(range(5))
    log_text = "".join(p.read_text() for p in sorted(CTX.logs.glob("train7*.log"))) if CTX.logs.is_dir() else ""
    for g in S77:
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            sub = "rankers" if g in ("H7", "HC7") else "nets"
            ref_run = Q.S5_RECORDS / sub / f"{REF7_S5[g]}_s{s}"
            missing = [str(p) for p in (run / "config.json", ref_run / "config.json") if not p.is_file()]
            if missing:
                out[f"{g}_s{s}"] = {"missing": missing, "pass": False}
                ok = False
                continue
            mine, ref = Q.read_json(run / "config.json"), Q.read_json(ref_run / "config.json")
            diff = sorted(x for x in set(mine) | set(ref) if mine.get(x) != ref.get(x) and not x.startswith("git_"))
            rec = {"s5_reference": str(ref_run), "differing_keys_vs_s5": diff,
                   "features_ok": bool(mine.get("features") == list(ref.get("features", [])) + Q.FWD48 and len(mine.get("features", [])) == 91),
                   "hot_runs_ok": bool(mine.get("hot_runs") == CTX.hot91 and ref.get("hot_runs") == Q.HOT85_RUNS)}
            allowed = {"dumps", "features", "hot_runs"}
            if g in ("H7", "HC7"):
                rec["dumps_ok"] = bool(mine.get("dumps") == {str(j): [mine_base[j]] + ([Q.C_DUMPS[j]] if g == "HC7" else []) for j in range(5)}
                                       and ref.get("dumps") == {str(j): [s5_base[j]] + ([Q.C_DUMPS[j]] if g == "HC7" else []) for j in range(5)})
                rec["weights_identical"] = bool((run / "weights.parquet").is_file() and (ref_run / "weights.parquet").is_file()
                                                and Q.sha256(run / "weights.parquet") == Q.sha256(ref_run / "weights.parquet"))
                fits = Q.read_json(run / "fits.json") if (run / "fits.json").is_file() else {}
                rec["folds_trained"] = all(f"fold_{j}" in fits and (run / f"fold_{j}.txt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
                rec["flag_columns_ok"] = "flag_columns" not in mine and "flag_columns" not in ref
            else:
                allowed.add("flag_columns")
                if g == "NM7":
                    rec["dumps_ok"] = bool(mine.get("dumps") == mine_base and ref.get("dumps") == s5_base)
                else:
                    rec["command_line_has_s7_base"] = ("--table C" in log_text and "--base-dumps " + ",".join(mine_base) in log_text)
                    rec["dumps_ok"] = bool(mine.get("dumps") == Q.C_DUMPS and ref.get("dumps") == Q.C_DUMPS and rec["command_line_has_s7_base"])
                rec["weights_identical"] = True          # train_nn_rankers.py --check-weights: w_hot = hot_C_s0's bit for bit
                fl, fr = mine.get("flag_columns", []), ref.get("flag_columns", [])
                rec["flag_columns"] = [fl, fr]
                rec["flag_columns_ok"] = bool(set(fr) <= set(fl) and all(i >= 85 for i in set(fl) - set(fr)))
                hist = Q.read_json(run / "history.json") if (run / "history.json").is_file() else {}
                rec["folds_trained"] = all(str(j) in hist and (run / f"fold_{j}.pt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
            rec["pass"] = bool(set(diff) <= allowed and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"] and rec["weights_identical"]
                               and rec["folds_trained"] and rec["flag_columns_ok"])
            ok = ok and rec["pass"]
            out[f"{g}_s{s}"] = rec
    return {"models": out, "pass": bool(ok), "folds": folds, "s5_reference_root": str(Q.S5_RECORDS)}


class Fold7(BS5.Fold5):
    """build_s5.Fold5 (S_g's main rows: P / L forward blocks, popularity, M2 family, G-L; gfwd768 and ffwdl blocks, G-L768, G-FFL) plus the
    f48 block and gate G-F48; G-L must find no differing column (fwd_* stay production in S_g7)."""

    def __init__(self, k, res, inst=None, rep=None):
        super().__init__(k, res, inst=inst, rep=rep)
        rep = self.rep
        qb, src, ids = self.rows.qidx_base.to_numpy(), self.rows.source.to_numpy(), self.rows.id.to_numpy()
        ll, cos, miss = C.lookup(C.read_scores(Q.ML48_CV, np.unique(qb)), qb, src, ids)
        g = f48_of(self.q, self.pub, self.gen, self.raw["L"], ll, cos)
        sw = pq.read_table(str(CTX.input_path(k)), columns=["qidx"] + Q.FWD48)
        if inst is not None:
            sw = sw.take(pa.array(self.rows.pos.to_numpy()))
        rows_ok = bool(np.array_equal(sw["qidx"].to_numpy(), self.q))
        eq = {c: bool(C.same_bits(g[:, j], sw[c].to_numpy(zero_copy_only=False).astype(np.float32))) for j, c in enumerate(Q.FWD48)}
        del sw
        rep["G_F48"] = {"ml48_rows_without_score": int(miss), "rows_equal_s7_table": rows_ok, "columns_equal": int(sum(eq.values())),
                        "of": len(eq), "differing": [c for c, v in eq.items() if not v]}
        rep["G_F48"]["pass"] = bool(miss == 0 and rows_ok and all(eq.values()))
        rep["G_L_s7"] = {"differing": rep["G_L"]["differing"], "pass": bool(rep["G_L"]["pass"] and rep["G_L"]["differing"] == [])}
        add_f48(self.B, {"L": g})


def seen_add_f48(SF, rep):
    """fwd48 of the A_np^seen rows: L = P_seen + (ML48 - P) on the MLP family (s2_build.SeenFold's rule, verbatim; build_s6.seen_add_l6),
    Lu = the unseen ML48 score; the other families of derive's input as SF's L / Lu (only the MLP columns are kept); G-s48."""
    qb, src, ids = SF.rows.qidx_base.to_numpy(), SF.rows.source.to_numpy(), SF.rows.id.to_numpy()
    bases = np.unique(qb)
    lp, cp, mp = C.lookup(C.read_scores(C.PROD["mlp"], bases), qb, src, ids)
    ln, cn, mn = C.lookup(C.read_scores(Q.ML48_CV, bases), qb, src, ids)
    sll, sc = SF.raw["P"]["mlp"]

    def rule(pl, pc, nl, ncos):   # nm_build.SeenFold's N formula (s2_build.SeenFold's copy), verbatim
        dll = np.where(np.isfinite(pl) & np.isfinite(nl), nl - pl, 0.0)
        dc = np.where(np.isfinite(pc) & np.isfinite(ncos), ncos - pc, 0.0)
        return np.where(np.isfinite(sll), sll + dll, sll), np.where(np.isfinite(sc), np.clip(sc + dc, 0.0, 1.0), sc)
    idl, idc = rule(lp, cp, lp, cp)
    sc_rule = np.where(np.isfinite(sc), np.clip(sc, 0.0, 1.0), sc)
    gs = {"unseen_pair_missing": [int(mp), int(mn)], "identity_L_eq_P_ll": bool(np.array_equal(idl, sll, equal_nan=True)),
          "identity_L_eq_P_cos": bool(np.array_equal(idc, sc, equal_nan=True)),
          "identity_L_eq_P_cos_against_clip (report; build_s5's G-s5 form)": bool(np.array_equal(idc, sc_rule, equal_nan=True)),
          "P_seen_cos_outside_0_1_rows": int((np.isfinite(sc) & ((sc < 0.0) | (sc > 1.0))).sum()),
          "nonfinite_pattern_ML48_equals_P_unseen": bool(np.array_equal(np.isfinite(ln), np.isfinite(lp)))}
    gs["pass"] = bool(mp == 0 and mn == 0 and gs["identity_L_eq_P_ll"] and gs["identity_L_eq_P_cos"])
    rep["G_s48"] = gs
    lsl, lsc = rule(lp, cp, ln, cn)
    add_f48(SF.B, {"L": f48_of(SF.q, SF.pub, SF.gen, SF.raw["L"], lsl, lsc), "Lu": f48_of(SF.q, SF.pub, SF.gen, SF.raw["Lu"], ln, cn)})


def cs_add_f48(CS, rep):
    """fwd48 of a C_strict fold: nm_build.cstrict_raw (UPBAG's merge rule) with the ML48 run and its residual run; gate r3-48."""
    rows = CS.rows
    g3 = B.gen3_keys(np.unique(rows.qidx_base.to_numpy()))
    ll, cos, info = B.cstrict_raw(rows, Q.ML48_CV, Q.residual_run(), g3)
    pll = CS.raw["P"]["mlp"][0]
    r3 = {**info, "nan_positions_equal_P": bool(np.array_equal(np.isnan(ll), np.isnan(pll))),
          "neginf_positions_equal_P": bool(np.array_equal(np.isneginf(ll), np.isneginf(pll)))}
    r3["pass"] = bool(info["rows_without_score_row"] == 0 and r3["nan_positions_equal_P"] and r3["neginf_positions_equal_P"])
    rep["G_r3_48"] = r3
    add_f48(CS.B, {"L": f48_of(CS.q, CS.pub, CS.gen, CS.raw["L"], ll, cos)})


def predict_all7(F, need, preds, tag=""):
    """build_s5.predict_all5 with the f48 block switched along with the forward block too (L / Lu; main and C_strict have L only)."""
    for cond, groups in need.items():
        fwd, pop = cond.split("_")
        g7 = fwd if ("g768", fwd) in F.B.data else "L"
        fl = fwd if ("ffl", fwd) in F.B.data else "L"
        f8 = fwd if ("f48", fwd) in F.B.data else "L"
        for table in ("base", "C"):
            gs = [g for g in groups if C.GROUPS[g][2] == table]
            if not gs:
                continue
            F.B.set(fwd=fwd, pop=pop, m2=table, g768=g7, ffl=fl, f48=f8)
            for g in gs:
                for s in range(3):
                    preds[(g, s, cond)] = C.predict(g, s, F.k, F.X, F.q)
            log(f"{tag} fold {F.k} {cond} {table} (g768 {g7}, ffl {fl}, f48 {f8}): {', '.join(gs)} predicted (rss {B.rss_gb():.1f} GB)")
    return preds


def gd_r13(p, st, kind):
    """TUNE appendix R13 item 1 (build_s6.gd_r13): a tree passes G-d only bit-equal; a network also when rows and non-finite positions
    are equal and max |p - st| over the finite positions <= GD_NET_TOL."""
    p64, s64 = np.asarray(p).astype(np.float64), np.asarray(st).astype(np.float64)
    rows_equal = p64.shape == s64.shape
    nonfinite_equal = bool(rows_equal and np.array_equal(np.isnan(p64), np.isnan(s64)) and np.array_equal(np.isposinf(p64), np.isposinf(s64))
                           and np.array_equal(np.isneginf(p64), np.isneginf(s64)))
    fin = (np.isfinite(p64) & np.isfinite(s64)) if rows_equal else np.zeros(0, bool)
    max_abs_finite = float(np.abs(p64[fin] - s64[fin]).max()) if fin.any() else 0.0
    within = bool(kind == "net" and rows_equal and nonfinite_equal and max_abs_finite <= GD_NET_TOL)
    return {"kind": kind, "rows_equal": bool(rows_equal), "nonfinite_positions_equal": nonfinite_equal, "max_abs_finite": max_abs_finite,
            "within_net_tolerance": within}


def gd_check7(preds, groups, k, pos, nrows, smoke):
    """G-d: every group under L_off (S_g7's with g768 / ffl / f48 = L) against its training-time oof_f<k>.npy (rule: R13 item 1)."""
    out = {}
    for g in groups:
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            st = np.load(run / f"oof_f{k}.npy")
            if not smoke and st.shape != (nrows,):
                raise SystemExit(f"fold {k}: {run} oof shape {st.shape}, fold rows {nrows}")
            v = {**SB.compare(preds[(g, s, "L_off")], st[pos]), "cond": "L_off", "oof_sha256": Q.sha256(run / f"oof_f{k}.npy")}
            v.update(gd_r13(preds[(g, s, "L_off")], st[pos], C.GROUPS[g][0]))
            v["pass"] = bool(v["bit_equal"] or v["within_net_tolerance"])
            out[f"{g}_s{s}"] = v
    return out


def build_fold(k, smoke=False, sg_only=False, trees_only=False, standin=None):
    if (sg_only or trees_only or standin) and not smoke:
        raise SystemExit("--sg-only / --trees-only / --standin are for smoke runs only")
    out_dir = (CTX.root / ("smoke_build" + "".join(f"_{x}" for x, f in (("sg", sg_only), ("trees", trees_only), ("standin", standin)) if f)))\
        if smoke else CTX.build
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke and (out_dir / f"build_f{k}.json").is_file():
        raise SystemExit(f"fold {k}: build record exists (one build per fold)")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    if not smoke and not Q.appendix_pins(Path(__file__), Q.HERE / "read_s7.py", Q.HERE / "g7c.py"):
        raise SystemExit("appendix R14 does not carry this build's / the reader's / g7c's sha256")
    bad = Q.ml48_problems()
    if bad:
        raise SystemExit(f"the ML48 source is not the pinned, gated one: {bad}")
    if not (SB.l24_scores_ok() and BS5.l768_ok() and BS5.ffl_run_ok() and inputs_ok(k)):
        raise SystemExit("S_g's G-b records / L24 archive, the L768 / FF-L24 runs and residual runs or S_g7's input table of this fold "
                         "do not match their records")
    t0 = time.monotonic()
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    groups = list(S4) + ([] if sg_only else list(S77))
    if trees_only:
        groups = [g for g in groups if C.GROUPS[g][0] == "tree"]
    construct = not trees_only
    rep = {"fold": k, "tag": CTX.tag, "registration_prefix_sha256": Q.REG_PREFIX_SHA, "registration_sha256_now": Q.sha256(Q.REG),
           "smoke": smoke, "sg_only": sg_only, "trees_only": trees_only, "standin": str(standin) if standin else None,
           "groups": groups, "group_runs": {g: [str(r) for r in C.GROUPS[g][1]] for g in groups}, "threads": BS5.MAX_THREADS,
           "pid": os.getpid(), "code_sha256": code_sha(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "inputs": {"table_sha256": Q.read_json(CTX.gates / f"inputs7_f{k}.json")["table_sha256"]},
           "ml48_run_sha256": Q.ML48_CV_SHA, "ml48_residual_sha256": Q.ML48_RES_SHA}
    if not (sg_only or trees_only or standin):
        gc = gate_c7(k)
        rep["G_c7_fold"] = gc
        if not gc["pass"]:
            Q.write_json(out_dir / f"c_failed_f{k}.json", rep)
            raise SystemExit(f"fold {k}: gate G-c7 failed; no prediction was made")

    def fail(name):
        Q.write_json(out_dir / f"d_failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: {name} failed (see {out_dir / f'd_failed_f{k}.json'}); no S_g7 rank of this part was made")

    def ranks(preds, q, veto, ranker, plan_sg, plan_s7, inst, part, extra=None, fill=False):
        """S_g's constructions -> gate G-a' against S_g's archive; only then S_g7's; the part's table."""
        cons = C.build_constructions(preds, q, veto, ranker, plan_sg, log_tag=f"fold {k} {part} S_g")
        prep = rep[{"main": "main", "cs": "cstrict", "seen": "seen"}[part]]
        prep["G_a"] = BS4.compare_sg(SB.ranks_frame(cons, inst, k, extra=extra, fill=fill), part, k, extra=tuple(extra or ()))
        log(f"fold {k}: G-a' {part} {prep['G_a']['pass']} {prep['G_a']['columns']}")
        if not prep["G_a"]["pass"]:
            fail(f"gate G-a' ({part})")
        if not sg_only:
            cons.update(C.build_constructions(preds, q, veto, ranker, plan_s7, log_tag=f"fold {k} {part} S_g7"))
        SB.ranks_frame(cons, inst, k, extra=extra, fill=fill).to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)

    inst = cinst = None
    if smoke:
        fb = res[res.fold == k]
        inst = fb.qidx[fb.qidx_base.isin(np.unique(fb.qidx_base)[:25])].to_numpy()
        cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
        regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
        cinst = np.intersect1d(cs.qidx[cs.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())[:25]
    need = {"L_on": groups, "L_off": groups}
    # ---- main rows
    mrep = {}
    rep["main"] = mrep
    F = Fold7(k, res, inst=inst, rep=mrep)
    log(f"fold {k}: main rows {len(F.q):,} (rss {B.rss_gb():.1f} GB); G-L {mrep['G_L_s7']['pass']} (differing {mrep['G_L']['differing']}); "
        f"G-L768 {mrep['G_L768']['pass']}; G-FFL {mrep['G_FFL']['pass']}; G-F48 {mrep['G_F48']['pass']}")
    if not (mrep["G_L_s7"]["pass"] and mrep["G_L768"]["pass"] and mrep["G_FFL"]["pass"] and mrep["G_F48"]["pass"]):
        fail("gate G-L / G-L768 / G-FFL / G-F48")
    preds = predict_all7(F, need, {}, "main")
    pos = F.rows.pos.to_numpy()
    gd = gd_check7(preds, groups, k, pos, len(F.q), smoke)
    mrep["G_d"] = gd
    mrep["G_d_pass"] = bool(all(v["pass"] for v in gd.values()))
    nets = [v for v in gd.values() if v["kind"] == "net"]
    log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal; {sum(v['pass'] for v in gd.values())} / {len(gd)} pass "
        f"(R13: trees bit-equal, networks max |d| <= {GD_NET_TOL:g}; networks' max |d| {max((v['max_abs_finite'] for v in nets), default=0.0):.3g})")
    if not mrep["G_d_pass"]:
        fail("gate G-d")
    mrep["rows"] = int(len(F.q))
    mrep["template_pos_whole_fold"] = bool(np.array_equal(pos, np.arange(len(F.q))))
    if construct:
        rk = F.ranker(listed)
        mrep["instances"] = int(len(rk.inst))
        ranks(preds, F.q, F.veto, rk, PLAN_SG, PLAN_S7, rk.inst, "main")
    del preds, F
    C.free_models(k)
    # ---- C_strict true lists
    crep = {}
    rep["cstrict"] = crep
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    SB.cs_add_l(CS, crep)
    BS4.cs_add_768(CS, crep, smoke=smoke)
    BS5.cs_add_ffl(CS, crep, smoke=smoke)
    cs_add_f48(CS, crep)
    log(f"fold {k}: C_strict rows {len(CS.q):,}; r3 {crep['G_r_r3']['pass']}; r3-768 {crep['G_r3_768']['pass']}; r3-ffl {crep['G_r3_ffl']['pass']}; "
        f"r3-48 {crep['G_r3_48']['pass']}; P merge rule {crep['P_merge_rule_all_families']}")
    if not (crep["G_r_r3"]["pass"] and crep["G_r3_768"]["pass"] and crep["G_r3_ffl"]["pass"] and crep["G_r3_48"]["pass"]
            and crep["P_merge_rule_all_families"]):
        fail("C_strict gate r3 / r3-768 / r3-ffl / r3-48 / P merge rule")
    cp = predict_all7(CS, need, {}, "cstrict")
    crep["rows"] = int(len(CS.q))
    if construct:
        ranks(cp, CS.q, CS.veto, CS.ranker(), PLAN_SG, PLAN_S7, CS.inst, "cs", extra={"high_branch": CS.high}, fill=True)
    del CS, cp
    C.free_models(k)
    # ---- A_np^seen rows
    srep = {}
    rep["seen"] = srep
    SF = SB.SeenFold(k, res, guard, rep=srep)
    BS4.seen_add_768(SF, srep)
    BS5.seen_add_ffl(SF, srep)
    seen_add_f48(SF, srep)
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}; G-s4 {srep['G_s4']['pass']}; G-s5 {srep['G_s5']['pass']}; "
        f"G-s48 {srep['G_s48']['pass']}")
    if not (srep["G_s"]["pass"] and srep["G_s4"]["pass"] and srep["G_s5"]["pass"] and srep["G_s48"]["pass"]):
        fail("gate G-s / G-s4 / G-s5 / G-s48")
    sp = predict_all7(SF, {"L_on": groups, "Lu_on": groups}, {}, "seen")
    if construct:
        ranks(sp, SF.q, SF.veto, SF.ranker(), SEEN_SG, SEEN_S7, np.unique(SF.q), "seen")
    del SF, sp
    C.free_models(k)
    if construct:
        rep["tables_sha256"] = {f"ranks_{p}_f{k}.parquet": Q.sha256(out_dir / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
    rep["sg_archive_tables_sha256"] = {f"ranks_{p}_f{k}.parquet": Q.sha256(SG_BUILD / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
    rep["minutes"] = round((time.monotonic() - t0) / 60, 1)
    rep["rss_gb_cgroup_at_end"] = round(B.rss_gb(), 1)
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json(out_dir / f"build_f{k}.json", rep)
    log(f"fold {k} done in {rep['minutes']} min")


# ---------------------------------------------------------------------------------------------------------------------------------
def gates():
    src = CTX.build
    rep = {"gates": "G-a', G-c7, G-d, G-L, G-L768, G-FFL, G-F48, r3, r3-768, r3-ffl, r3-48, G-s, G-s4, G-s5, G-s48, rebuild, tables",
           "tag": CTX.tag, "registration_prefix_sha256": Q.REG_PREFIX_SHA, "build_dir": str(src), "code_sha256": code_sha(), "parts": {}}
    sg_ok = []
    for k in range(5):
        b = json.loads((SG_BUILD / f"build_f{k}.json").read_text())
        for t, h in b["tables_sha256"].items():
            sg_ok.append(Q.sha256(SG_BUILD / t) == h)
    rep["sg_archived_tables_sha256"] = [int(sum(sg_ok)), len(sg_ok)]
    ok = all(sg_ok) and len(sg_ok) == 15
    folds = [k for k in range(5) if (src / f"build_f{k}.json").is_file()]
    for part in ("main", "cs", "seen"):
        extra = ("high_branch",) if part == "cs" else ()
        mine = pd.concat([pd.read_parquet(src / f"ranks_{part}_f{k}.parquet") for k in folds], ignore_index=True)
        dup = bool(mine.qidx.duplicated().any())
        mine = mine.set_index("qidx")
        st = pd.concat([BS4.archived(part, k, SG_COLS[part], extra) for k in range(5)])
        pr = {"instances_build": int(len(mine)), "instances_archive": int(len(st)), "duplicated_qidx": dup,
              "same_instance_set": bool(len(st) == len(mine) and mine.index.isin(st.index).all()), "columns": {}}
        for c in list(extra) + [f"rank_{x}" for x in SG_COLS[part]] + ["fold"]:
            eq = mine[c].to_numpy() == st[c].reindex(mine.index).to_numpy()
            pr["columns"][c] = [int(eq.sum()), int(len(eq))]
        pr["s7_columns_present"] = all(f"rank_{x}" in mine.columns for x in S7_COLS[part])
        pr["pass"] = bool(not dup and pr["same_instance_set"] and len(mine) == N_INST[part] and pr["s7_columns_present"]
                          and all(v[0] == v[1] == N_INST[part] for v in pr["columns"].values()))
        ok = ok and pr["pass"]
        rep["parts"][part] = pr
    rep["G_a_pass"] = bool(ok and len(folds) == 5)
    sub, gd_n, gd_e, gd_p = {}, 0, 0, 0
    for k in folds:
        b = json.loads((src / f"build_f{k}.json").read_text())
        gd = b["main"]["G_d"]
        gd_n += len(gd)
        gd_e += sum(v["bit_equal"] for v in gd.values())
        gd_p += sum(v["pass"] for v in gd.values())
        tables_now = {f"ranks_{p}_f{k}.parquet": Q.sha256(src / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
        sub[k] = {"G_L": b["main"]["G_L_s7"]["pass"], "G_L768": b["main"]["G_L768"]["pass"], "G_FFL": b["main"]["G_FFL"]["pass"],
                  "G_F48": b["main"]["G_F48"]["pass"], "G_d": [int(sum(v["bit_equal"] for v in gd.values())), len(gd)],
                  "G_d_pass_r13": [int(sum(v["pass"] for v in gd.values())), len(gd)],
                  "G_d_net_max_abs": max((v["max_abs_finite"] for v in gd.values() if v["kind"] == "net"), default=0.0),
                  "G_a_main": b["main"]["G_a"]["pass"], "G_a_cs": b["cstrict"]["G_a"]["pass"], "G_a_seen": b["seen"]["G_a"]["pass"],
                  "r3": b["cstrict"]["G_r_r3"]["pass"], "r3_768": b["cstrict"]["G_r3_768"]["pass"], "r3_ffl": b["cstrict"]["G_r3_ffl"]["pass"],
                  "r3_48": b["cstrict"]["G_r3_48"]["pass"], "P_merge_rule": b["cstrict"]["P_merge_rule_all_families"],
                  "G_s": b["seen"]["G_s"]["pass"], "G_s4": b["seen"]["G_s4"]["pass"], "G_s5": b["seen"]["G_s5"]["pass"], "G_s48": b["seen"]["G_s48"]["pass"],
                  "G_c7_fold": b["G_c7_fold"]["pass"],
                  "rebuild": bool(b["main"]["P_rebuild_equal_dump"] and b["main"]["pop_off_rebuild_equal_dump"] and b["cstrict"]["P_rebuild_equal_dump"]
                                  and b["cstrict"]["pop_off_rebuild_equal_dump"] and b["seen"]["whole_instances"]
                                  and b["seen"]["pop_off_rebuild_equal_dump"] and b["seen"]["dump_rows_match"]),
                  "smoke": b["smoke"], "sg_only": b["sg_only"], "standin": b.get("standin"),
                  "tables_unchanged_since_build": tables_now == b["tables_sha256"], "tables_sha256": b["tables_sha256"],
                  "code_sha256": b["code_sha256"], "minutes": b.get("minutes")}
    rep["folds"] = sub
    rep["G_d"] = {"bit_equal": [int(gd_e), int(gd_n)], "pass_r13": [int(gd_p), int(gd_n)], "pass": bool(gd_p == gd_n == 120),
                  "rule": "TUNE appendix R13 item 1: trees bit-equal; networks equal rows and non-finite positions, max |d| <= 1e-3"}
    keys = ("G_L", "G_L768", "G_FFL", "G_F48", "G_a_main", "G_a_cs", "G_a_seen", "r3", "r3_768", "r3_ffl", "r3_48", "P_merge_rule", "G_s",
            "G_s4", "G_s5", "G_s48", "G_c7_fold", "rebuild", "tables_unchanged_since_build")
    rep["per_fold_pass"] = bool(len(sub) == 5 and all(all(v[x] for x in keys) and not v["smoke"] and not v["sg_only"] and not v["standin"]
                                                      for v in sub.values()))
    rep["code_same_in_every_fold"] = bool(len({json.dumps(v["code_sha256"], sort_keys=True) for v in sub.values()}) == 1)
    gc = gate_c7(None)
    rep["G_c7"] = gc
    rep["pass"] = bool(rep["G_a_pass"] and rep["G_d"]["pass"] and rep["per_fold_pass"] and gc["pass"] and rep["code_same_in_every_fold"])
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json(CTX.gates / "build_gates.json", rep)
    log("G-a' " + json.dumps({p: [v["pass"], v["columns"]] for p, v in rep["parts"].items()}))
    log(f"G-d {rep['G_d']}; per-fold {rep['per_fold_pass']}; G-c7 {gc['pass']} -> {'PASS' if rep['pass'] else 'FAIL'}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", choices=["build", "gates", "c7"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sg-only", action="store_true")
    ap.add_argument("--trees-only", action="store_true")
    ap.add_argument("--standin")
    args = ap.parse_args()
    ctx = Q.Ctx(args.tag)
    if args.tag != "s2" and not args.smoke and args.stage == "build":
        raise SystemExit("only the s2 tag builds full rank tables")
    setup(ctx, standin=args.standin)
    if args.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        build_fold(args.fold, smoke=args.smoke, sg_only=args.sg_only, trees_only=args.trees_only, standin=args.standin)
    elif args.stage == "c7":      # G-c7 alone (report; the driver's pre-build check and smokes)
        print(json.dumps(gate_c7(args.fold), indent=1, default=str))
    else:
        gates()


if __name__ == "__main__":
    main()
