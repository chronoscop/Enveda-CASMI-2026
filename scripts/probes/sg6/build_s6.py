#!/usr/bin/env python
"""S_g6: the rank tables (registration runs/probes/tune1206/registration.md section 3; appendix D).

Code path = S_g5's build, FFADD's scripts/probes/ffadd/build_s5.py (this branch's byte copy of ffadd 087f547, sha256 4791d989...; imported
unchanged; it imports GNN768-ADD's build_s4.py and S_g's s2_build.py with the b9cf63d snapshot's nm_core / nm_build; feature matrix =
the hot runs' 73 features, then gfwd768_* (73-78) and ffwdl_* (79-84) in nm_core's g1 slot), extended by one more forward block:
  - L6 = the 18 forward columns (nm_core.derive of the three families' raw scores) with the replaced family's raw scores taken from
    its assembled five-fold run (s6_assemble.py) and every other family as in S_g's L block (MLP and FragForward production, GNN L24):
      main rows   the assembled run(s)                                         -> gate G-L6 (18 columns = S_g6's table bit for bit)
      C_strict    nm_build.cstrict_raw with the assembled run and the family's residual run (gate res_<fam>, s6_gate_res.py) -> r3-6
      A_np^seen   L6 = P_seen + (new - P) for the replaced family (s2_build.SeenFold's rule, verbatim; P = the family's production CV
                  scores, P_seen = M-1's seen scores of the family), the other families as L; L6u = the unseen new score (report only)
                  -> gate G-s6
    the gfwd768 and ffwdl blocks switch with it as with L (L6 -> their L, L6u -> their Lu);
  - S_g's L block stays for S_g's groups; its G-L is read against S_g6's table on the columns S_g6 did not replace (G-L-s6: the
    differing columns must be within the replaced ones; the replaced ones are G-L6's);
  - the build's table paths (s2_build.SWAPPED, g4c.INPUT, g5c.INPUT) point to S_g6's tables: G-L768 and G-FFL read S_g6's gfwd768 /
    ffwdl columns (= S_g5's).
Groups: S_g's HS, HCS, NMS, NCS (runs/probes/gnnlong/5fold/s2/{rankers,nets}) and S_g6's (RAM: <ctx.shm>/models)
  H6   tree hot, base table   rankers/hot_base_s{0,1,2}   (85 features)       HC6  tree hot, C table   rankers/hot_C_s{0,1,2}
  NM6  net, base table        nets/M2_s{0,1,2}                                NC6  net, C table        nets/C_s{0,1,2}
Constructions (fused = .25 x four groups' query z, veto -1e6, CV ranks without G1, as S_g / S_g5):
  A_S, A_S_s<s> (L_on), Aoff_S (L_off) of S_g's groups   -> gate G-a' against S_g's archived build tables (every instance)
  A_S6, A_S6_s<s> (L6_on), Aoff_S6 (L6_off) of S_g6's groups; seen rows: A_S (L_on), A_Su (Lu_on) -> G-a'; A_S6 (L6_on), A_S6u (L6u_on)
Gates per fold, before any S_g6 rank of the fold: G-c6 (the twelve S_g6 models' config.json against S_g5's counterparts: only "dumps"
(and git_*) may differ, dumps = S_g6's tables; trees: weights.parquet byte-identical; networks: flag_columns equal and the driver's
command line carries S_g6's base tables, and with an NNRREG recipe (s6_train.sh --nets-recipe R1..R5) its keys may differ and must hold
the recipe's values; fold k trained; and against S_g's counterparts as G-c5 did), G-L-s6, G-L6, G-L768, G-FFL,
G-d (the 24 S_g / S_g6 fold-k models' predictions on the fold's main rows under L_off / L6_off = their training-time oof_f<k>.npy bit
[TUNE appendix R13 item 1, 4090 -> 5090 move: tree models stay bit-equal; a network model passes when bit-equal or when its rows,
 NaN / +inf / -inf positions are equal and max |prediction - oof| over the finite positions <= GD_NET_TOL = 1e-3]
for bit), G-a', r3 / r3-768 / r3-ffl (as S_g5), r3-6 (C_strict rows without a new-family score row 0; NaN / -inf positions as the
family's P), G-s / G-s4 / G-s5 (as S_g5), G-s6 (the unseen P / new pair of every seen row; the rule with new := P gives P_seen bit for
bit). build_s5.py is ffadd 087f547 (sha256 4791d989...: FFADD appendix B supplement G-s5, the G-s5 cos identity against the seen
rule's own clip(P_seen, 0, 1); the FragForward P_seen cos exceeds 1 on 2 fold-0 A_np^seen rows).

Stages:
  --stage build --fold k [--smoke] [--sg-only] [--trees-only] [--standin-s5]  -> <run>/build/ranks_{main,cs,seen}_f<k>.parquet, build_f<k>.json
        --smoke: 25 query bases and 25 C_strict instances of fold k, output in <run>/smoke_build; --sg-only / --trees-only as build_s5;
        --standin-s5 (smoke only): S_g6's groups := S_g5's fold models (RAM /dev/shm/casmi_ffadd/models), G-c6 not run, G-d against
        their oof (with the equivalence tables (tag equiv) L6 = S_g5's inputs, so their training-time scores must come back bit for bit)
  --stage gates   G-a' on the five folds, G-c6, G-d (120 / 120), G-L-s6, G-L6, G-L768, G-FFL, r3, r3-768, r3-ffl, r3-6, G-s, G-s4, G-s5,
                  G-s6, rebuild flags, tables unchanged since their build, S_g's archived tables unchanged -> gates/build_gates.json

    S6_BUILD_THREADS=12 .venv/bin/python -I /root/wt-sg6/scripts/probes/sg6/build_s6.py --tag s2 --mlp MS1 --gnn GC3 --stage build --fold 0
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

MAX_THREADS = int(os.environ.get("S6_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    for _n in ("S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS"):
        os.environ[_n] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402

BS5_PATH = Q.FFADD_DIR / "build_s5.py"
if Q.sha256(BS5_PATH) != Q.S5_PINS["build_s5.py"]:
    raise SystemExit("build_s5.py differs from S_g5's pinned sha256")
import build_s5 as BS5  # noqa: E402   (imports build_s4 (pinned) -> s2_build (pinned) -> nm_core / nm_build (b9cf63d snapshot))

if Path(BS5.__file__).resolve() != BS5_PATH.resolve() or BS5.Q is not Q.G5:
    raise SystemExit(f"imported another build_s5 / g5c: {BS5.__file__}")
BS4, SB, C, B = BS5.BS4, BS5.SB, BS5.C, BS5.B
log = C.log
import s6_gate_res as GRES  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

S4 = SB.S4                                         # S_g's HS, HCS, NMS, NCS
S66 = ("H6", "HC6", "NM6", "NC6")
REF6 = {"H6": "H5", "HC6": "HC5", "NM6": "NM5", "NC6": "NC5"}
REF6_SG = {"H6": "HS", "HC6": "HCS", "NM6": "NMS", "NC6": "NCS"}
PLAN_SG, SEEN_SG = BS4.PLAN_SG, BS4.SEEN_SG
PLAN_S6 = [("L6_on", "all", {"A_S6": S66})] + [("L6_on", s, {f"A_S6_s{s}": S66}) for s in range(3)] + [("L6_off", "all", {"Aoff_S6": S66})]
SEEN_S6 = [("L6_on", "all", {"A_S6": S66}), ("L6u_on", "all", {"A_S6u": S66})]
SG_COLS = BS4.SG_COLS
S6_COLS = {"main": ["A_S6", "A_S6_s0", "A_S6_s1", "A_S6_s2", "Aoff_S6"], "cs": ["A_S6", "A_S6_s0", "A_S6_s1", "A_S6_s2", "Aoff_S6"],
           "seen": ["A_S6", "A_S6u"]}
N_INST = BS4.N_INST
SG_BUILD = BS4.SG_BUILD
S5_MODELS_RAM = Path("/dev/shm/casmi_ffadd/models")
S5_RECORDS = Q.S5 / "model_records"
CTX = None
# network recipes (NNRREG registration section 2: a passing arm's network recipe rides into S_g6's network groups; s6_train.sh
# --nets-recipe, recorded in <run>/nets_recipe.json): the config keys the recipe sets, the values they must hold
NETS_RECIPES = {"R0": {}, "R1": {"weight_decay": 0.01}, "R2": {"dropout": 0.3}, "R3": {"hidden": 1024, "dropout": 0.3},
                "R4": {"ema_decay": 0.999}, "R5": {"epochs": 36, "hidden": 1024, "dropout": 0.3, "weight_decay": 0.01, "ema_decay": 0.999}}


def nets_recipe():
    p = CTX.root / "nets_recipe.json"
    return Q.read_json(p)["recipe"] if p.is_file() else "R0"


def setup(ctx, standin_s5=False):
    """Rebind the build's table paths to S_g6's and register S_g6's groups (S_g5's fold models for --standin-s5)."""
    global CTX
    CTX = ctx
    Q.G5.INPUT = ctx.input                         # build_s5.Fold5's G-FFL
    Q.G5.Q4.INPUT = ctx.input                      # build_s4.Fold4's G-L768
    SB.SWAPPED = Path(str(ctx.input))              # s2_build.Fold's G-L (read as G-L-s6 here)
    if standin_s5:
        C.GROUPS["H6"] = ("tree", [S5_MODELS_RAM / "rankers" / f"hot_base_s{s}" for s in range(3)], "base", True)
        C.GROUPS["HC6"] = ("tree", [S5_MODELS_RAM / "rankers" / f"hot_C_s{s}" for s in range(3)], "C", True)
        C.GROUPS["NM6"] = ("net", [S5_MODELS_RAM / "nets" / f"M2_s{s}" for s in range(3)], "base", True)
        C.GROUPS["NC6"] = ("net", [S5_MODELS_RAM / "nets" / f"C_s{s}" for s in range(3)], "C", True)
    else:
        C.GROUPS["H6"] = ("tree", [ctx.rankers / f"hot_base_s{s}" for s in range(3)], "base", True)
        C.GROUPS["HC6"] = ("tree", [ctx.rankers / f"hot_C_s{s}" for s in range(3)], "C", True)
        C.GROUPS["NM6"] = ("net", [ctx.nets / f"M2_s{s}" for s in range(3)], "base", True)
        C.GROUPS["NC6"] = ("net", [ctx.nets / f"C_s{s}" for s in range(3)], "C", True)
    if C.G1F != list(Q.NEW12) or [C.CI[c] for c in Q.NEW12] != list(range(73, 85)):
        raise SystemExit("nm_core's column layout is not build_s5's (73 + gfwd768 + ffwdl)")


def code_sha():
    return {"build_s6.py": Q.sha256(__file__), "g6c.py": Q.sha256(Q.HERE / "g6c.py"), "s6_gate_res.py": Q.sha256(Q.HERE / "s6_gate_res.py"),
            **{f"{k} (pinned)": v for k, v in BS5.code_sha().items()}}


def nm_fam(fam):
    return Q.FAMILIES[fam]["nm_family"]


def inputs_ok(k):
    r = Q.read_json(CTX.gates / f"inputs6_f{k}.json")
    p = CTX.input_path(k)
    return bool(r.get("pass") and p.is_file() and Q.sha256(p) == r["table_sha256"])


def runs_ok():
    import s6_assemble as AS
    return all(AS.assembled_ok(CTX, f) for f in CTX.replaced())


# ---------------------------------------------------------------------------------------------------------------------------------
def gate_c6(k=None):
    """G-c6: each S_g6 model's config.json against S_g5's counterpart's (its model records after S_g5's RANKS_DONE, else its RAM
    models): only dumps (and git_*) differ; dumps = S_g6's tables (C dumps unchanged); trees: weights.parquet byte-identical; networks:
    flag_columns equal, NC6's base tables on the driver's command line; fold k (or every fold) trained. Also against S_g's counterparts
    as build_s5.gate_c5 (features = 73 + gfwd768 + ffwdl, hot_runs = the hot85 views)."""
    out, ok = {}, True
    mine_base = [str(CTX.input_path(j)) for j in range(5)]
    s5_base = [f"/dev/shm/casmi_ffadd/inputs/base_f{j}/inputs.parquet" for j in range(5)]      # S_g5's driver's --base-dumps strings
    sg_base = [f"runs/probes/gnnlong/5fold/s2/inputs/base_f{j}/inputs.parquet" for j in range(5)]
    folds = [k] if k is not None else list(range(5))
    log_text = "".join(p.read_text() for p in sorted(CTX.logs.glob("train6*.log"))) if CTX.logs.is_dir() else ""
    ref_root = S5_RECORDS if (S5_RECORDS / "rankers").is_dir() else S5_MODELS_RAM
    for g in S66:
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            sub = "rankers" if g in ("H6", "HC6") else "nets"
            ref_run = ref_root / sub / Path(C.GROUPS[g][1][s]).name
            sg_run = Path(C.GROUPS[REF6_SG[g]][1][s])
            missing = [str(p) for p in (run / "config.json", ref_run / "config.json", sg_run / "config.json") if not p.is_file()]
            if missing:
                out[f"{g}_s{s}"] = {"missing": missing, "pass": False}
                ok = False
                continue
            mine = Q.read_json(run / "config.json")
            ref = Q.read_json(ref_run / "config.json")
            sgc = Q.read_json(sg_run / "config.json")
            diff = sorted(x for x in set(mine) | set(ref) if mine.get(x) != ref.get(x) and not x.startswith("git_"))
            diff_sg = sorted(x for x in set(mine) | set(sgc) if mine.get(x) != sgc.get(x) and not x.startswith("git_"))
            rec = {"s5_reference": str(ref_run), "differing_keys_vs_s5": diff, "differing_keys_vs_sg": diff_sg,
                   "features_ok": mine.get("features") == sgc.get("features", []) + Q.NEW12 == ref.get("features"),
                   "hot_runs_ok": mine.get("hot_runs") == Q.HOT85_RUNS == ref.get("hot_runs")}
            if g in ("H6", "HC6"):
                rec["dumps_ok"] = bool(mine["dumps"] == {str(j): [mine_base[j]] + ([Q.C_DUMPS[j]] if g == "HC6" else []) for j in range(5)}
                                       and ref["dumps"] == {str(j): [s5_base[j]] + ([Q.C_DUMPS[j]] if g == "HC6" else []) for j in range(5)})
                rec["weights_identical"] = bool(all((d_ / "weights.parquet").is_file() for d_ in (run, ref_run, sg_run))
                                                and Q.sha256(run / "weights.parquet") == Q.sha256(ref_run / "weights.parquet")
                                                == Q.sha256(sg_run / "weights.parquet"))
                fits = Q.read_json(run / "fits.json") if (run / "fits.json").is_file() else {}
                rec["folds_trained"] = all(f"fold_{j}" in fits and (run / f"fold_{j}.txt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
                rec["flag_columns_ok"] = "flag_columns" not in mine and "flag_columns" not in ref
            else:
                if g == "NM6":
                    rec["dumps_ok"] = bool(mine["dumps"] == mine_base and ref["dumps"] == s5_base)
                else:
                    rec["command_line_has_s6_base"] = ("--table C" in log_text and "--base-dumps " + ",".join(mine_base) in log_text)
                    rec["dumps_ok"] = bool(mine["dumps"] == Q.C_DUMPS and ref["dumps"] == Q.C_DUMPS and rec["command_line_has_s6_base"])
                rec["weights_identical"] = True          # train_nn_rankers.py --check-weights: w_hot = hot_C_s0's bit for bit
                rec["flag_columns"] = [mine.get("flag_columns", []), ref.get("flag_columns", [])]
                rec["flag_columns_ok"] = mine.get("flag_columns", []) == ref.get("flag_columns", [])
                hist = Q.read_json(run / "history.json") if (run / "history.json").is_file() else {}
                rec["folds_trained"] = all(str(j) in hist and (run / f"fold_{j}.pt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
            extra = set()
            if g in ("NM6", "NC6") and nets_recipe() != "R0":     # the NNRREG trainer records weight_decay / ema_decay; the recipe's values
                want = {"weight_decay": 1e-4, "ema_decay": 0.0, **NETS_RECIPES[nets_recipe()]}
                extra = set(want)
                rec["nets_recipe"] = {"recipe": nets_recipe(), "values_ok": all(mine.get(x) == v for x, v in want.items())}
                rec["flag_columns_ok"] = rec["flag_columns_ok"] and rec["nets_recipe"]["values_ok"]
            rec["pass"] = bool(set(diff) <= {"dumps"} | extra and set(diff_sg) <= {"dumps", "features", "hot_runs", "flag_columns"} | extra
                               and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"] and rec["weights_identical"] and rec["folds_trained"]
                               and rec["flag_columns_ok"])
            ok = ok and rec["pass"]
            out[f"{g}_s{s}"] = rec
    return {"models": out, "pass": bool(ok), "folds": folds, "s5_reference_root": str(ref_root)}


class Fold6(BS5.Fold5):
    """build_s5.Fold5 (S_g's main rows: P / L forward blocks, popularity, M2 family; gfwd768 and ffwdl blocks) plus the L6 block and
    gate G-L6; s2_build's G-L read as G-L-s6."""

    def __init__(self, k, res, inst=None, rep=None):
        super().__init__(k, res, inst=inst, rep=rep)
        rep = self.rep
        gl = rep["G_L"]
        allowed = set(CTX.replaced_cols())
        rep["G_L_s6"] = {"differing": gl["differing"], "allowed_replaced_columns": sorted(allowed),
                         "pass": bool(gl["l24_rows_without_score"] == 0 and gl["rows_equal_swapped_dump"] and set(gl["differing"]) <= allowed)}
        qb, src, ids = self.rows.qidx_base.to_numpy(), self.rows.source.to_numpy(), self.rows.id.to_numpy()
        bases = np.unique(qb)
        raw6, miss6 = dict(self.raw["L"]), {}
        for fam in CTX.replaced():
            ll, cos, miss = C.lookup(C.read_scores(CTX.cv_dir(fam), bases), qb, src, ids)
            raw6[nm_fam(fam)] = (ll, cos)
            miss6[fam] = int(miss)
        fwd6 = C.derive(self.q, self.pub, self.gen, raw6)
        sw = pq.read_table(str(CTX.input_path(k)), columns=["qidx"] + C.FORWARD)
        if inst is not None:
            sw = sw.take(pa.array(self.rows.pos.to_numpy()))
        rows_ok = bool(np.array_equal(sw["qidx"].to_numpy(), self.q))
        eq = {c: bool(C.same_bits(fwd6[:, j], sw[c].to_numpy(zero_copy_only=False).astype(np.float32))) for j, c in enumerate(C.FORWARD)}
        del sw
        rep["G_L6"] = {"new_rows_without_score": miss6, "rows_equal_s6_table": rows_ok, "columns_equal": int(sum(eq.values())), "of": len(eq),
                       "differing": [c for c, v in eq.items() if not v]}
        rep["G_L6"]["pass"] = bool(all(v == 0 for v in miss6.values()) and rows_ok and all(eq.values()))
        self.raw["L6"] = raw6
        self.B.add("fwd", "L6", fwd6)


def seen_add_l6(SF, rep):
    """L6 / L6u of the A_np^seen rows: the replaced family's L6 = P_seen + (new - P) (s2_build.SeenFold's rule, verbatim), L6u = the unseen
    new score; the other families as SF's L / Lu; G-s6."""
    qb, src, ids = SF.rows.qidx_base.to_numpy(), SF.rows.source.to_numpy(), SF.rows.id.to_numpy()
    bases = np.unique(qb)
    raw6, raw6u, gs6 = dict(SF.raw["L"]), dict(SF.raw["Lu"]), {}
    for fam in CTX.replaced():
        nf = nm_fam(fam)
        lp, cp, mp = C.lookup(C.read_scores(C.PROD[nf], bases), qb, src, ids)
        ln, cn, mn = C.lookup(C.read_scores(CTX.cv_dir(fam), bases), qb, src, ids)
        sll, sc = SF.raw["P"][nf]

        def rule(pl, pc, nl, ncos, sll=sll, sc=sc):   # nm_build.SeenFold's N formula (s2_build.SeenFold's copy), verbatim
            dll = np.where(np.isfinite(pl) & np.isfinite(nl), nl - pl, 0.0)
            dc = np.where(np.isfinite(pc) & np.isfinite(ncos), ncos - pc, 0.0)
            return np.where(np.isfinite(sll), sll + dll, sll), np.where(np.isfinite(sc), np.clip(sc + dc, 0.0, 1.0), sc)
        idl, idc = rule(lp, cp, lp, cp)
        g = {"unseen_pair_missing": [int(mp), int(mn)], "identity_L_eq_P_ll": bool(np.array_equal(idl, sll, equal_nan=True)),
             "identity_L_eq_P_cos": bool(np.array_equal(idc, sc, equal_nan=True)),
             "nonfinite_pattern_new_equals_P_unseen": bool(np.array_equal(np.isfinite(ln), np.isfinite(lp)))}
        g["pass"] = bool(mp == 0 and mn == 0 and g["identity_L_eq_P_ll"] and g["identity_L_eq_P_cos"])
        gs6[fam] = g
        raw6[nf] = rule(lp, cp, ln, cn)
        raw6u[nf] = (ln, cn)
    gs6["pass"] = bool(all(v["pass"] for v in gs6.values()))
    rep["G_s6"] = gs6
    SF.raw["L6"], SF.raw["L6u"] = raw6, raw6u
    SF.B.add("fwd", "L6", C.derive(SF.q, SF.pub, SF.gen, raw6))
    SF.B.add("fwd", "L6u", C.derive(SF.q, SF.pub, SF.gen, raw6u))


def cs_add_l6(CS, rep):
    """L6 of a C_strict fold: nm_build.cstrict_raw (UPBAG's merge rule) with the assembled run and the family's residual run; r3-6."""
    rows = CS.rows
    g3 = B.gen3_keys(np.unique(rows.qidx_base.to_numpy()))
    raw6, r36 = dict(CS.raw["L"]), {}
    for fam in CTX.replaced():
        nf = nm_fam(fam)
        ll, cos, info = B.cstrict_raw(rows, CTX.cv_dir(fam), GRES.residual_run_of(CTX, fam), g3)
        pll = CS.raw["P"][nf][0]
        r = {**info, "nan_positions_equal_P": bool(np.array_equal(np.isnan(ll), np.isnan(pll))),
             "neginf_positions_equal_P": bool(np.array_equal(np.isneginf(ll), np.isneginf(pll)))}
        r["pass"] = bool(info["rows_without_score_row"] == 0 and r["nan_positions_equal_P"] and r["neginf_positions_equal_P"])
        r36[fam] = r
        raw6[nf] = (ll, cos)
    r36["pass"] = bool(all(v["pass"] for v in r36.values()))
    rep["G_r3_6"] = r36
    CS.raw["L6"] = raw6
    CS.B.add("fwd", "L6", C.derive(CS.q, CS.pub, CS.gen, raw6))


def predict_all6(F, need, preds, tag=""):
    """build_s5.predict_all5 with the L6 / L6u forward blocks: the gfwd768 and ffwdl blocks take their L for L6 and their Lu for L6u."""
    for cond, groups in need.items():
        fwd, pop = cond.split("_")
        side = {"L6": "L", "L6u": "Lu"}.get(fwd, fwd)
        g7 = side if ("g768", side) in F.B.data else "L"
        fl = side if ("ffl", side) in F.B.data else "L"
        for table in ("base", "C"):
            gs = [g for g in groups if C.GROUPS[g][2] == table]
            if not gs:
                continue
            F.B.set(fwd=fwd, pop=pop, m2=table, g768=g7, ffl=fl)
            for g in gs:
                for s in range(3):
                    preds[(g, s, cond)] = C.predict(g, s, F.k, F.X, F.q)
            log(f"{tag} fold {F.k} {cond} {table} (g768 {g7}, ffl {fl}): {', '.join(gs)} predicted (rss {B.rss_gb():.1f} GB)")
    return preds


GD_NET_TOL = 1e-3   # TUNE appendix R13 item 1: networks' G-d tolerance after the 4090 -> 5090 move (fixed before any 5090 measurement)


def gd_r13(p, st, kind):
    """TUNE appendix R13 item 1: a tree passes G-d only bit-equal; a network also when rows and non-finite positions are equal and
    max |p - st| over the finite positions <= GD_NET_TOL."""
    p64, s64 = np.asarray(p).astype(np.float64), np.asarray(st).astype(np.float64)
    rows_equal = p64.shape == s64.shape
    nonfinite_equal = bool(rows_equal and np.array_equal(np.isnan(p64), np.isnan(s64)) and np.array_equal(np.isposinf(p64), np.isposinf(s64))
                           and np.array_equal(np.isneginf(p64), np.isneginf(s64)))
    fin = (np.isfinite(p64) & np.isfinite(s64)) if rows_equal else np.zeros(0, bool)
    max_abs_finite = float(np.abs(p64[fin] - s64[fin]).max()) if fin.any() else 0.0
    within = bool(kind == "net" and rows_equal and nonfinite_equal and max_abs_finite <= GD_NET_TOL)
    return {"kind": kind, "rows_equal": bool(rows_equal), "nonfinite_positions_equal": nonfinite_equal, "max_abs_finite": max_abs_finite,
            "within_net_tolerance": within}


def gd_check6(preds, groups, k, pos, nrows, smoke):
    """G-d: S_g's groups under L_off, S_g6's under L6_off, against their training-time oof_f<k>.npy (pass rule: TUNE appendix R13 item 1)."""
    out = {}
    for g in groups:
        cond = "L6_off" if g in S66 else "L_off"
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            st = np.load(run / f"oof_f{k}.npy")
            if not smoke and st.shape != (nrows,):
                raise SystemExit(f"fold {k}: {run} oof shape {st.shape}, fold rows {nrows}")
            v = {**SB.compare(preds[(g, s, cond)], st[pos]), "cond": cond, "oof_sha256": Q.sha256(run / f"oof_f{k}.npy")}
            v.update(gd_r13(preds[(g, s, cond)], st[pos], C.GROUPS[g][0]))
            v["pass"] = bool(v["bit_equal"] or v["within_net_tolerance"])
            out[f"{g}_s{s}"] = v
    return out


def build_fold(k, smoke=False, sg_only=False, trees_only=False, standin_s5=False):
    if (sg_only or trees_only or standin_s5) and not smoke:
        raise SystemExit("--sg-only / --trees-only / --standin-s5 are for smoke runs only")
    out_dir = (CTX.root / ("smoke_build_" + "_".join(x for x, f in (("sg", sg_only), ("trees", trees_only), ("standin", standin_s5)) if f) or "smoke_build")
               if smoke else CTX.build)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke and (out_dir / f"build_f{k}.json").is_file():
        raise SystemExit(f"fold {k}: build record exists (one build per fold)")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    if not smoke and not Q.appendix_d_pins(Path(__file__), Q.HERE / "read_s6.py", Q.HERE / "g6c.py"):
        raise SystemExit("appendix D does not carry this build's / the reader's / g6c's sha256")
    if not (SB.l24_scores_ok() and BS5.l768_ok() and BS5.ffl_run_ok() and runs_ok() and inputs_ok(k)):
        raise SystemExit("S_g's G-b records / L24 archive, the L768 / FF-L24 runs and residual runs, the assembled new-family runs or "
                         "S_g6's input table of this fold do not match their records")
    t0 = time.monotonic()
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    groups = list(S4) + ([] if sg_only else list(S66))
    if trees_only:
        groups = [g for g in groups if C.GROUPS[g][0] == "tree"]
    construct = not trees_only
    rep = {"fold": k, "tag": CTX.tag, "arms": CTX.arms, "replaced_columns": CTX.replaced_cols(), "registration_prefix_sha256": Q.REG_PREFIX_SHA,
           "registration_sha256_now": Q.sha256(Q.REG), "smoke": smoke, "sg_only": sg_only, "trees_only": trees_only, "standin_s5": standin_s5,
           "groups": groups, "group_runs": {g: [str(r) for r in C.GROUPS[g][1]] for g in groups}, "threads": BS5.MAX_THREADS,
           "pid": os.getpid(), "code_sha256": code_sha(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "inputs": {"table_sha256": Q.read_json(CTX.gates / f"inputs6_f{k}.json")["table_sha256"]},
           "new_runs_sha256": {f: Q.read_json(CTX.cv_dir(f) / "coverage.json")["scores_sha256"] for f in CTX.replaced()},
           "residual_runs": {f: Q.read_json(CTX.gates / f"res_{f}.json")["residual"] for f in CTX.replaced()}}
    if not (sg_only or trees_only or standin_s5):
        gc = gate_c6(k)
        rep["G_c6_fold"] = gc
        if not gc["pass"]:
            Q.write_json(out_dir / f"c_failed_f{k}.json", rep)
            raise SystemExit(f"fold {k}: gate G-c6 failed; no prediction was made")

    def fail(name):
        Q.write_json(out_dir / f"d_failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: {name} failed (see {out_dir / f'd_failed_f{k}.json'}); no S_g6 rank of this part was made")

    def ranks(preds, q, veto, ranker, plan_sg, plan_s6, inst, part, extra=None, fill=False):
        """S_g's constructions -> gate G-a' against S_g's archive; only then S_g6's; the part's table."""
        cons = C.build_constructions(preds, q, veto, ranker, plan_sg, log_tag=f"fold {k} {part} S_g")
        prep = rep[{"main": "main", "cs": "cstrict", "seen": "seen"}[part]]
        prep["G_a"] = BS4.compare_sg(SB.ranks_frame(cons, inst, k, extra=extra, fill=fill), part, k, extra=tuple(extra or ()))
        log(f"fold {k}: G-a' {part} {prep['G_a']['pass']} {prep['G_a']['columns']}")
        if not prep["G_a"]["pass"]:
            fail(f"gate G-a' ({part})")
        if not sg_only:
            cons.update(C.build_constructions(preds, q, veto, ranker, plan_s6, log_tag=f"fold {k} {part} S_g6"))
        SB.ranks_frame(cons, inst, k, extra=extra, fill=fill).to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)

    inst = cinst = None
    if smoke:
        fb = res[res.fold == k]
        inst = fb.qidx[fb.qidx_base.isin(np.unique(fb.qidx_base)[:25])].to_numpy()
        cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
        regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
        cinst = np.intersect1d(cs.qidx[cs.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())[:25]
    sg_g = [g for g in groups if g in S4]
    s6_g = [g for g in groups if g in S66]
    need = {"L_on": sg_g, "L_off": sg_g, "L6_on": s6_g, "L6_off": s6_g}
    need = {c: g for c, g in need.items() if g}
    # ---- main rows
    mrep = {}
    rep["main"] = mrep
    F = Fold6(k, res, inst=inst, rep=mrep)
    log(f"fold {k}: main rows {len(F.q):,} (rss {B.rss_gb():.1f} GB); G-L-s6 {mrep['G_L_s6']['pass']} (differing {mrep['G_L']['differing']}); "
        f"G-L6 {mrep['G_L6']['pass']}; G-L768 {mrep['G_L768']['pass']}; G-FFL {mrep['G_FFL']['pass']}")
    if not (mrep["G_L_s6"]["pass"] and mrep["G_L6"]["pass"] and mrep["G_L768"]["pass"] and mrep["G_FFL"]["pass"]):
        fail("gate G-L-s6 / G-L6 / G-L768 / G-FFL")
    preds = predict_all6(F, need, {}, "main")
    pos = F.rows.pos.to_numpy()
    gd = gd_check6(preds, groups, k, pos, len(F.q), smoke)
    mrep["G_d"] = gd
    mrep["G_d_pass"] = bool(all(v["pass"] for v in gd.values()))
    nets = [v for v in gd.values() if v["kind"] == "net"]
    log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal; {sum(v['pass'] for v in gd.values())} / {len(gd)} pass "
        f"(R13: trees bit-equal, networks max |d| <= {GD_NET_TOL:g}; networks' max |d| {max((v['max_abs_finite'] for v in nets), default=0.0):.3g})")
    if not mrep["G_d_pass"]:
        fail("gate G-d")
    mrep["G_d_power_rows_where_S6_oof_differs_from_S_g"] = {f"{g}_s{s}": int((preds[(g, s, "L6_off")] != preds[(REF6_SG[g], s, "L_off")]).sum())
                                                            for g in S66 if g in groups and REF6_SG[g] in groups for s in range(3)}
    mrep["rows"] = int(len(F.q))
    mrep["template_pos_whole_fold"] = bool(np.array_equal(pos, np.arange(len(F.q))))
    if construct:
        rk = F.ranker(listed)
        mrep["instances"] = int(len(rk.inst))
        ranks(preds, F.q, F.veto, rk, PLAN_SG, PLAN_S6, rk.inst, "main")
    del preds, F
    C.free_models(k)
    # ---- C_strict true lists
    crep = {}
    rep["cstrict"] = crep
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    SB.cs_add_l(CS, crep)
    BS4.cs_add_768(CS, crep, smoke=smoke)
    BS5.cs_add_ffl(CS, crep, smoke=smoke)
    cs_add_l6(CS, crep)
    log(f"fold {k}: C_strict rows {len(CS.q):,}; r3 {crep['G_r_r3']['pass']}; r3-768 {crep['G_r3_768']['pass']}; r3-ffl {crep['G_r3_ffl']['pass']}; "
        f"r3-6 {crep['G_r3_6']['pass']}; P merge rule {crep['P_merge_rule_all_families']}")
    if not (crep["G_r_r3"]["pass"] and crep["G_r3_768"]["pass"] and crep["G_r3_ffl"]["pass"] and crep["G_r3_6"]["pass"]
            and crep["P_merge_rule_all_families"]):
        fail("C_strict gate r3 / r3-768 / r3-ffl / r3-6 / P merge rule")
    cp = predict_all6(CS, need, {}, "cstrict")
    crep["rows"] = int(len(CS.q))
    if construct:
        ranks(cp, CS.q, CS.veto, CS.ranker(), PLAN_SG, PLAN_S6, CS.inst, "cs", extra={"high_branch": CS.high}, fill=True)
    del CS, cp
    C.free_models(k)
    # ---- A_np^seen rows
    srep = {}
    rep["seen"] = srep
    SF = SB.SeenFold(k, res, guard, rep=srep)
    BS4.seen_add_768(SF, srep)
    BS5.seen_add_ffl(SF, srep)
    seen_add_l6(SF, srep)
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}; G-s4 {srep['G_s4']['pass']}; G-s5 {srep['G_s5']['pass']} "
        f"(P_seen cos outside [0, 1]: {srep['G_s5'].get('P_seen_cos_outside_0_1_rows')} rows); G-s6 {srep['G_s6']['pass']}")
    if not (srep["G_s"]["pass"] and srep["G_s4"]["pass"] and srep["G_s5"]["pass"] and srep["G_s6"]["pass"]):
        fail("gate G-s / G-s4 / G-s5 / G-s6")
    sneed = {"L_on": sg_g, "Lu_on": sg_g, "L6_on": s6_g, "L6u_on": s6_g}
    sp = predict_all6(SF, {c: g for c, g in sneed.items() if g}, {}, "seen")
    if construct:
        ranks(sp, SF.q, SF.veto, SF.ranker(), SEEN_SG, SEEN_S6, np.unique(SF.q), "seen")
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
    rep = {"gates": "G-a', G-c6, G-d, G-L-s6, G-L6, G-L768, G-FFL, r3, r3-768, r3-ffl, r3-6, G-s, G-s4, G-s5, G-s6, rebuild, tables",
           "tag": CTX.tag, "arms": CTX.arms, "registration_prefix_sha256": Q.REG_PREFIX_SHA, "build_dir": str(src), "code_sha256": code_sha(),
           "parts": {}}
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
        pr["s6_columns_present"] = all(f"rank_{x}" in mine.columns for x in S6_COLS[part])
        pr["pass"] = bool(not dup and pr["same_instance_set"] and len(mine) == N_INST[part] and pr["s6_columns_present"]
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
        gd_p += sum(v.get("pass", v["bit_equal"]) for v in gd.values())
        tables_now = {f"ranks_{p}_f{k}.parquet": Q.sha256(src / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
        sub[k] = {"G_L_s6": b["main"]["G_L_s6"]["pass"], "G_L6": b["main"]["G_L6"]["pass"], "G_L768": b["main"]["G_L768"]["pass"],
                  "G_FFL": b["main"]["G_FFL"]["pass"], "G_d": [int(sum(v["bit_equal"] for v in gd.values())), len(gd)], "G_d_pass_r13": [int(sum(v.get("pass", v["bit_equal"]) for v in gd.values())), len(gd)],
                  "G_a_main": b["main"]["G_a"]["pass"], "G_a_cs": b["cstrict"]["G_a"]["pass"], "G_a_seen": b["seen"]["G_a"]["pass"],
                  "r3": b["cstrict"]["G_r_r3"]["pass"], "r3_768": b["cstrict"]["G_r3_768"]["pass"], "r3_ffl": b["cstrict"]["G_r3_ffl"]["pass"],
                  "r3_6": b["cstrict"]["G_r3_6"]["pass"], "P_merge_rule": b["cstrict"]["P_merge_rule_all_families"],
                  "G_s": b["seen"]["G_s"]["pass"], "G_s4": b["seen"]["G_s4"]["pass"], "G_s5": b["seen"]["G_s5"]["pass"], "G_s6": b["seen"]["G_s6"]["pass"],
                  "G_c6_fold": b["G_c6_fold"]["pass"],
                  "rebuild": bool(b["main"]["P_rebuild_equal_dump"] and b["main"]["pop_off_rebuild_equal_dump"] and b["cstrict"]["P_rebuild_equal_dump"]
                                  and b["cstrict"]["pop_off_rebuild_equal_dump"] and b["seen"]["whole_instances"]
                                  and b["seen"]["pop_off_rebuild_equal_dump"] and b["seen"]["dump_rows_match"]),
                  "smoke": b["smoke"], "sg_only": b["sg_only"], "standin_s5": b.get("standin_s5"),
                  "tables_unchanged_since_build": tables_now == b["tables_sha256"], "tables_sha256": b["tables_sha256"],
                  "code_sha256": b["code_sha256"], "arms": b["arms"], "minutes": b.get("minutes"),
                  "G_d_power": b["main"].get("G_d_power_rows_where_S6_oof_differs_from_S_g")}
    rep["folds"] = sub
    rep["G_d"] = {"bit_equal": [int(gd_e), int(gd_n)], "pass_r13": [int(gd_p), int(gd_n)], "pass": bool(gd_p == gd_n == 120),
                  "rule": "TUNE appendix R13 item 1: trees bit-equal; networks equal rows and non-finite positions, max |d| <= 1e-3"}
    keys = ("G_L_s6", "G_L6", "G_L768", "G_FFL", "G_a_main", "G_a_cs", "G_a_seen", "r3", "r3_768", "r3_ffl", "r3_6", "P_merge_rule", "G_s",
            "G_s4", "G_s5", "G_s6", "G_c6_fold", "rebuild", "tables_unchanged_since_build")
    rep["per_fold_pass"] = bool(len(sub) == 5 and all(all(v[x] for x in keys) and not v["smoke"] and not v["sg_only"] and not v["standin_s5"]
                                                      and v["arms"] == CTX.arms for v in sub.values()))
    rep["code_same_in_every_fold"] = bool(len({json.dumps(v["code_sha256"], sort_keys=True) for v in sub.values()}) == 1)
    gc = gate_c6(None)
    rep["G_c6"] = gc
    rep["pass"] = bool(rep["G_a_pass"] and rep["G_d"]["pass"] and rep["per_fold_pass"] and gc["pass"] and rep["code_same_in_every_fold"])
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json(CTX.gates / "build_gates.json", rep)
    log("G-a' " + json.dumps({p: [v["pass"], v["columns"]] for p, v in rep["parts"].items()}))
    log(f"G-d {rep['G_d']}; per-fold {rep['per_fold_pass']}; G-c6 {gc['pass']} -> {'PASS' if rep['pass'] else 'FAIL'}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mlp")
    ap.add_argument("--gnn")
    ap.add_argument("--stage", choices=["build", "gates"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sg-only", action="store_true")
    ap.add_argument("--trees-only", action="store_true")
    ap.add_argument("--standin-s5", action="store_true")
    args = ap.parse_args()
    ctx = Q.Ctx(args.tag, args.mlp, args.gnn)
    ctx.arms_record()
    if args.tag != "s2" and not args.smoke and args.stage == "build":
        raise SystemExit("only the s2 tag builds full rank tables")
    setup(ctx, standin_s5=args.standin_s5)
    if args.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        build_fold(args.fold, smoke=args.smoke, sg_only=args.sg_only, trees_only=args.trees_only, standin_s5=args.standin_s5)
    else:
        gates()


if __name__ == "__main__":
    main()
