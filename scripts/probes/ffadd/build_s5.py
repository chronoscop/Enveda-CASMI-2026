#!/usr/bin/env python
"""FFADD step 2: the rank tables of S_g5 (registration runs/probes/ffadd/registration.md section 2; appendix B).

Code path = S_g4's build, GNN768-ADD's scripts/probes/gnn768add/build_s4.py (sha256 f5c0ae87..., imported unchanged; it imports S_g's
scripts/probes/gnnlong5f/s2_build.py (0b9fa52f...) with the b9cf63d snapshot's nm_core / nm_build, registers S_g's groups and rebinds
nm_core's g1 slot to the six gfwd768 columns), extended by one more column block:
  - the feature matrix X = the hot runs' 73 features, then twelve slots: nm_core's g1 slot (G1F; no group of this build reads S_g4's
    or NMSTACK's g1 meaning) carries gfwd768_* (S_g4's six, same positions 73-78 as in S_g4's build) and then ffwdl_* (79-84)
    (C.G1F / C.COLS / C.CI rebound once more before any table is built); groups flagged "g1" read 73 + 12 columns (trees: the booster's
    85 names are checked; networks: X[:, :85]); S_g's groups read the first 73 as before;
  - the gfwd768 block exactly as build_s4.py builds it (its Fold4 / cs_add_768 / seen_add_768: the L768 run, the L768 C_strict residual
    run of S_g4's gate r768, the A_np^seen rule; gate G-L768 now against S_g5's table, whose gfwd768 columns are S_g4's bit for bit);
  - the ffl block = add_forward_features(prefix ffwdl) of the FF-L24 raw scores, per part:
      main rows   the FF-L24 five-fold run runs/probes/ffadd/s2/ffl24_cv (s2_ffl_cv.py)       -> gate G-FFL against S_g5's table
      C_strict    nm_build.cstrict_raw with the FF-L24 run and the FF-L24 C_strict residual run (gate rffl, s2_gate_rff.py) -> gate r3-ffl
      A_np^seen   L = P_seen + (FF-L24 - P) for the FragForward family (the rule s2_build.SeenFold / build_s4 apply to the GNN, verbatim;
                  P = the production FF scores runs/fwdcv_20261020T132042Z_3, P_seen = the A_np^seen FF scores), Lu = the unseen FF-L24
                  score (report only)                                                             -> gate G-s5
    and it switches with the forward block (L / Lu), as the gfwd768 block does.
Groups: S_g's HS, HCS, NMS, NCS (runs/probes/gnnlong/5fold/s2/{rankers,nets}) and S_g5's (RAM: /dev/shm/casmi_ffadd/models)
  H5   tree hot, base table   rankers/hot_base_s{0,1,2}   (85 features)
  HC5  tree hot, C table      rankers/hot_C_s{0,1,2}
  NM5  net, base table        nets/M2_s{0,1,2}
  NC5  net, C table           nets/C_s{0,1,2}
Constructions (fused = .25 x four groups' query z, veto -1e6, CV ranks without G1, as S_g / S_g4):
  A_S, A_S_s<s> (L_on), Aoff_S (L_off) of S_g's groups   -> gate G-a' against S_g's archived build tables (every instance)
  A_S5, A_S5_s<s> (L_on), Aoff_S5 (L_off) of S_g5's groups
  seen rows: A_S (L_on), A_Su (Lu_on) -> G-a'; A_S5 (L_on), A_S5u (Lu_on, report only)
Gates per fold, before any S_g5 rank of the fold: G-c5 (the twelve S_g5 models' configuration against S_g's counterparts: only dumps,
features (73 + gfwd768_* + ffwdl_*), hot_runs (the hot85 views), flag_columns (networks: only columns >= 73 added) and git_* may differ;
weights.parquet byte-identical; fold k trained), s2_build's G-L (18 forward columns of the L block = S_g5's table), build_s4's G-L768
(six gfwd768 columns = S_g5's table bit for bit), G-FFL (six ffwdl columns = S_g5's table bit for bit, FF-L24 rows without a score 0),
G-d (the 24 S_g / S_g5 fold-k models' predictions under L_off on the fold's main rows = their training-time oof_f<k>.npy bit for bit),
G-a' (S_g's constructions rebuilt = S_g's archived tables, main / C_strict incl. high_branch / seen), r3 (s2_build's, L24), r3-768
(build_s4's), r3-ffl (C_strict rows without an FF-L24 score row 0; NaN / -inf positions as the production FF P's), G-s (s2_build's),
G-s4 (build_s4's), G-s5 (the unseen P / FF-L24 pair of every seen row; the rule with L := P gives P_seen bit for bit).

Stages:
  --stage build --fold k [--smoke] [--sg-only] [--trees-only]   -> s2/build/ranks_{main,cs,seen}_f<k>.parquet, build_f<k>.json
        --smoke: 25 query bases and 25 C_strict instances of fold k, output in the scratchpad; --sg-only (smoke only): without S_g5's
        groups; --trees-only (smoke only): tree groups only and no construction (while the GPU lock is held elsewhere); a smoke before
        gate rffl takes the production FF residual run as a stand-in for the C_strict residual rows (recorded)
  --stage gates   G-a' on the five folds (every instance, every S_g column), G-c5, G-d (120 / 120), G-L, G-L768, G-FFL, r3, r3-768,
                  r3-ffl, G-s, G-s4, G-s5, tables unchanged since their build, S_g's archived tables unchanged -> s2/gates/build_gates.json;
                  exit 1 on a failure

    S5_BUILD_THREADS=12 .venv/bin/python -I /root/wt-ffadd/scripts/probes/ffadd/build_s5.py --stage build --fold 0
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

MAX_THREADS = int(os.environ.get("S5_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    os.environ["S2_BUILD_THREADS"] = str(MAX_THREADS)
    os.environ["S4_BUILD_THREADS"] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5c as Q  # noqa: E402

BS4_PATH = Q.G4_WT / "build_s4.py"
if Q.sha256(BS4_PATH) != Q.G4_PINS["build_s4.py"]:
    raise SystemExit("build_s4.py differs from its pinned sha256")
import build_s4 as BS4  # noqa: E402   (imports g4c (= Q.Q4) and S_g's pinned s2_build; rebinds nm_core's g1 slot to gfwd768)

if Path(BS4.__file__).resolve() != BS4_PATH.resolve() or BS4.Q is not Q.Q4:
    raise SystemExit(f"imported another build_s4 / g4c: {BS4.__file__}")
SB, C, B = BS4.SB, BS4.C, BS4.B
log = C.log

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# ---- the twelve slots (nm_core's g1 slot: S_g4's gfwd768 six, then ffwdl six)
if C.G1F != list(Q.G768F) or C.COLS != C.FEAT + list(Q.G768F) or len(C.FEAT) != 73:
    raise SystemExit("nm_core's column layout is not build_s4's (73 + gfwd768)")
C.G1F = list(Q.NEW12)
C.COLS = C.FEAT + C.G1F
C.CI = {c: i for i, c in enumerate(C.COLS)}
Q.Q4.INPUT = Q.INPUT                           # build_s4.Fold4's gate G-L768 reads the gfwd768 columns of S_g5's table
SB.SWAPPED = Path(str(Q.INPUT))                # s2_build.Fold's gate G-L compares the L block with S_g5's table (18 forward columns)
if [C.CI[c] for c in Q.G768F] != list(range(73, 79)) or [C.CI[c] for c in Q.FFLF] != list(range(79, 85)):
    raise SystemExit("column positions")
if Path(C.CS_RES_P["ffwd"]).resolve() != Q.FF_PROD_RESIDUAL.resolve() or Path(C.PROD["ffwd"]).resolve() != Q.FF_PROD.resolve():
    raise SystemExit("nm_core's production FragForward runs are not the ones this arm compares with")
S4 = SB.S4                                     # S_g's HS, HCS, NMS, NCS
S55 = ("H5", "HC5", "NM5", "NC5")
C.GROUPS["H5"] = ("tree", [Q.RANKERS / f"hot_base_s{s}" for s in range(3)], "base", True)
C.GROUPS["HC5"] = ("tree", [Q.RANKERS / f"hot_C_s{s}" for s in range(3)], "C", True)
C.GROUPS["NM5"] = ("net", [Q.NETS / f"M2_s{s}" for s in range(3)], "base", True)
C.GROUPS["NC5"] = ("net", [Q.NETS / f"C_s{s}" for s in range(3)], "C", True)
REF5 = {"H5": "HS", "HC5": "HCS", "NM5": "NMS", "NC5": "NCS"}
PLAN_SG, SEEN_SG = BS4.PLAN_SG, BS4.SEEN_SG
PLAN_S5 = [("L_on", "all", {"A_S5": S55})] + [("L_on", s, {f"A_S5_s{s}": S55}) for s in range(3)] + [("L_off", "all", {"Aoff_S5": S55})]
SEEN_S5 = [("L_on", "all", {"A_S5": S55}), ("Lu_on", "all", {"A_S5u": S55})]
SG_COLS = BS4.SG_COLS
S5_COLS = {"main": ["A_S5", "A_S5_s0", "A_S5_s1", "A_S5_s2", "Aoff_S5"], "cs": ["A_S5", "A_S5_s0", "A_S5_s1", "A_S5_s2", "Aoff_S5"],
           "seen": ["A_S5", "A_S5u"]}
N_INST = BS4.N_INST
SCRATCH = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad/ffadd_build")
SG_BUILD = BS4.SG_BUILD


def code_sha():
    return {"build_s5.py": Q.sha256(__file__), "g5c.py": Q.sha256(Q.HERE / "g5c.py"), "build_s4.py (pinned)": Q.sha256(BS4_PATH),
            "g4c.py (pinned)": Q.sha256(Q.G4_WT / "g4c.py"), "s2_build.py (pinned)": Q.sha256(BS4.SB_PATH)}


def derive_ffl(q, pubchem, generated, ll, cos):
    """The six ffwdl columns (FFLF order, float32 [n, 6]) of whole-query rows: nm_core.derive's rule for one family."""
    from casmi.ranker.features import add_forward_features
    f = pd.DataFrame({"qidx": np.asarray(q), "pubchem": np.asarray(pubchem), "generated": np.asarray(generated)})
    add_forward_features(f, ll, cos, "ffwdl")
    return np.stack([f[c].to_numpy(np.float32) for c in Q.FFLF], axis=1)


def add_ffl(blocks, data):
    blocks.ix["ffl"] = [C.CI[c] for c in Q.FFLF]
    for name, v in data.items():
        blocks.add("ffl", name, v)
    blocks.set(ffl=next(iter(data)))


def predict_all5(F, need, preds, tag=""):
    """build_s4.predict_all4 with the ffl block switched along with the forward block too (L / Lu; main and C_strict have L only)."""
    for cond, groups in need.items():
        fwd, pop = cond.split("_")
        g7 = fwd if ("g768", fwd) in F.B.data else "L"
        fl = fwd if ("ffl", fwd) in F.B.data else "L"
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


def residual_ffl():
    r = json.loads(Q.FFL_RESIDUAL_RECORD.read_text())
    if not r.get("pass"):
        raise SystemExit("gate rffl not passed")
    run = Path(r["residual"]["run"])
    if Q.sha256(run / "scores.parquet") != r["residual"]["scores_sha256"]:
        raise SystemExit("the FF-L24 residual run changed since gate rffl")
    return run


def ffl_run_ok():
    cov = json.loads((Q.FFL_CV / "coverage.json").read_text())
    return bool(cov.get("pass") and Q.sha256(Q.FFL_CV / "scores.parquet") == cov.get("scores_sha256"))


def l768_ok():
    r = json.loads(Q.Q4.L768_RESIDUAL_RECORD.read_text())
    return bool(BS4.l768_run_ok() and Q.sha256(Q.Q4.L768_CV / "scores.parquet") == Q.L768_CV_SHA and r.get("pass")
                and r["residual"]["scores_sha256"] == Q.L768_RESIDUAL_SHA)


def inputs_ok(k):
    r = json.loads((Q.GATES / f"inputs5_f{k}.json").read_text())
    p = Path(str(Q.INPUT).format(k=k))
    return bool(r.get("pass") and p.is_file() and Q.sha256(p) == r["table_sha256"])


# ---------------------------------------------------------------------------------------------------------------------------------
def gate_c5(k=None):
    """G-c5: each S_g5 model's config.json against its S_g counterpart's: only dumps, features, hot_runs, flag_columns (and git_*) differ;
    features = S_g's 73 + gfwd768_* + ffwdl_*; hot_runs = the hot85 views; dumps = S_g5's tables (C dumps unchanged); weights.parquet
    byte-identical (trees; the networks check w_hot with --check-weights); flag_columns equal or extended by columns >= 73 only; fold k
    (or every fold) trained (build_s4.gate_c4 with this arm's names)."""
    out, ok = {}, True
    mine_base = [str(Q.INPUT).format(k=j) for j in range(5)]
    sg_base = [f"runs/probes/gnnlong/5fold/s2/inputs/base_f{j}/inputs.parquet" for j in range(5)]
    folds = [k] if k is not None else list(range(5))
    log_text = (Q.LOGS / "train2.log").read_text() if (Q.LOGS / "train2.log").is_file() else ""
    for g in S55:
        ref_g = REF5[g]
        for s in range(3):
            run, ref_run = Path(C.GROUPS[g][1][s]), Path(C.GROUPS[ref_g][1][s])
            mine = json.loads((run / "config.json").read_text())
            ref = json.loads((ref_run / "config.json").read_text())
            diff = sorted(x for x in set(mine) | set(ref) if mine.get(x) != ref.get(x) and not x.startswith("git_"))
            allowed = {"dumps", "features", "hot_runs", "flag_columns"}
            rec = {"differing_keys": diff, "features_ok": mine.get("features") == ref.get("features", []) + Q.NEW12,
                   "hot_runs_ok": mine.get("hot_runs") == Q.HOT85_RUNS and ref.get("hot_runs") == Q.HOT}
            if g in ("H5", "HC5"):
                rec["dumps_ok"] = bool(mine["dumps"] == {str(j): [mine_base[j]] + ([Q.C_DUMPS[j]] if g == "HC5" else []) for j in range(5)}
                                       and ref["dumps"] == {str(j): [sg_base[j]] + ([Q.C_DUMPS[j]] if g == "HC5" else []) for j in range(5)})
                rec["weights_identical"] = Q.sha256(run / "weights.parquet") == Q.sha256(ref_run / "weights.parquet")
                fits = json.loads((run / "fits.json").read_text()) if (run / "fits.json").is_file() else {}
                rec["folds_trained"] = all(f"fold_{j}" in fits and (run / f"fold_{j}.txt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
                rec["flag_columns_ok"] = "flag_columns" not in mine and "flag_columns" not in ref
            else:
                if g == "NM5":
                    rec["dumps_ok"] = bool(mine["dumps"] == mine_base and ref["dumps"] == sg_base)
                else:     # the C table's record lists only the (unchanged) C dumps: the driver's command line carries S_g5's base tables
                    rec["command_line_has_s5_base"] = ("--table C" in log_text and "--base-dumps " + ",".join(mine_base) in log_text)
                    rec["dumps_ok"] = bool(mine["dumps"] == Q.C_DUMPS and ref["dumps"] == Q.C_DUMPS and rec["command_line_has_s5_base"])
                rec["weights_identical"] = True          # train_nn_rankers.py --check-weights: w_hot = hot_C_s0's bit for bit
                fl, fr = mine.get("flag_columns", []), ref.get("flag_columns", [])
                rec["flag_columns"] = [fl, fr]
                rec["flag_columns_ok"] = bool(set(fr) <= set(fl) and all(i >= 73 for i in set(fl) - set(fr)))
                hist = json.loads((run / "history.json").read_text()) if (run / "history.json").is_file() else {}
                rec["folds_trained"] = all(str(j) in hist and (run / f"fold_{j}.pt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
            rec["pass"] = bool(set(diff) <= allowed and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"] and rec["weights_identical"]
                               and rec["folds_trained"] and rec["flag_columns_ok"])
            ok = ok and rec["pass"]
            out[f"{g}_s{s}"] = rec
    return {"models": out, "pass": bool(ok), "folds": folds}


class Fold5(BS4.Fold4):
    """build_s4.Fold4 (S_g's main rows with the P / L forward blocks, popularity, M2 family, gate G-L; the gfwd768 block and gate G-L768)
    plus the ffl block and gate G-FFL."""

    def __init__(self, k, res, inst=None, rep=None):
        super().__init__(k, res, inst=inst, rep=rep)
        rep = self.rep
        qb, src, ids = self.rows.qidx_base.to_numpy(), self.rows.source.to_numpy(), self.rows.id.to_numpy()
        ll, cos, miss = C.lookup(C.read_scores(Q.FFL_CV, np.unique(qb)), qb, src, ids)
        g = derive_ffl(self.q, self.pub, self.gen, ll, cos)
        sw = pq.read_table(str(Q.INPUT).format(k=k), columns=["qidx"] + Q.FFLF)
        if inst is not None:
            sw = sw.take(pa.array(self.rows.pos.to_numpy()))
        rows_ok = bool(np.array_equal(sw["qidx"].to_numpy(), self.q))
        eq = {c: bool(C.same_bits(g[:, j], sw[c].to_numpy(zero_copy_only=False).astype(np.float32))) for j, c in enumerate(Q.FFLF)}
        del sw
        rep["G_FFL"] = {"ffl24_rows_without_score": int(miss), "rows_equal_s5_table": rows_ok, "columns_equal": int(sum(eq.values())),
                        "of": len(eq), "differing": [c for c, v in eq.items() if not v]}
        rep["G_FFL"]["pass"] = bool(miss == 0 and rows_ok and all(eq.values()))
        add_ffl(self.B, {"L": g})


def seen_add_ffl(SF, rep):
    """ffwdl of the A_np^seen rows: L = P_seen + (FF-L24 - P) (s2_build.SeenFold's rule, verbatim, on the FragForward family), Lu = the
    unseen FF-L24 score; G-s5."""
    qb, src, ids = SF.rows.qidx_base.to_numpy(), SF.rows.source.to_numpy(), SF.rows.id.to_numpy()
    bases = np.unique(qb)
    lp, cp, mp = C.lookup(C.read_scores(C.PROD["ffwd"], bases), qb, src, ids)
    ln, cn, mn = C.lookup(C.read_scores(Q.FFL_CV, bases), qb, src, ids)
    sll, sc = SF.raw["P"]["ffwd"]

    def rule(pl, pc, nl, ncos):   # nm_build.SeenFold's N formula (s2_build.SeenFold's copy), verbatim
        dll = np.where(np.isfinite(pl) & np.isfinite(nl), nl - pl, 0.0)
        dc = np.where(np.isfinite(pc) & np.isfinite(ncos), ncos - pc, 0.0)
        return np.where(np.isfinite(sll), sll + dll, sll), np.where(np.isfinite(sc), np.clip(sc + dc, 0.0, 1.0), sc)
    idl, idc = rule(lp, cp, lp, cp)
    # FFADD appendix B supplement G-s5 (main-session ruling, 2026-12-07, before any S_g5 rank): the rule clips cos to [0, 1] by design,
    # and FragForward's stored seen cos exceeds 1 on a few rows (runs/probes/m1/scores/ffwd_new_f0.parquet max 1.277), so the identity
    # with L := P is checked against the rule's own clip of P_seen; the rows whose P_seen cos lies outside [0, 1] are counted and listed
    sc_rule = np.where(np.isfinite(sc), np.clip(sc, 0.0, 1.0), sc)
    oor = np.isfinite(sc) & ((sc < 0.0) | (sc > 1.0))
    gs = {"unseen_pair_missing": [int(mp), int(mn)], "identity_L_eq_P_ll": bool(np.array_equal(idl, sll, equal_nan=True)),
          "identity_L_eq_P_cos": bool(np.array_equal(idc, sc_rule, equal_nan=True)),
          "identity_L_eq_P_cos_unclipped (report)": bool(np.array_equal(idc, sc, equal_nan=True)),
          "P_seen_cos_outside_0_1_rows": int(oor.sum()),
          "P_seen_cos_outside_0_1_keys": [f"{a}|{b}|{c}" for a, b, c in zip(qb[oor], src[oor], ids[oor])][:100],
          "nonfinite_pattern_FFL24_equals_P_unseen": bool(np.array_equal(np.isfinite(ln), np.isfinite(lp)))}
    gs["pass"] = bool(mp == 0 and mn == 0 and gs["identity_L_eq_P_ll"] and gs["identity_L_eq_P_cos"])
    rep["G_s5"] = gs
    lsl, lsc = rule(lp, cp, ln, cn)
    add_ffl(SF.B, {"L": derive_ffl(SF.q, SF.pub, SF.gen, lsl, lsc), "Lu": derive_ffl(SF.q, SF.pub, SF.gen, ln, cn)})


def cs_add_ffl(CS, rep, smoke=False):
    """ffwdl of a C_strict fold: nm_build.cstrict_raw (UPBAG's merge rule) with the FF-L24 run and the FF-L24 residual run; gate r3-ffl.
    A smoke run before gate rffl exists takes the production FF residual run as a stand-in for the residual rows (code path only)."""
    rows = CS.rows
    g3 = B.gen3_keys(np.unique(rows.qidx_base.to_numpy()))
    if smoke and not Q.FFL_RESIDUAL_RECORD.is_file():
        res_run = Q.FF_PROD_RESIDUAL
        rep["smoke_ffl_residual_stand_in"] = str(res_run)
    else:
        res_run = residual_ffl()
    ll, cos, info = B.cstrict_raw(rows, Q.FFL_CV, res_run, g3)
    pll = CS.raw["P"]["ffwd"][0]
    r3 = {**info, "nan_positions_equal_P": bool(np.array_equal(np.isnan(ll), np.isnan(pll))),
          "neginf_positions_equal_P": bool(np.array_equal(np.isneginf(ll), np.isneginf(pll)))}
    r3["pass"] = bool(info["rows_without_score_row"] == 0 and r3["nan_positions_equal_P"] and r3["neginf_positions_equal_P"])
    rep["G_r3_ffl"] = r3
    add_ffl(CS.B, {"L": derive_ffl(CS.q, CS.pub, CS.gen, ll, cos)})


def build_fold(k, smoke=False, sg_only=False, trees_only=False):
    if (sg_only or trees_only) and not smoke:
        raise SystemExit("--sg-only / --trees-only are for smoke runs only")
    out_dir = (SCRATCH / ("smoke_trees" if trees_only else ("smoke_sg" if sg_only else "smoke"))) if smoke else Q.BUILD
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke and (out_dir / f"build_f{k}.json").is_file():
        raise SystemExit(f"fold {k}: build record exists (one build per fold)")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    if not smoke and not Q.appendix_b_pins(Path(__file__), Q.HERE / "read_s5.py", Q.HERE / "g5c.py"):
        raise SystemExit("appendix B does not carry this build's / the reader's sha256")
    if not (SB.l24_scores_ok() and l768_ok() and ffl_run_ok() and inputs_ok(k)):
        raise SystemExit("S_g's G-b records / L24 archive, the L768 run / residual run, the FF-L24 run or S_g5's input table of this fold "
                         "do not match their records")
    t0 = time.monotonic()
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    groups = list(S4) + ([] if sg_only else list(S55))
    if trees_only:      # smoke while the GPU lock is held elsewhere: tree groups only, gates up to G-d / r3 / G-s, no construction
        groups = [g for g in groups if C.GROUPS[g][0] == "tree"]
    construct = not trees_only
    rep = {"fold": k, "registration_prefix_sha256": Q.REG_PREFIX_SHA, "registration_sha256_now": Q.sha256(Q.REG), "smoke": smoke,
           "sg_only": sg_only, "trees_only": trees_only, "groups": groups, "threads": MAX_THREADS, "pid": os.getpid(), "code_sha256": code_sha(),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "inputs": {"table_sha256": json.loads((Q.GATES / f"inputs5_f{k}.json").read_text())["table_sha256"]},
           "l768_run_sha256": json.loads((Q.Q4.L768_CV / "coverage.json").read_text())["scores_sha256"],
           "ffl24_run_sha256": json.loads((Q.FFL_CV / "coverage.json").read_text())["scores_sha256"]}
    if not (sg_only or trees_only):
        gc = gate_c5(k)
        rep["G_c5_fold"] = gc
        if not gc["pass"]:
            Q.write_json(out_dir / f"c_failed_f{k}.json", rep)
            raise SystemExit(f"fold {k}: gate G-c5 failed; no prediction was made")

    def fail(name):
        Q.write_json(out_dir / f"d_failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: {name} failed (see {out_dir / f'd_failed_f{k}.json'}); no S_g5 rank of this part was made")

    def ranks(preds, q, veto, ranker, plan_sg, plan_s5, inst, part, extra=None, fill=False):
        """S_g's constructions -> gate G-a' against S_g's archive; only then S_g5's; the part's table."""
        cons = C.build_constructions(preds, q, veto, ranker, plan_sg, log_tag=f"fold {k} {part} S_g")
        prep = rep[{"main": "main", "cs": "cstrict", "seen": "seen"}[part]]
        prep["G_a"] = BS4.compare_sg(SB.ranks_frame(cons, inst, k, extra=extra, fill=fill), part, k, extra=tuple(extra or ()))
        log(f"fold {k}: G-a' {part} {prep['G_a']['pass']} {prep['G_a']['columns']}")
        if not prep["G_a"]["pass"]:
            fail(f"gate G-a' ({part})")
        if not sg_only:
            cons.update(C.build_constructions(preds, q, veto, ranker, plan_s5, log_tag=f"fold {k} {part} S_g5"))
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
    F = Fold5(k, res, inst=inst, rep=mrep)
    log(f"fold {k}: main rows {len(F.q):,} (rss {B.rss_gb():.1f} GB); G-L {mrep['G_L']['pass']}; G-L768 {mrep['G_L768']['pass']}; "
        f"G-FFL {mrep['G_FFL']['pass']}")
    if not (mrep["G_L"]["pass"] and mrep["G_L768"]["pass"] and mrep["G_FFL"]["pass"]):
        fail("gate G-L / G-L768 / G-FFL")
    preds = predict_all5(F, need, {}, "main")
    pos = F.rows.pos.to_numpy()
    gd = BS4.gd_check(preds, groups, k, pos, len(F.q), smoke)
    mrep["G_d"] = gd
    mrep["G_d_pass"] = bool(all(v["bit_equal"] for v in gd.values()))
    log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal")
    if not mrep["G_d_pass"]:
        fail("gate G-d")
    mrep["G_d_power_rows_where_S5_oof_differs_from_S_g"] = {f"{g}_s{s}": int((preds[(g, s, "L_off")] != preds[(REF5[g], s, "L_off")]).sum())
                                                            for g in S55 if g in groups for s in range(3)}
    mrep["rows"] = int(len(F.q))
    mrep["template_pos_whole_fold"] = bool(np.array_equal(pos, np.arange(len(F.q))))
    if construct:
        rk = F.ranker(listed)
        mrep["instances"] = int(len(rk.inst))
        ranks(preds, F.q, F.veto, rk, PLAN_SG, PLAN_S5, rk.inst, "main")
    del preds, F
    C.free_models(k)
    # ---- C_strict true lists
    crep = {}
    rep["cstrict"] = crep
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    SB.cs_add_l(CS, crep)
    BS4.cs_add_768(CS, crep, smoke=smoke)
    cs_add_ffl(CS, crep, smoke=smoke)
    log(f"fold {k}: C_strict rows {len(CS.q):,}; r3 {crep['G_r_r3']['pass']}; r3-768 {crep['G_r3_768']['pass']}; r3-ffl {crep['G_r3_ffl']['pass']}; "
        f"P merge rule {crep['P_merge_rule_all_families']}")
    if not (crep["G_r_r3"]["pass"] and crep["G_r3_768"]["pass"] and crep["G_r3_ffl"]["pass"] and crep["P_merge_rule_all_families"]):
        fail("C_strict gate r3 / r3-768 / r3-ffl / P merge rule")
    cp = predict_all5(CS, need, {}, "cstrict")
    crep["rows"] = int(len(CS.q))
    if construct:
        ranks(cp, CS.q, CS.veto, CS.ranker(), PLAN_SG, PLAN_S5, CS.inst, "cs", extra={"high_branch": CS.high}, fill=True)
    del CS, cp
    C.free_models(k)
    # ---- A_np^seen rows
    srep = {}
    rep["seen"] = srep
    SF = SB.SeenFold(k, res, guard, rep=srep)
    BS4.seen_add_768(SF, srep)
    seen_add_ffl(SF, srep)
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}; G-s4 {srep['G_s4']['pass']}; G-s5 {srep['G_s5']['pass']}")
    if not (srep["G_s"]["pass"] and srep["G_s4"]["pass"] and srep["G_s5"]["pass"]):
        fail("gate G-s / G-s4 / G-s5")
    sp = predict_all5(SF, {"L_on": groups, "Lu_on": groups}, {}, "seen")
    if construct:
        ranks(sp, SF.q, SF.veto, SF.ranker(), SEEN_SG, SEEN_S5, np.unique(SF.q), "seen")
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
    src = Q.BUILD
    rep = {"gates": "G-a', G-c5, G-d, G-L, G-L768, G-FFL, r3, r3-768, r3-ffl, G-s, G-s4, G-s5, rebuild, tables",
           "registration_prefix_sha256": Q.REG_PREFIX_SHA, "build_dir": str(src), "code_sha256": code_sha(), "parts": {}}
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
        pr["s5_columns_present"] = all(f"rank_{x}" in mine.columns for x in S5_COLS[part])
        pr["pass"] = bool(not dup and pr["same_instance_set"] and len(mine) == N_INST[part] and pr["s5_columns_present"]
                          and all(v[0] == v[1] == N_INST[part] for v in pr["columns"].values()))
        ok = ok and pr["pass"]
        rep["parts"][part] = pr
    rep["G_a_pass"] = bool(ok and len(folds) == 5)
    sub, gd_n, gd_e = {}, 0, 0
    for k in folds:
        b = json.loads((src / f"build_f{k}.json").read_text())
        gd = b["main"]["G_d"]
        gd_n += len(gd)
        gd_e += sum(v["bit_equal"] for v in gd.values())
        tables_now = {f"ranks_{p}_f{k}.parquet": Q.sha256(src / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
        sub[k] = {"G_L": b["main"]["G_L"]["pass"], "G_L768": b["main"]["G_L768"]["pass"], "G_FFL": b["main"]["G_FFL"]["pass"],
                  "G_d": [int(sum(v["bit_equal"] for v in gd.values())), len(gd)],
                  "G_a_main": b["main"]["G_a"]["pass"], "G_a_cs": b["cstrict"]["G_a"]["pass"], "G_a_seen": b["seen"]["G_a"]["pass"],
                  "r3": b["cstrict"]["G_r_r3"]["pass"], "r3_768": b["cstrict"]["G_r3_768"]["pass"], "r3_ffl": b["cstrict"]["G_r3_ffl"]["pass"],
                  "P_merge_rule": b["cstrict"]["P_merge_rule_all_families"],
                  "G_s": b["seen"]["G_s"]["pass"], "G_s4": b["seen"]["G_s4"]["pass"], "G_s5": b["seen"]["G_s5"]["pass"],
                  "G_c5_fold": b["G_c5_fold"]["pass"],
                  "rebuild": bool(b["main"]["P_rebuild_equal_dump"] and b["main"]["pop_off_rebuild_equal_dump"] and b["cstrict"]["P_rebuild_equal_dump"]
                                  and b["cstrict"]["pop_off_rebuild_equal_dump"] and b["seen"]["whole_instances"]
                                  and b["seen"]["pop_off_rebuild_equal_dump"] and b["seen"]["dump_rows_match"]),
                  "smoke": b["smoke"], "sg_only": b["sg_only"], "tables_unchanged_since_build": tables_now == b["tables_sha256"],
                  "tables_sha256": b["tables_sha256"], "code_sha256": b["code_sha256"], "minutes": b.get("minutes"),
                  "G_d_power": b["main"].get("G_d_power_rows_where_S5_oof_differs_from_S_g")}
    rep["folds"] = sub
    rep["G_d"] = {"bit_equal": [int(gd_e), int(gd_n)], "pass": bool(gd_e == gd_n == 120)}
    keys = ("G_L", "G_L768", "G_FFL", "G_a_main", "G_a_cs", "G_a_seen", "r3", "r3_768", "r3_ffl", "P_merge_rule", "G_s", "G_s4", "G_s5",
            "G_c5_fold", "rebuild", "tables_unchanged_since_build")
    rep["per_fold_pass"] = bool(len(sub) == 5 and all(all(v[x] for x in keys) and not v["smoke"] and not v["sg_only"] for v in sub.values()))
    rep["code_same_in_every_fold"] = bool(len({json.dumps(v["code_sha256"], sort_keys=True) for v in sub.values()}) == 1)
    gc = gate_c5(None)
    rep["G_c5"] = gc
    rep["pass"] = bool(rep["G_a_pass"] and rep["G_d"]["pass"] and rep["per_fold_pass"] and gc["pass"] and rep["code_same_in_every_fold"])
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Q.write_json(Q.GATES / "build_gates.json", rep)
    log("G-a' " + json.dumps({p: [v["pass"], v["columns"]] for p, v in rep["parts"].items()}))
    log(f"G-d {rep['G_d']}; per-fold {rep['per_fold_pass']}; G-c5 {gc['pass']} -> {'PASS' if rep['pass'] else 'FAIL'}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "gates"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sg-only", action="store_true")
    ap.add_argument("--trees-only", action="store_true")
    args = ap.parse_args()
    if args.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        build_fold(args.fold, smoke=args.smoke, sg_only=args.sg_only, trees_only=args.trees_only)
    else:
        gates()


if __name__ == "__main__":
    main()
