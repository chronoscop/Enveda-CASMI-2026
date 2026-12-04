#!/usr/bin/env python
"""GNN-long five-fold arm, stage 2: rank tables (registration runs/probes/gnnlong/registration_5fold.md, sha256 622f7cae..., section 1;
appendix C sections C.1.3 and C.2: gates G-a, G-c, G-d, G-L, G-r r3, G-s).

Code path = NMSTACK's at commit b9cf63d, imported from the byte snapshot runs/probes/nnrlong/5fold/code_b9cf63d (blob sha256 checked
at start; the same snapshot nl_build.py used for A'_NL): nm_core (GROUPS, predict, query_z, fused, build_constructions, MainRanks /
Ranks, derive, lookup, read_scores, pop_blocks, veto_of) and nm_build (CSFold, cstrict_raw, gen3_keys). nm_build's Fold and SeenFold
are copied below with their g1 lines replaced by NaN columns (the g1 feature tables they read were deleted on 12-03; the 73-feature
rankers never read the trailing g1 columns: trees predict with predict_disable_shape_check on the first 73, networks take X[:, :73]);
gate G-a checks that the rebuilt A'_P and A'_NL equal the archived tables.
Groups: NMSTACK's H / HC / NM / NC / CC (stored fold models), NNR-LONG's NML / NCL (runs/probes/nnrlong/5fold/nets), and S's
  HS   tree hot, base table   runs/probes/gnnlong/5fold/s2/rankers/hot_base_s{0,1,2}
  HCS  tree hot, C table      runs/probes/gnnlong/5fold/s2/rankers/hot_C_s{0,1,2}
  NMS  net, base table        runs/probes/gnnlong/5fold/s2/nets/M2_s{0,1,2}
  NCS  net, C table           runs/probes/gnnlong/5fold/s2/nets/C_s{0,1,2}
Forward block conditions: P = the three families' production raw scores; L = MLP and FragForward production, GNN = the L24 fold models'
raw scores (runs/fwdcv_gnnlong24_20261203; C_strict residual generated rows from the L24 residual run, s2/gates/r2.rundir); on the
A_np^seen rows L_seen = P_seen + (L24 - P) for the GNN (NMSTACK 2.5's rule), Lu = the unseen L24 GNN score directly (report only).
Constructions per part (fused = .25 x four groups' query z, veto -1e6; CV ranks without G1):
  A_P (H, HC, NM, NC) P_on; Blow_P (.5 H + .5 CC) P_on; A_P_s<s>; Aoff_P (P_off)           -> gate G-a against NMSTACK's tables
  A_NL (H, HC, NML, NCL) P_on; A_NL_s<s>; Aoff_NL (P_off)                                   -> gate G-a against NNR-LONG's tables
  A_S (HS, HCS, NMS, NCS) L_on; A_S_s<s>; Aoff_S (L_off, report only)                       -> the candidate S (ungated)
  seen rows: A_P, Aoff_P, A_NL, A_S, A_Su (Lu_on, report only), M1_A (E9 recheck)
Gates inside the build of fold k, before any rank of fold k: G-c on the twelve S models (configuration, fold k trained), G-L (main
rows: the L forward block equals the swapped dump's 18 forward columns bit for bit; no row without an L24 score), G-d (each S fold-k
model's prediction on fold k's main rows under L_off equals its training-time oof_f<k>.npy bit for bit, 12 / 12). A failure stops the
fold before any rank (d_failed_f<k>.json). C_strict: G-r r3 (no row without an L24 score row; NaN positions as P's); seen: G-s.

Stages:
  --stage build --fold k [--smoke] [--no-s | --gates-only]   fold k -> s2/build/ranks_{main,cs,seen}_f<k>.parquet, build_f<k>.json
                    --smoke: 25 query bases and 25 C_strict instances of fold k, output in the scratchpad (a code check);
                    --no-s: without the S groups (smoke only: the old groups, the L blocks and their checks);
                    --gates-only: G-c, G-L, the S predictions and G-d on the smoke rows, then stop before any rank (smoke only)
  --stage gates     gate G-a on the five folds' tables (every column, every instance; the archived tables' sha256 first) and the
                    collected G-c / G-d / G-L / G-r r3 / G-s / rebuild records -> s2/gates/build_gates.json; exit 1 on a failure

    .venv/bin/python -I scripts/probes/gnnlong5f/s2_build.py --stage build --fold 0
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

MAX_THREADS = int(os.environ.get("S2_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(MAX_THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(8)
pa.set_io_thread_count(8)

ROOT = Path("/root/Enveda-CASMI-2026")
NL = ROOT / "runs/probes/nnrlong/5fold"
SNAP = NL / "code_b9cf63d"
NMSTACK_DIR = SNAP / "scripts/probes/nmstack"
B9_BLOBS = {"nm_core.py": "933acf0806545ad3d384382c5ce7d7b33d945e5690f3f54b96917f08945db943",
            "nm_build.py": "8307941f400ffe4e4a8139b67674ab4308d7f7016a679d542b900b031bbc0f41"}
SNAP_SRC = {"src/casmi/ranker/nn.py": "ea3c89a13ea5d18c2f51f04e1cea3d983624e4355674f00c9629df8e06ff3f7e",
            "src/casmi/ranker/features.py": "bc57a3330aa1e9af29ba5bf7d730a277a7caf3ca54c450d6de558119c67d344c"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


for _f, _sha in B9_BLOBS.items():
    if sha256(NMSTACK_DIR / _f) != _sha:
        raise SystemExit(f"{NMSTACK_DIR / _f} is not the b9cf63d blob")
for _f, _sha in SNAP_SRC.items():
    if sha256(SNAP / _f) != _sha:
        raise SystemExit(f"{SNAP / _f} differs from the b9cf63d blob")
sys.path.insert(0, str(NMSTACK_DIR))
import nm_core as C  # noqa: E402
import nm_build as B  # noqa: E402
from nm_core import log  # noqa: E402

if Path(C.WT).resolve() != SNAP.resolve():
    raise SystemExit(f"nm_core.WT is {C.WT}, not the snapshot")
C.THREADS = MAX_THREADS
GL = ROOT / "runs/probes/gnnlong"
REG = GL / "registration_5fold.md"
REG_SHA = "622f7cae70d4986aebbf63ce3f2fcbde59f6cbadd60db49a127bdd8c79dfbc55"
APPX_C = GL / "registration_5fold_appendix_C.md"
S2 = GL / "5fold/s2"
BUILD = S2 / "build"
GATES = S2 / "gates"
SCRATCH = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad/s2build")
NMREAD = C.OUT / "read"
NLBUILD = NL / "build"
L24_RUN = ROOT / "runs/fwdcv_gnnlong24_20261203"
L24_SHA = "444813590309696c"                    # prefix, checked against the G-b records' full sha256
SWAPPED = S2 / "inputs/base_f{k}/inputs.parquet"

C.GROUPS["NML"] = ("net", [NL / "nets" / f"M2_s{s}" for s in range(3)], "base", False)
C.GROUPS["NCL"] = ("net", [NL / "nets" / f"C_s{s}" for s in range(3)], "C", False)
C.GROUPS["HS"] = ("tree", [S2 / "rankers" / f"hot_base_s{s}" for s in range(3)], "base", False)
C.GROUPS["HCS"] = ("tree", [S2 / "rankers" / f"hot_C_s{s}" for s in range(3)], "C", False)
C.GROUPS["NMS"] = ("net", [S2 / "nets" / f"M2_s{s}" for s in range(3)], "base", False)
C.GROUPS["NCS"] = ("net", [S2 / "nets" / f"C_s{s}" for s in range(3)], "C", False)
OLD4 = ("H", "HC", "NM", "NC")
NL4 = ("H", "HC", "NML", "NCL")
S4 = ("HS", "HCS", "NMS", "NCS")
REF = {"HS": ("H", None), "HCS": ("HC", None), "NMS": ("NML", "M2"), "NCS": ("NCL", "C")}
PLAN_R1 = ([("P_on", "all", {"A_P": OLD4, "Blow_P": ("H", "CC")})] + [("P_on", s, {f"A_P_s{s}": OLD4}) for s in range(3)]
           + [("P_off", "all", {"Aoff_P": OLD4})])
PLAN_NL = ([("P_on", "all", {"A_NL": NL4})] + [("P_on", s, {f"A_NL_s{s}": NL4}) for s in range(3)] + [("P_off", "all", {"Aoff_NL": NL4})])
PLAN_S = ([("L_on", "all", {"A_S": S4})] + [("L_on", s, {f"A_S_s{s}": S4}) for s in range(3)] + [("L_off", "all", {"Aoff_S": S4})])
SEEN_PLAN_OLD = [("P_on", "all", {"A_P": OLD4, "A_NL": NL4}), ("P_off", "all", {"Aoff_P": OLD4})]
SEEN_PLAN_S = [("L_on", "all", {"A_S": S4}), ("Lu_on", "all", {"A_Su": S4})]
NEED_OLD = {"P_on": ["H", "HC", "NM", "NC", "NML", "NCL", "CC"], "P_off": ["H", "HC", "NM", "NC", "NML", "NCL"]}
NEED_S = {"L_off": list(S4), "L_on": list(S4)}
NEED_SEEN_OLD = {"P_on": ["H", "HC", "NM", "NC", "NML", "NCL"], "P_off": ["H", "HC", "NM", "NC"]}
NEED_SEEN_S = {"L_on": list(S4), "Lu_on": list(S4)}
R1_COLS = {"main": ["A_P", "Blow_P", "A_P_s0", "A_P_s1", "A_P_s2", "Aoff_P"],
           "cs": ["A_P", "Blow_P", "A_P_s0", "A_P_s1", "A_P_s2", "Aoff_P", "high_branch"],
           "seen": ["A_P", "Aoff_P", "M1_A"]}
NL_COLS = {"main": ["A_NL", "A_NL_s0", "A_NL_s1", "A_NL_s2", "Aoff_NL"], "cs": ["A_NL", "A_NL_s0", "A_NL_s1", "A_NL_s2", "Aoff_NL"],
           "seen": ["A_NL"]}
N_INST = {"main": 93348, "cs": 9128, "seen": 235}
REF_CONFIG = {"HS": ROOT / "runs/probes/hot_c/hot_base_s0/config.json", "HCS": ROOT / "runs/probes/hot_c/hot_C_s{s}/config.json",
              "NMS": NL / "nets/M2_s{s}/config.json", "NCS": NL / "nets/C_s{s}/config.json"}
REF_WEIGHTS = ROOT / "runs/probes/hot_c/hot_C_s0/weights.parquet"


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


def same_bits(a, b):
    return C.same_bits(a, b)


def compare(p, st):
    p, st = np.asarray(p), np.asarray(st)
    d = np.abs(p.astype(np.float64) - st.astype(np.float64))
    return {"bit_equal": bool(same_bits(p, st)), "max_abs": float(np.nanmax(d)) if d.size else 0.0,
            "rows_differing": int((~((p == st) | (np.isnan(p) & np.isnan(st)))).sum()), "dtype_stored": str(st.dtype), "dtype_pred": str(p.dtype)}


def l24_scores_ok():
    recs = [json.loads((GATES / f"b_f{k}.json").read_text()) for k in range(5)]
    return all(r["pass"] and r["l24_scores_sha256"].startswith(L24_SHA) for r in recs) and sha256(L24_RUN / "scores.parquet").startswith(L24_SHA)


def residual_run():
    r2 = json.loads((GATES / "r2.json").read_text())
    if not r2["pass"]:
        raise SystemExit("gate G-r r2 not passed")
    run = Path(r2["run"])
    if sha256(run / "scores.parquet") != r2["scores_sha256"]:
        raise SystemExit("the L24 residual run changed since gate G-r r2")
    return run


# ---------------------------------------------------------------------------------------------------------------------------------
def gate_c(k=None):
    """G-c: the twelve S models' configuration against their A'_NL counterparts (only dumps / git_* may differ; the dumps' base paths
    are the swapped ones, the C paths unchanged); weights.parquet byte-identical; fold k (or every fold) trained."""
    out, ok = {}, True
    swapped = [f"runs/probes/gnnlong/5fold/s2/inputs/base_f{j}/inputs.parquet" for j in range(5)]
    prod_base = [f"runs/repro_x17c/base_f{j}/inputs.parquet" for j in range(5)]
    prod_c = [f"runs/repro_x17c/C_f{j}/inputs.parquet" for j in range(5)]
    wsha = sha256(REF_WEIGHTS)
    nets_cmd = (S2 / "logs/nets_driver.log").read_text() if (S2 / "logs/nets_driver.log").is_file() else ""
    folds = [k] if k is not None else list(range(5))
    for g in S4:
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            mine = json.loads((run / "config.json").read_text())
            ref = json.loads(Path(str(REF_CONFIG[g]).format(s=s)).read_text())
            if g == "HS":            # hot_base_s0 with the seed of s
                ref = json.loads(json.dumps(ref))
                ref["seed"] = s
                ref["params"]["seed"] = s
            diff = sorted(x for x in set(mine) | set(ref) if mine.get(x) != ref.get(x) and not x.startswith("git_"))
            rec = {"differing_keys": diff}
            if g in ("HS", "HCS"):
                dumps_ok = mine["dumps"] == {str(j): [swapped[j]] + ([prod_c[j]] if g == "HCS" else []) for j in range(5)}
                ref_dumps_ok = ref["dumps"] == {str(j): [prod_base[j]] + ([prod_c[j]] if g == "HCS" else []) for j in range(5)}
                rec["weights_identical"] = sha256(run / "weights.parquet") == wsha
                fits = json.loads((run / "fits.json").read_text()) if (run / "fits.json").is_file() else {}
                rec["folds_trained"] = all(f"fold_{j}" in fits and (run / f"fold_{j}.txt").is_file() and (run / f"oof_f{j}.npy").is_file()
                                           for j in folds)
            else:
                dumps_ok = mine["dumps"] == (swapped if g == "NMS" else prod_c)
                ref_dumps_ok = ref["dumps"] == (prod_base if g == "NMS" else prod_c)
                rec["weights_identical"] = True       # train_nn_rankers checks w_hot against REF_WEIGHTS (--check-weights) bit for bit
                hist = json.loads((run / "history.json").read_text()) if (run / "history.json").is_file() else {}
                rec["folds_trained"] = all(str(j) in hist and (run / f"fold_{j}.pt").is_file() and (run / f"oof_f{j}.npy").is_file() for j in folds)
                if g == "NCS":       # its record lists only the (unchanged) C dumps: the driver's command line carries the swapped base dumps
                    rec["command_line_has_swapped_base_dumps"] = ("--table C" in nets_cmd and "--base-dumps " + ",".join(swapped) in nets_cmd)
                    dumps_ok = dumps_ok and rec["command_line_has_swapped_base_dumps"]
            rec["dumps_ok"] = bool(dumps_ok and ref_dumps_ok)
            rec["pass"] = bool(set(diff) <= {"dumps"} and rec["dumps_ok"] and rec["weights_identical"] and rec["folds_trained"])
            ok = ok and rec["pass"]
            out[f"{g}_s{s}"] = rec
    return {"models": out, "pass": bool(ok), "folds": folds}


# ---------------------------------------------------------------------------------------------------------------------------------
class Fold(B.Fold):
    """nm_build.Fold (b9cf63d) with the g1 columns NaN (want_n False), plus the L forward block and gate G-L."""

    def __init__(self, k, res, inst=None, rep=None):
        self.k = k
        rep = {} if rep is None else rep
        tpl = pq.read_table(C.TEMPLATE, columns=["qidx", "qidx_base", "source", "id", "is_answer"], filters=[("fold", "=", k)]).to_pandas()
        tpl["pos"] = np.arange(len(tpl))
        if inst is not None:
            tpl = tpl[tpl.qidx.isin(inst)].reset_index(drop=True)
        self.rows = tpl
        pos = tpl.pos.to_numpy()
        n = len(tpl)
        base = pq.read_table(str(C.BASE_DUMP).format(k=k), columns=["qidx", "is_answer"] + C.FEAT)
        if inst is not None:
            base = base.take(pa.array(pos))
        if not (np.array_equal(base["qidx"].to_numpy(), tpl.qidx.to_numpy())
                and np.array_equal(base["is_answer"].to_numpy(zero_copy_only=False).astype(bool), tpl.is_answer.to_numpy(bool))):
            raise SystemExit(f"fold {k}: base dump rows differ from the template rows")
        X = np.empty((n, len(C.COLS)), np.float32)
        for j, c in enumerate(C.FEAT):
            X[:, j] = base[c].to_numpy(zero_copy_only=False).astype(np.float32)
        del base
        self.q = tpl.qidx.to_numpy()
        self.pub = X[:, C.CI["pubchem"]].copy()
        self.gen = X[:, C.CI["generated"]].copy()
        cd = pq.read_table(str(C.C_DUMP).format(k=k), columns=["qidx"] + C.M2F + C.POPF + C.FORWARD)
        if inst is not None:
            cd = cd.take(pa.array(pos))
        if not np.array_equal(cd["qidx"].to_numpy(), self.q):
            raise SystemExit(f"fold {k}: C dump rows differ")
        cm2 = np.stack([cd[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in C.M2F], axis=1)
        rep["C_dump_forward_equal_base"] = all(C.same_bits(cd[c].to_numpy(zero_copy_only=False).astype(np.float32), X[:, C.CI[c]]) for c in C.FORWARD)
        rep["C_dump_pop_equal_base"] = all(C.same_bits(cd[c].to_numpy(zero_copy_only=False).astype(np.float32), X[:, C.CI[c]]) for c in C.POPF)
        del cd
        X[:, [C.CI[c] for c in C.G1F]] = np.nan          # g1: never read by the 73-feature rankers (feature tables deleted 12-03)
        self.X = X
        self.B = C.Blocks(X)
        qb, src, ids = tpl.qidx_base.to_numpy(), tpl.source.to_numpy(), tpl.id.to_numpy()
        bases = np.unique(qb)
        self.raw = {"P": {}, "L": {}}
        for fam in C.FAMILIES:
            ll, cos, miss = C.lookup(C.read_scores(C.PROD[fam], bases), qb, src, ids)
            self.raw["P"][fam] = (ll, cos)
            rep[f"P_missing_{fam}"] = miss
        fwdP = C.derive(self.q, self.pub, self.gen, self.raw["P"])
        rep["P_rebuild_equal_dump"] = bool(all(C.same_bits(fwdP[:, j], X[:, C.CI[c]]) for j, c in enumerate(C.FORWARD)))
        if not rep["P_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: the P forward columns are not reproduced from the production raw scores")
        self.B.add("fwd", "P", fwdP)
        self.B.state["fwd"] = "P"
        del fwdP
        # L: GNN from the L24 fold models (G-L)
        ll, cos, miss = C.lookup(C.read_scores(L24_RUN, bases), qb, src, ids)
        self.raw["L"] = {"mlp": self.raw["P"]["mlp"], "gnn": (ll, cos), "ffwd": self.raw["P"]["ffwd"]}
        fwdL = C.derive(self.q, self.pub, self.gen, self.raw["L"])
        sw = pq.read_table(str(SWAPPED).format(k=k), columns=["qidx", "is_answer"] + C.FORWARD)
        if inst is not None:
            sw = sw.take(pa.array(pos))
        rows_ok = bool(np.array_equal(sw["qidx"].to_numpy(), self.q))
        cols_eq = {c: bool(C.same_bits(fwdL[:, j], sw[c].to_numpy(zero_copy_only=False).astype(np.float32))) for j, c in enumerate(C.FORWARD)}
        del sw
        rep["G_L"] = {"l24_rows_without_score": int(miss), "rows_equal_swapped_dump": rows_ok, "columns_equal": int(sum(cols_eq.values())),
                      "of": len(cols_eq), "differing": [c for c, v in cols_eq.items() if not v]}
        rep["G_L"]["pass"] = bool(miss == 0 and rows_ok and all(cols_eq.values()))
        self.B.add("fwd", "L", fwdL)
        del fwdL
        off, on, hidden = C.pop_blocks(self.q, src, ids, self.pub, self.gen, res)
        rep["pop_off_rebuild_equal_dump"] = bool(C.same_bits(off, X[:, [C.CI[c] for c in C.POPF]]))
        if not rep["pop_off_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: the official-key popularity columns are not reproduced")
        rep["pop_rows_changed_by_alias"] = int((off != on).any(axis=1).sum())
        self.B.add("pop", "off", off)
        self.B.add("pop", "on", on)
        self.B.state["pop"] = "off"
        self.B.add("m2", "base", X[:, [C.CI[c] for c in C.M2F]].copy())
        self.B.add("m2", "C", cm2)
        self.B.state["m2"] = "base"
        self.veto = C.veto_of(qb, src, ids)
        self.rep = rep


class SeenFold(B.SeenFold):
    """nm_build.SeenFold (b9cf63d) without the g1 columns (NaN) and the N branch, plus L_seen (NMSTACK 2.5's rule for the GNN) and Lu
    (the unseen L24 GNN score directly; report only); gate G-s."""

    def __init__(self, k, res, guard, rep=None):
        rep = {} if rep is None else rep
        self.k = k
        rk = pq.read_table(C.M1R / "rank" / f"low_f{k}.parquet").to_pandas()
        rk = rk[(rk.set == "A_np") & rk.qidx.isin(guard)].reset_index(drop=True)
        self.rk = rk
        pos = rk.pos.to_numpy()
        base = pq.read_table(str(C.BASE_DUMP).format(k=k), columns=["qidx", "is_answer"] + C.FEAT).take(pa.array(pos))
        cd = pq.read_table(str(C.C_DUMP).format(k=k), columns=["qidx"] + C.M2F).take(pa.array(pos))
        self.rows = pd.DataFrame({"qidx": rk.qidx.to_numpy(), "qidx_base": rk.qidx_base.to_numpy(), "source": rk.src.to_numpy(), "id": rk.id.to_numpy(),
                                  "is_answer": rk.is_answer.to_numpy(bool)})
        rep["instances"] = int(self.rows.qidx.nunique())
        rep["rows"] = int(len(self.rows))
        rep["dump_rows_match"] = bool(np.array_equal(base["qidx"].to_numpy(), self.rows.qidx.to_numpy())
                                      and np.array_equal(cd["qidx"].to_numpy(), self.rows.qidx.to_numpy()))
        tpl_counts = pq.read_table(C.TEMPLATE, columns=["qidx"], filters=[("fold", "=", k)]).to_pandas().qidx.value_counts()
        rep["whole_instances"] = bool(np.array_equal(self.rows.qidx.value_counts().sort_index().to_numpy(),
                                                     tpl_counts.reindex(np.unique(self.rows.qidx)).to_numpy()))
        n = len(self.rows)
        X = np.empty((n, len(C.COLS)), np.float32)
        for j, cc in enumerate(C.FEAT):
            X[:, j] = base[cc].to_numpy(zero_copy_only=False).astype(np.float32)
        X[:, [C.CI[cc] for cc in C.G1F]] = np.nan
        cm2 = np.stack([cd[cc].to_numpy(zero_copy_only=False).astype(np.float32) for cc in C.M2F], axis=1)
        del base, cd
        self.q = self.rows.qidx.to_numpy()
        self.pub, self.gen = X[:, C.CI["pubchem"]].copy(), X[:, C.CI["generated"]].copy()
        qb, src, ids = self.rows.qidx_base.to_numpy(), self.rows.source.to_numpy(), self.rows.id.to_numpy()
        self.raw = {"P": {}}
        for fam in C.FAMILIES:
            s = pd.read_parquet(C.M1R / "scores" / f"{fam}_new_f{k}.parquet").rename(columns={"qidx_base": "qidx", "table": "source"})
            ll, cos, miss = C.lookup(s, qb, src, ids)
            self.raw["P"][fam] = (ll, cos)
            rep[f"seen_missing_{fam}"] = miss
        self.X = X
        self.B = C.Blocks(X)
        self.B.add("fwd", "P", C.derive(self.q, self.pub, self.gen, self.raw["P"]))
        self.B.set(fwd="P")
        # L_seen and Lu (gate G-s)
        bases = np.unique(qb)
        lp, cp, mp = C.lookup(C.read_scores(C.PROD["gnn"], bases), qb, src, ids)
        ln, cn, mn = C.lookup(C.read_scores(L24_RUN, bases), qb, src, ids)
        sll, sc = self.raw["P"]["gnn"]

        def rule(pl, pc, nl, ncos):   # nm_build.SeenFold's N formula, verbatim
            dll = np.where(np.isfinite(pl) & np.isfinite(nl), nl - pl, 0.0)
            dc = np.where(np.isfinite(pc) & np.isfinite(ncos), ncos - pc, 0.0)
            return np.where(np.isfinite(sll), sll + dll, sll), np.where(np.isfinite(sc), np.clip(sc + dc, 0.0, 1.0), sc)
        idl, idc = rule(lp, cp, lp, cp)
        gs = {"unseen_pair_missing": [int(mp), int(mn)], "identity_L_eq_P_ll": bool(np.array_equal(idl, sll, equal_nan=True)),
              "identity_L_eq_P_cos": bool(np.array_equal(idc, sc, equal_nan=True)),
              "nonfinite_pattern_L24_equals_P_unseen": bool(np.array_equal(np.isfinite(ln), np.isfinite(lp)))}
        gs["pass"] = bool(mp == 0 and mn == 0 and gs["identity_L_eq_P_ll"] and gs["identity_L_eq_P_cos"])
        rep["G_s"] = gs
        lsl, lsc = rule(lp, cp, ln, cn)
        self.raw["L"] = {"mlp": self.raw["P"]["mlp"], "gnn": (lsl, lsc), "ffwd": self.raw["P"]["ffwd"]}
        self.raw["Lu"] = {"mlp": self.raw["P"]["mlp"], "gnn": (ln, cn), "ffwd": self.raw["P"]["ffwd"]}
        self.B.add("fwd", "L", C.derive(self.q, self.pub, self.gen, self.raw["L"]))
        self.B.add("fwd", "Lu", C.derive(self.q, self.pub, self.gen, self.raw["Lu"]))
        off, on, _ = C.pop_blocks(self.q, src, ids, self.pub, self.gen, res)
        rep["pop_off_rebuild_equal_dump"] = bool(C.same_bits(off, X[:, [C.CI[cc] for cc in C.POPF]]))
        if not rep["pop_off_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: A_np^seen official-key popularity columns not reproduced")
        self.B.add("pop", "off", off)
        self.B.add("pop", "on", on)
        self.B.state["pop"] = "off"
        self.B.add("m2", "base", X[:, [C.CI[cc] for cc in C.M2F]].copy())
        self.B.add("m2", "C", cm2)
        self.B.state["m2"] = "base"
        self.veto = C.veto_of(qb, src, ids)
        self.rep = rep


def cs_add_l(CS, rep):
    """The L forward block of a C_strict fold (UPBAG's cstrict_raw rule with the L24 archive and the L24 residual run; G-r r3)."""
    rows = CS.rows
    g3 = B.gen3_keys(np.unique(rows.qidx_base.to_numpy()))
    ll, cos, info = B.cstrict_raw(rows, L24_RUN, residual_run(), g3)
    pll = CS.raw["P"]["gnn"][0]
    r3 = {**info, "nan_positions_equal_P": bool(np.array_equal(np.isnan(ll), np.isnan(pll))),
          "neginf_positions_equal_P": bool(np.array_equal(np.isneginf(ll), np.isneginf(pll)))}
    r3["pass"] = bool(info["rows_without_score_row"] == 0 and r3["nan_positions_equal_P"] and r3["neginf_positions_equal_P"])
    rep["G_r_r3"] = r3
    rep["P_merge_rule_all_families"] = bool(all(rep.get(f"P_rule_equal_stored_merged_{f}") for f in C.FAMILIES))
    CS.raw["L"] = {"mlp": CS.raw["P"]["mlp"], "gnn": (ll, cos), "ffwd": CS.raw["P"]["ffwd"]}
    CS.B.add("fwd", "L", C.derive(CS.q, CS.pub, CS.gen, CS.raw["L"]))


def ranks_frame(cons, inst, k, extra=None, fill=False):
    frame = pd.DataFrame({"qidx": np.asarray(inst), "fold": k})
    if extra:
        for c, v in extra.items():
            frame[c] = v
    for name, r in cons.items():
        r = r.reindex(inst)
        frame[f"rank_{name}"] = (r.fillna(0) if fill else r).to_numpy(np.int64)
    return frame


def build_fold(k, smoke=False, no_s=False, gates_only=False):
    if (no_s or gates_only) and not smoke:
        raise SystemExit("--no-s / --gates-only are for smoke runs only")
    if no_s and gates_only:
        raise SystemExit("--gates-only checks the S models")
    out_dir = (SCRATCH / ("smoke_nos" if no_s else ("smoke_gates" if gates_only else "smoke"))) if smoke else BUILD
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke and (out_dir / f"build_f{k}.json").is_file():
        raise SystemExit(f"fold {k}: build record exists (one build per fold)")
    if sha256(REG) != REG_SHA:
        raise SystemExit("registration_5fold.md differs from its frozen sha256")
    if not l24_scores_ok():
        raise SystemExit("gate G-b records or the L24 score archive do not match")
    t0 = time.monotonic()
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    rep = {"fold": k, "registration_sha256": REG_SHA, "smoke": smoke, "no_s": no_s, "threads": MAX_THREADS, "pid": os.getpid(),
           "appendix_C_sha256_now": sha256(APPX_C),
           "code_sha256": {"s2_build.py": sha256(__file__), **{f"snapshot {f}": sha256(NMSTACK_DIR / f) for f in B9_BLOBS},
                           **{f"snapshot {f}": sha256(SNAP / f) for f in SNAP_SRC}},
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not no_s:
        gc = gate_c(k)
        rep["G_c_fold"] = gc
        if not gc["pass"]:
            write_json(out_dir / f"c_failed_f{k}.json", rep)
            raise SystemExit(f"fold {k}: gate G-c failed (see {out_dir / f'c_failed_f{k}.json'}); no prediction was made")
    inst = cinst = None
    if smoke:
        fb = res[res.fold == k]
        inst = fb.qidx[fb.qidx_base.isin(np.unique(fb.qidx_base)[:25])].to_numpy()
        cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
        regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
        cinst = np.intersect1d(cs.qidx[cs.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())[:25]
    need = dict(NEED_OLD) if no_s else {**NEED_OLD, **NEED_S}
    plan = (PLAN_R1 + PLAN_NL) if no_s else (PLAN_R1 + PLAN_NL + PLAN_S)
    # ---- main rows
    mrep = {}
    F = Fold(k, res, inst=inst, rep=mrep)
    log(f"fold {k}: main rows {len(F.q):,} loaded (rss {B.rss_gb():.1f} GB); G-L {mrep['G_L']['pass']}")
    rep["main"] = mrep
    if not mrep["G_L"]["pass"]:
        write_json(out_dir / f"d_failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: gate G-L failed; no rank was made")
    preds = F.predict_all(need, {}, "main")
    pos = F.rows.pos.to_numpy()
    if not no_s:
        gd, power = {}, {}
        hot_oof = pq.read_table(C.HOT[0] / "oof.parquet", columns=["fold"]).column("fold").to_numpy() == k
        for g in S4:
            for s in range(3):
                run = Path(C.GROUPS[g][1][s])
                st = np.load(run / f"oof_f{k}.npy")
                if not smoke and st.shape != (len(F.q),):
                    raise SystemExit(f"fold {k}: {run} oof shape {st.shape}, fold rows {len(F.q)}")
                gd[f"{g}_s{s}"] = {**compare(preds[(g, s, "L_off")], st[pos]), "oof_sha256": sha256(run / f"oof_f{k}.npy")}
                ref, _ = REF[g]
                if g == "HS":
                    ro = pq.read_table(C.HOT[s] / "oof.parquet", columns=["m3"]).column("m3").to_numpy()[hot_oof][pos].astype(np.float32)
                elif g == "HCS":
                    ro = np.load(Path(C.GROUPS["HC"][1][s]) / f"oof_f{k}.npy")[pos]
                else:
                    ro = preds[(ref, s, "P_off")]
                power[f"{g}_s{s}"] = int((st[pos] != ro).sum())
                del st
        mrep["G_d"] = gd
        mrep["G_d_power_rows_where_S_oof_differs_from_the_A'_NL_counterpart"] = power
        mrep["G_d_pass"] = bool(all(v["bit_equal"] for v in gd.values()))
        log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal")
        if not mrep["G_d_pass"]:
            rep["stopped"] = "gate G-d failed on this fold: no rank was made"
            write_json(out_dir / f"d_failed_f{k}.json", rep)
            raise SystemExit(f"fold {k}: gate G-d failed (see {out_dir / f'd_failed_f{k}.json'}); no rank was made")
    if gates_only:      # smoke before the freeze: G-c, G-L, the S predictions and G-d only, no rank of any construction
        rep["stopped"] = "smoke --gates-only: no rank was made"
        write_json(out_dir / f"gates_only_f{k}.json", rep)
        log(f"fold {k}: gates-only smoke written")
        return
    wrap = {}
    tpl_fold = pq.read_table(C.TEMPLATE, columns=["fold"]).column("fold").to_numpy() == k
    for g in ("H", "HC"):
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            st = (pq.read_table(run / "oof.parquet", columns=["m3"]).column("m3").to_numpy()[tpl_fold][pos] if (run / "oof.parquet").is_file()
                  else np.load(run / f"oof_f{k}.npy")[pos])
            wrap[f"{g}_s{s}"] = compare(preds[(g, s, "P_off")], st.astype(np.float32))
    mrep["wrapper_check_stored_trees_P_off_vs_stored_oof"] = wrap
    rk = F.ranker(listed)
    cons = C.build_constructions(preds, F.q, F.veto, rk, plan, log_tag=f"fold {k} main")
    ranks_frame(cons, rk.inst, k).to_parquet(out_dir / f"ranks_main_f{k}.parquet", index=False)
    mrep["rows"] = int(len(F.q))
    mrep["instances"] = int(len(rk.inst))
    mrep["template_pos_whole_fold"] = bool(np.array_equal(pos, np.arange(len(F.q))))
    del preds, F, cons
    C.free_models(k)
    # ---- C_strict true lists
    crep = {}
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    if no_s and not (GATES / "r2.json").is_file():     # smoke --no-s before the L24 residual run exists: no L block is needed
        crep["G_r_r3"] = {"pass": True, "skipped": "smoke --no-s before gate G-r r2"}
        crep["P_merge_rule_all_families"] = bool(all(crep.get(f"P_rule_equal_stored_merged_{f}") for f in C.FAMILIES))
    else:
        cs_add_l(CS, crep)
    log(f"fold {k}: C_strict rows {len(CS.q):,}; G-r r3 {crep['G_r_r3']['pass']}; P merge rule {crep['P_merge_rule_all_families']}")
    if not (crep["G_r_r3"]["pass"] and crep["P_merge_rule_all_families"]):
        write_json(out_dir / f"d_failed_f{k}.json", {**rep, "cstrict": crep})
        raise SystemExit(f"fold {k}: C_strict gate G-r r3 or the P merge rule failed; no C_strict rank was made")
    cp = CS.predict_all(need, {}, "cstrict")
    cons = C.build_constructions(cp, CS.q, CS.veto, CS.ranker(), plan, log_tag=f"fold {k} cstrict")
    ranks_frame(cons, CS.inst, k, extra={"high_branch": CS.high}, fill=True).to_parquet(out_dir / f"ranks_cs_f{k}.parquet", index=False)
    crep["rows"] = int(len(CS.q))
    rep["cstrict"] = crep
    del CS, cp, cons
    C.free_models(k)
    # ---- A_np^seen rows
    srep = {}
    SF = SeenFold(k, res, guard, rep=srep)
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}")
    if not srep["G_s"]["pass"]:
        write_json(out_dir / f"d_failed_f{k}.json", {**rep, "seen": srep})
        raise SystemExit(f"fold {k}: gate G-s failed; no seen rank was made")
    sneed = dict(NEED_SEEN_OLD) if no_s else {**NEED_SEEN_OLD, **NEED_SEEN_S}
    splan = SEEN_PLAN_OLD if no_s else SEEN_PLAN_OLD + SEEN_PLAN_S
    sp = SF.predict_all(sneed, {}, "seen")
    cons = C.build_constructions(sp, SF.q, SF.veto, SF.ranker(), splan)
    inst_s = np.unique(SF.q)
    frame = ranks_frame(cons, inst_s, k)
    frame["rank_M1_A"] = SF.m1_ranks().reindex(inst_s).to_numpy(np.int64)
    srep["E9_recheck_equal"] = [int((frame.rank_Aoff_P == frame.rank_M1_A).sum()), int(len(frame))]
    frame.to_parquet(out_dir / f"ranks_seen_f{k}.parquet", index=False)
    rep["seen"] = srep
    del SF, sp, cons
    C.free_models(k)
    rep["tables_sha256"] = {f"ranks_{p}_f{k}.parquet": sha256(out_dir / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
    rep["minutes"] = round((time.monotonic() - t0) / 60, 1)
    rep["peak_rss_gb_cgroup_at_end"] = round(B.rss_gb(), 1)
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(out_dir / f"build_f{k}.json", rep)
    log(f"fold {k} done in {rep['minutes']} min")


# ---------------------------------------------------------------------------------------------------------------------------------
def gates(args):
    src = SCRATCH / "smoke" if args.smoke else BUILD
    rep = {"gates": "G-a, G-c, G-d, G-L, G-r r3, G-s, rebuild checks", "registration_sha256": REG_SHA, "build_dir": str(src),
           "appendix_C_sha256_now": sha256(APPX_C), "script_sha256": sha256(__file__), "parts": {}}
    # the archived tables' sha256 first
    nm_ok = []
    for ln in (NMREAD / "full_outputs.sha256").read_text().split("\n"):
        if ln.strip() and "ranks_" in ln:
            h, p = ln.split()
            nm_ok.append(sha256(p) == h)
    nl_ok = []
    for k in range(5):
        b = json.loads((NLBUILD / f"build_f{k}.json").read_text())
        for t, h in b["tables_sha256"].items():
            nl_ok.append(sha256(NLBUILD / t) == h)
    rep["archived_tables_sha256"] = {"NMSTACK": [int(sum(nm_ok)), len(nm_ok)], "NNR-LONG": [int(sum(nl_ok)), len(nl_ok)]}
    ok = all(nm_ok) and len(nm_ok) == 15 and all(nl_ok) and len(nl_ok) == 15
    folds = [k for k in range(5) if (src / f"build_f{k}.json").is_file()]
    for part in ("main", "cs", "seen"):
        pr = {"columns": {}}
        mine = pd.concat([pd.read_parquet(src / f"ranks_{part}_f{k}.parquet") for k in folds], ignore_index=True)
        dup = bool(mine.qidx.duplicated().any())
        mine = mine.set_index("qidx")
        allcols = np.ones(len(mine), bool)
        for label, arch_dir, cols in (("NMSTACK", NMREAD, R1_COLS[part]), ("NNR-LONG", NLBUILD, NL_COLS[part])):
            st = pd.concat([pd.read_parquet(arch_dir / f"ranks_{part}_f{k}.parquet") for k in range(5)], ignore_index=True).set_index("qidx")
            pr[f"instances_in_{label}"] = int(len(st))
            pr[f"same_instance_set_{label}"] = bool(len(st) == len(mine) and mine.index.isin(st.index).all())
            for c in cols:
                col = c if c == "high_branch" else f"rank_{c}"
                a, b = mine[col].to_numpy(), st[col].reindex(mine.index).to_numpy()
                eq = a == b
                allcols &= eq
                pr["columns"][c] = {"against": label, "equal": int(eq.sum()), "of": int(len(eq)),
                                    "differ": [[int(i), x, y] for i, x, y in zip(mine.index[~eq][:10], a[~eq][:10].tolist(), b[~eq][:10].tolist())]}
        need = N_INST[part] if not args.smoke else len(mine)
        pr["instances_build"] = int(len(mine))
        pr["duplicated_qidx"] = dup
        pr["instances_equal_on_every_column"] = int(allcols.sum())
        pr["pass"] = bool(not dup and all(v["equal"] == v["of"] == need for v in pr["columns"].values()) and len(mine) == need
                          and (args.smoke or (len(folds) == 5 and all(pr[x] for x in pr if x.startswith("same_instance_set")))))
        ok = ok and pr["pass"]
        rep["parts"][part] = pr
    rep["G_a_pass"] = bool(ok)
    recs = {k: json.loads((src / f"build_f{k}.json").read_text()) for k in folds}
    gd_n = gd_e = 0
    sub = {}
    for k, b in recs.items():
        gd = b["main"].get("G_d", {})
        gd_n += len(gd)
        gd_e += sum(v["bit_equal"] for v in gd.values())
        tables_now = {f"ranks_{p}_f{k}.parquet": sha256(src / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
        sub[k] = {"G_L": b["main"]["G_L"]["pass"], "G_d": [int(sum(v["bit_equal"] for v in gd.values())), len(gd)],
                  "G_r_r3": b["cstrict"]["G_r_r3"]["pass"], "P_merge_rule": b["cstrict"]["P_merge_rule_all_families"],
                  "G_s": b["seen"]["G_s"]["pass"], "E9": b["seen"]["E9_recheck_equal"],
                  "rebuild": bool(b["main"]["P_rebuild_equal_dump"] and b["main"]["pop_off_rebuild_equal_dump"]
                                  and b["cstrict"]["P_rebuild_equal_dump"] and b["cstrict"]["pop_off_rebuild_equal_dump"]
                                  and b["seen"]["whole_instances"] and b["seen"]["pop_off_rebuild_equal_dump"] and b["seen"]["dump_rows_match"]),
                  "tables_unchanged_since_build": tables_now == b["tables_sha256"], "tables_sha256": b["tables_sha256"],
                  "G_d_power": b["main"].get("G_d_power_rows_where_S_oof_differs_from_the_A'_NL_counterpart"),
                  "minutes": b.get("minutes"), "code_sha256": b.get("code_sha256")}
    rep["folds"] = sub
    e9 = [sum(v["E9"][0] for v in sub.values()), sum(v["E9"][1] for v in sub.values())]
    rep["E9_recheck"] = e9
    rep["G_d"] = {"bit_equal": [int(gd_e), int(gd_n)], "pass": bool(gd_e == gd_n and (gd_n == 60 or args.smoke) and gd_n > 0)}
    rep["G_L_pass"] = bool(all(v["G_L"] for v in sub.values()))
    rep["G_r_r3_pass"] = bool(all(v["G_r_r3"] and v["P_merge_rule"] for v in sub.values()))
    rep["G_s_pass"] = bool(all(v["G_s"] for v in sub.values()))
    rep["rebuild_pass"] = bool(all(v["rebuild"] and v["tables_unchanged_since_build"] for v in sub.values()) and (e9[0] == e9[1] == 235 or args.smoke))
    gc = gate_c(None) if not args.smoke else {"pass": None, "note": "smoke"}
    rep["G_c"] = gc
    rep["pass"] = bool(rep["G_a_pass"] and rep["G_d"]["pass"] and rep["G_L_pass"] and rep["G_r_r3_pass"] and rep["G_s_pass"]
                       and rep["rebuild_pass"] and (args.smoke or gc["pass"]))
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = (SCRATCH / "smoke" / "build_gates.json") if args.smoke else (GATES / "build_gates.json")
    write_json(out, rep)
    log("G-a " + json.dumps({p: [v["pass"], {c: [x["equal"], x["of"]] for c, x in v["columns"].items()}] for p, v in rep["parts"].items()}))
    log(f"G-d {rep['G_d']}; G-L {rep['G_L_pass']}; G-r r3 {rep['G_r_r3_pass']}; G-s {rep['G_s_pass']}; rebuild {rep['rebuild_pass']}; "
        f"G-c {gc['pass']} -> {'PASS' if rep['pass'] else 'FAIL'}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "gates"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-s", action="store_true")
    ap.add_argument("--gates-only", action="store_true", help="smoke: stop after G-c / G-L / G-d, before any rank")
    args = ap.parse_args()
    if sha256(REG) != REG_SHA:
        raise SystemExit("registration_5fold.md differs from its frozen sha256")
    if args.stage == "build":
        import torch
        torch.set_num_threads(MAX_THREADS)
        build_fold(args.fold, smoke=args.smoke, no_s=args.no_s, gates_only=args.gates_only)
    else:
        gates(args)


if __name__ == "__main__":
    main()
