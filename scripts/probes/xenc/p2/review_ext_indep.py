#!/usr/bin/env python
"""Independent reviewer's recomputation for read_x_ext.py / decide_p2.py (review of 2026-12-09 19:5x AZ; not part of the reading).
Own code only (no import of read_x_ext, r12_check, ext_read_g6 or world_g6): the dumps, gates, queries and labels are read directly.

  A  W per molecule (1,353): RR@25 of the answer's official key, G6's own gate (gl_gate.csv: a_prime -> the A' dump's rank, s -> the S
     dump's) = ext_rr_g6(_myco).parquet rr_S_g6 (G6's registered reading), and = RR of the replay lists' key_w (positions)
  B  d12_6 = [RR(S_g6') - RR(A')]_G6 - [RR(S_g5) - RR(A')]_G5x per molecule; mean over the 1,192 and the molecule bootstrap SE (2,000,
     rng seed 0, sd ddof 1) = the r12_g7 rehearsal record's combined_input (R18-d K4)
  C  A' consistency: molecules (1,353) whose A' answer rank differs between G6 and G5x = 30 (R13 supplement 4 threshold 60)
  D  populations: 1,192 = the stored ext_rr; e180 486; NP-like 500 (ext np_like + r2 AnalytiCon); class-1-like 131 = G6's gated;
     MycoMSBase 161; timsTOF (G6 queries' query_instrument) = e180 u MycoMSBase = 647
  E  the substitute-X run (review/rerun/dry_g5x/w, X := G5x's S-arm lists, review_ext_rerun.py g5x): per-molecule d = RR(G5x S list,
     G6's gate and A' rank) - RR(W) recomputed here; every for_decide mean and SE; the world's external columns (P0 = ext_rr_g5 rr_N_pk,
     W = clip(P0 + d12_6, 0, 1), X = W + d) and the counts of X outside [0, 1] / of W's clip
  F  decide_p2.py's line arithmetic on --dry-inputs records (combine, T_tims, T_NP) recomputed by hand
Writes runs/probes/xenc/p2/ext_read/review/indep.json.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/review_ext_indep.py
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
P2 = ROOT / "runs/probes/xenc/p2"
REV = P2 / "ext_read/review"
EXT6, G5X, EXT5 = ROOT / "runs/probes/deploy5/ext6", ROOT / "runs/probes/deploy5/ext_g5x", ROOT / "runs/probes/deploy5/ext"
BATCHES = ("e180", "otherlight", "othernp", "r2", "myco")          # the reader's frame order (ext_read_g6.BATCHES + myco)
LIST_BATCH = {"e180": 0, "myco": 1, "otherlight": 2, "othernp": 3, "r2": 4}
PINS = {ROOT / "runs/probes/ext_v2/subs/labels.parquet": "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79",
        ROOT / "runs/probes/casmi22_exam/rr.parquet": "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef",
        ROOT / "runs/probes/myco_exam/data/labels.parquet": "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1",
        ROOT / "runs/probes/final_pair/ext_rr.parquet": "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43",
        EXT6 / "ext_rr_g6.parquet": "62cdc6ebf31f1fecf8c6f2f31e2dfef5ba7815b2db919461411c618d530430ca",
        EXT6 / "ext_rr_g6_myco.parquet": "0695d5f2548904d9a6ddc97397ad97be23b9df965160e70f8a8e0457c71b505b",
        EXT5 / "ext_rr_g5.parquet": "afe224a82d68e32d5f2345465c85a14fdbe2b454b569672b2d3577609b095480",
        ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json":
        "7063095ecb3deac0742b3d01dbb6d31940564a38dbb8159eebf25df8646f3970"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def rr(rank):
    r = np.asarray(rank, np.float64)
    out = np.zeros(len(r))
    ok = (r >= 1) & (r <= 25)
    out[ok] = 1.0 / r[ok]
    return out


def boot_se(d, reps=2000, seed=0):
    d = np.asarray(d, np.float64)
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    return float(np.std(d[idx].mean(axis=1), ddof=1))


def answer_rank(dump_dir, label, order):
    """Smallest dump rank whose official key is the label's; 0 when none (my own rule, written from the registered description)."""
    c = pd.read_parquet(Path(dump_dir) / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    c["molecule_id"] = c.molecule_id.astype(str)
    lab = label.reindex(c.molecule_id.to_numpy()).to_numpy(object)
    key = c.official_key.to_numpy(object)
    hit = np.array([isinstance(a, str) and a != "" and k == a for k, a in zip(key, lab)], bool)
    best = c[hit].groupby("molecule_id")["rank"].min()
    n_rows = c.groupby("molecule_id").size()
    return best.reindex(order).fillna(0).astype(np.int64).to_numpy(), n_rows.reindex(order).fillna(0).astype(np.int64).to_numpy()


def main():
    out = {"pins": {str(p): sha256(p) == h for p, h in PINS.items()}}
    if not all(out["pins"].values()):
        raise SystemExit(f"an input differs from its pin: {out['pins']}")
    lab = pd.concat([pd.read_parquet(p, columns=["molecule_id", "official_key"]).assign(molecule_id=lambda t: t.molecule_id.astype(str))
                     .set_index("molecule_id").official_key for p in list(PINS)[:3]])
    if lab.index.duplicated().any():
        raise SystemExit("labels: duplicate molecules")
    rows = []
    for b in BATCHES:
        r6, r5 = EXT6 / f"G6_{b}", G5X / f"G5_{b}"
        order = pd.read_parquet(r6 / "candidate_dump_gl_off" / "queries.parquet", columns=["molecule_id"]).molecule_id.astype(str).to_numpy()
        qi = pd.read_parquet(r6 / "candidate_dump" / "queries.parquet", columns=["molecule_id", "query_instrument"])
        qi = qi.assign(molecule_id=qi.molecule_id.astype(str)).set_index("molecule_id").query_instrument.reindex(order).astype(str).to_numpy()
        g6 = pd.read_csv(r6 / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}).set_index("molecule_id").reindex(order)
        g5 = pd.read_csv(r5 / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}).set_index("molecule_id").reindex(order)
        rs6, n6 = answer_rank(r6 / "candidate_dump", lab, order)
        ra6, _ = answer_rank(r6 / "candidate_dump_gl_off", lab, order)
        rs5, _ = answer_rank(r5 / "candidate_dump", lab, order)
        ra5, _ = answer_rank(r5 / "candidate_dump_gl_off", lab, order)
        rows.append(pd.DataFrame({"molecule_id": order, "batch": b, "instrument": qi, "arm6": g6.arm.to_numpy(object),
                                  "s6": g6.s_star.to_numpy(np.float64), "arm5": g5.arm.to_numpy(object), "rank_S6": rs6, "rank_A6": ra6,
                                  "rank_S5": rs5, "rank_A5": ra5, "n_rows6": n6}))
    f = pd.concat(rows, ignore_index=True).set_index("molecule_id")
    gate6, gate5 = f.arm6.to_numpy(object) == "a_prime", f.arm5.to_numpy(object) == "a_prime"
    out["gate rule s* >= .8 (G6)"] = bool((gate6 == (f.s6.to_numpy() >= 0.8)).all())
    f["rr_W"] = np.where(gate6, rr(f.rank_A6), rr(f.rank_S6))
    f["rr_A6"], f["rr_A5"] = rr(f.rank_A6), rr(f.rank_A5)
    f["rr_G5"] = np.where(gate5, rr(f.rank_A5), rr(f.rank_S5))
    f["d12"] = (f.rr_W - f.rr_A6) - (f.rr_G5 - f.rr_A5)
    stored = pd.read_parquet(list(PINS)[3]).assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id")
    main = f[f.batch != "myco"].join(stored[["set", "subset", "high"]])
    myco = f[f.batch == "myco"]
    # A: W known answer, against G6's registered reading and the replay lists' key_w
    e6 = pd.read_parquet(list(PINS)[4]).assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id").reindex(main.index)
    e6m = pd.read_parquet(list(PINS)[5]).assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id").reindex(myco.index)
    out["A: rr_W = ext_rr_g6 rr_S_g6 (1,192; molecules differing)"] = int((main.rr_W.to_numpy() != e6.rr_S_g6.to_numpy()).sum())
    out["A: rr_W = ext_rr_g6_myco rr_S_g6 (161; differing)"] = int((myco.rr_W.to_numpy() != e6m.rr_S_g6.to_numpy()).sum())
    out["A: W - A' = ext_rr_g6 d6A (differing)"] = int(((main.rr_W - main.rr_A6).to_numpy() != e6.d6A.to_numpy()).sum())
    kw = []
    for b in BATCHES:
        t = pd.read_parquet(P2 / f"deploy/equiv_final/src_e2e/lists_f{LIST_BATCH[b]}.parquet", columns=["molecule_id", "pos", "key_w"])
        kw.append(t.assign(molecule_id=t.molecule_id.astype(str)))
    kw = pd.concat(kw, ignore_index=True)
    labk = lab.reindex(kw.molecule_id.to_numpy()).to_numpy(object)
    hitw = np.array([isinstance(a, str) and a != "" and k == a for k, a in zip(kw.key_w.to_numpy(object), labk)], bool)
    pos_w = kw[hitw].groupby("molecule_id").pos.min().reindex(f.index).fillna(0).astype(np.int64).to_numpy()
    rr_w_lists = np.where(gate6, rr(f.rank_A6), rr(pos_w))
    out["A: RR from the lists' key_w (positions) = rr_W (1,353; differing)"] = int((rr_w_lists != f.rr_W.to_numpy()).sum())
    len_w = kw.groupby("molecule_id").size().reindex(f.index).to_numpy()
    out["A: list length = min(25, G6 S dump rows) (differing)"] = int((len_w != np.minimum(25, f.n_rows6.to_numpy())).sum())
    # B: d12_6 = the rehearsal's combined input
    reh = json.loads(list(PINS)[7].read_text())
    ci = reh["combined_input"]
    m12, s12 = float(main.d12.mean()), boot_se(main.d12.to_numpy())
    out["B: d12_6 mean (1,192) vs rehearsal d_ext"] = [m12, ci["d_ext"], abs(m12 - ci["d_ext"])]
    out["B: d12_6 bootstrap SE vs rehearsal se_ext"] = [s12, ci["se_ext"], abs(s12 - ci["se_ext"])]
    # C: A' consistency
    out["C: A' answer rank differs G6 vs G5x (1,353)"] = int((f.rank_A6.to_numpy() != f.rank_A5.to_numpy()).sum())
    out["C: rehearsal record's statistic"] = reh["a_prime_consistency"]["measure"]["a_answer_rank_differ"]
    # D: populations
    nplike = (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()
    out["D: populations"] = {"main = stored 1,192": bool(len(main) == 1192 and set(main.index) == set(stored.index)),
                             "e180": int((main.batch == "e180").sum()), "NP-like": int(nplike.sum()),
                             "class-1-like (stored high) = G6 gated (131)": bool(set(main.index[main.high.to_numpy(bool)]) == set(main.index[gate6[:len(main)]])
                                                                              and int(main.high.sum()) == 131),
                             "MycoMSBase": int(len(myco)), "MycoMSBase gated": int(gate6[len(main):].sum()),
                             "timsTOF (queries) = e180 u MycoMSBase": bool(set(f.index[f.instrument == "timstof"]) == set(f.index[f.batch.isin(["e180", "myco"])])),
                             "timsTOF n": int((f.instrument == "timstof").sum()),
                             "instruments": {k: int(v) for k, v in f.instrument.value_counts().items()},
                             "NP-like x timsTOF (the critique's 0)": int((nplike & (main.instrument == "timstof").to_numpy()).sum())}
    # E: the substitute-X run
    sub = REV / "rerun/dry_g5x/w"
    if (sub / "ext_read.json").is_file():
        rj = json.loads((sub / "ext_read.json").read_text())
        px = pd.read_parquet(sub / "ext_rr_x.parquet").assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id")
        pxm = pd.read_parquet(sub / "ext_rr_x_myco.parquet").assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id")
        rank_x = np.where(f.rank_S5.to_numpy() <= len_w, f.rank_S5.to_numpy(), 0)
        f["rr_X"] = np.where(gate6, rr(f.rank_A6), rr(rank_x))
        f["d"] = f.rr_X - f.rr_W
        d_main, d_myco = f.d.to_numpy()[:len(main)], f.d.to_numpy()[len(main):]
        got = pd.concat([px.d, pxm.d]).reindex(f.index).to_numpy()
        fd = rj["for_decide"]
        e = {"per-molecule d (1,353; max |diff|)": float(np.max(np.abs(got - f.d.to_numpy()))),
             "d nonzero molecules (substitute)": int((f.d != 0).sum())}
        tims = f.batch.isin(["e180", "myco"]).to_numpy()
        mine = {"d_ext": float(d_main.mean()), "se_ext": boot_se(d_main), "d_ext_tims": float(f.d.to_numpy()[tims].mean()),
                "se_ext_tims": boot_se(f.d.to_numpy()[tims]), "d_myco": float(d_myco.mean()), "se_myco": boot_se(d_myco),
                "x4_e180": float(d_main[(main.batch == "e180").to_numpy()].mean()), "x4_np_like": float(d_main[nplike].mean()),
                "x6_myco": float(d_myco.mean())}
        d12_r12 = pd.concat([px.d12, pxm.d12]).reindex(f.index).to_numpy()
        e["d12 column (r12_check.per_molecule) = my d12_6 (1,353; max |diff|)"] = float(np.max(np.abs(d12_r12 - f.d12.to_numpy())))
        both_s = ((f.arm6 == "s") & (f.arm5 == "s") & (f.rank_A6 == f.rank_A5)).to_numpy()
        e["X path vs r12's known numbers: both runs' arm s and equal A' rank -> d = -d12 (n, max |d + d12|)"] = [
            int(both_s.sum()), float(np.max(np.abs(got[both_s] + d12_r12[both_s])))]
        e["for_decide vs mine (max |diff|)"] = max(abs(mine[k] - fd[k]) for k in mine)
        e["for_decide vs mine"] = {k: [mine[k], fd[k]] for k in mine}
        p0 = pd.read_parquet(list(PINS)[6]).assign(molecule_id=lambda t: t.molecule_id.astype(str)).set_index("molecule_id").rr_N_pk.reindex(main.index).to_numpy()
        w_col = np.clip(p0 + main.d12.to_numpy(), 0.0, 1.0)
        x_col = w_col + d_main
        e["world columns: ext_P0 / ext_W / ext_X = mine (max |diff|)"] = [float(np.max(np.abs(px.ext_P0.reindex(main.index).to_numpy() - p0))),
                                                                       float(np.max(np.abs(px.ext_W.reindex(main.index).to_numpy() - w_col))),
                                                                       float(np.max(np.abs(px.ext_X.reindex(main.index).to_numpy() - x_col)))]
        e["W clip active (molecules)"] = int((p0 + main.d12.to_numpy() != w_col).sum())
        e["X = W + d outside [0, 1] (substitute; molecules)"] = [int((x_col < 0).sum()), int((x_col > 1).sum())]
        clipped = np.clip(x_col, 0.0, 1.0)
        e["registered draft X = clip(W + d, 0, 1) vs unclipped: molecules differing, mean diff, max |diff|"] = [
            int((clipped != x_col).sum()), float(np.mean(clipped - x_col)), float(np.max(np.abs(clipped - x_col)))]
        alt = np.clip(p0 + main.d12.to_numpy() + d_main, 0.0, 1.0)
        e["R18-c chain X' = clip(P0 + d12_6 + d, 0, 1) vs clip(W + d): molecules differing"] = int((alt != clipped).sum())
        e["reader's own X-column record"] = rj["x"]["world"]["X column"]
        e["for_decide world_cold (substitute)"] = fd.get("world_cold")
        out["E: substitute X := G5x S lists"] = e
    else:
        out["E: substitute X := G5x S lists"] = "not run"
    # F: decide arithmetic on the dry-input decisions
    fo = {}
    for tag in ("s5_w", "sg_g5x", "s5_g5x"):
        dj = REV / f"decide_dry_{tag}.json"
        if not dj.is_file():
            continue
        r = json.loads(dj.read_text())
        cvj = json.loads(Path(r["inputs"]["cv"]["file"]).read_text())
        exj = json.loads(Path(r["inputs"]["ext"]["file"]).read_text())
        b = cvj["read_x"]["blocks"]
        dcv = b["d_cv = HM[X - W](L1, folds 1-4)"]
        tb = b["d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"]
        nb = b["d_cv,tims,NP: is_np instances only (report only)"]
        x = exj["for_decide"]

        def ivw(d1, s1, d2, s2):
            if not (s1 > 0 and s2 > 0):
                return None, None
            w1, w2 = 1 / s1 ** 2, 1 / s2 ** 2
            return (w1 * d1 + w2 * d2) / (w1 + w2), (w1 + w2) ** -0.5
        rec = {}
        T, S = ivw(dcv["point"], math.sqrt(dcv["se_boot"] ** 2 + dcv["sigma"] ** 2), x["d_ext"], x["se_ext"])
        L = r["lines"]
        k1 = [k for k in L if k.startswith("P2-1")][0]
        rec["P2-1"] = {"mine": None if T is None else [T, S, T - 1.645 * S, bool(T - 1.645 * S > 0 and x["d_ext"] >= -x["se_ext"])],
                       "decide": [L[k1].get("T"), L[k1].get("SE_T"), L[k1].get("lower"), L[k1]["pass"]]}
        Tt, St = ivw(tb["point"], math.sqrt(tb["se_boot"] ** 2 + dcv["sigma"] ** 2), x["d_ext_tims"], x["se_ext_tims"])
        kt = [k for k in L if k.startswith("T_tims")][0]
        rec["T_tims"] = {"mine": None if Tt is None else [Tt, St, bool(Tt >= 0)], "decide": [L[kt].get("T_tims"), L[kt].get("SE_T"), L[kt]["pass"]]}
        Tn, Sn = ivw(nb["point"], math.sqrt(nb["se_boot"] ** 2 + dcv["sigma"] ** 2), x["d_myco"], x["se_myco"])
        kn = [k for k in L if k.startswith("T_NP")][0]
        rec["T_NP"] = {"mine": None if Tn is None else [Tn, Sn, bool(Tn >= -Sn)], "decide": [L[kn].get("T_NP"), L[kn].get("SE_NP"), L[kn]["pass"]]}
        rec["verdict / why"] = [r["verdict"], r["why"]]
        rec["integrity"] = {k: v for k, v in r["integrity"].items() if isinstance(v, (bool, float))}
        fo[tag] = rec
    out["F: decide arithmetic (dry inputs)"] = fo
    REV.mkdir(parents=True, exist_ok=True)
    (REV / "indep.json").write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False))
    print(json.dumps(out, indent=1, default=float, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    main()
