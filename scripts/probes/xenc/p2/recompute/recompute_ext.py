#!/usr/bin/env python
"""XENC P2 - independent recomputation of the external reading (runs/probes/xenc/p2/ext_read/ext_read.json d526c83e..., read_x_ext.py
a58f18f9). Own implementation, numpy / pandas only: nothing of read_x, read_x_ext, decide_p2, read_s7, s2_read, ext_read_g6 or r12_check is
imported (their sources were read for the definitions). Inputs:
  lists     runs/probes/xenc/p2/deploy/equiv_final/src_e2e/lists_f<b>.parquet (b = 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2): per
            molecule s*, gate_out, the first 25 official keys before XENC (key_w = W) and after (key_x = X); SHA256 = replay.json's
  labels    the answers' official keys: runs/probes/ext_v2/subs/labels.parquet (v2 800), runs/probes/casmi22_exam/rr.parquet (R2 392),
            runs/probes/myco_exam/data/labels.parquet (MycoMSBase 161)
  stored    runs/probes/final_pair/ext_rr.parquet (set, subset, high) of the 1,192
  G6 / G5x  runs/probes/deploy5/ext6/G6_<b> and runs/probes/deploy5/ext_g5x/G5_<b>: A' dump (candidate_dump_gl_off), S-arm dump
            (candidate_dump), gl_gate.csv, queries.parquet (query_instrument)
  P0 ext    runs/probes/deploy5/ext/ext_rr_g5.parquet rr_N_pk (S_g5's external line column)
Per molecule: rank = the smallest list position whose key is the answer's official key (0: not in the 25); gate-in (s* >= .8) molecules
submit G6's A' list for X and W alike -> d = 0; gate-out: d = RR(key_x rank) - RR(key_w rank). Groups and the 1,353 order as the
reading's frame (batches e180, otherlight, othernp, r2, then myco; within a batch the A' dump's query order); SE = sd (ddof 1) of 2,000
molecule-bootstrap means (default_rng(0)); a second SE on another order (molecules sorted by id) as a robustness report.
d12_6 = [RR(S_g6') - RR(A')]_G6 - [RR(S_g5) - RR(A')]_G5x per molecule from the dumps (gated RR); external world columns W = clip(P0 +
d12_6, 0, 1), X = clip(W + d, 0, 1).
Writes runs/probes/xenc/p2/recompute/ext.json and ext_molecules.parquet.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p2/recompute"
SRC = ROOT / "runs/probes/xenc/p2/deploy/equiv_final/src_e2e"
REPLAY = SRC / "replay.json"
G6 = ROOT / "runs/probes/deploy5/ext6"
G5X = ROOT / "runs/probes/deploy5/ext_g5x"
EXT5 = ROOT / "runs/probes/deploy5/ext/ext_rr_g5.parquet"
REHEARSAL = ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json"
LABELS = {"v2": (ROOT / "runs/probes/ext_v2/subs/labels.parquet", "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79"),
          "r2": (ROOT / "runs/probes/casmi22_exam/rr.parquet", "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef"),
          "myco": (ROOT / "runs/probes/myco_exam/data/labels.parquet", "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1")}
STORED = (ROOT / "runs/probes/final_pair/ext_rr.parquet", "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43")
LIST_BATCH = ["e180", "myco", "otherlight", "othernp", "r2"]          # lists_f<b>
FRAME_BATCH = ["e180", "otherlight", "othernp", "r2", "myco"]         # the reading's frame order
SOURCES = {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"}
REPS, SEED = 2000, 0
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1.0), 0.0)


def labels():
    out, shas = [], {}
    for k, (p, want) in LABELS.items():
        t = pd.read_parquet(p)
        if "molecule_id" in t.columns:
            t = t.set_index("molecule_id")
        s = t.official_key
        s.index = s.index.astype(str)
        out.append(s)
        shas[k] = {"sha256": sha256(p), "pinned (ext_read_g6.FILES)": sha256(p) == want, "molecules": int(len(s))}
    lab = pd.concat(out)
    if lab.index.duplicated().any():
        raise SystemExit("a molecule id in two label files")
    st = pd.read_parquet(STORED[0])
    if "molecule_id" in st.columns:
        st = st.set_index("molecule_id")
    st.index = st.index.astype(str)
    shas["stored ext_rr"] = {"sha256": sha256(STORED[0]), "pinned": sha256(STORED[0]) == STORED[1], "molecules": int(len(st))}
    return lab, st[["set", "subset", "high"]], shas


def dump_answers(dump_dir, lab):
    """Per molecule of the dump (its query order): the answer's best (smallest) rank, 0 if absent; its source (-1 if absent); s*."""
    c = pd.read_parquet(Path(dump_dir) / "candidates.parquet", columns=["molecule_id", "official_key", "source", "rank"])
    q = pd.read_parquet(Path(dump_dir) / "queries.parquet", columns=["molecule_id", "s_star", "query_instrument"])
    q["molecule_id"] = q.molecule_id.astype(str)
    c["molecule_id"] = c.molecule_id.astype(str)
    ans = lab.reindex(c.molecule_id.to_numpy()).to_numpy(object)
    hit = c[(c.official_key.astype(str).to_numpy(object) == ans) & pd.notna(ans)]
    best = hit.loc[hit.groupby("molecule_id")["rank"].idxmin()].set_index("molecule_id")
    return pd.DataFrame({"rank": best["rank"].reindex(q.molecule_id).fillna(0).astype(np.int64).to_numpy(),
                         "source": best.source.reindex(q.molecule_id).fillna(-1).astype(int).to_numpy(),
                         "s_star": q.s_star.to_numpy(np.float64), "instrument": q.query_instrument.astype(str).to_numpy(object)},
                        index=pd.Index(q.molecule_id.to_numpy(), name="molecule_id"))


def gate(run_dir, index):
    g = pd.read_csv(Path(run_dir) / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                    na_values={"s_star": ["", "NaN", "nan"]}).set_index("molecule_id")
    if set(g.index) != set(index) or len(g) != len(index):
        raise SystemExit(f"{run_dir}: gate molecules differ")
    return g.arm.reindex(index).to_numpy(object), g.s_star.reindex(index).to_numpy(np.float64)


def list_rank(lists, lab, col):
    ans = lab.reindex(lists.molecule_id.to_numpy()).to_numpy(object)
    key = lists[col].to_numpy(object)
    ok = (key == ans) & pd.notna(ans) & (key != "")
    pos = np.where(ok, lists.pos.to_numpy(np.int64), 10 ** 9)
    first = pd.Series(pos, index=lists.molecule_id.to_numpy()).groupby(level=0).min()
    return first.where(first < 10 ** 9, 0).astype(np.int64)


def boot_se(d, order_seed=None):
    d = np.asarray(d, np.float64)
    idx = np.random.default_rng(SEED).integers(0, len(d), (REPS, len(d)))
    m = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "n": int(len(d)), "se_boot": float(np.std(m, ddof=1)),
            "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))], "up": int((d > 0).sum()), "down": int((d < 0).sum()),
            "se_analytic": float(np.std(d, ddof=1) / np.sqrt(len(d)))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPLAY.read_text())
    lab, stored, lab_rec = labels()
    log(f"labels {len(lab)}; stored {len(stored)}")
    # the lists (SHA256 = replay.json's)
    frames, lists_rec = [], {}
    for b, name in enumerate(LIST_BATCH):
        p = SRC / f"lists_f{b}.parquet"
        h = sha256(p)
        lists_rec[name] = {"sha256": h, "equal_replay": h == rep["batches"][str(b)]["lists_sha256"]}
        t = pd.read_parquet(p, columns=["batch", "molecule_id", "s_star", "gate_out", "pos", "key_w", "key_x"])
        t["molecule_id"] = t.molecule_id.astype(str)
        t["bname"] = name
        frames.append(t)
    lists = pd.concat(frames, ignore_index=True)
    rank_w, rank_x = list_rank(lists, lab, "key_w"), list_rank(lists, lab, "key_x")
    gout = lists.groupby("molecule_id").gate_out.agg(["min", "max"])
    if not (gout["min"] == gout["max"]).all():
        raise SystemExit("gate_out not constant within a molecule")
    gate_out_l = gout["min"].astype(bool)
    bname_l = lists.groupby("molecule_id").bname.first()
    # the reading's frame: G6 A' dump order per batch (e180, otherlight, othernp, r2, myco)
    rows = []
    for name in FRAME_BATCH:
        a6 = dump_answers(G6 / f"G6_{name}" / "candidate_dump_gl_off", lab)
        s6 = dump_answers(G6 / f"G6_{name}" / "candidate_dump", lab).reindex(a6.index)
        a5 = dump_answers(G5X / f"G5_{name}" / "candidate_dump_gl_off", lab).reindex(a6.index)
        s5 = dump_answers(G5X / f"G5_{name}" / "candidate_dump", lab).reindex(a6.index)
        arm6, ss6 = gate(G6 / f"G6_{name}", a6.index)
        arm5, _ = gate(G5X / f"G5_{name}", a6.index)
        f = pd.DataFrame(index=a6.index)
        f["batch"], f["arm6"], f["arm5"], f["s_star6"] = name, arm6, arm5, ss6
        f["rank_A6"], f["rank_S6"], f["rank_A5"], f["rank_S5"] = a6["rank"], s6["rank"], a5["rank"], s5["rank"]
        f["source6"] = a6.source.map(SOURCES).to_numpy(object)
        f["instrument"] = s6.instrument.to_numpy(object)
        f["s_star_dump"] = a6.s_star.to_numpy()
        rows.append(f)
    F = pd.concat(rows)
    if F.index.duplicated().any() or set(F.index) != set(lists.molecule_id):
        raise SystemExit("frame molecules differ from the lists'")
    F["gate_out_list"] = gate_out_l.reindex(F.index).to_numpy(bool)
    F["rank_W"], F["rank_X"] = rank_w.reindex(F.index).to_numpy(np.int64), rank_x.reindex(F.index).to_numpy(np.int64)
    gin = F.arm6.to_numpy(object) == "a_prime"
    checks = {"lists SHA256 = replay.json": all(v["equal_replay"] for v in lists_rec.values()),
              "labels / stored pinned": all(v.get("pinned (ext_read_g6.FILES)", v.get("pinned")) for v in lab_rec.values()),
              "molecules 1,353": len(F) == 1353,
              "gate: lists gate_out = (G6 gl_gate arm == s)": bool(np.array_equal(F.gate_out_list.to_numpy(), ~gin)),
              "gate: arm = (A' dump s* >= .8)": bool(np.array_equal(gin, np.nan_to_num(F.s_star_dump.to_numpy(), nan=-1) >= 0.8)),
              "batch of the lists = frame batch": bool((bname_l.reindex(F.index).to_numpy(object) == F.batch.to_numpy(object)).all()),
              "RR(key_w rank) = RR(G6 S-arm dump answer rank) (molecules differing)": int((rr(F.rank_W) != rr(F.rank_S6)).sum())}
    # per molecule RR and d
    rr_a6 = rr(F.rank_A6)
    F["rr_W"] = np.where(gin, rr_a6, rr(F.rank_W))
    F["rr_X"] = np.where(gin, rr_a6, rr(F.rank_X))
    F["d"] = F.rr_X - F.rr_W
    # d12_6 (G6 vs G5x), gated RR in each run
    rr_cand = np.where(gin, rr_a6, rr(F.rank_S6))
    gin5 = F.arm5.to_numpy(object) == "a_prime"
    rr_g5 = np.where(gin5, rr(F.rank_A5), rr(F.rank_S5))
    F["d12"] = (rr_cand - rr_a6) - (rr_g5 - rr(F.rank_A5))
    F["a_rank_differ_G6_G5x"] = F.rank_A6.to_numpy() != F.rank_A5.to_numpy()
    main = F[F.batch != "myco"].join(stored)
    myco = F[F.batch == "myco"].copy()
    if len(main) != 1192 or main[["set", "subset", "high"]].isna().any().any() or len(myco) != 161:
        raise SystemExit("not the stored 1,192 / 161")
    e5 = pd.read_parquet(EXT5)
    if "molecule_id" in e5.columns:
        e5 = e5.set_index("molecule_id")
    e5.index = e5.index.astype(str)
    main["ext_P0"] = e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["ext_W"] = np.clip(main.ext_P0.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)
    main["ext_X"] = np.clip(main.ext_W.to_numpy() + main.d.to_numpy(), 0.0, 1.0)
    reh = json.loads(REHEARSAL.read_text())
    checks["d12_6 mean over the 1,192 = the rehearsal's d_ext (abs diff)"] = abs(float(main.d12.mean()) - reh["combined_input"]["d_ext"])
    checks["A' answer rank differs G6 vs G5x (1,353) = 30"] = int(F.a_rank_differ_G6_G5x.sum())
    checks["timsTOF queries = e180 u myco (647)"] = bool(np.array_equal(F.instrument.to_numpy(object) == "timstof",
                                                                     F.batch.isin(["e180", "myco"]).to_numpy())
                                                     and int((F.instrument == "timstof").sum()) == 647)
    checks["gate-in molecules d = 0"] = bool((F.d.to_numpy()[gin] == 0).all())
    checks["class-1-like (high) = G6 gate-in among the 1,192 (131)"] = bool(
        np.array_equal(main.high.to_numpy(bool), main.arm6.to_numpy(object) == "a_prime") and int(main.high.sum()) == 131)
    # groups (r12_check.groups' definitions) on the 1,192 in frame order
    dm = main.d.to_numpy(np.float64)
    G = {"all": np.ones(len(main), bool), "class-1-like": main.high.to_numpy(bool),
         "NP-like": (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()}
    for b in ("e180", "otherlight", "othernp", "r2"):
        G[f"batch {b}"] = (main.batch == b).to_numpy()
    for s, sub in (("ext", "e180"), ("ext", "np_like"), ("ext", "other"), ("r2", "AnalytiCon"), ("r2", "eMolecules")):
        G[f"{s} {sub}"] = ((main.set == s) & (main.subset == sub)).to_numpy()
    for src in SOURCES.values():
        G[f"answer source: {src}"] = (main.source6 == src).to_numpy()
    G["not gated (S arm)"] = (main.arm6 == "s").to_numpy()
    groups = {g: boot_se(dm[m]) for g, m in G.items() if m.any()}
    groups["MycoMSBase"] = boot_se(myco.d.to_numpy(np.float64))
    groups["all + MycoMSBase (1,353)"] = boot_se(F.d.to_numpy(np.float64))
    groups["all without e180 (706)"] = boot_se(dm[main.batch.to_numpy(object) != "e180"])
    tm = F.batch.isin(["e180", "myco"]).to_numpy()
    tims = boot_se(F.d.to_numpy(np.float64)[tm])
    # robustness: the bootstrap on another molecule order (sorted by id) -> another resampling realisation
    alt = {}
    for g, dvec in (("all", main.sort_index().d), ("timsTOF", F[tm].sort_index().d), ("MycoMSBase", myco.sort_index().d)):
        alt[g] = boot_se(dvec.to_numpy(np.float64))["se_boot"]
    gate_out = ~gin
    moves = {"gate-out molecules": int(gate_out.sum()),
             "answer rank up / down (gate-out)": [int(((F.rr_X > F.rr_W) & gate_out).sum()), int(((F.rr_X < F.rr_W) & gate_out).sum())],
             "answer gained / lost first place": [int(((F.rr_X == 1) & (F.rr_W != 1)).sum()), int(((F.rr_W == 1) & (F.rr_X != 1)).sum())]}
    kx = lists.groupby("molecule_id", sort=False).key_x.agg(tuple)
    kw = lists.groupby("molecule_id", sort=False).key_w.agg(tuple)
    moves["lists changed (1,353)"] = int((kx != kw.reindex(kx.index)).sum())
    moves["first place changed"] = int(sum(a[:1] != b[:1] for a, b in zip(kx, kw.reindex(kx.index))))
    xcol = {"ext_X below 0 / above 1": [int((main.ext_X < 0).sum()), int((main.ext_X > 1).sum())],
            "unclipped W + d outside [0, 1]": [int(((main.ext_W + main.d) < 0).sum()), int(((main.ext_W + main.d) > 1).sum())],
            "mean ext_X - ext_W": float((main.ext_X - main.ext_W).mean()), "mean ext_X - ext_P0": float((main.ext_X - main.ext_P0).mean()),
            "W column clip active (molecules)": int((main.ext_P0 + main.d12 != main.ext_W).sum())}
    out = {"kind": "xenc_p2_recompute_ext", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
           "inputs": {"labels": lab_rec, "lists": lists_rec, "replay_sha256": sha256(REPLAY), "ext_rr_g5_sha256": sha256(EXT5)},
           "checks": checks, "groups": groups, "timsTOF (e180 u MycoMSBase)": tims,
           "robustness: SE on molecules sorted by id": alt,
           "for_decide": {"d_ext": groups["all"]["mean"], "se_ext": groups["all"]["se_boot"], "n_ext": groups["all"]["n"],
                          "d_ext_tims": tims["mean"], "se_ext_tims": tims["se_boot"], "n_ext_tims": tims["n"],
                          "d_myco": groups["MycoMSBase"]["mean"], "se_myco": groups["MycoMSBase"]["se_boot"], "n_myco": groups["MycoMSBase"]["n"],
                          "x4_e180": groups["batch e180"]["mean"], "n_e180": groups["batch e180"]["n"],
                          "x4_np_like": groups["NP-like"]["mean"], "n_np_like": groups["NP-like"]["n"], "x6_myco": groups["MycoMSBase"]["mean"],
                          "a_prime_statistic": checks["A' answer rank differs G6 vs G5x (1,353) = 30"]},
           "moves": moves, "x_column": xcol}
    cols = ["batch", "arm6", "rank_A6", "rank_W", "rank_X", "rr_W", "rr_X", "d", "d12", "instrument"]
    pm = pd.concat([main[cols + ["set", "subset", "high", "ext_P0", "ext_W", "ext_X"]], myco[cols]])
    pm.to_parquet(OUT / "ext_molecules.parquet")
    out["ext_molecules_sha256"] = sha256(OUT / "ext_molecules.parquet")
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - T0
    (OUT / "ext.json").write_text(json.dumps(out, indent=1, default=float))
    fd = out["for_decide"]
    log(f"d_ext {fd['d_ext']:+.12f} (SE {fd['se_ext']:.12f}); tims {fd['d_ext_tims']:+.12f}; myco {fd['d_myco']:+.12f} "
        f"(SE {fd['se_myco']:.12f}); checks {checks}")


if __name__ == "__main__":
    main()
