#!/usr/bin/env python
"""XENC-M - independent recomputation of the two external readings:
  vs W     runs/probes/xenc/m/ext_read/ext_read.json               (933e6a3c...; m_read_ext.py on read_x_ext.py a58f18f9)
  vs X_P2  runs/probes/xenc/m/ext_read_vs_p2/ext_read_vs_p2.json   (b14ff59f...; m_read_ext.py --vs-p2)
Own implementation (numpy / pandas): nothing of m_read_ext, m_read, read_x_ext, read_x, decide_p2, ext_read_g6 or r12_check is imported
(their sources were read for the definitions). Inputs:
  W side    runs/probes/xenc/p2/deploy/equiv_final/src_e2e/lists_f<b>.parquet key_w (SHA256 = its replay.json)
  X_M       runs/probes/xenc/m/ext/lists_f<b>.parquet key_x (m_ext_rerank rows -> m_ext_lists; SHA256 = m/ext/lists.json)
  X_P2      runs/probes/xenc/m/ext_p2research/lists_f<b>.parquet key_x (P2's research-side rows p2/deploy/equiv_final/research ->
            m_ext_lists --p2-research; R22-g S7); cross-checked against P2's own src_l1 lists (key_x)
  labels    runs/probes/ext_v2/subs/labels.parquet (v2 800), runs/probes/casmi22_exam/rr.parquet (R2 392),
            runs/probes/myco_exam/data/labels.parquet (MycoMSBase 161); stored set / subset / high runs/probes/final_pair/ext_rr.parquet
  G6 / G5x  runs/probes/deploy5/ext6/G6_<b>, runs/probes/deploy5/ext_g5x/G5_<b> (A' dump, S-arm dump, gl_gate.csv)
  P0 ext    runs/probes/deploy5/ext/ext_rr_g5.parquet rr_N_pk
Per molecule: list rank = the smallest position whose key is the answer's official key (0 = not in the 25); gate-in (G6 arm a_prime)
molecules take G6's A' rank for every construction (d = 0); d = RR(X) - RR(ref). Frame order: batches e180, otherlight, othernp, r2,
then myco; within a batch the G6 A' dump's query order. SE = sd (ddof 1) of 2,000 molecule-bootstrap means, default_rng(0).
Writes runs/probes/xenc/m/recompute/ext.json and ext_molecules.parquet.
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
OUT = ROOT / "runs/probes/xenc/m/recompute"
SRC_E2E = ROOT / "runs/probes/xenc/p2/deploy/equiv_final/src_e2e"
SRC_L1 = ROOT / "runs/probes/xenc/p2/deploy/equiv_final/src_l1"
XM_LISTS = ROOT / "runs/probes/xenc/m/ext"
P2R_LISTS = ROOT / "runs/probes/xenc/m/ext_p2research"
G6 = ROOT / "runs/probes/deploy5/ext6"
G5X = ROOT / "runs/probes/deploy5/ext_g5x"
EXT5 = ROOT / "runs/probes/deploy5/ext/ext_rr_g5.parquet"
LABELS = {"v2": (ROOT / "runs/probes/ext_v2/subs/labels.parquet", "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79"),
          "r2": (ROOT / "runs/probes/casmi22_exam/rr.parquet", "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef"),
          "myco": (ROOT / "runs/probes/myco_exam/data/labels.parquet", "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1")}
STORED = (ROOT / "runs/probes/final_pair/ext_rr.parquet", "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43")
LIST_BATCH = ["e180", "myco", "otherlight", "othernp", "r2"]            # lists_f<b>
FRAME_BATCH = ["e180", "otherlight", "othernp", "r2", "myco"]           # the frame's order
SOURCES = {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"}
COLS = ["batch", "molecule_id", "qidx", "s_star", "gate_out", "pos", "key_w", "key_x"]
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
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def labels():
    out, rec = [], {}
    for k, (p, want) in LABELS.items():
        t = pd.read_parquet(p)
        if "molecule_id" in t.columns:
            t = t.set_index("molecule_id")
        s = t.official_key
        s.index = s.index.astype(str)
        out.append(s)
        rec[k] = {"sha256": sha256(p), "pinned": sha256(p) == want, "molecules": int(len(s))}
    lab = pd.concat(out)
    if lab.index.duplicated().any():
        raise SystemExit("a molecule in two label files")
    st = pd.read_parquet(STORED[0])
    if "molecule_id" in st.columns:
        st = st.set_index("molecule_id")
    st.index = st.index.astype(str)
    rec["stored ext_rr"] = {"sha256": sha256(STORED[0]), "pinned": sha256(STORED[0]) == STORED[1], "molecules": int(len(st))}
    return lab, st[["set", "subset", "high"]], rec


def dump_answers(d, lab):
    c = pd.read_parquet(Path(d) / "candidates.parquet", columns=["molecule_id", "official_key", "source", "rank"])
    q = pd.read_parquet(Path(d) / "queries.parquet", columns=["molecule_id", "s_star", "query_instrument"])
    q["molecule_id"] = q.molecule_id.astype(str)
    c["molecule_id"] = c.molecule_id.astype(str)
    ans = lab.reindex(c.molecule_id.to_numpy()).to_numpy(object)
    hit = c[(c.official_key.to_numpy(object) == ans)]
    best = hit.sort_values(["molecule_id", "rank"], kind="mergesort").drop_duplicates("molecule_id").set_index("molecule_id")
    return pd.DataFrame({"rank": best["rank"].reindex(q.molecule_id).fillna(0).astype(np.int64).to_numpy(),
                         "source": best.source.reindex(q.molecule_id).fillna(-1).astype(int).to_numpy(),
                         "s_star": q.s_star.to_numpy(np.float64), "instrument": q.query_instrument.astype(str).to_numpy(object)},
                        index=pd.Index(q.molecule_id.to_numpy(), name="molecule_id"))


def gate(run, index):
    g = pd.read_csv(Path(run) / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                    na_values={"s_star": ["", "NaN", "nan"]}, float_precision="round_trip").set_index("molecule_id")
    if set(g.index) != set(index) or len(g) != len(index):
        raise SystemExit(f"{run}: gate molecules differ")
    return g.arm.reindex(index).to_numpy(object), g.s_star.reindex(index).to_numpy(np.float64)


def a_lists(run):
    t = pd.read_csv(Path(run) / "gl_gate_arm_a_prime.csv", dtype=str, keep_default_na=False)
    return t.set_index("molecule_id").smiles


def read_lists(d):
    fr = []
    for b, name in enumerate(LIST_BATCH):
        t = pd.read_parquet(Path(d) / f"lists_f{b}.parquet", columns=COLS)
        t["molecule_id"] = t.molecule_id.astype(str)
        t["bname"] = name
        fr.append(t)
    return pd.concat(fr, ignore_index=True)


def list_rank(lists, lab, col):
    ans = lab.reindex(lists.molecule_id.to_numpy()).to_numpy(object)
    key = lists[col].to_numpy(object)
    ok = (key == ans) & pd.notna(ans) & (key != "")
    pos = np.where(ok, lists.pos.to_numpy(np.int64), 10 ** 9)
    first = pd.Series(pos, index=lists.molecule_id.to_numpy()).groupby(level=0).min()
    return first.where(first < 10 ** 9, 0).astype(np.int64)


def boot(d):
    d = np.asarray(d, np.float64)
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    m = d[idx].mean(axis=1)
    return {"mean": float(np.mean(d)), "n": int(len(d)), "se_boot": float(np.std(m, ddof=1)),
            "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))], "up": int((d > 0).sum()), "down": int((d < 0).sum()),
            "se_analytic": float(np.std(d, ddof=1) / np.sqrt(len(d)))}


def groups_of(main, myco, F, d_main, d_myco, d_all):
    G = {"all": np.ones(len(main), bool), "class-1-like": main.high.to_numpy(bool),
         "NP-like": (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()}
    for b in ("e180", "otherlight", "othernp", "r2"):
        G[f"batch {b}"] = (main.batch == b).to_numpy()
    for s, sub in (("ext", "e180"), ("ext", "np_like"), ("ext", "other"), ("r2", "AnalytiCon"), ("r2", "eMolecules")):
        G[f"{s} {sub}"] = ((main.set == s) & (main.subset == sub)).to_numpy()
    for src in SOURCES.values():
        G[f"answer source: {src}"] = (main.source6 == src).to_numpy()
    G["not gated (S arm)"] = (main.arm6 == "s").to_numpy()
    g = {k: boot(d_main[m]) for k, m in G.items() if m.any()}
    g["MycoMSBase"] = boot(d_myco)
    g["all + MycoMSBase (1,353)"] = boot(d_all)
    g["all without e180 (706)"] = boot(d_main[main.batch.to_numpy(object) != "e180"])
    tm = F.batch.isin(["e180", "myco"]).to_numpy()
    tims = boot(d_all[tm])
    fd = {"d_ext": g["all"]["mean"], "se_ext": g["all"]["se_boot"], "n_ext": g["all"]["n"], "d_ext_tims": tims["mean"],
          "se_ext_tims": tims["se_boot"], "n_ext_tims": tims["n"], "d_myco": g["MycoMSBase"]["mean"], "se_myco": g["MycoMSBase"]["se_boot"],
          "n_myco": g["MycoMSBase"]["n"], "x4_e180": g["batch e180"]["mean"], "se_x4_e180": g["batch e180"]["se_boot"], "n_e180": g["batch e180"]["n"],
          "x4_np_like": g["NP-like"]["mean"], "se_x4_np_like": g["NP-like"]["se_boot"], "n_np_like": g["NP-like"]["n"],
          "x6_myco": g["MycoMSBase"]["mean"], "se_x6_myco": g["MycoMSBase"]["se_boot"],
          "d_ext e180 (report)": g["batch e180"]["mean"], "d_ext other three batches (report)": g["all without e180 (706)"]["mean"]}
    return g, tims, fd


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab, stored, lab_rec = labels()
    rep = json.loads((SRC_E2E / "replay.json").read_text())
    lj_m = json.loads((XM_LISTS / "lists.json").read_text())
    lj_p = json.loads((P2R_LISTS / "lists.json").read_text())
    W = read_lists(SRC_E2E)
    XMl = read_lists(XM_LISTS)
    P2l = read_lists(P2R_LISTS)
    L1l = read_lists(SRC_L1)
    checks = {}
    for b in range(5):
        checks[f"src_e2e lists_f{b} SHA256 = replay.json"] = sha256(SRC_E2E / f"lists_f{b}.parquet") == rep["batches"][str(b)]["lists_sha256"]
        checks[f"m/ext lists_f{b} SHA256 = lists.json"] = sha256(XM_LISTS / f"lists_f{b}.parquet") == lj_m["batches"][str(b)]["lists_sha256"]
        checks[f"m/ext_p2research lists_f{b} SHA256 = lists.json"] = sha256(P2R_LISTS / f"lists_f{b}.parquet") == lj_p["batches"][str(b)]["lists_sha256"]
    for nm, t in (("X_M lists", XMl), ("X_P2 research lists", P2l), ("P2 src_l1 lists", L1l)):
        same = bool(len(t) == len(W) and all(np.array_equal(t[c].to_numpy(), W[c].to_numpy()) for c in ("batch", "molecule_id", "qidx", "gate_out", "pos", "key_w"))
                    and np.array_equal(t.s_star.to_numpy(np.float64), W.s_star.to_numpy(np.float64), equal_nan=True))
        checks[f"{nm}: W side (batch, molecule, qidx, s*, gate_out, pos, key_w) = src_e2e's"] = same
    checks["X_P2 research lists key_x = P2 src_l1 key_x (rows differing)"] = int((P2l.key_x.to_numpy(object) != L1l.key_x.to_numpy(object)).sum())
    checks["report: X_P2 research lists key_x vs P2 src_e2e key_x (rows differing)"] = int((P2l.key_x.to_numpy(object) != W.key_x.to_numpy(object)).sum())
    rank = {"W": list_rank(W, lab, "key_w"), "XM": list_rank(XMl, lab, "key_x"), "P2": list_rank(P2l, lab, "key_x"),
            "P2e2e (report)": list_rank(W, lab, "key_x")}
    gout = W.groupby("molecule_id").gate_out.agg(["min", "max"])
    if not (gout["min"] == gout["max"]).all():
        raise SystemExit("gate_out not constant within a molecule")
    rows = []
    acmp = {}
    for name in FRAME_BATCH:
        a6 = dump_answers(G6 / f"G6_{name}" / "candidate_dump_gl_off", lab)
        s6 = dump_answers(G6 / f"G6_{name}" / "candidate_dump", lab).reindex(a6.index)
        a5 = dump_answers(G5X / f"G5_{name}" / "candidate_dump_gl_off", lab).reindex(a6.index)
        s5 = dump_answers(G5X / f"G5_{name}" / "candidate_dump", lab).reindex(a6.index)
        arm6, ss6 = gate(G6 / f"G6_{name}", a6.index)
        arm5, _ = gate(G5X / f"G5_{name}", a6.index)
        l6, l5 = a_lists(G6 / f"G6_{name}"), a_lists(G5X / f"G5_{name}")
        acmp[name] = {"molecules": int(len(a6)), "a_answer_rank_differ": int((a6["rank"].to_numpy() != a5["rank"].to_numpy()).sum()),
                      "a_lists_differ": int((l6.reindex(a6.index).to_numpy(object) != l5.reindex(a6.index).to_numpy(object)).sum())}
        f = pd.DataFrame(index=a6.index)
        f["batch"], f["arm6"], f["arm5"], f["s_star6"] = name, arm6, arm5, ss6
        f["rank_A6"], f["rank_S6"], f["rank_A5"], f["rank_S5"] = a6["rank"], s6["rank"], a5["rank"], s5["rank"]
        f["source6"] = a6.source.map(SOURCES).to_numpy(object)
        f["instrument"] = s6.instrument.to_numpy(object)
        f["s_star_dump"] = a6.s_star.to_numpy()
        rows.append(f)
    F = pd.concat(rows)
    if F.index.duplicated().any() or set(F.index) != set(W.molecule_id):
        raise SystemExit("frame molecules differ from the lists'")
    gin = F.arm6.to_numpy(object) == "a_prime"
    checks["molecules 1,353"] = len(F) == 1353
    checks["gate: lists gate_out = (G6 arm == s)"] = bool(np.array_equal(gout["min"].astype(bool).reindex(F.index).to_numpy(), ~gin))
    checks["gate: arm = (A' dump s* >= .8)"] = bool(np.array_equal(gin, np.nan_to_num(F.s_star_dump.to_numpy(), nan=-1) >= 0.8))
    rr_a6 = rr(F.rank_A6)
    RR = {}
    for k, r in rank.items():
        F[f"rank_{k}"] = r.reindex(F.index).to_numpy(np.int64)
        RR[k] = np.where(gin, rr_a6, rr(F[f"rank_{k}"]))
        F[f"rr_{k}"] = RR[k]
    checks["RR(key_w rank) = RR(G6 S-arm dump rank) (molecules differing)"] = int((rr(F.rank_W) != rr(F.rank_S6)).sum())
    rr_cand = np.where(gin, rr_a6, rr(F.rank_S6))
    gin5 = F.arm5.to_numpy(object) == "a_prime"
    F["d12"] = (rr_cand - rr_a6) - (np.where(gin5, rr(F.rank_A5), rr(F.rank_S5)) - rr(F.rank_A5))
    a_stat = int((F.rank_A6.to_numpy() != F.rank_A5.to_numpy()).sum())
    checks["timsTOF queries = e180 u myco (647)"] = bool(np.array_equal(F.instrument.to_numpy(object) == "timstof", F.batch.isin(["e180", "myco"]).to_numpy())
                                                     and int((F.instrument == "timstof").sum()) == 647)
    F["d_vsW"] = RR["XM"] - RR["W"]
    F["d_vsP2"] = RR["XM"] - RR["P2"]
    F["d_P2e2e_vsW (report)"] = RR["P2e2e (report)"] - RR["W"]
    checks["gate-in molecules: d = 0 (both pairings)"] = bool((F.d_vsW.to_numpy()[gin] == 0).all() and (F.d_vsP2.to_numpy()[gin] == 0).all())
    main = F[F.batch != "myco"].join(stored)
    myco = F[F.batch == "myco"].copy()
    if len(main) != 1192 or main[["set", "subset", "high"]].isna().any().any() or len(myco) != 161:
        raise SystemExit("not the stored 1,192 / 161")
    checks["class-1-like (high) = G6 gate-in among the 1,192 (131)"] = bool(np.array_equal(main.high.to_numpy(bool), main.arm6.to_numpy(object) == "a_prime")
                                                                            and int(main.high.sum()) == 131)
    e5 = pd.read_parquet(EXT5)
    if "molecule_id" in e5.columns:
        e5 = e5.set_index("molecule_id")
    e5.index = e5.index.astype(str)
    main["ext_P0"] = e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["ext_W"] = np.clip(main.ext_P0.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)
    main["ext_X"] = np.clip(main.ext_W.to_numpy() + main.d_vsW.to_numpy(), 0.0, 1.0)
    out = {"kind": "xenc_m_recompute_ext", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
           "inputs": {"labels": lab_rec, "replay.json": sha256(SRC_E2E / "replay.json"), "m/ext/lists.json": sha256(XM_LISTS / "lists.json"),
                      "m/ext_p2research/lists.json": sha256(P2R_LISTS / "lists.json"), "ext_rr_g5": sha256(EXT5),
                      "lists sha256": {f"{n}/lists_f{b}": sha256(d / f"lists_f{b}.parquet") for n, d in (("src_e2e", SRC_E2E), ("m_ext", XM_LISTS),
                                                                                                         ("p2research", P2R_LISTS)) for b in range(5)}},
           "checks": checks, "a_prime_consistency": {"statistic": a_stat, "threshold": 60, "pass": a_stat <= 60, "per batch": acmp,
                                                     "a_lists_differ (report)": int(sum(v["a_lists_differ"] for v in acmp.values()))}}
    for mode, col in (("vs_W", "d_vsW"), ("vs_P2", "d_vsP2"), ("report: X_P2 (src_e2e) vs W", "d_P2e2e_vsW (report)")):
        g, tims, fd = groups_of(main, myco, F, main[col].to_numpy(np.float64), myco[col].to_numpy(np.float64), F[col].to_numpy(np.float64))
        if mode == "vs_W":
            fd["a_prime_statistic"] = a_stat
        gate_out = ~gin
        ref = {"vs_W": "W", "vs_P2": "P2", "report: X_P2 (src_e2e) vs W": "W"}[mode]
        mine = {"vs_W": "XM", "vs_P2": "XM", "report: X_P2 (src_e2e) vs W": "P2e2e (report)"}[mode]
        moves = {"gate-out molecules": int(gate_out.sum()), "RR differs (gate-out)": int(((F[col] != 0).to_numpy() & gate_out).sum()),
                 "better / worse": [int((F[col] > 0).sum()), int((F[col] < 0).sum())],
                 "answer gained / lost first place": [int(((RR[mine] == 1) & (RR[ref] != 1)).sum()), int(((RR[ref] == 1) & (RR[mine] != 1)).sum())]}
        out[mode] = {"for_decide": fd, "groups": g, "timsTOF (e180 u MycoMSBase)": tims, "moves": moves}
        log(f"{mode}: d_ext {fd['d_ext']:+.12f} (SE {fd['se_ext']:.12f}); tims {fd['d_ext_tims']:+.12f}; myco {fd['d_myco']:+.12f} (SE {fd['se_myco']:.12f})")
    kx = XMl.groupby("molecule_id", sort=False).key_x.agg(tuple)
    kw = W.groupby("molecule_id", sort=False).key_w.agg(tuple).reindex(kx.index)
    out["vs_W"]["moves"]["lists changed (1,353)"] = int((kx != kw).sum())
    out["vs_W"]["moves"]["first place changed"] = int(sum(a[:1] != b[:1] for a, b in zip(kx, kw)))
    out["x_column"] = {"ext_X below 0 / above 1 (clip)": [int(((main.ext_W + main.d_vsW) < 0).sum()), int(((main.ext_W + main.d_vsW) > 1).sum())],
                       "mean ext_X - ext_W": float((main.ext_X - main.ext_W).mean())}
    cols = ["batch", "arm6", "rank_A6", "rank_W", "rank_XM", "rank_P2", "rr_W", "rr_XM", "rr_P2", "d_vsW", "d_vsP2", "d12", "instrument"]
    pm = pd.concat([main[cols + ["set", "subset", "high", "ext_P0", "ext_W", "ext_X"]], myco[cols]])
    pm.to_parquet(OUT / "ext_molecules.parquet")
    out["ext_molecules_sha256"] = sha256(OUT / "ext_molecules.parquet")
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - T0
    (OUT / "ext.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"checks {json.dumps(checks)}")


if __name__ == "__main__":
    main()
