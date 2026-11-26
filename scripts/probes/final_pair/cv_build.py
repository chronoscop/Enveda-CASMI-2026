#!/usr/bin/env python
"""FINAL-PAIR step 1: per-instance answer ranks / RR and top-1 keys of candidate second finals on the five folds' 93,348 CV view
instances, from stored out-of-fold scores only (no refit).

Groups (stage2b_read: each group's seed mean -> query z): H = tree-M2 hot, HC = tree-C hot, NM = net-M2, NC = net-C, CC = tree-C cold.
High branch V = v16sv (seed mean of three, its own candidate rows). Veto -1e6 as stage2b_read (ref_mismatch_t06, neg_penalty < 0).
Constructions (low-branch score; 'g' = gated: s* >= 0.8 -> V):
  A      = .25 (H + HC + NM + NC), ungated             (final A v34 without G1; must equal nn_retest/blend/four)
  B      = g | .5 H + .5 CC                            (final B v27 = v36 on CV; must equal c_cold_prod/blend/x17_C_g16)
  B_u    = .5 H + .5 CC, ungated
  A_g    = g | A
  Mix_g  = g | .5 A + .5 (.5 H + .5 CC)
  Five   = .2 (H + HC + NM + NC + CC), ungated
  A_cc   = .25 (H + CC + NM + NC), ungated            (A with the cold C trees in place of the hot ones)
  CC_g   = g | CC
  H      = H, ungated                                   (the tuned hot trees alone)
  *_ng   = the same with every generated candidate removed (low and high branch): generated answers -> rank 0
Stored (ranks only): four_g17 (A, high branch v17), two_g17 (A'' = v30), x17_base_g16 (V22 = old final B).
Ranks: descending score, ties by (source, id) ascending (= seed_average.answer_ranks); instances whose stored rank is 0 keep 0.
Writes runs/probes/final_pair/cv_ranks.parquet and cv_build.json (reproduction checks).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "dreams_ft"))
sys.path.insert(0, str(ROOT / "scripts"))
import stage2b_read as S2B  # noqa: E402

OUT = ROOT / "runs" / "probes" / "final_pair"
V16 = [ROOT / "runs" / r for r in ("m3_20261020T141723Z_3", "m3_20261020T141723Z_2", "m3_20261020T141723Z")]
STORED = {"four_g17": ROOT / "runs/probes/nn_retest/blend/four_g17", "two_g17": ROOT / "runs/probes/nn_retest/blend/two_g17",
          "x17_base_g16": ROOT / "runs/probes/c_cold_prod/blend/x17_base_g16"}
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


class Lists:
    """Candidate rows sorted by query: fast answer rank and top-1 per query."""

    def __init__(self, qidx, source, ident, is_answer, inst):
        self.inst = inst                                   # the instances (qidx) in output order
        pos = pd.Series(np.arange(len(inst)), index=inst)
        self.q = pos.reindex(qidx).to_numpy()
        if np.isnan(self.q.astype(float)).any():
            raise SystemExit("rows of unknown instances")
        self.q = self.q.astype(np.int64)
        if not (np.diff(self.q) >= 0).all():
            raise SystemExit("rows not sorted by instance")
        self.Q = len(inst)
        self.key = (source.astype(np.int64) << 40) | ident.astype(np.int64)
        self.source = source
        self.start = np.searchsorted(self.q, np.arange(self.Q))
        self.nonempty = np.bincount(self.q, minlength=self.Q) > 0
        ans = np.flatnonzero(is_answer)
        if len(np.unique(self.q[ans])) != len(ans):
            raise SystemExit("more than one answer row in a query")
        self.ans_row = np.full(self.Q, -1, np.int64)
        self.ans_row[self.q[ans]] = ans
        self.ans_source = np.where(self.ans_row >= 0, source[np.maximum(self.ans_row, 0)], -1)

    def rank_top(self, score, drop=None):
        """(answer rank per instance, 0 = no answer row or dropped; top-1 key per instance, -1 = empty list)."""
        s = score.astype(np.float64)
        keep = np.ones(len(s), bool) if drop is None else ~drop
        s = np.where(keep, s, -np.inf)
        has = self.ans_row >= 0
        ar = np.maximum(self.ans_row, 0)
        a_s = np.where(has, s[ar], np.nan)
        a_k = np.where(has, self.key[ar], 0)
        rs, rk = a_s[self.q], a_k[self.q]
        better = ((s > rs) | ((s == rs) & (self.key < rk))) & keep
        cnt = np.bincount(self.q, weights=better, minlength=self.Q)
        rank = np.where(has & np.isfinite(a_s), cnt + 1, 0).astype(np.int64)
        ne = self.nonempty
        mx = np.full(self.Q, -np.inf)
        mx[ne] = np.maximum.reduceat(s, self.start[ne])
        at_max = (s == mx[self.q]) & np.isfinite(s)
        big = np.iinfo(np.int64).max
        kk = np.where(at_max, self.key, big)
        top = np.full(self.Q, big)
        top[ne] = np.minimum.reduceat(kk, self.start[ne])
        top = np.where(top == big, -1, top)
        return rank, top


def veto_mask(frame):
    pen = pd.read_parquet(S2B.VETO / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    key = lambda qb, s, i: (np.asarray(qb, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    vetoed = pd.Index(key(pen.qidx, pen.source, pen.id))
    return vetoed.get_indexer(key(frame.qidx_base, frame.source, frame.id)) >= 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = S2B.Template()
    res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
    inst = res.qidx.to_numpy()
    f = t.frame
    L = Lists(f.qidx.to_numpy(), f.source.to_numpy(), f.id.to_numpy(), f.is_answer.to_numpy(bool), inst)
    log(f"low frame {len(f):,} rows; veto {t.veto.mean():.4f}")
    groups = {"H": S2B.HOT, "HC": S2B.HOT_C, "NM": S2B.NET_M2, "NC": S2B.NET_C, "CC": S2B.COLD_C}
    z = {}
    for g, runs in groups.items():
        z[g] = t.group_z(runs)
        log(f"group {g} z done")
    stored_rank = res.rank_m3.to_numpy()
    listed = stored_rank > 0
    gen = f.source.to_numpy() == 2
    low = {"A": 0.25 * (z["H"] + z["HC"] + z["NM"] + z["NC"]), "Blow": 0.5 * z["H"] + 0.5 * z["CC"]}
    low["Mix"] = 0.5 * low["A"] + 0.5 * low["Blow"]
    low["Five"] = 0.2 * (z["H"] + z["HC"] + z["NM"] + z["NC"] + z["CC"])
    low["A_cc"] = 0.25 * (z["H"] + z["CC"] + z["NM"] + z["NC"])
    low["CC"] = z["CC"]
    low["H"] = z["H"]
    del z
    low_r, low_t = {}, {}
    for name, s in low.items():
        sv = np.where(t.veto, s - 1e6, s)
        for ng in (False, True):
            r, tp = L.rank_top(sv, drop=gen if ng else None)
            r = np.where(listed, r, 0)
            low_r[name + ("_ng" if ng else "")], low_t[name + ("_ng" if ng else "")] = r, tp
        log(f"low {name} ranked")
    del low
    # high branch V (its own rows)
    vf = pq.read_table(V16[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"]).to_pandas()
    vs = np.mean([pq.read_table(r / "oof.parquet", columns=["m3"])["m3"].to_numpy().astype(np.float64) for r in V16], axis=0)
    vveto = veto_mask(vf)
    LV = Lists(vf.qidx.to_numpy(), vf.source.to_numpy(), vf.id.to_numpy(), vf.is_answer.to_numpy(bool), inst)
    vsv = np.where(vveto, vs - 1e6, vs)
    v_r, v_t = LV.rank_top(vsv)
    v_r_ng, v_t_ng = LV.rank_top(vsv, drop=vf.source.to_numpy() == 2)
    hi_stored = pd.read_parquet(S2B.HIGH_B / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(inst).to_numpy()
    v_r = np.where(hi_stored > 0, v_r, 0)
    v_r_ng = np.where(hi_stored > 0, v_r_ng, 0)
    hi = res.s_star.to_numpy(np.float64) >= 0.8
    check = {"V_vs_v_hi16s_equal_high": int((v_r[hi] == hi_stored[hi]).sum()), "high": int(hi.sum()),
             "V_vs_v_hi16s_equal_all": int((v_r == hi_stored).sum())}
    log(f"V reproduces v_hi16s on {check['V_vs_v_hi16s_equal_high']:,} / {check['high']:,} high instances")
    del vf, vs, vsv
    ranks, tops = {}, {}
    plan = {"A": ("A", False), "B": ("Blow", True), "B_u": ("Blow", False), "A_g": ("A", True), "Mix_g": ("Mix", True),
            "Five": ("Five", False), "A_cc": ("A_cc", False), "CC_g": ("CC", True), "H": ("H", False)}
    for name, (lowname, g) in plan.items():
        for ng in (False, True):
            ln = lowname + ("_ng" if ng else "")
            r, tp = low_r[ln].copy(), low_t[ln].copy()
            if g:
                r = np.where(hi, v_r_ng if ng else v_r, r)
                # top-1 of the high branch: its own candidate table; generated ids are table-local -> flagged (source 2 in the key)
                tp = np.where(hi, (v_t_ng if ng else v_t), tp)
            ranks[name + ("_ng" if ng else "")], tops[name + ("_ng" if ng else "")] = r, tp
    for name, p in (("A", S2B.STORED_A), ("B", S2B.STORED_B)):
        st = pd.read_parquet(p / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(inst).to_numpy()
        check[f"{name}_equal_stored"] = int((st == ranks[name]).sum())
        log(f"{name} equals {p.name}: {check[f'{name}_equal_stored']:,} / {len(inst):,}")
    for name, p in STORED.items():
        ranks[name] = pd.read_parquet(p / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(inst).to_numpy()
    out = pd.DataFrame({"qidx": inst, "high": hi, "ans_source_low": L.ans_source})
    for k, v in ranks.items():
        out[f"rank_{k}"] = v
    for k, v in tops.items():
        out[f"top_{k}"] = v
    out.to_parquet(OUT / "cv_ranks.parquet", index=False)
    (OUT / "cv_build.json").write_text(json.dumps(check, indent=1))
    log("written", check)


if __name__ == "__main__":
    main()
