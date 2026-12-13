#!/usr/bin/env python
"""C_STRICT: the B gate of the masked instances, and the two finals' answer ranks on the masked ranker inputs (decisions:
runs/probes/c_strict/decisions_pre_results.md). No model is refitted: every score comes from the production fold models.

    python score.py gate --name <name>     # s*' of the regenerated base queries -> affected_hi_<name>, masks_hi_<name> (high branch)
    python score.py score --name <name>    # -> runs/probes/c_strict/work/<name>/ranks.parquet (+ rows.parquet: answer rows)

Finals (stage2b_read.build; checked there against the stored constructions on all 93,348 view instances):
  A = 0.25 z(tree-M2 hot) + 0.25 z(tree-C hot) + 0.25 z(net-M2) + 0.25 z(net-C)     (z within the query of each group's seed mean)
  B = s* >= 0.8: v16sv (seed mean of three) ; else 0.5 z(tree-M2 hot) + 0.5 z(tree-C cold)
  veto: pool rows of runs/probes/ref_mismatch_t06 with neg_penalty < 0 get -1e6 (both finals, both branches)
Groups (fold k's models score fold k's rows): tree-M2 hot = runs/m3_20261025T063530Z, T092355Z, T130019Z (fold_<k>.txt) on the M2
table; tree-C hot = runs/probes/hot_c/hot_C_s{0,1,2}; tree-C cold = runs/probes/c_cold_prod/C_s{0,1,2} (the C table: the M2 table with
the six M2-family columns of the C inputs); net-M2 / net-C = /root/repro-a/runs/nn_rankers_repro_a/{M2,C}_s{0,1,2}/fold_<k>.pt (the
clean-clone fold models whose out-of-fold scores give every CV instance its registered rank, reproduce.md section 9); v16sv =
runs/m3_20261020T141723Z{_3,_2,} (seeds 0, 1, 2). Ranks: descending score, ties by (source, id), 0 when the answer is not listed.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
from blend_rankers import query_z  # noqa: E402

M1 = ROOT / "runs/m1_20261011T042236Z"
MASKS = ROOT / "runs/probes/c_strict/masks"
WORK = ROOT / "runs/probes/c_strict/work"
HOT = [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
HOT_C = [ROOT / "runs/probes/hot_c" / f"hot_C_s{s}" for s in range(3)]
COLD_C = [ROOT / "runs/probes/c_cold_prod" / f"C_s{s}" for s in range(3)]
NNR = Path("/root/repro-a/runs/nn_rankers_repro_a")
NET_M2 = [NNR / f"M2_s{s}" for s in range(3)]
NET_C = [NNR / f"C_s{s}" for s in range(3)]
HI16S = [ROOT / "runs" / r for r in ("m3_20261020T141723Z_3", "m3_20261020T141723Z_2", "m3_20261020T141723Z")]
VETO = ROOT / "runs/probes/ref_mismatch_t06/scores.parquet"
M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]
GATE = 0.8
C_OFFSET = 20_000_000
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def cmd_gate(args):
    """s*' = max s_lib over the M1 candidates left after the pool-scope masks (the M1 definition, checked in train_m3 --strict)."""
    w = WORK / args.name
    gen = Path((w / "gen_low.txt").read_text().strip())
    base_q = pd.read_parquet(gen / "queries.parquet", columns=["qidx"]).qidx.to_numpy()
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id", "s_lib"])
    cand = cand[cand.qidx.isin(base_q)]
    masks = pd.read_parquet(MASKS / f"masks_{args.name}.parquet")
    pm = masks[masks.scope.eq("pool") & (masks.pool_id >= 0)]
    drop = np.isin(cand.qidx.to_numpy(np.int64) * (1 << 31) + cand.pool_id.to_numpy(np.int64),
                   pm.qidx.to_numpy(np.int64) * (1 << 31) + pm.pool_id.to_numpy(np.int64))
    s_new = cand[~drop].groupby("qidx").s_lib.max().astype(np.float64).reindex(base_q).fillna(0.0)
    s_old = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "s_star"]).set_index("qidx").s_star.reindex(base_q)
    if args.name.startswith("eq") and not np.allclose(s_new.to_numpy(), s_old.to_numpy(), rtol=0, atol=1e-6):
        raise SystemExit("empty masks changed s*")
    out = pd.DataFrame({"qidx": base_q, "s_star_old": s_old.to_numpy(), "s_star_new": s_new.to_numpy()})
    out.to_parquet(w / "s_star.parquet", index=False)
    hi = out.qidx[out.s_star_new >= GATE].to_numpy()
    pd.DataFrame({"qidx": hi, "analog": True, "parent": True, "candidate": True, "extra": True}).to_parquet(MASKS / f"affected_hi_{args.name}.parquet", index=False)
    masks[masks.qidx.isin(hi)].to_parquet(MASKS / f"masks_hi_{args.name}.parquet", index=False)
    log(f"{len(base_q):,} regenerated base queries; s* >= {GATE}: {int((out.s_star_old >= GATE).sum()):,} before, {len(hi):,} after the masks")


class Ranks:
    """Answer rank per instance by descending score, ties by (source, id); 0 when the instance has no answer row."""

    def __init__(self, frame):
        q = frame.qidx.to_numpy(np.int64)
        self.inst, self.qpos = np.unique(q, return_inverse=True)
        ans = frame.is_answer.to_numpy(bool)
        cnt = np.bincount(self.qpos[ans], minlength=len(self.inst))
        if cnt.max(initial=0) > 1:
            raise SystemExit("instances with several answer rows")
        self.has = cnt == 1
        arow = np.full(len(self.inst), -1, np.int64)
        arow[self.qpos[ans]] = np.flatnonzero(ans)
        self.row_a = np.where(arow[self.qpos] >= 0, arow[self.qpos], 0)
        self.ok = arow[self.qpos] >= 0
        self.tie = (frame.source.to_numpy().astype(np.int64) << 40) | frame.id.to_numpy(np.int64)
        self.tie_a = self.tie[self.row_a]
        self.arow = arow

    def __call__(self, score):
        sa = score[self.row_a]
        before = self.ok & ((score > sa) | ((score == sa) & (self.tie < self.tie_a)))
        r = np.bincount(self.qpos, weights=before, minlength=len(self.inst)).astype(np.int64) + 1
        return np.where(self.has, r, 0)


def veto_of(frame):
    pen = pd.read_parquet(VETO)
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    return vetoed.get_indexer((frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24)
                              | frame.id.to_numpy(np.int64)) >= 0


def tree_scores(runs, table, fold, threads):
    import lightgbm as lgb
    out = []
    for r in runs:
        booster = lgb.Booster(model_file=str(Path(r) / f"fold_{fold}.txt"))
        names = booster.feature_name()
        x = np.column_stack([table[n].to_numpy(np.float32) for n in names])
        out.append(booster.predict(x, num_threads=threads).astype(np.float64))
    return out


def net_scores(runs, table, fold):
    from casmi.ranker.nn import NetRanker
    out = []
    for r in runs:
        net = NetRanker(Path(r) / f"fold_{fold}.pt")
        out.append(net.predict_table(table, net.features).astype(np.float64))
    return out


def seed_mean(xs):
    return np.mean(xs, axis=0)


def cmd_score(args):
    w = WORK / args.name
    parts, rows = [], []
    for k in range(5):
        fb, fc = w / f"cgen_base_f{k}.parquet", w / f"cgen_C_f{k}.parquet"
        if not fb.is_file():
            continue
        b = pd.read_parquet(fb)
        c = pq.read_table(fc, columns=["qidx", "is_answer", "source", "id"] + M2_FAMILY).to_pandas()
        for col in ("qidx", "is_answer", "source", "id"):
            if not np.array_equal(b[col].to_numpy(), c[col].to_numpy()):
                raise SystemExit(f"fold {k}: the C dump's rows differ from the base dump's ({col})")
        if not (b.fold.to_numpy() == k).all():
            raise SystemExit(f"fold {k}: rows of another fold")
        ct = b.copy()
        for n in M2_FAMILY:
            ct[n] = c[n].to_numpy()
        del c
        log(f"fold {k}: {len(b):,} C_gen rows, {b.qidx.nunique():,} instances")
        q = b.qidx.to_numpy()
        g = {"tree_M2": seed_mean(tree_scores(HOT, b, k, args.threads)), "tree_C_hot": seed_mean(tree_scores(HOT_C, ct, k, args.threads)),
             "tree_C_cold": seed_mean(tree_scores(COLD_C, ct, k, args.threads)), "net_M2": seed_mean(net_scores(NET_M2, b, k)),
             "net_C": seed_mean(net_scores(NET_C, ct, k))}
        z = {name: query_z(q, s) for name, s in g.items()}
        veto = veto_of(b)
        sa = 0.25 * z["tree_M2"] + 0.25 * z["tree_C_hot"] + 0.25 * z["net_M2"] + 0.25 * z["net_C"]
        sb = 0.5 * z["tree_M2"] + 0.5 * z["tree_C_cold"]
        rk = Ranks(b)
        ra, rb = rk(np.where(veto, sa - 1e6, sa)), rk(np.where(veto, sb - 1e6, sb))
        gen_rows = b.source.to_numpy() == 2
        n_gen = np.bincount(rk.qpos[gen_rows], minlength=len(rk.inst))
        part = pd.DataFrame({"qidx": rk.inst, "fold": k, "rank_A": ra, "rank_B_low": rb, "n_rows": np.bincount(rk.qpos, minlength=len(rk.inst)),
                             "n_generated": n_gen})
        ans = rk.arow >= 0
        ar = rk.arow[ans]
        part["answer_listed"] = ans
        part["answer_source"] = -1
        part.loc[ans, "answer_source"] = b.source.to_numpy()[ar]
        part["answer_fam_parents"] = 0.0
        part.loc[ans, "answer_fam_parents"] = b.fam_parents.to_numpy()[ar]
        part["q_s_star"] = pd.Series(b.q_s_star.to_numpy(), index=q).groupby(level=0).first().reindex(rk.inst).to_numpy()
        parts.append(part)
        rows.append(pd.DataFrame({"qidx": rk.inst[ans], "official_key": b.official_key.to_numpy()[ar], "score_A": sa[ar], "score_B_low": sb[ar],
                                  **{f"g_{n}": s[ar] for n, s in g.items()}}))
        pd.DataFrame({"qidx": q, "source": b.source.to_numpy(), "id": b.id.to_numpy(), "official_key": b.official_key.to_numpy(),
                      "is_answer": b.is_answer.to_numpy(bool), "s_A": sa, "s_B_low": sb, "veto": veto}).to_parquet(w / f"rows_f{k}.parquet", index=False)
        del b, ct, g, z
    ranks = pd.concat(parts, ignore_index=True)
    ranks["qidx_base"] = ranks.qidx - C_OFFSET
    # B: the gate on the masked s*; the high branch from the masked v16sv inputs
    s_star = pd.read_parquet(w / "s_star.parquet").set_index("qidx").s_star_new
    ranks["s_star_new"] = s_star.reindex(ranks.qidx_base).to_numpy()
    if np.isnan(ranks.s_star_new.to_numpy()).any():
        raise SystemExit("instances without s*'")
    ranks["rank_B_high"] = 0
    hi_file = w / "cgen_hi.parquet"
    high = ranks.s_star_new.to_numpy() >= GATE
    if high.any():
        h = pd.read_parquet(hi_file)
        hs = np.zeros(len(h))
        for k in sorted(h.fold.unique()):
            sel = (h.fold.to_numpy() == k)
            hs[sel] = seed_mean(tree_scores(HI16S, h[sel], int(k), args.threads))
        hrk = Ranks(h)
        hv = veto_of(h)
        hr = pd.Series(hrk(np.where(hv, hs - 1e6, hs)), index=hrk.inst)
        pd.DataFrame({"qidx": h.qidx.to_numpy(), "source": h.source.to_numpy(), "id": h.id.to_numpy(), "official_key": h.official_key.to_numpy(),
                      "is_answer": h.is_answer.to_numpy(bool), "s_hi": hs, "veto": hv}).to_parquet(w / "rows_hi.parquet", index=False)
        missing = ~np.isin(ranks.qidx.to_numpy()[high], hrk.inst)
        if missing.any():
            raise SystemExit(f"{int(missing.sum())} high-branch instances without high-branch inputs")
        ranks.loc[high, "rank_B_high"] = hr.reindex(ranks.qidx[high]).to_numpy()
        log(f"high branch: {int(high.sum()):,} instances")
    ranks["rank_B"] = np.where(high, ranks.rank_B_high, ranks.rank_B_low)
    ranks.to_parquet(w / "ranks.parquet", index=False)
    pd.concat(rows, ignore_index=True).to_parquet(w / "answer_rows.parquet", index=False)
    rr = lambda r: np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)  # noqa: E731
    log(f"{len(ranks):,} instances; MRR A {rr(ranks.rank_A).mean():.4f}, B {rr(ranks.rank_B).mean():.4f} (raw, unweighted)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gate", "score"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    {"gate": cmd_gate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
