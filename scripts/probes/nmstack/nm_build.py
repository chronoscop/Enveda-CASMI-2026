#!/usr/bin/env python
"""NMSTACK builder (registration runs/probes/nmstack/registration.md, sha256 f257ce22...; sections 1, 2, 4, 9).

Stages (one fold at a time, one process: the GPU, for the networks, is used by this process alone under /tmp/casmi_gpu.lock):
  --stage gates   P only (registration section 0: no N-conditioned score of a ranker with g1 columns, no combined construction's rank,
                  no fold-k reading of the g1 networks). Gates E1 (alias off, P: the old four groups' A against cv_ranks rank_A, all
                  93,348), E2 (alias on, P: A'_P against popkey/ranks.parquet rank_A_new, >= 99.9% equal, every view's MRR within .0002),
                  E3 (alias off, P: H_g1 / HC_g1 against their stored oof_f<k>.npy bit for bit; report: the networks against their stored
                  training-time out-of-fold scores, the old trees against the stored OOF), E4 (alias off: A_N and A_UPBAG on UPBAG's
                  sample against upbag/rr_main.parquet, >= 99.9% equal; old four groups, no g1 column), E5 (E4b-1 / E4b-2 of UPBAG 12.6 /
                  appendix B on the 200 e5 base queries: bag(P, rescored P) of the old four groups, alias on and off), E7 (C_strict
                  lists, alias off, P: RR against cstrict_rr.parquet A_batch, >= 99.5% equal), E9 (A_np^seen: P_seen against M-1's
                  stored seen ranks, 235 / 235), and the rebuild checks (P forward columns and official-key popularity columns equal the
                  dumps bit for bit; N covers every row). Writes runs/probes/nmstack/read/gates.json and gates_ranks_f<k>.parquet.
  --stage full    every condition (P / N realizations x popularity alias on / off), every group (old four, g1 four, CC), every
                  construction of nm_core.construction_plan on the main rows, the C_strict lists and the A_np^seen rows. Writes
                  read/ranks_{main,cs,seen}_f<k>.parquet and read/build_full.json. Part of the single reading (registration 0).
  --stage dry     the N := P dry run (gate E6) on a subset (the e5 base queries' instances, 30 regenerated C_strict instances and the
                  A_np^seen instances per fold): N's raw scores are read (coverage checked) and then replaced by P's; checks
                  S == G_P, U == A'_P (and per seed, alias off, the hhc variant) bit for bit on the fused scores. Writes only booleans
                  (read/dry_e6.json); no rank and no RR of any construction.
  --stage judge   appendix B.4 step 3: the gates judged again from the gates run's stored files (read/gates.json, gates_ranks.parquet,
                  e5_diag.json, build_checks.json), gate E5 by appendix B.1's revised E4b-1; no ranker prediction, no new rank. Writes
                  read/gates_rejudged.json; read/gates.json stays as written by the gates run.

    CASMI_CPUS=38 PYTHONPATH=/root/wt-nmstack/src /root/Enveda-CASMI-2026/.venv/bin/python -u scripts/probes/nmstack/nm_build.py --stage gates
"""
import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("CASMI_CPUS", "38"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as C  # noqa: E402
from nm_core import log  # noqa: E402

RD = C.OUT / "read"
DRY = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad/nmread/dry")
REG_SHA = "f257ce22411d59ac1c99e08d179f3b1f46a30bb2d2812507524257b504e47134"
REG_BYTES = 10989          # the frozen registration (sections 0-9); dated appendices follow
# gate E5, E4b-1 as revised by appendix B.1 (registration_appendix_B.md, 2026-11-30): share of instances with the same RR@25 (the line
# of E7 / UPBAG E2), |mean RR@25 difference| (the line of E2), and per differing instance |rank change| and the list's largest |ll
# change| (UPBAG appendix B's lines) with a near-tie cluster under P (an ll within 1e-6 of another candidate of the same source)
E5_SHARE, E5_MEAN, E5_DRANK, E5_DLL, E5_TIE = 0.995, 0.0002, 2, 1e-3, 1e-6
RANK_COLS = [c for c in C.FORWARD if c.endswith("_rank") or c.endswith("_rank_src")]


def rr25(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank >= 1) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def rss_gb():
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            if line.startswith("total_rss "):
                return int(line.split()[1]) / 1e9
    except OSError:
        pass
    return float("nan")


# ---------------------------------------------------------------------------------------------------------------------------------
class Fold:
    """One fold's main rows (optionally whole instances of a subset): template keys, X with the base dump's 73 features and the g1
    columns, the C dump's M2 family, raw P (and N) forward scores and the derived blocks."""

    def __init__(self, k, res, inst=None, want_n=True, rep=None):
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
        g1 = pq.read_table(str(C.G1_FEATS).format(k=k), columns=["qidx", "is_answer"] + C.G1F)
        if inst is not None:
            g1 = g1.take(pa.array(pos))
        if not (np.array_equal(g1["qidx"].to_numpy(), self.q)
                and np.array_equal(g1["is_answer"].to_numpy(zero_copy_only=False).astype(bool), tpl.is_answer.to_numpy(bool))):
            raise SystemExit(f"fold {k}: g1 feature rows differ")
        for c in C.G1F:
            X[:, C.CI[c]] = g1[c].to_numpy(zero_copy_only=False).astype(np.float32)
        rep["g1_nan_share"] = float(np.isnan(X[:, C.CI["mfg1_ll"]]).mean())
        del g1
        self.X = X
        self.B = C.Blocks(X)
        qb, src, ids = tpl.qidx_base.to_numpy(), tpl.source.to_numpy(), tpl.id.to_numpy()
        bases = np.unique(qb)
        self.raw = {"P": {}, "N": {}}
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
        if want_n:
            for fam in C.FAMILIES:
                ll, cos, miss = C.lookup(C.read_scores(C.n_runs("n", fam), bases), qb, src, ids)
                rep[f"N_missing_{fam}"] = miss
                if miss:
                    raise SystemExit(f"fold {k}: {miss:,} rows without an N score ({fam})")
                fin = np.isfinite(ll) & np.isfinite(self.raw["P"][fam][0])
                rep[f"N_vs_P_ll_corr_{fam}"] = float(np.corrcoef(ll[fin], self.raw["P"][fam][0][fin])[0, 1])
                rep[f"N_P_nonfinite_pattern_equal_{fam}"] = bool(np.array_equal(np.isfinite(ll), np.isfinite(self.raw["P"][fam][0])))
                self.raw["N"][fam] = (ll, cos)
        off, on, hidden = C.pop_blocks(self.q, src, ids, self.pub, self.gen, res)
        rep["pop_off_rebuild_equal_dump"] = bool(C.same_bits(off, X[:, [C.CI[c] for c in C.POPF]]))
        if not rep["pop_off_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: the official-key popularity columns are not reproduced")
        rep["pop_rows_changed_by_alias"] = int((off != on).any(axis=1).sum())
        rep["pop_hidden_rows"] = int(hidden)
        self.B.add("pop", "off", off)
        self.B.add("pop", "on", on)
        self.B.state["pop"] = "off"
        self.B.add("m2", "base", X[:, [C.CI[c] for c in C.M2F]].copy())
        self.B.add("m2", "C", cm2)
        self.B.state["m2"] = "base"
        self.veto = C.veto_of(qb, src, ids)
        self.rep = rep

    def set_n(self, raw_n, name="N"):
        self.B.add("fwd", name, C.derive(self.q, self.pub, self.gen, raw_n))

    def predict_all(self, need, preds, tag=""):
        """need: {cond: groups}; cond = '<fwd>_<pop>'. Fills preds[(group, seed, cond)]."""
        for cond, groups in need.items():
            fwd, pop = cond.split("_")
            for table in ("base", "C"):
                gs = [g for g in groups if C.GROUPS[g][2] == table]
                if not gs:
                    continue
                self.B.set(fwd=fwd, pop=pop, m2=table)
                for g in gs:
                    for s in range(3):
                        preds[(g, s, cond)] = C.predict(g, s, self.k, self.X, self.q)
                log(f"{tag} fold {self.k} {cond} {table}: {', '.join(gs)} predicted (rss {rss_gb():.1f} GB)")
        return preds

    def ranker(self, res_listed):
        return C.MainRanks(self.q, self.rows.source.to_numpy(), self.rows.id.to_numpy(), self.rows.is_answer.to_numpy(bool), res_listed)


def sub_fold(F, mask):
    """A Fold restricted to rows (whole instances) without reloading: shares nothing mutable with F."""
    G = Fold.__new__(Fold)
    G.k = F.k
    G.rows = F.rows[mask].reset_index(drop=True)
    G.X = F.X[mask].copy()
    G.q = F.q[mask]
    G.pub, G.gen = F.pub[mask], F.gen[mask]
    G.B = C.Blocks(G.X)
    for (blk, name), v in F.B.data.items():
        G.B.add(blk, name, v[mask])
    G.B.state = dict(F.B.state)
    G.raw = {r: {fam: (v[0][mask], v[1][mask]) for fam, v in d.items()} for r, d in F.raw.items()}
    G.veto = F.veto[mask]
    G.rep = {}
    return G


def slice_preds(preds, mask):
    return {kk: v[mask] for kk, v in preds.items()}


def zfused(preds, q, groups, cond, seeds=(0, 1, 2), avg_with=None):
    """Fused A-type score: .25 sum of the groups' query z; avg_with = a second cond (output-layer average of two realizations)."""
    zs = {}
    for g in groups:
        m = C.group_mean(preds, g, cond, seeds)
        if avg_with is not None:
            m = 0.5 * (m + C.group_mean(preds, g, avg_with, seeds))
        zs[g] = C.query_z(q, m)
    return C.fused(zs, tuple(groups))


# ---------------------------------------------------------------------------------------------------------------------------------
class CSFold:
    """The C_strict lists of fold k (regenerated qualifying instances; runs/probes/c_strict/work/batch/cgen_{base,C}_f<k>)."""

    def __init__(self, k, res, inst=None, want_n=True, want_g1=True, rep=None):
        rep = {} if rep is None else rep
        self.k = k
        cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
        qual = cs.qidx[cs.B_batch.notna()].to_numpy()
        regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold", "s_star_new"])
        regen = regen[regen.fold == k]
        q_cs = np.intersect1d(qual, regen.qidx.to_numpy())
        if inst is not None:
            q_cs = np.intersect1d(q_cs, inst)
        rep["instances"] = int(len(q_cs))
        cols = ["qidx", "qidx_base", "source", "id", "is_answer", "official_key"] + C.FEAT
        b = ds.dataset(str(C.CS_W / f"cgen_base_f{k}.parquet")).to_table(columns=cols, filter=ds.field("qidx").isin([int(x) for x in q_cs]))
        c = ds.dataset(str(C.CS_W / f"cgen_C_f{k}.parquet")).to_table(columns=["qidx", "is_answer", "source", "id"] + C.M2F,
                                                                     filter=ds.field("qidx").isin([int(x) for x in q_cs]))
        for col in ("qidx", "is_answer", "source", "id"):
            if not np.array_equal(b[col].to_numpy(zero_copy_only=False), c[col].to_numpy(zero_copy_only=False)):
                raise SystemExit(f"fold {k}: C_strict C dump rows differ ({col})")
        rows = pd.DataFrame({x: b[x].to_numpy(zero_copy_only=False) for x in ("qidx", "qidx_base", "source", "id", "is_answer", "official_key")})
        self.rows = rows
        n = len(rows)
        X = np.empty((n, len(C.COLS)), np.float32)
        for j, cc in enumerate(C.FEAT):
            X[:, j] = b[cc].to_numpy(zero_copy_only=False).astype(np.float32)
        X[:, [C.CI[g] for g in C.G1F]] = np.nan
        cm2 = np.stack([c[cc].to_numpy(zero_copy_only=False).astype(np.float32) for cc in C.M2F], axis=1)
        del b, c
        self.q = rows.qidx.to_numpy()
        if len(np.flatnonzero(np.r_[True, self.q[1:] != self.q[:-1]])) != len(np.unique(self.q)):
            raise SystemExit(f"fold {k}: C_strict rows of an instance are not contiguous")
        self.pub, self.gen = X[:, C.CI["pubchem"]].copy(), X[:, C.CI["generated"]].copy()
        qb, src, ids = rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy()
        g3 = gen3_keys(np.unique(qb))
        self.raw = {"P": {}, "N": {}}
        for fam in C.FAMILIES:
            merged = C.read_scores(C.CS_MERGED_P[fam], np.unique(qb))
            llm, cm, miss_m = C.lookup(merged, qb, src, ids)
            ll, cos, info = cstrict_raw(rows, C.PROD[fam], C.CS_RES_P[fam], g3)
            rep[f"P_rule_equal_stored_merged_{fam}"] = bool(np.array_equal(ll, llm, equal_nan=True) and np.array_equal(cos, cm, equal_nan=True))
            rep[f"P_merge_{fam}"] = info
            self.raw["P"][fam] = (llm, cm)
        fwdP = C.derive(self.q, self.pub, self.gen, self.raw["P"])
        rep["P_rebuild_equal_dump"] = bool(all(C.same_bits(fwdP[:, j], X[:, C.CI[cc]]) for j, cc in enumerate(C.FORWARD)))
        if not rep["P_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: C_strict P forward columns not reproduced")
        self.X = X
        self.B = C.Blocks(X)
        self.B.add("fwd", "P", fwdP)
        self.B.state["fwd"] = "P"
        if want_n:
            for fam in C.FAMILIES:
                ll, cos, info = cstrict_raw(rows, C.n_runs("n", fam), C.n_runs("r", fam), g3)
                rep[f"N_merge_{fam}"] = info
                if info["rows_without_score_row"]:
                    raise SystemExit(f"fold {k}: C_strict rows without an N score row ({fam}): {info}")
                fin = np.isfinite(ll) & np.isfinite(self.raw["P"][fam][0])
                rep[f"N_nonfinite_{fam}"] = int((~np.isfinite(ll)).sum())
                rep[f"P_nonfinite_{fam}"] = int((~np.isfinite(self.raw["P"][fam][0])).sum())
                rep[f"N_vs_P_ll_corr_{fam}"] = float(np.corrcoef(ll[fin], self.raw["P"][fam][0][fin])[0, 1])
                self.raw["N"][fam] = (ll, cos)
        if want_g1:
            g, _, info = cstrict_raw(rows, str(C.G1_SCORES).format(k=k), (str(C.G1_CS).format(k=k), "res"), g3)
            rep["g1_merge"] = info
            if info["rows_without_score_row"]:
                raise SystemExit(f"fold {k}: C_strict rows without a g1 score row: {info}")
            rep["g1_finite_share"] = float(np.isfinite(g).mean())
            X[:, [C.CI[cc] for cc in C.G1F]] = C.derive_g1(self.q, self.pub, self.gen, g)
        res_ = res
        off, on, hidden = C.pop_blocks(self.q, src, ids, self.pub, self.gen, res_)
        rep["pop_off_rebuild_equal_dump"] = bool(C.same_bits(off, X[:, [C.CI[cc] for cc in C.POPF]]))
        if not rep["pop_off_rebuild_equal_dump"]:
            raise SystemExit(f"fold {k}: C_strict official-key popularity columns not reproduced")
        rep["pop_rows_changed_by_alias"] = int((off != on).any(axis=1).sum())
        self.B.add("pop", "off", off)
        self.B.add("pop", "on", on)
        self.B.state["pop"] = "off"
        self.B.add("m2", "base", X[:, [C.CI[cc] for cc in C.M2F]].copy())
        self.B.add("m2", "C", cm2)
        self.B.state["m2"] = "base"
        self.veto = C.veto_of(qb, src, ids)
        sstar = regen.set_index("qidx").s_star_new
        self.high = (sstar.reindex(q_cs).to_numpy(np.float64) >= 0.8)
        self.inst = q_cs
        self.rep = rep

    set_n = Fold.set_n
    predict_all = Fold.predict_all

    def ranker(self, _=None):
        return C.Ranks(self.q, self.rows.source.to_numpy(), self.rows.id.to_numpy(), self.rows.is_answer.to_numpy(bool))


def gen3_keys(bases):
    c = ds.dataset(str(C.GEN3 / "candidates.parquet")).to_table(columns=["qidx", "gen_id"],
                                                               filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    s = pd.read_parquet(C.GEN3 / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id")
    if not np.array_equal(s.gen_id.to_numpy(), np.arange(len(s))):
        raise SystemExit("GEN3 gen ids are not 0..n-1")
    key = s.official_key.to_numpy(dtype=object)
    return c.assign(official_key=key[c.gen_id.to_numpy(np.int64)])


def cstrict_raw(rows, base_run, residual, g3):
    """UPBAG build.cstrict_raw (merge_scores.py's rule): pool / PubChem rows and the generated rows the production generation run also
    listed (same base query and official key) from base_run; the residual generated rows from residual ((run or file, part) or runs)."""
    qb, src, ids = rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy()
    sc = C.read_scores(base_run, np.unique(qb))
    gen = src == 2
    codes = pd.Index(pd.unique(np.concatenate([g3.official_key.to_numpy(dtype=object), rows.official_key.to_numpy(dtype=object)])))
    pk = lambda a, kk: (np.asarray(a, np.int64) << 32) | codes.get_indexer(kk).astype(np.int64)  # noqa: E731
    pos = pd.Index(pk(g3.qidx, g3.official_key)).get_indexer(pk(qb, rows.official_key.to_numpy(dtype=object)))
    ref_id = np.where(pos >= 0, g3.gen_id.to_numpy(np.int64)[np.maximum(pos, 0)], -1)
    look_id = np.where(gen, np.where(ref_id >= 0, ref_id, -1), ids)
    ll, cos, _ = C.lookup(sc, qb, src, np.where(look_id >= 0, look_id, 0))
    found = pd.Index(C.key3(sc.qidx, sc.source, sc.id)).get_indexer(C.key3(qb, src, np.where(look_id >= 0, look_id, 0))) >= 0
    base_missing = int((~found & (look_id >= 0)).sum())
    ll[gen & (ref_id < 0)], cos[gen & (ref_id < 0)] = np.nan, np.nan
    res_rows = gen & (ref_id < 0)
    missing_rows = 0
    if res_rows.any():
        if isinstance(residual, tuple):
            rs = C.read_scores(residual[0], np.unique(qb[res_rows]), part=residual[1])
        else:
            rs = C.read_scores(residual, np.unique(qb[res_rows]))
        rs = rs[rs.source == 2]
        l2, c2, missing_rows = C.lookup(rs, qb[res_rows], src[res_rows], ids[res_rows])
        ll[res_rows], cos[res_rows] = l2, c2
    return ll, cos, {"rows": int(len(rows)), "generated_reused": int((gen & (ref_id >= 0)).sum()), "generated_residual": int(res_rows.sum()),
                     "base_rows_without_score_row": base_missing, "residual_rows_without_score_row": int(missing_rows),
                     "rows_without_score_row": int(base_missing + missing_rows), "nan": int(np.isnan(ll).sum())}


# ---------------------------------------------------------------------------------------------------------------------------------
class SeenFold:
    """A_np^seen (UPBAG 5.3 / 12.4): M-1's seen rows of the 235 unread A_np instances of fold k; P_seen = M-1's seen raw scores; N_seen =
    P_seen + (N - P) of the same (base query, source, id) row in the unseen pair; popularity recomputed on the rows; g1 columns of the
    unseen rows at the same dump positions (registration 2.5)."""

    def __init__(self, k, res, guard, want_n=True, rep=None):
        rep = {} if rep is None else rep
        self.k = k
        rk = pq.read_table(C.M1R / "rank" / f"low_f{k}.parquet").to_pandas()
        rk = rk[(rk.set == "A_np") & rk.qidx.isin(guard)].reset_index(drop=True)
        self.rk = rk
        pos = rk.pos.to_numpy()
        base = pq.read_table(str(C.BASE_DUMP).format(k=k), columns=["qidx", "is_answer"] + C.FEAT).take(pa.array(pos))
        cd = pq.read_table(str(C.C_DUMP).format(k=k), columns=["qidx"] + C.M2F).take(pa.array(pos))
        g1 = pq.read_table(str(C.G1_FEATS).format(k=k), columns=["qidx"] + C.G1F).take(pa.array(pos))
        self.rows = pd.DataFrame({"qidx": rk.qidx.to_numpy(), "qidx_base": rk.qidx_base.to_numpy(), "source": rk.src.to_numpy(), "id": rk.id.to_numpy(),
                                  "is_answer": rk.is_answer.to_numpy(bool)})
        rep["instances"] = int(self.rows.qidx.nunique())
        rep["rows"] = int(len(self.rows))
        rep["dump_rows_match"] = bool(np.array_equal(base["qidx"].to_numpy(), self.rows.qidx.to_numpy())
                                      and np.array_equal(cd["qidx"].to_numpy(), self.rows.qidx.to_numpy())
                                      and np.array_equal(g1["qidx"].to_numpy(), self.rows.qidx.to_numpy()))
        tpl_counts = pq.read_table(C.TEMPLATE, columns=["qidx"], filters=[("fold", "=", k)]).to_pandas().qidx.value_counts()
        rep["whole_instances"] = bool(np.array_equal(self.rows.qidx.value_counts().sort_index().to_numpy(),
                                                     tpl_counts.reindex(np.unique(self.rows.qidx)).to_numpy()))
        n = len(self.rows)
        X = np.empty((n, len(C.COLS)), np.float32)
        for j, cc in enumerate(C.FEAT):
            X[:, j] = base[cc].to_numpy(zero_copy_only=False).astype(np.float32)
        for cc in C.G1F:
            X[:, C.CI[cc]] = g1[cc].to_numpy(zero_copy_only=False).astype(np.float32)
        cm2 = np.stack([cd[cc].to_numpy(zero_copy_only=False).astype(np.float32) for cc in C.M2F], axis=1)
        del base, cd, g1
        self.q = self.rows.qidx.to_numpy()
        self.pub, self.gen = X[:, C.CI["pubchem"]].copy(), X[:, C.CI["generated"]].copy()
        qb, src, ids = self.rows.qidx_base.to_numpy(), self.rows.source.to_numpy(), self.rows.id.to_numpy()
        self.raw = {"P": {}, "N": {}}
        for fam in C.FAMILIES:
            s = pd.read_parquet(C.M1R / "scores" / f"{fam}_new_f{k}.parquet").rename(columns={"qidx_base": "qidx", "table": "source"})
            ll, cos, miss = C.lookup(s, qb, src, ids)
            self.raw["P"][fam] = (ll, cos)
            rep[f"seen_missing_{fam}"] = miss
        self.X = X
        self.B = C.Blocks(X)
        self.B.add("fwd", "P", C.derive(self.q, self.pub, self.gen, self.raw["P"]))
        self.B.set(fwd="P")
        if want_n:
            bases = np.unique(qb)
            rawN = {}
            for fam in C.FAMILIES:
                lp, cp, mp = C.lookup(C.read_scores(C.PROD[fam], bases), qb, src, ids)
                ln, cn, mn = C.lookup(C.read_scores(C.n_runs("n", fam), bases), qb, src, ids)
                rep[f"unseen_pair_missing_{fam}"] = [mp, mn]
                if mp or mn:
                    raise SystemExit(f"fold {k}: A_np^seen rows without the unseen P / N pair ({fam})")
                dll = np.where(np.isfinite(lp) & np.isfinite(ln), ln - lp, 0.0)
                dc = np.where(np.isfinite(cp) & np.isfinite(cn), cn - cp, 0.0)
                sll, sc = self.raw["P"][fam]
                rawN[fam] = (np.where(np.isfinite(sll), sll + dll, sll), np.where(np.isfinite(sc), np.clip(sc + dc, 0.0, 1.0), sc))
            self.raw["N"] = rawN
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

    set_n = Fold.set_n
    predict_all = Fold.predict_all
    ranker = CSFold.ranker

    def m1_ranks(self):
        """M-1's own seen construction of A from its stored seen member scores (UPBAG seen_part's A_Pseen_M1)."""
        cols = {"H": "tree_M2", "HC": "tree_Chot", "NM": "net_M2", "NC": "net_C"}
        z = {g: C.query_z(self.q, np.mean([self.rk[f"seen_{c}_s{s}"].to_numpy(np.float64) for s in range(3)], axis=0)) for g, c in cols.items()}
        f = C.fused(z, C.OLD4)
        return self.ranker()(np.where(self.veto, f - 1e6, f))


# ---------------------------------------------------------------------------------------------------------------------------------
def views_mrr(res, rank_a, rank_b, mask_inst):
    """Per-view raw / dm / dpm MRR of two rank columns on the given instances (E2)."""
    sys.path.insert(0, str(C.WT / "scripts/probes"))
    from late_tail import Yardstick
    m1_run = C.ROOT / json.loads((C.HOT[0] / "config.json").read_text())["m1_run"]
    full = pd.read_parquet(C.RESULTS)
    st = Yardstick(full, m1_run, 1)
    out = {}
    for view, mask in st.masks.items():
        for w in ("raw", "dm", "dpm"):
            if not st.has_weight(view, w):
                continue
            a = st.mean(rr25(rank_a), view, w)[0]
            b = st.mean(rr25(rank_b), view, w)[0]
            out[f"{view} {w}"] = float(a - b)
    return out


def gates(args):
    res_full = pd.read_parquet(C.RESULTS)
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    cv = pd.read_parquet(C.CV_RANKS, columns=["qidx", "rank_A"]).set_index("qidx").rank_A
    pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_A_new", "rank_A_old", "rank_B_new"]).set_index("qidx")
    rrm = pd.read_parquet(C.UPB / "rr_main.parquet").set_index("qidx")
    e5 = pd.read_parquet(C.OUT / "lists/e5.parquet").qidx.to_numpy()
    cs_store = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "A_batch", "B_batch"]).set_index("qidx")
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    report = {"stage": "gates" + (" (smoke)" if args.smoke else ""), "registration_sha256": REG_SHA, "folds": {}}
    all_ranks = []
    out_dir = DRY / "gates_smoke" if args.smoke else RD
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in [int(x) for x in args.folds.split(",")]:
        rep = {}
        inst = cinst = None
        if args.smoke:      # a quick code check only: a few bases of the fold, the fold's e5 bases, a few UPBAG sample bases
            fb = res[res.fold == k]
            pick = set(np.unique(fb.qidx_base)[:40]) | set(e5) | set(res.qidx_base[res.qidx.isin(rrm.index) & (res.fold == k)].unique()[:20])
            inst = fb.qidx[fb.qidx_base.isin(pick)].to_numpy()
            regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
            cinst = np.intersect1d(cs_store.index[cs_store.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())[:30]
        F = Fold(k, res, inst=inst, want_n=False, rep=rep)
        log(f"fold {k}: {len(F.q):,} rows loaded (rss {rss_gb():.1f} GB)")
        preds = {}
        F.predict_all({"P_off": ["H", "HC", "NM", "NC", "Hg", "HCg", "NMg", "NCg"], "P_on": ["H", "HC", "NM", "NC"]}, preds, "gates")
        rk = F.ranker(listed)
        f_off = zfused(preds, F.q, C.OLD4, "P_off")
        f_on = zfused(preds, F.q, C.OLD4, "P_on")
        a_off = rk(np.where(F.veto, f_off - 1e6, f_off))
        a_on = rk(np.where(F.veto, f_on - 1e6, f_on))
        del f_off, f_on
        inst = a_off.index.to_numpy()
        e1 = a_off.to_numpy() == cv.reindex(inst).to_numpy()
        e2 = a_on.to_numpy() == pk.rank_A_new.reindex(inst).to_numpy()
        rep["E1_equal"] = [int(e1.sum()), int(len(e1))]
        rep["E1_differ_qidx"] = [int(x) for x in inst[~e1][:50]]
        rep["E2_equal"] = [int(e2.sum()), int(len(e2))]
        rep["E2_differ_qidx"] = [int(x) for x in inst[~e2][:50]]
        rep["A_off_equal_popkey_old"] = int((a_off.to_numpy() == pk.rank_A_old.reindex(inst).to_numpy()).sum())
        # E3: stored out-of-fold scores
        e3 = {}
        fpos = F.rows.pos.to_numpy()
        for g in ("Hg", "HCg"):
            for s in range(3):
                st = np.load(Path(C.GROUPS[g][1][s]) / f"oof_f{k}.npy")[fpos]
                p = preds[(g, s, "P_off")]
                e3[f"{g}_s{s}"] = {"bit_equal": bool(C.same_bits(p, st.astype(np.float32))), "max_abs": float(np.abs(p - st).max())}
        rep["E3"] = e3
        e3b = {}
        tpl_fold = pq.read_table(C.TEMPLATE, columns=["fold"]).column("fold").to_numpy() == k
        for g in ("H", "HC"):
            for s in range(3):
                run = Path(C.GROUPS[g][1][s])
                if (run / "oof.parquet").is_file():
                    st = pq.read_table(run / "oof.parquet", columns=["m3"]).column("m3").to_numpy()[tpl_fold][fpos]
                else:
                    st = np.load(run / f"oof_f{k}.npy")[fpos]
                p = preds[(g, s, "P_off")]
                e3b[f"{g}_s{s}"] = {"bit_equal": bool(C.same_bits(p, st.astype(np.float32))), "max_abs": float(np.abs(p - st).max())}
        for g in ("NM", "NC", "NMg", "NCg"):
            for s in range(3):
                st = np.load(Path(C.GROUPS[g][1][s]) / f"oof_f{k}.npy")[fpos]
                p = preds[(g, s, "P_off")]
                e3b[f"{g}_s{s}"] = {"bit_equal": bool(C.same_bits(p, st.astype(np.float32))), "max_abs": float(np.abs(p - st).max())}
        rep["E3_report_other_members"] = e3b
        del tpl_fold
        # E4: UPBAG sample instances (alias off), A_P / A_N / A_UPBAG against rr_main (UPBAG's Ranks)
        sub = np.isin(F.q, rrm.index.to_numpy())
        if sub.any():
            G = sub_fold(F, sub)
            bases = np.unique(G.rows.qidx_base)
            rawN = {}
            for fam in C.FAMILIES:
                ll, cos, miss = C.lookup(C.read_scores(C.n_runs("n", fam), bases), G.rows.qidx_base, G.rows.source, G.rows.id)
                if miss:
                    raise SystemExit(f"fold {k}: E4 rows without an N score ({fam})")
                rawN[fam] = (ll, cos)
            G.set_n(rawN)
            pg = slice_preds({kk: v for kk, v in preds.items() if kk[2] == "P_off" and kk[0] in C.OLD4}, sub)
            G.predict_all({"N_off": list(C.OLD4)}, pg, "E4")
            rk4 = C.Ranks(G.q, G.rows.source.to_numpy(), G.rows.id.to_numpy(), G.rows.is_answer.to_numpy(bool))
            r = {}
            for name, args_ in (("A_P", ("P_off", None)), ("A_N", ("N_off", None)), ("A_UPBAG", ("P_off", "N_off"))):
                f = zfused(pg, G.q, C.OLD4, args_[0], avg_with=args_[1])
                r[name] = rk4(np.where(G.veto, f - 1e6, f))
            e4 = {}
            for name in r:
                stored = rrm[f"rank_{name}"].reindex(r[name].index).to_numpy()
                eq = r[name].to_numpy() == stored
                e4[name] = {"equal": int(eq.sum()), "of": int(len(eq)), "differ": [[int(i), int(a), int(b)] for i, a, b in
                                                                                    zip(r[name].index[~eq][:20], r[name].to_numpy()[~eq][:20], stored[~eq][:20])]}
            rep["E4"] = e4
            del G, pg
        # E5 (E4b-1 / E4b-2): bag(P, rescored P), old four groups, alias on and off, MainRanks on the e5 bases' instances
        sub = np.isin(F.rows.qidx_base.to_numpy(), e5)
        if sub.any():
            G = sub_fold(F, sub)
            bases = np.unique(G.rows.qidx_base)
            rawR = {}
            e5rep = {}
            for fam in C.FAMILIES:
                ll, cos, miss = C.lookup(C.read_scores(C.run_dir(C.OUT / "logs", f"e5_{fam}"), bases), G.rows.qidx_base, G.rows.source, G.rows.id)
                rawR[fam] = (ll, cos)
                e5rep[f"{fam}_missing"] = miss
            G.set_n(rawR, name="R")
            pg = slice_preds({kk: v for kk, v in preds.items() if kk[0] in C.OLD4}, sub)
            G.predict_all({"R_off": list(C.OLD4), "R_on": list(C.OLD4)}, pg, "E5")
            rk5 = G.ranker(listed)
            drow = np.zeros(len(G.q))
            for fam in C.FAMILIES:
                llr, llp = rawR[fam][0], G.raw["P"][fam][0]
                both = np.isfinite(llr) & np.isfinite(llp)
                drow = np.maximum(drow, np.where(both, np.abs(llr - llp), 0.0))
            dlist = pd.Series(drow).groupby(G.q).max()
            for pop in ("on", "off"):
                fP = zfused(pg, G.q, C.OLD4, f"P_{pop}")
                fB = zfused(pg, G.q, C.OLD4, f"P_{pop}", avg_with=f"R_{pop}")
                rP, rB = rk5(np.where(G.veto, fP - 1e6, fP)), rk5(np.where(G.veto, fB - 1e6, fB))
                changed = rP.index[(rP != rB).to_numpy()]
                e5rep[f"alias_{pop}"] = {"instances": int(len(rP)), "E4b1_rr25_identical": int((rr25(rP.to_numpy()) == rr25(rB.to_numpy())).sum()),
                                         "rank_identical": int((rP == rB).sum()),
                                         "E4b2_changed": [{"qidx": int(i), "rank_P": int(rP[i]), "rank_bag": int(rB[i]),
                                                           "list_max_abs_dll": float(dlist[i])} for i in changed]}
            rep["E5"] = e5rep
            del G, pg
        all_ranks.append(pd.DataFrame({"qidx": inst, "fold": k, "rank_Aoff_P": a_off.to_numpy(), "rank_A_P": a_on.to_numpy()}))
        del preds, F
        C.free_models(k)
        # E7: C_strict lists, alias off, P
        crep = {}
        CS = CSFold(k, res, inst=cinst, want_n=False, want_g1=True, rep=crep)
        cp = CS.predict_all({"P_off": list(C.OLD4)}, {}, "E7")
        rkc = CS.ranker()
        f = zfused(cp, CS.q, C.OLD4, "P_off")
        rc = rkc(np.where(CS.veto, f - 1e6, f))
        stored = cs_store.A_batch.reindex(rc.index).to_numpy()
        eq = np.isclose(rr25(rc.to_numpy()), stored, rtol=0, atol=1e-12)
        crep["E7_regenerated_equal"] = [int(eq.sum()), int(len(eq))]
        crep["E7_differ"] = [[int(i), int(r_), float(s_)] for i, r_, s_ in zip(rc.index[~eq][:20], rc.to_numpy()[~eq][:20], stored[~eq][:20])]
        all_ranks.append(pd.DataFrame({"qidx": rc.index.to_numpy(), "fold": k, "cs_rank_Aoff_P": rc.to_numpy()}))
        rep["cstrict"] = crep
        del CS, cp
        # E9: A_np^seen, alias off, P
        srep = {}
        SF = SeenFold(k, res, guard, want_n=False, rep=srep)
        sp = SF.predict_all({"P_off": list(C.OLD4)}, {}, "E9")
        f = zfused(sp, SF.q, C.OLD4, "P_off")
        rs = SF.ranker()(np.where(SF.veto, f - 1e6, f))
        rm1 = SF.m1_ranks()
        srep["E9_equal"] = [int((rs == rm1).sum()), int(len(rs))]
        rep["seen"] = srep
        C.free_models(k)
        report["folds"][k] = rep
        log(f"fold {k}: E1 {rep['E1_equal']} E2 {rep['E2_equal']} E3 {all(v['bit_equal'] for v in e3.values())} "
            f"E4 {[(n_, v['equal'], v['of']) for n_, v in rep.get('E4', {}).items()]} "
            f"E5 {[(p_, v['E4b1_rr25_identical'], v['instances'], len(v['E4b2_changed'])) for p_, v in rep['E5'].items() if p_.startswith('alias')]} "
            f"E7 {crep['E7_regenerated_equal']} E9 {srep['E9_equal']}")
        (out_dir / "gates.json").write_text(json.dumps(report, indent=1, default=str))
    ranks = pd.concat(all_ranks, ignore_index=True)
    ranks.to_parquet(out_dir / "gates_ranks.parquet", index=False)
    judge_gates(report, res_full, ranks, cs_store)
    (out_dir / "gates.json").write_text(json.dumps(report, indent=1, default=str))
    log(json.dumps(report["verdict"], indent=1, default=str))


def e5_tie_evidence(qidx, fold, swapped):
    """Appendix B.1 criterion 3, third item, for one e5 instance, from stored files only (the template rows, the base dump's source
    flags and forward columns, the production raw scores P and the e5 runs' rescored P; no ranker prediction, no rank of any
    construction): for the answer row and the rows that swapped places with it (source, id), per family the smallest |ll - ll'| to
    another candidate of the same source under P (near-tie cluster: < 1e-6 in at least one family), and the rank-type forward features
    (add_forward_features' *_rank / *_rank_src) that differ between P and the rescored P."""
    flt = ds.field("qidx") == int(qidx)
    tpl = ds.dataset(str(C.TEMPLATE)).to_table(columns=["qidx", "qidx_base", "source", "id", "is_answer"], filter=flt).to_pandas()
    dump = ds.dataset(str(C.BASE_DUMP).format(k=fold)).to_table(columns=["qidx", "is_answer", "pubchem", "generated"] + C.FORWARD, filter=flt).to_pandas()
    out = {"rows": int(len(tpl)), "rows_aligned": bool(len(tpl) > 0 and len(tpl) == len(dump)
                                                       and np.array_equal(tpl.is_answer.to_numpy(bool), dump.is_answer.to_numpy(bool))),
           "near_tie_cluster_P": False, "rank_feature_changed": False}
    if not out["rows_aligned"]:
        return out
    q, qb, src, ids = tpl.qidx.to_numpy(), tpl.qidx_base.to_numpy(), tpl.source.to_numpy(), tpl.id.to_numpy()
    pub, gen = dump.pubchem.to_numpy(np.float32), dump.generated.to_numpy(np.float32)
    raw, missing = {"P": {}, "R": {}}, 0
    for fam in C.FAMILIES:
        for tag, run in (("P", C.PROD[fam]), ("R", C.run_dir(C.OUT / "logs", f"e5_{fam}"))):
            ll, cos, miss = C.lookup(C.read_scores(run, np.unique(qb)), qb, src, ids)
            raw[tag][fam] = (ll, cos)
            missing += miss
    fP, fR = C.derive(q, pub, gen, raw["P"]), C.derive(q, pub, gen, raw["R"])
    out["raw_rows_missing"] = int(missing)
    out["P_forward_equal_dump"] = bool(all(C.same_bits(fP[:, j], dump[c].to_numpy(np.float32)) for j, c in enumerate(C.FORWARD)))
    ans = np.flatnonzero(tpl.is_answer.to_numpy(bool))
    rows = [("answer", int(i)) for i in ans]
    for s_, i_ in swapped:
        rows += [("swapped", int(i)) for i in np.flatnonzero((src == s_) & (ids == i_))]
    recs = []
    for role, i in rows:
        same = src == src[i]
        same[i] = False
        tie = {}
        for fam in C.FAMILIES:
            ll = raw["P"][fam][0]
            other = ll[same & np.isfinite(ll)]
            tie[fam] = float(np.min(np.abs(other - ll[i]))) if len(other) and np.isfinite(ll[i]) else None
        changed = {c: [float(fP[i, j]), float(fR[i, j])] for j, c in enumerate(C.FORWARD)
                   if c in RANK_COLS and not (fP[i, j] == fR[i, j] or (np.isnan(fP[i, j]) and np.isnan(fR[i, j])))}
        recs.append({"role": role, "source": int(src[i]), "id": int(ids[i]), "min_abs_dll_same_source_P": tie,
                     "near_tie_P": bool(any(v is not None and v < E5_TIE for v in tie.values())), "rank_features_changed": changed})
    out["evidence_rows"] = recs
    out["near_tie_cluster_P"] = bool(any(r["near_tie_P"] for r in recs))
    out["rank_feature_changed"] = bool(any(r["rank_features_changed"] for r in recs))
    return out


def judge_gates(report, res_full, ranks, cs_store):
    f = report["folds"]
    v = {}
    e1 = [sum(f[k]["E1_equal"][i] for k in f) for i in (0, 1)]
    v["E1"] = {"equal": e1, "pass": e1[0] == e1[1] == 93348}
    e2 = [sum(f[k]["E2_equal"][i] for k in f) for i in (0, 1)]
    main = ranks[ranks.rank_A_P.notna()].set_index("qidx")
    pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_A_new"]).set_index("qidx").rank_A_new
    q = res_full.qidx.to_numpy()
    if len(main) == len(q):
        dv = views_mrr(res_full, main.rank_A_P.reindex(q).to_numpy(), pk.reindex(q).to_numpy(), None)
        max_dv = max(abs(x) for x in dv.values())
    else:
        dv, max_dv = {}, float("nan")
    v["E2"] = {"equal": e2, "share": e2[0] / max(e2[1], 1), "view_mrr_diff": dv, "max_abs_view_mrr_diff": max_dv,
               "pass": bool(e2[0] / max(e2[1], 1) >= 0.999 and max_dv <= 0.0002)}
    e3 = [x["bit_equal"] for k in f for x in f[k]["E3"].values()]
    v["E3"] = {"bit_equal_members": [int(sum(e3)), len(e3)], "pass": all(e3)}
    e4 = {}
    for name in ("A_N", "A_UPBAG", "A_P"):
        a = [sum(f[k]["E4"][name][i] for k in f if "E4" in f[k]) for i in ("equal", "of")]
        e4[name] = {"equal": a, "share": a[0] / max(a[1], 1)}
    v["E4"] = {**e4, "pass": bool(e4["A_N"]["share"] >= 0.999 and e4["A_UPBAG"]["share"] >= 0.999)}
    e5 = {}
    ok5 = True
    diag_file = RD / "e5_diag.json"            # the gates run's diagnostic: the rows that overtook the answer (fused scores, P only)
    diag = json.loads(diag_file.read_text()).get("changed", {}) if diag_file.is_file() else {}
    for pop in ("on", "off"):
        n = sum(f[k]["E5"][f"alias_{pop}"]["instances"] for k in f)
        b1 = sum(f[k]["E5"][f"alias_{pop}"]["E4b1_rr25_identical"] for k in f)
        ch = [dict(c, fold=int(k)) for k in f for c in f[k]["E5"][f"alias_{pop}"]["E4b2_changed"]]
        outside = [c for c in ch if c["rank_P"] > 25 and c["rank_bag"] > 25] if ch else []
        inside_change = [c for c in ch if not (c["rank_P"] > 25 and c["rank_bag"] > 25)]
        ok_b2 = len(outside) <= 0.01 * n and all(abs(c["rank_P"] - c["rank_bag"]) <= 2 and c["list_max_abs_dll"] <= 1e-3 for c in outside)
        # E4b-1 as revised by appendix B.1: (1) share of instances with the same RR@25 >= 99.5%, (2) |mean RR@25 difference over all e5
        # instances| <= .0002, (3) every instance with a different RR@25: |rank change| <= 2, the list's largest |ll change| <= 1e-3, the
        # answer row or a row that swapped places with it in a near-tie cluster under P and a rank-type forward feature of these rows
        # different between P and the rescored P; each listed. The instances with a different RR@25 are the rank changes touching the
        # top 25 (a rank change with a rank <= 25 changes 1 / rank).
        share = b1 / max(n, 1)
        mean_diff = float(sum(float(rr25(c["rank_bag"])) - float(rr25(c["rank_P"])) for c in inside_change)) / max(n, 1)
        listed = []
        for c in inside_change:
            swapped = [(o["source"], o["id"]) for o in diag.get(f"{c['qidx']} alias {pop}", {}).get("overtaking", [])]
            ev = e5_tie_evidence(c["qidx"], c["fold"], swapped)
            rec = {**c, "rr25_P": float(rr25(c["rank_P"])), "rr25_bag": float(rr25(c["rank_bag"])), "abs_rank_change": abs(c["rank_P"] - c["rank_bag"]),
                   "swapped_rows_from_e5_diag": [list(x) for x in swapped], **ev}
            rec["pass"] = bool(rec["abs_rank_change"] <= E5_DRANK and c["list_max_abs_dll"] <= E5_DLL and ev["rows_aligned"]
                               and ev.get("raw_rows_missing") == 0 and ev.get("P_forward_equal_dump") is True
                               and ev["near_tie_cluster_P"] and ev["rank_feature_changed"])
            listed.append(rec)
        crit = {"1 share of instances with the same RR@25 >= 0.995": bool(share >= E5_SHARE),
                "2 abs mean RR@25 difference <= 0.0002": bool(abs(mean_diff) <= E5_MEAN),
                "3 every instance with a different RR@25 (listed)": bool(len(inside_change) == n - b1 and all(r["pass"] for r in listed))}
        e5[f"alias_{pop}"] = {"instances": n, "E4b1_rr25_identical": b1, "E4b1_share": share, "E4b1_mean_rr25_diff_bag_minus_P": mean_diff,
                              "E4b1_criteria_appendix_B1": crit, "E4b1_differing_instances": listed, "E4b1_pass": bool(all(crit.values())),
                              "E4b1_pass_before_appendix_B (every instance the same RR@25)": bool(b1 == n),
                              "E4b2_outside25_changed": outside, "E4b2_pass": bool(ok_b2), "pass": bool(all(crit.values()) and ok_b2)}
        ok5 = ok5 and e5[f"alias_{pop}"]["pass"]
    bc = json.loads((C.OUT / "build_checks.json").read_text())
    e5["raw_E4_criterion_build"] = {fam: bc["e5_raw"][fam]["pass_E4_criterion"] for fam in C.FAMILIES}
    v["E5"] = {**e5, "pass": bool(ok5 and all(e5["raw_E4_criterion_build"].values()))}
    e7 = [sum(f[k]["cstrict"]["E7_regenerated_equal"][i] for k in f) for i in (0, 1)]
    # all qualifying instances: regenerated -> the rebuilt list RR, the rest -> stored A (rank_A of cv_ranks, = the rebuilt E1 A)
    cs_ranks = ranks[ranks.cs_rank_Aoff_P.notna()].set_index("qidx").cs_rank_Aoff_P
    qual = cs_store.index[cs_store.B_batch.notna()].to_numpy()
    cv = pd.read_parquet(C.CV_RANKS, columns=["qidx", "rank_A"]).set_index("qidx").rank_A
    mine = np.where(np.isin(qual, cs_ranks.index), rr25(cs_ranks.reindex(qual).fillna(0).to_numpy()), rr25(cv.reindex(qual).to_numpy()))
    same_all = np.isclose(mine, cs_store.A_batch.reindex(qual).to_numpy(), rtol=0, atol=1e-12)
    v["E7"] = {"regenerated_equal": e7, "regenerated_share": e7[0] / max(e7[1], 1), "qualifying_equal": [int(same_all.sum()), int(len(qual))],
               "qualifying_share": float(same_all.mean()), "pass": bool(e7[0] / max(e7[1], 1) >= 0.995 and same_all.mean() >= 0.995)}
    g1 = bc["g1_cs"]
    v["E8"] = {"max_abs_diff": g1["E8_max_abs_diff"], "nan_pattern_equal": g1["E8_nan_pattern_equal"],
               "residual_finite_share_min": g1["residual_finite_share_min"],
               "e8_rows_finite_share_by_fold": {kk: g1[kk]["e8_finite_share_new"] for kk in ("0", "1", "2", "3", "4")},
               "coverage_side": "the residual scoring (all residual rows per fold; MFG1 registration's per-fold coverage of (base query, candidate))",
               "pass": bool(g1["E8_max_abs_diff"] <= 1e-4 and g1["E8_nan_pattern_equal"] and g1["residual_finite_share_min"] >= 0.99)}
    e9 = [sum(f[k]["seen"]["E9_equal"][i] for k in f) for i in (0, 1)]
    v["E9"] = {"equal": e9, "pass": e9[0] == e9[1] == 235}
    rb = {"P_rebuild_equal_dump": all(f[k]["P_rebuild_equal_dump"] for k in f), "pop_off_rebuild_equal_dump": all(f[k]["pop_off_rebuild_equal_dump"] for k in f),
          "cs_P_rebuild_equal_dump": all(f[k]["cstrict"]["P_rebuild_equal_dump"] for k in f),
          "cs_pop_off_rebuild_equal_dump": all(f[k]["cstrict"]["pop_off_rebuild_equal_dump"] for k in f),
          "cs_P_rule_equal_merged": all(f[k]["cstrict"][f"P_rule_equal_stored_merged_{fam}"] for k in f for fam in C.FAMILIES),
          "seen_whole_instances": all(f[k]["seen"]["whole_instances"] for k in f), "seen_pop_off_equal_dump": all(f[k]["seen"]["pop_off_rebuild_equal_dump"] for k in f)}
    v["rebuild"] = {**rb, "pass": all(rb.values())}
    v["E6"] = "the N := P dry run (--stage dry), after the reading script is committed"
    v["all_pass_except_E6"] = all(v[g]["pass"] for g in ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E9", "rebuild"))
    report["verdict"] = v


def rejudge(args):
    """Appendix B.4 step 3: judge the gates again from the gates run's stored files. Nothing is scored, no rank is produced: E1-E4, E7,
    E9 and the rebuild checks from read/gates.json and gates_ranks.parquet, E8 and E5's raw criterion from build_checks.json, E5 by
    appendix B.1 (e5_tie_evidence reads raw forward scores only; the swapped rows come from read/e5_diag.json)."""
    import hashlib
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    stored = json.loads((RD / "gates.json").read_text())
    old = stored.pop("verdict")
    ranks = pd.read_parquet(RD / "gates_ranks.parquet")
    res_full = pd.read_parquet(C.RESULTS)
    cs_store = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "A_batch", "B_batch"]).set_index("qidx")
    judge_gates(stored, res_full, ranks, cs_store)
    gate_names = ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E9", "rebuild")
    out = {"stage": "judge (appendix B.4 step 3: the stored gates run judged again; E5 by appendix B.1)", "registration_sha256": REG_SHA,
           "appendix_sha256": {n: sha(C.OUT / n) for n in ("registration_appendix_A.md", "registration_appendix_B.md")},
           "source_files_sha256": {str(x.relative_to(C.OUT)): sha(x) for x in (RD / "gates.json", RD / "gates_ranks.parquet", RD / "e5_diag.json",
                                                                             RD / "e5_feat.json", C.OUT / "build_checks.json") if x.is_file()},
           "verdict_of_the_gates_run": {**{g: old[g]["pass"] for g in gate_names}, "all_pass_except_E6": old["all_pass_except_E6"]},
           "verdict": stored["verdict"]}
    (RD / "gates_rejudged.json").write_text(json.dumps(out, indent=1, default=str))
    log(json.dumps({**{g: out["verdict"][g]["pass"] for g in gate_names}, "all_pass_except_E6": out["verdict"]["all_pass_except_E6"]}))


# ---------------------------------------------------------------------------------------------------------------------------------
def full(args, dry=False):
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    out_dir = DRY if dry else RD
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"stage": "dry" if dry else "full", "registration_sha256": REG_SHA, "folds": {}}
    plan = C.construction_plan()
    need_all = {"P_on": list(C.GROUPS), "N_on": list(C.GROUPS), "P_off": list(C.OLD4 + C.G14), "N_off": list(C.OLD4 + C.G14)}
    e5 = pd.read_parquet(C.OUT / "lists/e5.parquet").qidx.to_numpy()
    for k in [int(x) for x in args.folds.split(",")]:
        rep = {}
        if dry:
            inst = res.qidx[(res.fold == k) & res.qidx_base.isin(e5)].to_numpy()
        else:
            inst = None
        F = Fold(k, res, inst=inst, want_n=True, rep=rep)
        if dry:
            F.raw["N"] = F.raw["P"]
        F.set_n(F.raw["N"])
        log(f"fold {k}: main rows {len(F.q):,} loaded (rss {rss_gb():.1f} GB)")
        preds = F.predict_all(need_all, {}, "main")
        rk = F.ranker(listed)
        if dry:
            rep["E6_main"] = C.build_constructions(preds, F.q, F.veto, rk, plan, check_np=True)
        else:
            cons = C.build_constructions(preds, F.q, F.veto, rk, plan, log_tag=f"fold {k} main")
            frame = pd.DataFrame({"qidx": rk.inst, "fold": k})
            for name, r in cons.items():
                frame[f"rank_{name}"] = r.reindex(rk.inst).to_numpy(np.int64)
            frame.to_parquet(out_dir / f"ranks_main_f{k}.parquet", index=False)
        del preds, F
        C.free_models(k)
        crep = {}
        cinst = None
        if dry:
            cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
            regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
            cq = np.intersect1d(cs.qidx[cs.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())
            cinst = cq[:30]
        CS = CSFold(k, res, inst=cinst, want_n=True, want_g1=True, rep=crep)
        if dry:
            CS.raw["N"] = CS.raw["P"]
        CS.set_n(CS.raw["N"])
        cp = CS.predict_all(need_all, {}, "cstrict")
        rkc = CS.ranker()
        if dry:
            crep["E6_cstrict"] = C.build_constructions(cp, CS.q, CS.veto, rkc, plan, check_np=True)
        else:
            cons = C.build_constructions(cp, CS.q, CS.veto, rkc, plan, log_tag=f"fold {k} cstrict")
            frame = pd.DataFrame({"qidx": CS.inst, "fold": k, "high_branch": CS.high})
            for name, r in cons.items():
                frame[f"rank_{name}"] = r.reindex(CS.inst).fillna(0).to_numpy(np.int64)
            frame.to_parquet(out_dir / f"ranks_cs_f{k}.parquet", index=False)
        rep["cstrict"] = crep
        del CS, cp
        C.free_models(k)
        srep = {}
        SF = SeenFold(k, res, guard, want_n=True, rep=srep)
        if dry:
            SF.raw["N"] = SF.raw["P"]
        SF.set_n(SF.raw["N"])
        sp = SF.predict_all({"P_on": list(C.OLD4 + C.G14), "N_on": list(C.OLD4 + C.G14), "P_off": list(C.OLD4)}, {}, "seen")
        splan = [("P_on", "all", {"A_P": C.OLD4, "G_P": C.G14, "Ghh_P": C.HHC}), ("N_on", "all", {"A_N": C.OLD4, "G_N": C.G14}),
                 ("avg_on", "all", {"U": C.OLD4, "S": C.G14, "Shh": C.HHC}), ("P_off", "all", {"Aoff_P": C.OLD4})]
        rks = SF.ranker()
        if dry:
            srep["E6_seen"] = C.build_constructions(sp, SF.q, SF.veto, rks, splan, check_np=True)
        else:
            cons = C.build_constructions(sp, SF.q, SF.veto, rks, splan)
            inst_s = np.unique(SF.q)
            frame = pd.DataFrame({"qidx": inst_s, "fold": k})
            for name, r in cons.items():
                frame[f"rank_{name}"] = r.reindex(inst_s).to_numpy(np.int64)
            frame["rank_M1_A"] = SF.m1_ranks().reindex(inst_s).to_numpy(np.int64)
            srep["E9_recheck_equal"] = int((frame.rank_Aoff_P == frame.rank_M1_A).sum())
            frame.to_parquet(out_dir / f"ranks_seen_f{k}.parquet", index=False)
        rep["seen"] = srep
        del SF, sp
        C.free_models(k)
        report["folds"][k] = rep
        (out_dir / ("dry_e6.json" if dry else "build_full.json")).write_text(json.dumps(report, indent=1, default=str))
        log(f"fold {k} done")
    if dry:
        checks = [v for k in report["folds"] for part in ("E6_main",) for v in report["folds"][k][part].values()]
        checks += [v for k in report["folds"] for v in report["folds"][k]["cstrict"]["E6_cstrict"].values()]
        checks += [v for k in report["folds"] for v in report["folds"][k]["seen"]["E6_seen"].values()]
        report["E6_pass"] = bool(all(checks)) and len(checks) > 0
        report["E6_checks"] = len(checks)
    (out_dir / ("dry_e6.json" if dry else "build_full.json")).write_text(json.dumps(report, indent=1, default=str))
    log("done")


def main():
    import torch
    torch.set_num_threads(C.THREADS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["gates", "full", "dry", "judge"], required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true", help="gates on a few instances per fold, written to the scratchpad (code check only)")
    args = ap.parse_args()
    import hashlib
    reg = (C.OUT / "registration.md").read_bytes()
    if hashlib.sha256(reg[:REG_BYTES]).hexdigest() != REG_SHA:
        raise SystemExit("registration.md's frozen part (sections 0-9) differs from its sha256")
    if args.stage == "gates":
        gates(args)
    elif args.stage == "judge":
        rejudge(args)
    else:
        full(args, dry=args.stage == "dry")


if __name__ == "__main__":
    main()
