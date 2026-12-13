#!/usr/bin/env python
"""POPKEY step 0b (CPU): what the alias lookup changes in the CV candidate rows of final A's low-branch frame.

Per candidate structure: counts_off = the popularity table's counts of the official key (what train_m3 --popularity and the submission
look up), counts_alias = those of the alias key (alias_keys.py: COCONUT form for pool rows, the record's own key for PubChem rows,
none for training-only pool rows and generated rows), counts_new = element-wise max(counts_off, counts_alias). Per row, as
train_m3 / add_popularity_features: generated rows carry no counts; in a C_gen twin the rows of the answer's component carry none.
The CV table (c1d1429c293bbf9a + split 9e71507dfb34b1e4) is the one the stored rankers were trained with.

Rows = runs/m3_20261025T063530Z/oof.parquet (the 57,446,809 candidate rows of the 93,348 CV view instances; the per-fold ranker
dumps are its fold-k rows in order). Views: A_e180 (A without the np examples), A_np, A_x, B, B_pc, E_pc (B_pc pc_only twins),
C_gen, E_gen, C_strict (C_gen instances of the C_strict batch ruler: their C_gen rows, an approximation of the batch-masked lists).
Per view: instances, rows whose own counts change, rows whose any popularity feature changes (the in-query ranks and gaps move with
a neighbour), answers changed (and in the table before / after), decoys changed (before / after), the change of the ranking score
log1p(kept sources) + log1p(synonyms) on changed rows; answers by C3YARD layer (found / taut / dark, runs/probes/c3yard/strata.parquet).
Sensitivity (never a feature): rule 'rep' = the pool's representative output_smiles for every pool row (the training label, i.e. the
library form, for training structures) -- the size of the 'has spectra' leak the main rule avoids.

    python -I scripts/probes/popkey/step0.py
Writes runs/probes/popkey/step0.json (+ work/row_change.parquet: per CV instance, answer changed / answer counts before and after).
"""
import json
import os
from pathlib import Path
import sys
import time

for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_n] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))      # this checkout's package
from casmi.chem.popularity import SPLIT_COLUMNS, SPLIT_KEPT, Popularity  # noqa: E402
from casmi.ranker.features import add_popularity_features  # noqa: E402

OUT = ROOT / "runs/probes/popkey"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
POP = ROOT / "artifacts/pubchem_popularity/c1d1429c293bbf9a"
SPLIT = ROOT / "artifacts/pubchem_popularity_split/9e71507dfb34b1e4"
GEN3 = ROOT / "runs/gen_20261020T084817Z/structures.parquet"
COMP = ROOT / "artifacts/cv/b61da58a34ee356e/structures.parquet"
STRATA = ROOT / "runs/probes/c3yard/strata.parquet"
CSTRICT = ROOT / "runs/probes/final_pair/cstrict_rr.parquet"
POPF = ["pop_syn", "pop_pmid", "pop_gap", "pop_rank", "pop_rank_src", "pop_src", "pop_vbio", "pop_vend", "pop_lit", "pop_db", "pop_scr"]
VIEWS = ["A_e180", "A_np", "A_x", "B", "B_pc", "E_pc", "C_gen", "E_gen", "C_strict"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ExtCounts:
    """Official, alias and new counts per extended pool id (pool, PubChem, generated), for a rule ('main' or 'rep')."""

    def __init__(self, pop, rule="main"):
        ap = pd.read_parquet(OUT / "alias_pool.parquet")
        pc = pd.read_parquet(OUT / "alias_pc.parquet")
        gen = pd.read_parquet(GEN3, columns=["gen_id", "official_key"]).sort_values("gen_id")
        if not (gen.gen_id.to_numpy() == np.arange(len(gen))).all():
            raise SystemExit("gen ids are not positions")
        self.n_pool, self.n_pc, self.n_gen = len(ap), len(pc), len(gen)
        self.keys = np.concatenate([ap.official_key.to_numpy(object), pc.official_key.to_numpy(object), gen.official_key.to_numpy(object)])
        alias_pool = (ap.coco_key if rule == "main" else ap.rep_key).to_numpy(object)
        alias = np.concatenate([alias_pool, pc.alias_key.to_numpy(object), np.full(len(gen), "", object)])
        alias = np.where(alias == self.keys, "", alias)          # an alias equal to the official key adds nothing
        self.off = pop.lookup(self.keys[: self.n_pool + self.n_pc])
        al = np.zeros_like(self.off)
        has = alias[: self.n_pool + self.n_pc] != ""
        al[has] = pop.lookup(alias[: self.n_pool + self.n_pc][has])
        self.alias_hit = has & (al[:, 0] > 0)
        self.new = np.maximum(self.off, al)
        self.changed = (self.new != self.off).any(axis=1)
        self.alias = alias

    def rows(self, ext, which):
        """[len(ext), 11] counts (generated rows 0)."""
        src = self.off if which == "off" else self.new
        out = np.zeros((len(ext), src.shape[1]), src.dtype)
        known = ext < self.n_pool + self.n_pc
        out[known] = src[ext[known]]
        return out


def score(c):
    kept = [3 + SPLIT_COLUMNS.index(k) for k in SPLIT_KEPT]
    return np.log1p(c[:, kept].astype(np.float64).sum(axis=1)) + np.log1p(c[:, 1].astype(np.float64))


def main():
    t0 = time.time()
    pop = Popularity(POP, SPLIT)
    res = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx", "qidx_base", "view", "component_id", "is_np", "pc_only", "fold", "s_star"])
    cs = pd.read_parquet(CSTRICT, columns=["qidx", "B_batch"])
    if not np.array_equal(cs.qidx.to_numpy(), res.qidx.to_numpy()):
        raise SystemExit("cstrict_rr rows differ from results rows")
    view, twin, isnp = res.view.to_numpy(object), res.pc_only.to_numpy(bool), res.is_np.to_numpy(bool)
    vmask = {"A_e180": (view == "A") & ~isnp, "A_np": (view == "A") & isnp, "A_x": view == "A_x", "B": (view == "B") & ~twin,
             "B_pc": (view == "B_pc") & ~twin, "E_pc": (view == "B_pc") & twin, "C_gen": (view == "C_gen") & ~twin,
             "E_gen": (view == "C_gen") & twin, "C_strict": cs.B_batch.notna().to_numpy()}
    strata = pd.read_parquet(STRATA, columns=["qidx_base", "layer"]).drop_duplicates("qidx_base").set_index("qidx_base").layer
    layer = strata.reindex(res.qidx_base).to_numpy(object)
    comp = pd.read_parquet(COMP, columns=["official_key", "component_id"]).drop_duplicates("official_key").set_index("official_key").component_id
    by_q = res.set_index("qidx")
    oof = pq.read_table(HOT0 / "oof.parquet", columns=["qidx", "source", "id", "fold", "is_answer"]).to_pandas()
    log(f"rows {len(oof):,}; instances {len(res):,}")
    out = {"rule": "main: pool rows -> COCONUT form (training-only: none); PubChem rows -> the CID's own InChIKey14 (else RDKit from SMILES); "
                   "generated -> none; new = max(official, alias) element-wise", "table": str(POP.name), "split": str(SPLIT.name)}
    inst_rec = {}
    for rule in ("main", "rep"):
        ec = ExtCounts(pop, rule)
        off_ = np.where(oof.source.to_numpy() == 0, 0, np.where(oof.source.to_numpy() == 1, ec.n_pool, ec.n_pool + ec.n_pc))
        ext = oof.id.to_numpy(np.int64) + off_
        off_ = None
        if rule == "main":
            out["structures"] = {
                "pool": {"n": ec.n_pool, "alias_differs": int((ec.alias[: ec.n_pool] != "").sum()),
                         "official_in_table": int((ec.off[: ec.n_pool, 0] > 0).sum()), "alias_in_table_off_not": int((ec.alias_hit[: ec.n_pool] & (ec.off[: ec.n_pool, 0] == 0)).sum()),
                         "counts_changed": int(ec.changed[: ec.n_pool].sum())},
                "pubchem": {"n": ec.n_pc, "alias_differs": int((ec.alias[ec.n_pool: ec.n_pool + ec.n_pc] != "").sum()),
                            "official_in_table": int((ec.off[ec.n_pool:, 0] > 0).sum()), "alias_in_table_off_not": int((ec.alias_hit[ec.n_pool:] & (ec.off[ec.n_pool:, 0] == 0)).sum()),
                            "counts_changed": int(ec.changed[ec.n_pool:].sum())}}
            log("structures", out["structures"])
        row_comp = comp.reindex(ec.keys[ext]).to_numpy(object)
        hidden = (by_q.view.reindex(oof.qidx).to_numpy(object) == "C_gen") & (row_comp == by_q.component_id.reindex(oof.qidx).to_numpy(object))
        row_comp = None
        gen = oof.source.to_numpy() == 2
        c_off, c_new = ec.rows(ext, "off"), ec.rows(ext, "new")
        zero = hidden | gen
        c_off[zero] = 0
        c_new[zero] = 0
        own_changed = (c_off != c_new).any(axis=1)
        s_off, s_new = score(c_off), score(c_new)
        found_off, found_new = c_off[:, 0] > 0, c_new[:, 0] > 0
        # any popularity feature of the row (in-query ranks / gaps included), fold by fold
        feat_changed = np.zeros(len(oof), bool)
        if rule == "main":
            pubchem = (oof.source.to_numpy() == 1).astype(np.int8)
            for k in range(5):
                pos = np.flatnonzero(oof.fold.to_numpy() == k)
                g0 = pd.DataFrame({"qidx": oof.qidx.to_numpy()[pos], "pubchem": pubchem[pos], "generated": gen[pos].astype(np.int8)})
                g1 = g0.copy()
                add_popularity_features(g0, c_off[pos])
                add_popularity_features(g1, c_new[pos])
                feat_changed[pos] = np.any(np.stack([g0[c].to_numpy() != g1[c].to_numpy() for c in POPF]), axis=0)
                g0 = g1 = None
                log(f"fold {k}: feature changes {feat_changed[pos].mean():.4f}")
        q = oof.qidx.to_numpy()
        qpos = pd.Series(np.arange(len(res)), index=res.qidx.to_numpy()).reindex(q).to_numpy()
        ans = oof.is_answer.to_numpy(bool)
        # per instance: answer row changed, answer found before / after, answer score change; any row changed
        a_rows = np.flatnonzero(ans)
        inst = pd.DataFrame({"qidx": res.qidx.to_numpy()})
        a_ch = np.zeros(len(res), bool)
        a_f0 = np.zeros(len(res), bool)
        a_f1 = np.zeros(len(res), bool)
        a_ds = np.zeros(len(res))
        has_a = np.zeros(len(res), bool)
        a_ch[qpos[a_rows]] = own_changed[a_rows]
        a_f0[qpos[a_rows]] = found_off[a_rows]
        a_f1[qpos[a_rows]] = found_new[a_rows]
        a_ds[qpos[a_rows]] = (s_new - s_off)[a_rows]
        has_a[qpos[a_rows]] = True
        inst["has_answer_row"], inst["ans_changed"], inst["ans_found_off"], inst["ans_found_new"], inst["ans_dscore"] = has_a, a_ch, a_f0, a_f1, a_ds
        inst["rows"] = np.bincount(qpos, minlength=len(res))
        inst["rows_own_changed"] = np.bincount(qpos, weights=own_changed, minlength=len(res)).astype(np.int64)
        inst["decoys_own_changed"] = np.bincount(qpos, weights=own_changed & ~ans, minlength=len(res)).astype(np.int64)
        if rule == "main":
            inst["rows_feat_changed"] = np.bincount(qpos, weights=feat_changed, minlength=len(res)).astype(np.int64)
        rec = {}
        dec = ~ans
        for v in VIEWS:
            m = vmask[v]
            rm = m[qpos]
            n_inst = int(m.sum())
            r = {"instances": n_inst, "rows": int(rm.sum()),
                 "rows_own_changed_share": round(float(own_changed[rm].mean()), 4),
                 "instances_with_a_changed_row": round(float((inst.rows_own_changed.to_numpy()[m] > 0).mean()), 4),
                 "answers_listed": int(has_a[m].sum()),
                 "answers_changed": int(a_ch[m].sum()), "answers_changed_share_of_listed": round(float(a_ch[m].sum() / max(has_a[m].sum(), 1)), 4),
                 "answers_in_table_before": round(float(a_f0[m & has_a].mean()), 4), "answers_in_table_after": round(float(a_f1[m & has_a].mean()), 4),
                 "answers_dscore_mean_changed": round(float(a_ds[m & a_ch].mean()), 3) if (m & a_ch).any() else None,
                 "decoys": int((rm & dec).sum()), "decoys_changed_share": round(float(own_changed[rm & dec].mean()), 4),
                 "decoys_in_table_before": round(float(found_off[rm & dec].mean()), 4), "decoys_in_table_after": round(float(found_new[rm & dec].mean()), 4),
                 "decoys_dscore_mean_changed": round(float((s_new - s_off)[rm & dec & own_changed].mean()), 3) if (rm & dec & own_changed).any() else None}
            if rule == "main":
                r["rows_feat_changed_share"] = round(float(feat_changed[rm].mean()), 4)
            for src, name in ((0, "pool"), (1, "pubchem")):
                sm = rm & dec & (oof.source.to_numpy() == src)
                r[f"decoys_{name}_changed_share"] = round(float(own_changed[sm].mean()), 4) if sm.any() else None
            if v in ("B", "B_pc", "E_pc", "C_gen", "C_strict"):
                r["answers_by_layer"] = {}
                for L in ("found", "taut", "dark"):
                    lm = m & (layer == L)
                    r["answers_by_layer"][L] = {"instances": int(lm.sum()), "listed": int(has_a[lm].sum()), "changed": int(a_ch[lm].sum()),
                                                "in_table_before": round(float(a_f0[lm & has_a].mean()), 4) if (lm & has_a).any() else None,
                                                "in_table_after": round(float(a_f1[lm & has_a].mean()), 4) if (lm & has_a).any() else None}
            rec[v] = r
        out[f"views_{rule}"] = rec
        inst_rec[rule] = inst
        log(rule, json.dumps({v: [rec[v]["answers_changed"], rec[v]["answers_listed"], rec[v]["rows_own_changed_share"]] for v in VIEWS}))
        c_off = c_new = s_off = s_new = ext = hidden = None
    m, r = inst_rec["main"], inst_rec["rep"]
    m = m.merge(r[["qidx", "ans_changed", "ans_found_new"]].rename(columns={"ans_changed": "ans_changed_rep", "ans_found_new": "ans_found_new_rep"}), on="qidx")
    m.to_parquet(OUT / "work/row_change.parquet", index=False)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / "step0.json").write_text(json.dumps(out, indent=1))
    log("written", out["minutes"], "min")


if __name__ == "__main__":
    main()
