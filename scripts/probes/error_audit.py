#!/usr/bin/env python
"""Error audit of a ranker run (2026-10-16, the user's "take it apart and look where it fails"): where each view instance
loses its answer and which slices of queries lose most, before any new hypothesis. Read-only.

    python scripts/probes/error_audit.py --run runs/m3_<UTC>

1. Funnel per view (A_np, A_e180, A_x, B, B_pc, C_gen; E twins left out): answer listed, in the top 25, first; MRR and MRR
   given listed; with the main cell's weights (A raw, B / B_pc dpm, C_gen dm) and raw.
2. Silent losses: duplicate official identities in a query's top 25 by the OOF score (the CV ranks rows, the submission
   dedups by official identity: duplicates above the answer understate the CV) — share of lists, slots, answers pushed down.
3. Slices per view: query adduct, polarity, number of spectra, instrument, collision energies, precursor mass, answer
   elements, candidate count, top analog similarity. Per slice: n, weighted share, MRR, and the main-cell points it loses
   against its view (coefficient x share x (view MRR - slice MRR); coefficients S1: A_np 0.16, B 0.26, B_pc 0.26, C_gen
   0.32), with a component-bootstrap CI of slice MRR - rest MRR. Sorted by points lost.
Writes runs/probes/error_audit_<run name>.md.
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

COEF = {"A_np": 0.16, "B": 0.26, "B_pc": 0.26, "C_gen": 0.32, "A_x": 0.0, "A_e180": 0.0}


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def elements(formula):
    counts = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula if isinstance(formula, str) else ""):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    run = Path(args.run)
    config = read_json(run / "config.json")
    m1 = Path(config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    r = pd.read_parquet(run / "results.parquet")
    r = r[~(r.pc_only.astype(bool) & r.view.isin(["B_pc", "C_gen"]))].copy()       # E twins
    r["vname"] = np.where(r.view.eq("A"), np.where(r.is_np.astype(bool), "A_np", "A_e180"), r.view)
    r["rr"] = reciprocal(r.rank_m3)
    density = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
    popularity = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx").w_pop
    dm = density.w_B_all.reindex(r.qidx_base).fillna(0.0).to_numpy()
    dpm = dm * popularity.reindex(r.qidx_base).fillna(1.0).to_numpy()
    r["w"] = np.where(r.vname.isin(["B", "B_pc"]), dpm, np.where(r.vname.eq("C_gen"), dm, 1.0))
    r["maxT"] = density.maxT.reindex(r.qidx_base).to_numpy()

    # query and answer descriptors (base query)
    queries = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id", "answer_pool_id"]).set_index("qidx")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "ionization_mode", "ce_min", "ce_max", "ce_count"])
    adduct, mode, ce_min, ce_max, ce_count = (meta[c].to_numpy() for c in ("adduct", "ionization_mode", "ce_min", "ce_max", "ce_count"))
    desc = {}
    for qb, qid in queries.query_id.items():
        rows = np.asarray(cv_rows[qid], np.int64)
        a = pd.Series(adduct[rows]).value_counts()
        merged = bool((ce_count[rows] > 1).any())
        single = sorted({int(x) for x, y in zip(ce_min[rows], ce_max[rows]) if np.isfinite(x) and x == y})
        desc[qb] = (a.index[0] if len(a) else "?", str(pd.Series(mode[rows]).mode().iloc[0]) if len(rows) else "?",
                    "merged" if merged and not single else ("single " + "/".join(map(str, single[:3])) if single else ("mixed" if merged else "none")))
    d = pd.DataFrame.from_dict(desc, orient="index", columns=["adduct", "polarity", "ce"])
    r = r.join(d, on="qidx_base")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "heavy_atoms"])
    formula = pool.formula.to_numpy()[queries.answer_pool_id.reindex(r.qidx_base).fillna(0).astype(np.int64).to_numpy()]
    el = [elements(f) for f in formula]
    r["halogen"] = np.where([any(e.get(x, 0) for x in ("Cl", "Br", "I")) for e in el], "Cl/Br/I", np.where([e.get("F", 0) > 0 for e in el], "F only", "none"))
    r["sulfur"] = np.where([e.get("S", 0) > 0 for e in el], "S", "no S")
    r["phosphorus"] = np.where([e.get("P", 0) > 0 for e in el], "P", "no P")
    r["nitrogen"] = pd.cut([e.get("N", 0) for e in el], [-1, 0, 2, 100], labels=["N 0", "N 1-2", "N 3+"]).astype(str)
    r["mass_bin"] = pd.cut(r.mass, [0, 250, 400, 600, 900, 5000], labels=["<250", "250-400", "400-600", "600-900", ">900"]).astype(str)
    r["n_spec_bin"] = pd.cut(r.n_spectra, [0, 1, 3, 7, 1000], labels=["1", "2-3", "4-7", "8+"]).astype(str)
    r["n_cand_bin"] = pd.cut(r.n_candidates, [0, 20, 60, 150, 100000], labels=["<=20", "21-60", "61-150", ">150"]).astype(str)
    r["analog_bin"] = pd.cut(r.top_analog_sim.fillna(0), [-1, 0.5, 0.7, 0.85, 2], labels=["<0.5", "0.5-0.7", "0.7-0.85", ">=0.85"]).astype(str)
    r["density_bin"] = pd.cut(r.maxT.fillna(-1), [-2, -0.5, 0.5, 0.7, 2], labels=["n/a", "<0.5", "0.5-0.7", ">=0.7"]).astype(str)

    lines = [f"# Error audit: {run.name}", "", f"{len(r):,} view instances (E twins left out). Weights: A raw, B / B_pc dpm, C_gen dm.", "",
             "## 1. Funnel", "", "| view | n | listed | top 25 | first | MRR | MRR given listed | raw: listed | raw: MRR |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in ("A_np", "A_e180", "A_x", "B", "B_pc", "C_gen"):
        g = r[r.vname.eq(v)]
        w = g.w.to_numpy()
        listed, top25, first = (g.rank_m3 > 0).to_numpy(), ((g.rank_m3 > 0) & (g.rank_m3 <= 25)).to_numpy(), g.rank_m3.eq(1).to_numpy()
        wm = lambda x: float((x * w).sum() / max(w.sum(), 1e-12))   # noqa: E731
        lines.append(f"| {v} | {len(g):,} | {wm(listed):.3f} | {wm(top25):.3f} | {wm(first):.3f} | {wm(g.rr.to_numpy()):.4f} | "
                     f"{float((g.rr * w)[listed].sum() / max(w[listed].sum(), 1e-12)):.4f} | {listed.mean():.3f} | {g.rr.mean():.4f} |")

    # 2. duplicates in the top 25
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    oof = oof[oof.qidx.isin(r.qidx)]
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    oof["pos"] = oof.groupby("qidx").cumcount() + 1
    top = oof[oof.pos <= 25].copy()
    del oof
    pool_key = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"]).official_key.to_numpy()
    pc_key = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "official_key"]).set_index("pc_id").official_key
    gen_key = pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "official_key"]).set_index("gen_id").official_key
    src, ids = top.source.to_numpy(), top.id.to_numpy(np.int64)
    key = np.empty(len(top), dtype=object)
    key[src == 0] = pool_key[ids[src == 0]]
    key[src == 1] = pc_key.reindex(ids[src == 1]).to_numpy()
    key[src == 2] = gen_key.reindex(ids[src == 2]).to_numpy()
    top["key"] = key
    top["dup"] = top.duplicated(["qidx", "key"]).to_numpy()
    ans_pos = top[top.is_answer.astype(bool)].groupby("qidx").pos.min()
    top = top.join(ans_pos.rename("ans_pos"), on="qidx")
    dup_above = top[top.dup & (top.pos < top.ans_pos)].groupby("qidx").size()
    dups = top.groupby("qidx").dup.sum()
    r["dups_top25"] = dups.reindex(r.qidx).fillna(0).to_numpy()
    r["dups_above"] = dup_above.reindex(r.qidx).fillna(0).to_numpy()
    r["rr_dedup"] = reciprocal(np.where(r.rank_m3 > 0, r.rank_m3 - r.dups_above, 0))
    lines += ["", "## 2. Duplicate official identities in the top 25 (CV ranks rows; the submission dedups)", "",
              "| view | lists with a duplicate | duplicate slots per list | answers with a duplicate above | MRR | MRR after dedup | difference |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for v in ("A_np", "A_x", "B", "B_pc", "C_gen"):
        g = r[r.vname.eq(v)]
        w = g.w.to_numpy() / max(g.w.sum(), 1e-12)
        lines.append(f"| {v} | {float(((g.dups_top25 > 0) * w).sum()):.3f} | {float((g.dups_top25 * w).sum()):.2f} | "
                     f"{float(((g.dups_above > 0) * w).sum()):.3f} | {float((g.rr * w).sum()):.4f} | {float((g.rr_dedup * w).sum()):.4f} | "
                     f"{float(((g.rr_dedup - g.rr) * w).sum()):+.4f} |")
    src_dup = top[top.dup].source.value_counts().to_dict()
    lines.append(f"\nDuplicate rows by source of the later copy (0 pool, 1 PubChem, 2 generated): {src_dup}")

    # 3. slices
    comp = pd.factorize(r.component_id)[0]
    n_comp = comp.max() + 1
    draws = np.random.default_rng(0).integers(0, n_comp, (args.reps, n_comp))
    slices = ["adduct", "polarity", "ce", "query_instrument", "n_spec_bin", "mass_bin", "halogen", "sulfur", "phosphorus", "nitrogen",
              "n_cand_bin", "analog_bin", "density_bin"]
    rows_out = []
    for v in ("A_np", "A_x", "B", "B_pc", "C_gen"):
        g = r[r.vname.eq(v)]
        gi = np.flatnonzero(r.vname.eq(v).to_numpy())
        w, rr = r.w.to_numpy(), r.rr.to_numpy()
        view_mrr = float((rr[gi] * w[gi]).sum() / max(w[gi].sum(), 1e-12))
        for s in slices:
            values = r[s].to_numpy()
            counts = g[s].value_counts()
            for val, n in counts.items():
                if n < 30:
                    continue
                m = np.zeros(len(r), bool)
                m[gi] = values[gi] == val
                rest = np.zeros(len(r), bool)
                rest[gi] = values[gi] != val
                share = float(w[m].sum() / max(w[gi].sum(), 1e-12))
                mrr = float((rr[m] * w[m]).sum() / max(w[m].sum(), 1e-12))
                lost = COEF[v] * share * (view_mrr - mrr)
                num_s = np.bincount(comp[m], weights=(rr * w)[m], minlength=n_comp)
                den_s = np.bincount(comp[m], weights=w[m], minlength=n_comp)
                num_r = np.bincount(comp[rest], weights=(rr * w)[rest], minlength=n_comp)
                den_r = np.bincount(comp[rest], weights=w[rest], minlength=n_comp)
                diff = num_s[draws].sum(1) / np.maximum(den_s[draws].sum(1), 1e-12) - num_r[draws].sum(1) / np.maximum(den_r[draws].sum(1), 1e-12)
                lo, hi = np.quantile(diff, [0.025, 0.975])
                rows_out.append((v, s, str(val), int(n), share, mrr, view_mrr, lost, lo, hi))
    sl = pd.DataFrame(rows_out, columns=["view", "slice", "value", "n", "share", "mrr", "view_mrr", "lost", "lo", "hi"])
    lines += ["", "## 3. Slices: main-cell points lost against the view (S1 coefficients; A_x has none), worst 40", "",
              "| view | slice | value | n | weighted share | MRR | view MRR | points lost | slice − rest (95% CI) |",
              "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for t in sl.sort_values("lost", ascending=False).head(40).itertuples(index=False):
        lines.append(f"| {t.view} | {t.slice} | {t.value} | {t.n:,} | {t.share:.3f} | {t.mrr:.4f} | {t.view_mrr:.4f} | {t.lost:+.4f} | "
                     f"{t.lo:+.3f}..{t.hi:+.3f} |")
    lines += ["", "### A_x slices (class-1 twins; no main-cell coefficient: sorted by share × (view − slice))", "",
              "| slice | value | n | share | MRR | view MRR | share × gap |", "|---|---|---:|---:|---:|---:|---:|"]
    ax = sl[sl.view.eq("A_x")].assign(g=lambda x: x.share * (x.view_mrr - x.mrr)).sort_values("g", ascending=False).head(15)
    for t in ax.itertuples(index=False):
        lines.append(f"| {t.slice} | {t.value} | {t.n:,} | {t.share:.3f} | {t.mrr:.4f} | {t.view_mrr:.4f} | {t.g:+.4f} |")
    out = paths.repo_root() / "runs" / "probes"
    out.mkdir(parents=True, exist_ok=True)
    sl.to_parquet(out / f"error_audit_{run.name}_slices.parquet", index=False)
    r[["qidx", "qidx_base", "vname", "rank_m3", "rr", "w", "dups_top25", "dups_above", "adduct", "polarity", "ce", "mass_bin", "halogen",
       "n_spec_bin", "analog_bin", "density_bin"]].to_parquet(out / f"error_audit_{run.name}_instances.parquet", index=False)
    text = "\n".join(lines) + "\n"
    (out / f"error_audit_{run.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
