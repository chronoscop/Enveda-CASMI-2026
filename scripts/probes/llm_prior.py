#!/usr/bin/env python
"""Open-LLM structure prior, the premise (review section 34, question 3; registered in docs/experiments.md 2026-10-17 19:44
UTC). Does an open model add information beyond popularity and NP-likeness, i.e. does it turn the ranker's wrong winners
back into the answers? v17 seed-0 out-of-fold lists, role seed 0:
  B_fail     views B and B_pc, query library not enveda-180, top-1 wrong and the answer in the list: answer vs the top-1;
             "conditional" = the answer's PubChem deposits (n_sid) <= the winner's (popularity tied or reversed; generated
             candidates count 0) -- the gate;
  B_success  same views, the answer is the top-1: answer vs the second (monitor: does the prior flip right answers?);
  E_fail     B_pc with enveda-180 queries (synthetic answers): answer vs the top-1 (monitor: does it favour natural products?).
Scores come from scripts/probes/llm_prior_score.py (logit yes - logit no per SMILES, run in the LLM venv). Pair accuracy =
share of pairs where the answer scores higher (ties 0.5); 95% intervals by bootstrap over pairs (one pair per query).
Gate: conditional B_fail accuracy >= 0.60 with the lower bound > 0.50 -> continue; otherwise the line stops.

    python scripts/probes/llm_prior.py pairs [--fail 4000] [--success 2000]
    /root/ext/llm_venv/bin/python scripts/probes/llm_prior_score.py --model /root/ext/llm/Qwen3-8B
    python scripts/probes/llm_prior.py analyse

Files in runs/probes/llm_prior/ (pairs.parquet, smiles.parquet, scores.parquet); the report is runs/probes/llm_prior.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.popularity import Popularity

RUN = "runs/m3_20261016T213118Z_3"


def out_dir():
    d = paths.repo_root() / "runs" / "probes" / "llm_prior"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_pairs(args):
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    dirs = json.loads((Path(cfg["m1_run"]) / "stage1.json").read_text())["dirs"]
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles"])
    pcs = pd.read_parquet(Path(cfg["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "official_key", "output_smiles"]).sort_values("pc_id")
    gen = pd.read_parquet(Path(cfg["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id")
    smiles = [pool.output_smiles.to_numpy(dtype=object), pcs.output_smiles.to_numpy(dtype=object), gen.output_smiles.to_numpy(dtype=object)]
    pop = Popularity(cfg["popularity"])
    sid = [pop.lookup(pool.official_key.to_numpy(dtype=object))[:, 0].astype(np.int64),
           pop.lookup(pcs.official_key.to_numpy(dtype=object))[:, 0].astype(np.int64), np.zeros(len(gen), np.int64)]
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "view", "role_seed", "query_lib", "rank_m3"])
    res = res[res.role_seed.eq(0) & res.view.isin(["B", "B_pc"])]
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    oof = oof[oof.qidx.isin(res.qidx)].sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount() + 1
    src, ids = oof.source.to_numpy(), oof.id.to_numpy()
    oof["smiles"] = np.select([src == 0, src == 1, src == 2], [smiles[0][np.where(src == 0, ids, 0)], smiles[1][np.where(src == 1, ids, 0)],
                                                                 smiles[2][np.where(src == 2, ids, 0)]], default=None)
    oof["n_sid"] = np.select([src == 0, src == 1], [sid[0][np.where(src == 0, ids, 0)], sid[1][np.where(src == 1, ids, 0)]], default=0)
    ans = oof[oof.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    top = oof[oof.pos.eq(1)].set_index("qidx")
    second = oof[oof.pos.eq(2)].set_index("qidx")
    q = res.set_index("qidx").loc[ans.index.intersection(res.qidx)]
    rows = []
    for qidx, r in q.iterrows():
        a = ans.loc[qidx]
        enveda = r.query_lib == "enveda-180"
        if a.pos > 1:
            kind = "E_fail" if (enveda and r["view"] == "B_pc") else (None if enveda else "B_fail")
            other = top.loc[qidx]
        elif not enveda and qidx in second.index:
            kind, other = "B_success", second.loc[qidx]
        else:
            kind = None
        if kind is None or not isinstance(a.smiles, str) or not isinstance(other.smiles, str):
            continue
        rows.append((kind, int(qidx), r["view"], r.query_lib, int(a.pos), a.smiles, other.smiles, int(a.n_sid), int(other.n_sid), int(other.source)))
    pairs = pd.DataFrame(rows, columns=["set", "qidx", "view", "query_lib", "answer_pos", "answer_smiles", "other_smiles", "answer_sid",
                                        "other_sid", "other_source"])
    pairs["conditional"] = pairs.answer_sid <= pairs.other_sid
    rng = np.random.default_rng(0)
    keep = []
    for kind, n in (("B_fail", args.fail), ("B_success", args.success), ("E_fail", 10 ** 9)):
        idx = np.flatnonzero(pairs.set.eq(kind).to_numpy())
        keep.append(rng.permutation(idx)[:n])
    pairs = pairs.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
    d = out_dir()
    pairs.to_parquet(d / "pairs.parquet", index=False)
    uniq = pd.Series(pd.unique(pd.concat([pairs.answer_smiles, pairs.other_smiles])), name="smiles")
    uniq.to_frame().to_parquet(d / "smiles.parquet", index=False)
    print(pairs.groupby("set").agg(n=("qidx", "size"), conditional=("conditional", "mean")), flush=True)
    print(f"{len(uniq):,} unique SMILES -> {d / 'smiles.parquet'}", flush=True)


def accuracy(a, b, rng, n_boot=2000):
    win = np.where(a > b, 1.0, np.where(a == b, 0.5, 0.0))
    if not len(win):
        return float("nan"), float("nan"), float("nan"), 0
    boots = [win[rng.integers(0, len(win), len(win))].mean() for _ in range(n_boot)]
    return float(win.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), len(win)


def analyse(args):
    d = out_dir()
    pairs = pd.read_parquet(d / "pairs.parquet")
    scores = pd.read_parquet(d / "scores.parquet").set_index("smiles")
    pairs["a"] = scores.score.reindex(pairs.answer_smiles).to_numpy()
    pairs["b"] = scores.score.reindex(pairs.other_smiles).to_numpy()
    missing = int(pairs[["a", "b"]].isna().any(axis=1).sum())
    pairs = pairs.dropna(subset=["a", "b"])
    rng = np.random.default_rng(0)
    meta = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
    lines = ["# Open-LLM structure prior: premise (review section 34, question 3)", "",
             f"Model `{meta.get('model', '?')}`, prompt: \"{meta.get('prompt', '?')}\"; score = logit(yes) - logit(no). "
             f"Mean probability mass on yes / no tokens: {meta.get('yes_no_mass', float('nan')):.3f}. Pairs without a score: {missing}.", "",
             "| set | subset | n | answer scores higher | 95% interval |", "|---|---|---:|---:|---|"]

    def row(name, sub, frame):
        acc, lo, hi, n = accuracy(frame.a.to_numpy(), frame.b.to_numpy(), rng)
        lines.append(f"| {name} | {sub} | {n:,} | {acc:.3f} | {lo:.3f}–{hi:.3f} |")
        return acc, lo

    f = pairs[pairs.set.eq("B_fail")]
    gate_acc, gate_lo = row("B_fail", "**conditional (answer n_sid <= winner)**", f[f.conditional])
    row("B_fail", "answer more popular", f[~f.conditional])
    row("B_fail", "all", f)
    for v in ("B", "B_pc"):
        row("B_fail", f"conditional, view {v}", f[f.conditional & f.view.eq(v)])
    row("B_fail", "conditional, winner generated", f[f.conditional & f.other_source.eq(2)])
    row("B_fail", "conditional, winner from pool / PubChem", f[f.conditional & f.other_source.ne(2)])
    s = pairs[pairs.set.eq("B_success")]
    success_acc, _ = row("B_success", "all (answer is top-1 vs the second)", s)
    row("B_success", "conditional", s[s.conditional])
    e = pairs[pairs.set.eq("E_fail")]
    e_acc, _ = row("E_fail", "all (synthetic answers)", e)
    row("E_fail", "conditional", e[e.conditional])

    allc = pd.concat([pd.DataFrame({"score": pairs.a, "sid": pairs.answer_sid}), pd.DataFrame({"score": pairs.b, "sid": pairs.other_sid})])
    rho = allc.score.rank().corr(np.log1p(allc.sid).rank())
    lines += ["", f"Spearman correlation of the score with log(1 + n_sid) over the scored candidates: {rho:.3f}."]
    passed = gate_acc >= 0.60 and gate_lo > 0.50
    lines += ["", f"**Gate** (conditional B_fail accuracy >= 0.60 with the lower bound > 0.50): {gate_acc:.3f} (lower {gate_lo:.3f}) -> "
              f"**{'PASS: continue (candidate feature; B and E views apart)' if passed else 'FAIL: the line stops'}**"]
    risks = [n for n, x in (("B_success", success_acc), ("E_fail", e_acc)) if x < 0.45]
    lines.append(f"Monitors (< 0.45 is a risk): {', '.join(risks) if risks else 'none'}.")
    (paths.repo_root() / "runs" / "probes" / "llm_prior.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["pairs", "analyse"])
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--fail", type=int, default=4000)
    parser.add_argument("--success", type=int, default=2000)
    args = parser.parse_args()
    build_pairs(args) if args.step == "pairs" else analyse(args)


if __name__ == "__main__":
    main()
