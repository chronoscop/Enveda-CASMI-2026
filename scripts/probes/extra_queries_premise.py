#!/usr/bin/env python
"""Extra training queries, fold-0 premise (2026-10-23; docs/extra_queries.md, docs/experiments.md): does the ranker gain from
more query bundles of the structures it already trains on?

Reads the ranker inputs train_m3.py dumped from the merged runs (scripts/merge_extra_queries.py; --dump-ranker-inputs with the
default --extra-weight structure, so the dump has the columns extra and n_s = the structure's instances in the view). Arms, all
with train_m3.PARAMS and the configuration's objective, early stopping on the nested dev split (which never holds an extra):
  base       the production queries only, each with its weight without extras (dumped weight x n_s);
  structure  production queries and extras, a structure's weight split over its instances (the dumped weights);
  equal      production queries and extras, every instance with its structure's whole weight;
  dup        the control: the structure arm with every extra replaced by a copy of its own production query's rows: as many
             rows and the same weights, no new information (min_data_in_leaf, bagging);
  reweight   control of the equal arm (2026-10-23): the production queries only, each with the equal arm's weight of its
             structure (a structure with an extra counts twice): the same view totals and per-structure weights, no new lists;
  balance    control of both: the production queries with their base weights scaled per (view, E flag) to the equal arm's
             totals (the class balance of the equal arm, no reweighting within a view; needs --queries);
evaluated on the held-out fold's production queries. Reported per view: MRR@25 raw / dm / dpm of each arm, each arm minus base
with 95% bootstrap intervals over components, and the base arm's agreement with the production run's ranks (the merge check).

    python scripts/probes/extra_queries_premise.py --inputs runs/probes/xq_inputs.parquet [--m3-run runs/m3_20261022T122216Z]

Writes runs/probes/extra_queries_premise.md / .json.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi import paths  # noqa: E402
from ranker_datasize import META, VIEWS, answer_rr, boot  # noqa: E402
from train_m3 import PARAMS, XENDCG, lgb_dataset  # noqa: E402

DUP_OFFSET = 100_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--m3-run", default="runs/m3_20261022T122216Z", help="the production configuration's seed-0 run (views, "
                        "weights, ranks of the fold's production queries)")
    parser.add_argument("--arms", default="base,structure,equal,dup")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--line", type=float, default=0.003)
    parser.add_argument("--out", default="runs/probes/extra_queries_premise")
    parser.add_argument("--smoke-rows", type=int, default=0)
    parser.add_argument("--queries", help="the merged M1 run's queries.parquet (view, pc_only per base query) for the balance arm")
    args = parser.parse_args()
    started = time.monotonic()
    config = json.loads((Path(args.m3_run) / "config.json").read_text())
    objective = config["params"].get("objective", PARAMS["objective"])
    used = [c for c in pq.read_schema(args.inputs).names if c not in META]
    if args.smoke_rows:
        import pyarrow as pa
        f = pq.ParquetFile(args.inputs)
        step = max(f.metadata.num_row_groups // max(args.smoke_rows // f.metadata.row_group(0).num_rows, 1), 1)
        features = pa.concat_tables([f.read_row_group(g) for g in range(0, f.metadata.num_row_groups, step)]).to_pandas()
    else:
        features = pq.read_table(args.inputs).to_pandas()
    if not {"extra", "n_s"} <= set(features.columns):
        raise SystemExit(f"{args.inputs} has no extra / n_s columns (dump the merged runs)")
    print(f"{len(features):,} rows ({int(features.extra.sum()):,} of extras), {len(used)} features; objective {objective}; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    q = features.groupby("qidx", sort=False)[["weight", "extra", "n_s", "fold", "dev"]].first()
    if (q.extra & q.dev).any():
        raise SystemExit("an extra query is in the nested dev split")
    weights = {"structure": q.weight, "base": q.weight * q.n_s, "equal": q.weight * q.n_s, "reweight": q.weight * q.n_s * q.n_s}
    fold, has, dev, extra = (features[c].to_numpy() for c in ("fold", "has_answer", "dev", "extra"))
    has, dev, extra = has.astype(bool), dev.astype(bool), extra.astype(bool)
    training = (fold != args.fold) & has
    rows = {"base": training & ~extra, "structure": training, "equal": training, "reweight": training & ~extra, "balance": training & ~extra}
    if "balance" in args.arms.split(","):   # base weights scaled per (view, E flag) to the equal arm's totals over the training folds
        mq = pd.read_parquet(args.queries, columns=["qidx", "view", "pc_only"]).set_index("qidx")
        offset = np.select([q.index >= 30_000_000, q.index >= 20_000_000, q.index >= 10_000_000], [30_000_000, 20_000_000, 10_000_000], 0)
        base_q = q.index.to_numpy() - offset
        view = np.where(offset == 30_000_000, "A_x", np.where(offset == 20_000_000, "C_gen", np.where(offset == 10_000_000, "B_pc",
                        mq.view.reindex(base_q).to_numpy(dtype=object))))
        group = pd.Series(view.astype(str), index=q.index) + "|" + pd.Series(mq.pc_only.reindex(base_q).fillna(False).to_numpy(bool).astype(str), index=q.index)
        in_train = q.fold.ne(args.fold).to_numpy()
        eq_total = weights["equal"][in_train].groupby(group[in_train]).sum()
        base_total = weights["base"][in_train & ~q.extra.astype(bool).to_numpy()].groupby(group[in_train & ~q.extra.astype(bool).to_numpy()]).sum()
        factor = (eq_total / base_total).fillna(1.0)
        weights["balance"] = weights["base"] * group.map(factor).fillna(1.0).to_numpy()
        print("balance factors by (view, E):", factor.round(4).to_dict(), flush=True)
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet",
                          columns=["qidx", "view", "fold", "component_id", "rank_m3", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    test = np.flatnonzero((fold == args.fold) & ~extra)
    t_q, t_ans, t_mass = features.qidx.to_numpy()[test], features.is_answer.to_numpy(bool)[test], features.mass_ppm.to_numpy()[test]
    t_x = features[used].iloc[test]
    arms = args.arms.split(",")
    rr, ranks, info = {}, {}, []
    for arm in arms:
        frame, w = features, weights.get(arm)
        if arm == "dup":   # every extra's rows -> a copy of its production query's rows, same (split) weight
            twin_of = q.n_s.gt(1) & ~q.extra.astype(bool) & q.fold.ne(args.fold)
            copy = features[training & ~extra & features.qidx.map(twin_of).to_numpy(bool)]
            copy = copy.assign(qidx=copy.qidx.to_numpy() + DUP_OFFSET)
            frame = pd.concat([features[~extra], copy], ignore_index=True)
            w = pd.concat([q.weight[~q.extra.astype(bool)], q.weight[twin_of].set_axis(q.index[twin_of] + DUP_OFFSET)])
            f_fold, f_has, f_dev = frame.fold.to_numpy(), frame.has_answer.to_numpy(bool), frame.dev.to_numpy(bool)
            mask = (f_fold != args.fold) & f_has
            print(f"dup: {len(copy):,} copied rows of {int(twin_of.sum()):,} view instances", flush=True)
        else:
            mask = rows[arm]
            f_dev = dev
        d_train = lgb_dataset(frame, np.flatnonzero(mask & ~f_dev), w, used)
        d_dev = lgb_dataset(frame, np.flatnonzero(mask & f_dev), w, used, reference=d_train)
        d_train.construct()
        d_dev.construct()
        if objective == "rank_xendcg":
            for d in (d_train, d_dev):
                d.set_label(d.get_label() * XENDCG["answer_label"])
        for seed in (int(s) for s in args.seeds.split(",")):
            t0 = time.monotonic()
            params = dict(PARAMS, objective=objective, seed=seed, num_threads=args.threads)
            if objective == "rank_xendcg":
                params["max_delta_step"] = XENDCG["max_delta_step"]
            model = lgb.train(params, d_train, num_boost_round=args.rounds, valid_sets=[d_dev], valid_names=["dev"],
                              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
            rr[(arm, seed)], ranks[(arm, seed)] = answer_rr(t_q, t_ans, t_mass, model.predict(t_x, num_iteration=model.best_iteration), queries)
            agree = float(np.mean(ranks[(arm, seed)] == res.rank_m3.to_numpy())) if (arm, seed) == ("base", 0) else float("nan")
            info.append({"arm": arm, "seed": seed, "train_rows": int(d_train.num_data()), "best_iteration": int(model.best_iteration),
                         "dev_map25": float(model.best_score["dev"]["map@25"]), "ranks_equal_run": agree,
                         "minutes": round((time.monotonic() - t0) / 60, 1)})
            print(info[-1], flush=True)
        del d_train, d_dev, frame
    mean = {a: np.mean([v for (aa, _), v in rr.items() if aa == a], axis=0) for a in arms}
    pd.DataFrame({f"{a}_s{s}": v for (a, s), v in rr.items()}, index=queries).to_parquet(paths.repo_root() / f"{args.out}.parquet")
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.astype(str).to_numpy()

    def wm(x, w):
        return float((x * w).sum() / max(w.sum(), 1e-12))
    lines = [f"# Extra training queries, fold {args.fold} premise ({objective}; inputs {Path(args.inputs).name}, seeds {args.seeds})", "",
             "| arm | seed | training rows | best iteration | dev map@25 | ranks = production run | minutes |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['seed']} | {r['train_rows']:,} | {r['best_iteration']} | {r['dev_map25']:.4f} | {r['ranks_equal_run']:.4f} | {r['minutes']} |"
              for r in info]
    groups = [(v, view == v) for v in VIEWS] + [("B ∪ B_pc ∪ C_gen", np.isin(view, ("B", "B_pc", "C_gen")))]
    verdict = {}
    for arm in [a for a in arms if a != "base"]:
        lines += ["", f"| view | queries | base raw / dm / dpm | {arm} raw / dm / dpm | {arm} − base dm (95% CI) | dpm (95% CI) |",
                  "|---|---|---|---|---|---|"]
        verdict[arm] = {}
        for label, m in groups:
            if not m.any():
                continue
            d = mean[arm][m] - mean["base"][m]
            lo, hi = boot(d, dm[m], comp[m])
            lo_p, hi_p = boot(d, dpm[m], comp[m])
            verdict[arm][label] = {"dm": wm(d, dm[m]), "dm_lo": float(lo), "dm_hi": float(hi), "dpm": wm(d, dpm[m])}
            lines.append(f"| {label} | {m.sum():,} | {mean['base'][m].mean():.4f} / {wm(mean['base'][m], dm[m]):.4f} / {wm(mean['base'][m], dpm[m]):.4f} | "
                         f"{mean[arm][m].mean():.4f} / {wm(mean[arm][m], dm[m]):.4f} / {wm(mean[arm][m], dpm[m]):.4f} | "
                         f"{wm(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {wm(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) |")
    pooled = np.isin(view, ("B", "B_pc", "C_gen"))
    seeds = sorted({s for _, s in rr})
    if len(seeds) > 1:
        noise = rr[("base", seeds[1])] - rr[("base", seeds[0])]
        lines += ["", f"Seed noise (base seed {seeds[1]} − seed {seeds[0]}, B ∪ B_pc ∪ C_gen, dm): {wm(noise[pooled], dm[pooled]):+.4f}"]
    passed = None
    if {"structure", "dup"} <= set(verdict):
        s, a_x = verdict["structure"]["B ∪ B_pc ∪ C_gen"], verdict["structure"].get("A_x", {"dm": 0.0})
        over_dup = wm(mean["structure"][pooled] - mean["dup"][pooled], dm[pooled])
        passed = bool(s["dm"] >= args.line and s["dm_lo"] > 0 and over_dup > 0 and a_x["dm"] >= -0.005)
        lines.append(f"\nRegistered line: structure − base pooled classes 2-3 dm >= +{args.line:g} with lower bound > 0 "
                     f"({s['dm']:+.4f}, {s['dm_lo']:+.4f}), structure − dup > 0 ({over_dup:+.4f}), A_x >= −0.005 ({a_x['dm']:+.4f}): "
                     f"{'PASS' if passed else 'not passed'}.")
    lines.append(f"\nTotal {(time.monotonic() - started) / 60:.1f} min.")
    text = "\n".join(lines) + "\n"
    if not args.smoke_rows:
        (paths.repo_root() / f"{args.out}.json").write_text(json.dumps({"pass": passed, "views": verdict, "runs": info}, indent=1),
                                                             encoding="utf-8")
    (paths.repo_root() / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
