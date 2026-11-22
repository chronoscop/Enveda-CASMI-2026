"""LightGBM's map@k metric is not bitwise reproducible (fast-rankers, 2026-11-22): one trained model's dev map@25, evaluated again and
again on the same scores, takes several values that differ in the last bits (the per-query values are summed over OpenMP threads in an
order that depends on the schedule). train_c_rankers.py's fits.json records this value (dev_map25), so two runs that give the same
model file and the same scores can still differ there by an ulp.

    python map_nondet.py <out.json> [threads]       # synthetic rank_xendcg data, 10,000 dev queries of 50 candidates
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = sys.argv[2] if len(sys.argv) > 2 else "8"
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402


def main():
    threads = int(os.environ["OMP_NUM_THREADS"])
    rng = np.random.default_rng(0)
    nq, per = 20000, 50
    n = nq * per
    x = rng.standard_normal((n, 10)).astype(np.float32)
    label = np.zeros(n, int)
    label[np.arange(nq) * per + rng.integers(0, per, nq)] = 14
    x[label > 0, 0] += 1.0
    w = np.repeat(rng.uniform(0.2, 3.0, nq), per)
    tr, dv = slice(0, n // 2), slice(n // 2, n)
    d_tr = lgb.Dataset(x[tr], label=label[tr], group=np.full(nq // 2, per), weight=w[tr])
    d_dv = lgb.Dataset(x[dv], label=label[dv], group=np.full(nq // 2, per), weight=w[dv], reference=d_tr)
    params = {"objective": "rank_xendcg", "metric": "map", "eval_at": [25], "num_leaves": 31, "verbosity": -1, "num_threads": threads,
              "deterministic": True, "force_row_wise": True, "seed": 0, "max_delta_step": 1.0}
    model = lgb.train(params, d_tr, num_boost_round=30, valid_sets=[d_dv], valid_names=["dev"], keep_training_booster=True)
    values = [model.eval_valid()[0][2] for _ in range(200)]
    distinct = sorted(set(values))
    record = {"lightgbm": lgb.__version__, "threads": threads, "evaluations": len(values), "distinct_values": [repr(v) for v in distinct],
              "spread": distinct[-1] - distinct[0], "scores_identical": True}
    record["scores_identical"] = all(np.array_equal(model.predict(x[dv], num_threads=t), model.predict(x[dv], num_threads=1)) for t in (2, threads))
    with open(sys.argv[1], "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
