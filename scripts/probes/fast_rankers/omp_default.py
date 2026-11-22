"""Why train_c_rankers.py scored on one core (fast-rankers, 2026-11-22): with the training scripts' thread settings (OMP_NUM_THREADS =
the LightGBM threads, MKL_NUM_THREADS 1), importing train_m3 imports torch (casmi.retrieval.pubchem_channel -> casmi.models.fingerprint),
which sets OpenMP's default thread count to MKL_NUM_THREADS; LightGBM's predict without num_threads then runs on one thread.

    python omp_default.py <out.json> [threads]

Records omp_get_max_threads() before and after the import, and the wall / CPU time of one predict (1,000,000 rows x 73 features, 200
trees of 127 leaves) without and with num_threads, and whether the scores are the same bits.
"""
import ctypes
import json
import os
from pathlib import Path
import resource
import sys
import time

threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.environ["OMP_NUM_THREADS"] = str(threads)
for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
gomp = ctypes.CDLL("libgomp.so.1")
before = gomp.omp_get_max_threads()
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

after_lightgbm = gomp.omp_get_max_threads()
root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "src"), str(root / "scripts")]
import train_m3  # noqa: E402

after_train_m3 = gomp.omp_get_max_threads()


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main():
    rng = np.random.default_rng(0)
    n, p = 400_000, 73
    x = rng.standard_normal((n, p)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] * x[:, 2] + rng.standard_normal(n) > 0).astype(int)
    model = lgb.train({"objective": "lambdarank", "num_leaves": 127, "min_data_in_leaf": 200, "verbosity": -1, "num_threads": threads,
                       "deterministic": True, "force_row_wise": True}, lgb.Dataset(x, label=y, group=np.full(n // 200, 200)), num_boost_round=200)
    test = rng.standard_normal((1_000_000, p)).astype(np.float32)
    runs, scores = {}, {}
    for name, kwargs in (("default", {}), (f"num_threads={threads}", {"num_threads": threads})):
        t, c = time.perf_counter(), cpu()
        scores[name] = model.predict(test, **kwargs)
        wall, used = time.perf_counter() - t, cpu() - c
        runs[name] = {"wall_s": round(wall, 2), "cpu_s": round(used, 2), "cores": round(used / wall, 2)}
    names = list(scores)
    record = {"threads": threads, "omp_get_max_threads": {"start": before, "after import lightgbm": after_lightgbm,
                                                          "after import train_m3 (torch)": after_train_m3},
              "train_m3": train_m3.__file__, "torch_imported": "torch" in sys.modules, "predict": runs,
              "scores_identical": bool(np.array_equal(scores[names[0]].view(np.uint64), scores[names[1]].view(np.uint64)))}
    with open(sys.argv[1], "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
