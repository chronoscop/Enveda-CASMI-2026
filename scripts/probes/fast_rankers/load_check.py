"""The load phase of scripts/train_c_rankers.py alone (fast-rankers, 2026-11-22): timed steps and a digest of the frame it builds.

    PYTHONPATH=<code>/src:<code>/scripts python load_check.py <out.json> <threads>      # from the repository root (the runs' paths)

(Under guard_trace.py give the guard another prefix than <out.json>'s stem: the guard writes <prefix>.json. On 2026-11-22 both
were runs/probes/fast_rankers/load_{before,after}, so the files hold the guard's records and the digests survive in the .log files.)

Runs the code tree's weights_table, check_dump_weights, load and main's checks on the tuned-hot tree-M2 inputs (arm base, as
scripts/probes/fast_rankers/fold.sh) and writes their wall times and, per frame column in order, its name, dtype and the SHA-256 of
its values' bytes (plus the index): two code trees build the same frame if the digests are equal.
"""
import hashlib
import inspect
import json
import os
import sys
import time

threads = int(sys.argv[2])
os.environ["CASMI_CPUS"] = str(threads)
os.environ["OMP_NUM_THREADS"] = str(threads)
for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

import train_c_rankers as TR  # noqa: E402
from casmi.assets import read_json  # noqa: E402

HOT = ["runs/m3_20261025T063530Z", "runs/m3_20261025T092355Z", "runs/m3_20261025T130019Z"]
M1 = "runs/m1_20261011T042236Z"
BASE = [f"runs/repro_x17c/base_f{k}/inputs.parquet" for k in range(5)]


def main():
    times, log = {}, (lambda *a: None)
    tick = time.monotonic()

    def step(name):
        nonlocal tick
        now = time.monotonic()
        times[name] = round(now - tick, 2)
        tick = now

    used = read_json(f"{HOT[0]}/config.json")["features"]
    weights = TR.weights_table(HOT[0], M1, "hot")
    step("weights_table")
    TR.check_dump_weights(HOT[0], M1, BASE, log)
    step("check_dump_weights")
    kwargs = {"threads": threads} if "threads" in inspect.signature(TR.load).parameters else {}
    frame = TR.load("base", used, BASE, [], log, **kwargs)
    step("load")
    weights_by_q = weights.set_index("qidx")["w_hot"]
    if set(weights_by_q.index) != set(np.unique(frame.qidx.to_numpy())):
        raise SystemExit("weights")
    step("check: queries")
    has_answer = frame.has_answer.to_numpy(bool)
    any_answer = frame.groupby("qidx").is_answer.transform("any").to_numpy()
    step("check: groupby any")
    expected = any_answer & (weights_by_q.reindex(frame.qidx).to_numpy() > 0)
    assert np.array_equal(has_answer, expected)
    step("check: reindex weights")
    n_queries = frame.qidx.nunique()
    step("nunique")
    digest = [{"name": str(name), "dtype": str(frame[name].dtype), "sha256": hashlib.sha256(np.ascontiguousarray(frame[name].to_numpy()).view(np.uint8)).hexdigest()}
              for name in frame.columns]
    record = {"rows": len(frame), "queries": int(n_queries), "columns": len(frame.columns), "index": repr(frame.index),
              "times_s": times, "digest": digest, "digest_sha256": hashlib.sha256(json.dumps(digest).encode()).hexdigest()}
    with open(sys.argv[1], "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({k: v for k, v in record.items() if k != "digest"}, indent=1))


if __name__ == "__main__":
    main()
