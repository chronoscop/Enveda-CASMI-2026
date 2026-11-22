"""Per-phase wall time, CPU and py-spy breakdown of one scripts/probes/fast_rankers/fold.sh run (fast-rankers profile, 2026-11-22).

    python phases.py <run dir> [<run dir> ...]     # runs/probes/fast_rankers/<label>; writes <run dir>/phases.json and prints tables

Phases from the run's timestamped log (guard.log): load (process start to "loaded in"), per fold "fit" ("[fold k]" to "trained in":
train_m3.fit = the float32 matrices, LightGBM's Dataset construction and boosting with the dev evaluation) and "after fit"
("trained in" to "[fold k] done": the model file, fold k's matrix, LightGBM predict, oof_f<k>.npy), final, and the tail. CPU per phase
from the 1 s trace (the ranker process with all its threads); cores = CPU seconds / wall seconds; "others" = the rest of the container
(the other jobs) over the same interval. py-spy (5 Hz, idle samples included, main thread only, so samples x 0.2 s = wall time) splits
the wall time by what the main thread was doing: by category (the innermost frame that matches a rule) and by the innermost line of
train_c_rankers.py / train_m3.py on the stack.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

RATE = 5.0
# (category, substrings any of which marks it), tested against the main thread's frames from the innermost one out
RULES = [
    ("LightGBM predict", ["LGBM_BoosterPredictForMat", "predict (lightgbm/basic.py"]),
    ("LightGBM model text round trip (end of lgb.train)", ["LGBM_BoosterSaveModelToString", "LGBM_BoosterLoadModelFromString",
                                                           "model_to_string (lightgbm", "model_from_string (lightgbm"]),
    ("LightGBM save_model", ["LGBM_BoosterSaveModel (", "save_model (lightgbm/basic.py"]),
    ("LightGBM Dataset construction", ["LGBM_DatasetCreateFromMat", "construct (lightgbm/basic.py", "_lazy_init (lightgbm/basic.py",
                                       "LGBM_DatasetSetField", "set_field (lightgbm/basic.py"]),
    ("LightGBM Booster setup (LGBM_BoosterCreate, valid data)", ["LGBM_BoosterCreate", "LGBM_BoosterAddValidData"]),
    ("LightGBM boosting (UpdateOneIter)", ["LGBM_BoosterUpdateOneIter", "update (lightgbm/basic.py"]),
    ("LightGBM dev evaluation", ["LGBM_BoosterGetEval", "eval_valid (lightgbm/basic.py", "__inner_eval (lightgbm/basic.py"]),
    ("float32 matrices", ["lgb_dataset (", "float32_matrix (", "fill (train_m3", "main (train_c_rankers.py:251)",
                          "main (train_c_rankers.py:252)"]),
    ("parquet reads / to_pandas", ["read_table (", "read_parquet (", "to_pandas", "arrow::", "parquet::"]),
    ("pandas concat", ["concat (pandas"]),
    ("weights / checks", ["weights_table (", "check_dump_weights (", "run_weights (", "query_weights ("]),
    ("write outputs", ["save (numpy", "write_json_atomic (", "to_parquet ("]),
    ("imports", ["_find_and_load ("]),
]
SCRIPTS = ("train_c_rankers.py", "train_m3.py")


def read_log(path):
    lines = []
    for raw in Path(path).read_text().splitlines():
        stamp, _, text = raw.partition("\t")
        try:
            lines.append((float(stamp), text))
        except ValueError:
            continue
    return lines


def phases(lines, start, end):
    """[(name, t0, t1)] from the log's markers."""
    out, mark, name = [], start, "load"
    for t, text in lines:
        m = re.match(r"\[fold (\d+)\]( done| exists)?", text)
        if "loaded in" in text:
            out.append((name, mark, t)); mark, name = t, "setup"
        elif m and not m.group(2):
            out.append((name, mark, t)); mark, name = t, f"fold {m.group(1)}: fit"
        elif text.strip().startswith("trained in"):
            out.append((name, mark, t)); mark, name = t, name.replace(": fit", ": after fit")
        elif m and m.group(2) == " done":
            out.append((name, mark, t)); mark, name = t, "between"
        elif text.startswith("[final]") and "done" not in text:
            out.append((name, mark, t)); mark, name = t, "final: fit"
        elif text.startswith("[final] done"):
            out.append((name, mark, t)); mark, name = t, "between"
        elif text.startswith("done in"):
            out.append((name, mark, t)); mark, name = t, "tail"
    out.append((name, mark, end))
    return [p for p in out if p[2] > p[1]]


def between(trace, column, t0, t1):
    return float(np.interp(t1, trace[:, 0], trace[:, column]) - np.interp(t0, trace[:, 0], trace[:, column]))


def pyspy_main(path):
    """Main-thread stacks (outermost frame first, without the thread label) and their sample counts."""
    stacks = []
    for line in Path(path).read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        frames = stack.split(";")
        if frames and "MainThread" in frames[0]:
            stacks.append((frames[1:], int(count)))
    return stacks


def classify(frames):
    for frame in reversed(frames):
        for name, keys in RULES:
            if any(k in frame for k in keys):
                return name
    return "other"


def script_line(frames):
    for frame in reversed(frames):
        if any(f"({s}:" in frame for s in SCRIPTS):
            return frame
    return "(outside the scripts)"


def main():
    for run in sys.argv[1:]:
        run = Path(run)
        lines = read_log(run / "guard.log")
        trace = np.loadtxt(run / "guard.trace.csv", delimiter=",", skiprows=1, ndmin=2)
        trace = trace[trace[:, 2] > 0] if (trace[:, 2] > 0).any() else trace   # from the ranker's first CPU second
        start, end = trace[0, 0], trace[-1, 0]
        table = []
        for name, t0, t1 in phases(lines, start, end):
            t0, t1 = max(t0, start), min(t1, end)
            if t1 <= t0:
                continue
            cpu, container = between(trace, 2, t0, t1), between(trace, 4, t0, t1)
            table.append({"phase": name, "seconds": round(t1 - t0, 1), "cpu_seconds": round(cpu, 1), "cores": round(cpu / (t1 - t0), 2),
                          "others_cores": round((container - cpu) / (t1 - t0), 1)})
        total = {"seconds": round(end - start, 1), "cpu_seconds": round(float(trace[-1, 2] - trace[0, 2]), 1),
                 "tree_rss_peak_gb": float(trace[:, 1].max()), "total_rss_peak_gb": float(trace[:, 3].max())}
        categories, lines_ = {}, {}
        if (run / "pyspy.raw").is_file():
            for frames, count in pyspy_main(run / "pyspy.raw"):
                key = classify(frames)
                categories[key] = categories.get(key, 0) + count
                where = script_line(frames)
                lines_[where] = lines_.get(where, 0) + count
        categories = {k: round(v / RATE, 1) for k, v in sorted(categories.items(), key=lambda kv: -kv[1])}
        lines_ = {k: round(v / RATE, 1) for k, v in sorted(lines_.items(), key=lambda kv: -kv[1])[:30]}
        record = {"phases": table, "total": total, "pyspy_main_thread_seconds": categories, "pyspy_script_lines_seconds": lines_}
        (run / "phases.json").write_text(json.dumps(record, indent=1))
        print(f"== {run}")
        for row in table:
            print(f"  {row['phase']:22s} {row['seconds'] / 60:7.2f} min  CPU {row['cpu_seconds'] / 60:8.1f} min  {row['cores']:6.2f} cores"
                  f"  (others {row['others_cores']:5.1f})")
        print(f"  {'total':22s} {total['seconds'] / 60:7.2f} min  CPU {total['cpu_seconds'] / 60:8.1f} min; tree RSS peak "
              f"{total['tree_rss_peak_gb']:.1f} GB, container peak {total['total_rss_peak_gb']:.1f} GB")
        for key, seconds in categories.items():
            print(f"    py-spy {key:56s} {seconds / 60:6.2f} min")
        for key, seconds in list(lines_.items())[:15]:
            print(f"    line   {key:56s} {seconds / 60:6.2f} min")


if __name__ == "__main__":
    main()
