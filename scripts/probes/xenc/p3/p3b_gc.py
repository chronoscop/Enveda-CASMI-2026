#!/usr/bin/env python
"""XENC P3b gate G-c (TUNE registration appendix R21: "配方与种子与 S_g6′ 逐项相同（配置闸）"): every P3b model's configuration against
S_g6''s counterpart (runs/probes/sg6/shm_snapshot/models: S_g6''s twelve member runs, its 5090-built RAM models saved to disk).

Trees hot_{base,C}_s{0,1,2}: config.json equal to S_g6''s except dumps (fold k: [the P3b table of fold k] (+ the unchanged C dump for arm C)),
  features (= S_g6''s 85 + xenc_e, xenc_s, xenc_rank, xenc_gap), hot_runs (= the hot89 views) and git_*; weights.parquet byte-identical to
  S_g6''s; fold_<k>.txt and oof_f<k>.npy for k = 0-4 (oof length = the fold's rows); fits.json with folds 0-4.
Networks {M2,C}_s{0,1,2}: config.json equal to S_g6''s except dumps (M2: the five P3b tables; C: the C dumps, unchanged), features,
  hot_runs, flag_columns (S_g6''s kept; extra columns >= 85 only) and git_*; fold_<k>.pt, oof_f<k>.npy for k = 0-4; history.json without
  any test_weighted_mrr key (strip_test_key.py ran).
Also: the five input tables = their passed records (sha256), the hot89 views = their record. Writes runs/probes/xenc/p3/b/gates/gc.json and
a sha256 manifest of every model file (models_manifest.json).

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_gc.py [--partial]
"""
import argparse
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

import numpy as np  # noqa: E402

ALLOWED = {"dumps", "features", "hot_runs", "flag_columns"}


def strip_git(c):
    return {k: v for k, v in c.items() if not k.startswith("git_")}


def check_run(kind, name, partial):
    mine_d = P.MODELS / ("rankers" if kind == "tree" else "nets") / name
    ref_d = P.SG6_MODELS / ("rankers" if kind == "tree" else "nets") / name
    rec = {"run": str(mine_d), "reference": str(ref_d)}
    if not (mine_d / "config.json").is_file():
        rec.update({"present": False, "pass": False})
        return rec, {}
    mine, ref = strip_git(P.read_json(mine_d / "config.json")), strip_git(P.read_json(ref_d / "config.json"))
    diff = sorted(k for k in set(mine) | set(ref) if mine.get(k) != ref.get(k))
    rec["keys_differing"] = diff
    rec["only_allowed_keys_differ"] = bool(set(diff) <= ALLOWED)
    rec["features_ok"] = mine.get("features") == list(ref["features"]) + P.XENC_COLS
    rec["hot_runs_ok"] = mine.get("hot_runs") == P.hot89_runs()
    tables = [str(P.input_path(k)) for k in P.FOLDS]
    if kind == "tree":
        want = {str(k): [tables[k]] + ([P.C_DUMPS[k]] if mine.get("arm") == "C" else []) for k in P.FOLDS}
        rec["dumps_ok"] = mine.get("dumps") == want and [v[1:] for v in ref["dumps"].values()] == [v[1:] for v in want.values()]
        rec["weights_byte_identical"] = P.sha256(mine_d / "weights.parquet") == P.sha256(ref_d / "weights.parquet")
        rec["flag_ok"] = True
        files = [f"fold_{k}.txt" for k in P.FOLDS] + [f"oof_f{k}.npy" for k in P.FOLDS] + ["fits.json", "weights.parquet", "config.json"]
    else:
        want = tables if mine.get("table") == "M2" else P.C_DUMPS
        rec["dumps_ok"] = mine.get("dumps") == want and (mine.get("table") == "M2" or mine.get("dumps") == ref.get("dumps"))
        rec["weights_byte_identical"] = True
        fl, rfl = mine.get("flag_columns", []), ref.get("flag_columns", [])
        rec["flag_columns"] = fl
        rec["flag_ok"] = bool(fl[:len(rfl)] == rfl and all(i >= 85 for i in fl[len(rfl):]))
        h = P.read_json(mine_d / "history.json") if (mine_d / "history.json").is_file() else {}
        rec["history_has_test_key"] = "test_weighted_mrr" in (mine_d / "history.json").read_text() if (mine_d / "history.json").is_file() else None
        rec["best_epochs"] = {k: v.get("best_epoch") for k, v in h.items()}
        files = [f"fold_{k}.pt" for k in P.FOLDS] + [f"oof_f{k}.npy" for k in P.FOLDS] + ["history.json", "config.json"]
    present = {f: (mine_d / f).is_file() for f in files}
    rec["files_present"] = [int(sum(present.values())), len(present)]
    oof_len = {}
    for k in P.FOLDS:
        p = mine_d / f"oof_f{k}.npy"
        if p.is_file():
            oof_len[k] = int(np.load(p, mmap_mode="r").shape[0])
    rec["oof_lengths_ok"] = all(oof_len[k] == P.FOLD_ROWS[k] for k in oof_len)
    manifest = {f"{name}/{f}": P.sha256(mine_d / f) for f, ok in present.items() if ok}
    complete = all(present.values())
    rec["complete"] = complete
    rec["pass"] = bool(rec["only_allowed_keys_differ"] and rec["features_ok"] and rec["hot_runs_ok"] and rec["dumps_ok"]
                       and rec["weights_byte_identical"] and rec["flag_ok"] and rec["oof_lengths_ok"] and (complete or partial)
                       and (kind == "tree" or rec["history_has_test_key"] is False or (partial and rec["history_has_test_key"] is None)))
    return rec, manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true", help="during training: missing fold files do not fail (record only, no gc.json)")
    args = ap.parse_args()
    out = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_sha256": P.sha256(__file__), "runs": {}}
    manifest = {}
    for a in ("base", "C"):
        for s in range(3):
            n = f"hot_{a}_s{s}"
            out["runs"][n], m = check_run("tree", n, args.partial)
            manifest.update({f"rankers/{x}": h for x, h in m.items()})
    for t in ("M2", "C"):
        for s in range(3):
            n = f"{t}_s{s}"
            out["runs"][n], m = check_run("net", n, args.partial)
            manifest.update({f"nets/{x}": h for x, h in m.items()})
    tables = {}
    for k in P.FOLDS:
        r = P.GATES / f"inputs_f{k}.json"
        t = P.input_path(k)
        tables[k] = bool(P.ok_json(r) and t.is_file() and P.sha256(t) == P.read_json(r)["table_sha256"])
    out["tables_equal_records"] = tables
    out["hot89_record_pass"] = P.ok_json(P.GATES / "hot89.json")
    out["pass"] = bool(all(v["pass"] for v in out["runs"].values()) and all(tables.values()) and out["hot89_record_pass"])
    dest = P.GATES / ("gc_partial.json" if args.partial else "gc.json")
    P.write_json(dest, out)
    if not args.partial:
        P.write_json(P.GATES / "models_manifest.json", {"files_sha256": manifest, "made_utc": out["made_utc"]})
    P.log(f"G-c: {sum(v['pass'] for v in out['runs'].values())} / {len(out['runs'])} runs pass; tables {tables}; -> {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
