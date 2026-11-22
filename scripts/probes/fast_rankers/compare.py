"""Bit-exact equivalence of two train_c_rankers.py run directories (fast-rankers, 2026-11-22).

    python compare.py <out.json> <run A> <run B> <folds, e.g. 0 or 0,1> [--final]

Per fold k: fold_k.txt byte for byte (and, if they differ, the differing lines), oof_f<k>.npy byte for byte and as arrays (number of
differing scores, max |difference|), the fits.json record without its minutes and dev_map25; weights.parquet as a table; with --final,
final.txt. dev_map25 (LightGBM's map@25 on the dev split at the best iteration) is reported with its difference but not required to be
bitwise equal: LightGBM sums the per-query values over OpenMP threads in a schedule-dependent order, so one model's metric already
varies in the last bits from one evaluation to the next (runs/probes/fast_rankers.md). Exit 0 only if everything else is identical.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out, a, b, folds = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), [int(k) for k in sys.argv[4].split(",") if k != ""]
    final = "--final" in sys.argv[5:]
    report, same = {"a": str(a), "b": str(b), "folds": {}}, True
    fits_a, fits_b = json.loads((a / "fits.json").read_text()), json.loads((b / "fits.json").read_text())
    names = [f"fold_{k}" for k in folds] + (["final"] if final else [])
    for name in names:
        model_a, model_b = a / f"{name}.txt", b / f"{name}.txt"
        rec = {"model_sha256": [sha(model_a), sha(model_b)], "model_bytes": [model_a.stat().st_size, model_b.stat().st_size]}
        rec["model_identical"] = model_a.read_bytes() == model_b.read_bytes()
        if not rec["model_identical"]:
            la, lb = model_a.read_text().splitlines(), model_b.read_text().splitlines()
            rec["model_differing_lines"] = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb))
        fa = {k: v for k, v in fits_a[name].items() if k not in ("minutes", "dev_map25")}
        fb = {k: v for k, v in fits_b[name].items() if k not in ("minutes", "dev_map25")}
        rec["fits"] = [fa, fb]
        rec["fits_identical"] = fa == fb
        rec["dev_map25"] = [fits_a[name]["dev_map25"], fits_b[name]["dev_map25"]]
        rec["dev_map25_difference"] = fits_b[name]["dev_map25"] - fits_a[name]["dev_map25"]
        rec["minutes"] = [fits_a[name].get("minutes"), fits_b[name].get("minutes")]
        ok = rec["model_identical"] and rec["fits_identical"]
        if name != "final":
            k = int(name.split("_")[1])
            oa, ob = a / f"oof_f{k}.npy", b / f"oof_f{k}.npy"
            sa, sb = np.load(oa), np.load(ob)
            rec["oof_sha256"] = [sha(oa), sha(ob)]
            rec["oof_rows"] = [len(sa), len(sb)]
            rec["oof_file_identical"] = oa.read_bytes() == ob.read_bytes()
            if len(sa) == len(sb):
                rec["oof_differing_scores"] = int((sa.view(np.uint32) != sb.view(np.uint32)).sum())
                rec["oof_max_abs_difference"] = float(np.max(np.abs(sa.astype(np.float64) - sb.astype(np.float64)), initial=0.0))
            ok = ok and rec["oof_file_identical"] and rec.get("oof_differing_scores") == 0
        rec["identical"] = ok
        same = same and ok
        report["folds"][name] = rec
    wa, wb = pd.read_parquet(a / "weights.parquet"), pd.read_parquet(b / "weights.parquet")
    report["weights_identical"] = bool(wa.equals(wb))
    same = same and report["weights_identical"]
    report["identical"] = same
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
