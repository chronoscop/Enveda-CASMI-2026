"""FINAL-REVIEW repro check: compare the subset runs with the archived final-A dumps and with each other (SMALLPACK E1's metrics:
same candidate keys, same top 25 by the pre-G1 score 'unshifted', sources of the differing keys, largest raw group-score difference on
shared keys), per molecule. Writes compare.json next to this file."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/root/Enveda-CASMI-2026")
D = R / "runs/probes/final_review/repro"
STORED = {"r2": R / "runs/probes/casmi22_exam/runs/A", "e180": R / "runs/z1_deploy_checks/r4/e180"}
RAW = [f"raw_g{g}_s{s}" for g in range(4) for s in range(3)]


def dump(d):
    return pd.read_parquet(Path(d) / "candidate_dump" / "candidates.parquet")


def top25(c):
    c = c.assign(o=np.arange(len(c))).sort_values(["molecule_id", "unshifted", "o"], ascending=[True, False, True], kind="stable")
    return {m: g.official_key.head(25).tolist() for m, g in c.groupby("molecule_id", sort=False)}


def compare(new, old):
    mols = sorted(new.molecule_id.unique())
    old = old[old.molecule_id.isin(mols)]
    tn, to = top25(new), top25(old)
    per = {}
    for m in mols:
        a, b = new[new.molecule_id == m], old[old.molecule_id == m]
        ka, kb = set(a.official_key), set(b.official_key)
        diff = ka ^ kb
        src = pd.concat([a, b])
        j = a.merge(b, on="official_key", suffixes=("", "_o"))
        rd = float(np.nanmax(np.abs(j[RAW].to_numpy(np.float64) - j[[c + "_o" for c in RAW]].to_numpy(np.float64)))) if len(j) else np.nan
        per[m] = {"same_keys": ka == kb, "n_new": len(a), "n_old": len(b), "diff_sources": {int(k): int(v) for k, v in src[src.official_key.isin(diff)].source.value_counts().items()},
                  "same_top25": tn[m] == to.get(m), "top1_same": tn[m][:1] == to.get(m, [None])[:1], "raw_max_abs_diff_shared": rd,
                  "first_diff_pos": next((i + 1 for i, (x, y) in enumerate(zip(tn[m], to.get(m, []))) if x != y), None) if tn[m] != to.get(m) else None}
    s = {"molecules": len(mols), "same_keys": sum(p["same_keys"] for p in per.values()), "same_top25": sum(p["same_top25"] for p in per.values()),
         "top1_same": sum(p["top1_same"] for p in per.values()),
         "differing": {m: p for m, p in per.items() if not (p["same_keys"] and p["same_top25"])},
         "raw_max_abs_diff_same_key_molecules": max([p["raw_max_abs_diff_shared"] for p in per.values() if p["same_keys"]] + [0.0])}
    return s


def main():
    runs = sorted({p.name.rsplit("_", 1)[0] for p in D.glob("*_r2") if (p / "candidate_dump").is_dir()} |
                  {p.name.rsplit("_", 1)[0] for p in D.glob("*_e180") if (p / "candidate_dump").is_dir()})
    out = {}
    for s in ("r2", "e180"):
        old = dump(STORED[s])
        have = {r: dump(D / f"{r}_{s}") for r in runs if (D / f"{r}_{s}" / "candidate_dump").is_dir()}
        for r, new in have.items():
            out[f"{r} vs archive | {s}"] = compare(new, old)
        names = list(have)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                out[f"{a} vs {b} | {s}"] = compare(have[a], have[b])
    (D / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(f"{k:34s} keys {v['same_keys']}/{v['molecules']} top25 {v['same_top25']}/{v['molecules']} top1 {v['top1_same']}/{v['molecules']} "
              f"raw|same-key mols {v['raw_max_abs_diff_same_key_molecules']:.3g} differing {sorted(v['differing'])}")


if __name__ == "__main__":
    main()
