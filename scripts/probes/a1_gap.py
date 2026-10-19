#!/usr/bin/env python
"""Where A1 still misses class-3 answers (docs/experiments.md 2026-10-19; Fable round 27 A and 27 b point 2: decompose with a
mass-difference class before choosing A1's second version).

On the A1 sample (500 truly new class-3 answers; runs/probes/product_search/queries.parquet): whether the full wide run
(runs/gen_20261018T190454Z) generated the answer and whether the pruned run (runs/gen_20261019T001140Z) kept it; for the
answers it did not generate, the five pool structures most similar to the answer (ECFP4 Tanimoto; the answer's leakage
component excluded, as in the C_gen view) and the mass difference answer - neighbour, classified in this order:
  template      one of edit set 2's mass changes (the generator has the edit; why it missed: parent rank, site rules);
  reverse       the removal of a group the set only adds (prenyl, sulfate, pentose, deoxyhexose);
  np_mod        a common natural-product modification the set lacks (glucuronide, rutinoside / dihexoside / pentosyl-
                hexoside, malonyl, caffeoyl, coumaroyl, feruloyl, galloyl, sinapoyl, malonylhexoside), either direction;
  two           the sum of two of edit set 2's mass changes (a two-step edit);
  isomer        mass difference 0;
  other.
Per answer the best class over its neighbours with Tanimoto >= 0.5 (in the order above) and the class of the nearest
neighbour; shares raw and density-weighted (w_B_all), and the neighbour's similarity.

    python scripts/probes/a1_gap.py

Writes runs/probes/a1_gap.md and .parquet.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from casmi import paths
from casmi.chem.edits import EDIT_SETS
from casmi.models.fingerprint import unpack_fingerprints

SAMPLE = "runs/probes/product_search/queries.parquet"
M2_RUN = Path("runs/m2_20261011T051116Z")
WIDE, PRUNED = Path("runs/gen_20261018T190454Z"), Path("runs/gen_20261019T001140Z")
TOL, K, MIN_T = 0.005, 5, 0.5
NP_MODS = {"glucuronide": 176.0321, "rutinoside": 308.1111, "dihexoside": 324.1056, "pentosylhexoside": 294.0951, "malonyl": 86.0004,
           "caffeoyl": 162.0317, "coumaroyl": 146.0368, "feruloyl": 176.0473, "galloyl": 152.0110, "sinapoyl": 206.0579,
           "malonylhexoside": 248.0532}
ORDER = ["template", "reverse", "np_mod", "two", "isomer", "other"]


def classify(delta, template, reverse, two):
    if abs(delta) <= TOL:
        return "isomer", ""
    for name, deltas in (("template", template), ("reverse", reverse)):
        hit = [k for k, d in deltas.items() if abs(delta - d) <= TOL]
        if hit:
            return name, hit[0]
    hit = [k for k, d in NP_MODS.items() if abs(abs(delta) - d) <= TOL]
    if hit:
        return "np_mod", ("+" if delta > 0 else "-") + hit[0]
    hit = [k for k, d in two.items() if abs(delta - d) <= TOL]
    if hit:
        return "two", hit[0]
    return "other", f"{delta:+.3f}"


def main():
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    sample = pd.read_parquet(SAMPLE, columns=["qidx", "official_key", "w_B_all"])
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "exact_mass", "output_smiles"])
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"]).drop_duplicates("official_key").set_index("official_key").component_id
    key_to_pid = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    key_to_pid = key_to_pid[~key_to_pid.index.duplicated()]
    edits = EDIT_SETS[2]
    template = {e.name: e.delta for e in edits}
    added_only = [e for e in edits if e.delta > 0 and not any(abs(f.delta + e.delta) <= TOL for f in edits)]
    reverse = {f"-{e.name}": -e.delta for e in added_only}
    two = {f"{a.name}+{b.name}": a.delta + b.delta for a, b in itertools.combinations_with_replacement(edits, 2) if abs(a.delta + b.delta) > TOL}
    wide = ds.dataset(WIDE / "candidates.parquet").to_table(columns=["qidx", "is_answer"], filter=ds.field("qidx").isin(sample.qidx.to_numpy())).to_pandas()
    pruned = ds.dataset(PRUNED / "candidates.parquet").to_table(columns=["qidx", "is_answer"], filter=ds.field("qidx").isin(sample.qidx.to_numpy())).to_pandas()
    sample["generated"] = sample.qidx.isin(wide.qidx[wide.is_answer.astype(bool)])
    sample["kept"] = sample.qidx.isin(pruned.qidx[pruned.is_answer.astype(bool)])
    ecfp = np.load(Path(dirs["pool"]) / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(Path(dirs["pool"]) / "maccs167.npy", mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp = torch.as_tensor(unpack_fingerprints(np.asarray(ecfp), np.asarray(maccs))[:, :2048], dtype=torch.float16, device=dev)
    cnt = fp.float().sum(1)
    comp_of_pool = pool.official_key.map(comp).to_numpy()
    mass = pool.exact_mass.to_numpy(np.float64)
    rows = []
    for r in sample.itertuples():
        rec = {"qidx": r.qidx}
        if r.generated or r.official_key not in key_to_pid.index:
            rows.append(rec)
            continue
        a = int(key_to_pid[r.official_key])
        inter = (fp @ fp[a]).float()
        tani = (inter / (cnt + cnt[a] - inter).clamp(min=1)).cpu().numpy()
        banned = comp_of_pool == comp.get(r.official_key)
        tani[banned] = -1.0
        top = np.argsort(-tani)[:K]
        classes = [classify(mass[a] - mass[j], template, reverse, two) + (float(tani[j]),) for j in top]
        rec.update(nn_t=classes[0][2], nn_class=classes[0][0], nn_detail=classes[0][1])
        ok = [c for c in classes if c[2] >= MIN_T]
        best = min(ok, key=lambda c: ORDER.index(c[0])) if ok else ("no_close", "", float("nan"))
        rec.update(best_class=best[0], best_detail=best[1], best_t=best[2])
        rows.append(rec)
    res = sample.merge(pd.DataFrame(rows), on="qidx", how="left")
    res.to_parquet(paths.repo_root() / "runs" / "probes" / "a1_gap.parquet", index=False)
    w = res.w_B_all.to_numpy(np.float64)

    def share(mask):
        mask = np.asarray(mask, bool)
        return f"{mask.mean():.3f} / {np.average(mask, weights=w):.3f}"

    miss = ~res.generated.to_numpy(bool)
    lines = ["# Where A1 still misses class-3 answers (500 truly new answers)", "",
             "Cells: share of all 500 answers, raw / density-weighted.", "",
             "| status | share |", "|---|---|",
             f"| generated by the wide run | {share(res.generated)} |",
             f"| generated and kept by the pruning (350) | {share(res.kept)} |",
             f"| generated, pruned away | {share(res.generated & ~res.kept)} |",
             f"| not generated | {share(miss)} |", "",
             f"Not generated, by the best class over the 5 nearest pool neighbours with Tanimoto >= {MIN_T} (order: {', '.join(ORDER)}):", "",
             "| class | share of all answers | median neighbour Tanimoto |", "|---|---|---:|"]
    for c in ORDER + ["no_close"]:
        m = miss & (res.best_class.to_numpy() == c)
        lines.append(f"| {c} | {share(m)} | {np.nanmedian(res.best_t[m]) if m.any() else float('nan'):.2f} |")
    lines += ["", "Not generated, class of the nearest neighbour (any similarity):", "", "| class | share of all answers |", "|---|---|"]
    for c in ORDER:
        lines.append(f"| {c} | {share(miss & (res.nn_class.to_numpy() == c))} |")
    for c in ("template", "reverse", "np_mod", "two"):
        m = miss & (res.best_class.to_numpy() == c)
        if m.any():
            top = res[m].best_detail.value_counts().head(8)
            lines += ["", f"Most frequent {c} details: " + ", ".join(f"{k} {v}" for k, v in top.items())]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "a1_gap.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
