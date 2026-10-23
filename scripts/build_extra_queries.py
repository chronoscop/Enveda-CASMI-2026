#!/usr/bin/env python
"""Extra training queries: more CV query bundles for structures that already have one (docs/extra_queries.md, 2026-10-23).

    python scripts/build_extra_queries.py [--folds 1,2,3,4] [--per-structure 1] [--replicas 200]

The ranker is short of training lists (scripts/probes/ranker_datasize.py), and every B structure of the CV design has one query
bundle (cv/design.py) although most have more eligible spectra. For each role-seed-0 B query of the given folds (E twins'
base queries included) whose component is outside train_m3's nested dev split, this draws --per-structure further bundles from
the structure's eligible spectra not in its query: its query group first, then its other groups in design.py's b_group order
(timsTOF, most eligible spectra, hash); size drawn from BUNDLE_SIZE_WEIGHTS and capped as design.py does. An extra keeps the
query's structure, component, fold, role seed and view, so the fold masks hold it out exactly like its query; it is a
training list only (train_m3.py never reports it). --replicas copies of original queries (same spectra, query_id + ':r') go
through the same pipeline as a check that it reproduces the production lists and scores, and are dropped at the merge.

Writes artifacts/cv_extra/<key>/: queries.parquet (the CV query columns plus extra_of / replica_of), structures.parquet (a
link to the CV design's), manifest.json. Run scripts/run_cv.py m1 --cv-dir <it> --assets-from <the production M1 run> next.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi.assets import asset_dir, code_sha256, is_complete, read_json, spec_key, write_json_atomic
from casmi.cv.design import BUNDLE_SIZE_WEIGHTS, TIMS, eligible_query_rows, group_ids
from casmi.data.contract import contracts_dir, ledger_config
from casmi.utils import stable_hash
from train_m3 import DEV_PERCENT, DEV_SEED


def extra_bundles(queries, meta, per_structure, seed):
    """One record per extra bundle of `queries` (CV query rows): spectra disjoint from the query's and from earlier extras."""
    sizes = np.array(sorted(BUNDLE_SIZE_WEIGHTS))
    weights = np.array([BUNDLE_SIZE_WEIGHTS[k] for k in sizes], dtype=float)
    weights /= weights.sum()
    eligible = meta[meta.eligible]
    rows_by_group = {g: r.to_numpy() for g, r in eligible.groupby("group").row_id}
    groups = eligible.groupby(["official_key", "group", "instrument_family"]).size().rename("n").reset_index()
    groups["h"] = [stable_hash(g, seed + 2) for g in groups.group]
    groups["tims"] = groups.instrument_family.eq(TIMS)
    order = groups.sort_values(["official_key", "tims", "n", "h"], ascending=[True, False, False, True])
    groups_of = order.groupby("official_key", sort=False).group.agg(list)
    records = []
    for q in queries.itertuples(index=False):
        used = set(int(r) for r in q.row_ids)
        candidates = [q.query_group] + [g for g in groups_of.get(q.official_key, []) if g != q.query_group]
        for j in range(1, per_structure + 1):
            for group in candidates:
                available = np.array([r for r in rows_by_group.get(group, ()) if int(r) not in used], np.int64)
                if len(available):
                    break
            else:
                break
            rng = np.random.default_rng(stable_hash(f"{q.official_key}|x{j}", seed + 5))
            k = int(min(rng.choice(sizes, p=weights), len(available)))
            picked = np.sort(rng.choice(available, size=k, replace=False))
            used.update(int(r) for r in picked)
            records.append({**q._asdict(), "query_id": f"{q.query_id}:x{j}", "query_group": group,
                            "query_instrument": group.rsplit("|", 1)[1], "query_lib": group.split("|")[1], "n_spectra": k,
                            "row_ids": picked.tolist(), "extra_of": q.query_id, "replica_of": None, "same_group": group == q.query_group})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z", help="production M1 run (its CV design and library)")
    parser.add_argument("--folds", default="1,2,3,4")
    parser.add_argument("--per-structure", type=int, default=1)
    parser.add_argument("--replicas", type=int, default=200)
    parser.add_argument("--sample", type=int, default=0, help="only this many randomly chosen queries (smoke tests of the pipeline)")
    args = parser.parse_args()
    started = time.monotonic()
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    cv_manifest = read_json(dirs["cv"] / "manifest.json")
    seed = int(cv_manifest["spec"]["seed"])
    folds = sorted(int(f) for f in args.folds.split(","))
    spec = {"kind": "cv_extra", "version": 1, "cv_key": cv_manifest["key"], "folds": folds, "per_structure": args.per_structure,
            "replicas": args.replicas, "dev": [DEV_SEED, DEV_PERCENT], "seed": seed, **({"sample": args.sample} if args.sample else {}),
            "code": code_sha256(["cv/design.py"]) + ":" + __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()[:16]}
    out = asset_dir("cv_extra", spec)
    if is_complete(out):
        print("Reusing extra queries:", out, flush=True)
        return
    queries = pd.read_parquet(dirs["cv"] / "queries.parquet")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["row_id", "official_key", "inchikey14", "ingest_lib", "instrument_family", "ionization_mode",
                                    "adduct_n", "adduct_z", "is_test_adduct", "n_peaks", "precursor_error_ppm", "base_peak_intensity"])
    if not (meta.row_id.to_numpy() == np.arange(len(meta))).all():
        raise SystemExit("library row_id is not the row position")
    conflicts = pd.read_csv(contracts_dir() / "known_conflicts.csv")
    meta["group"] = group_ids(meta)
    meta["eligible"] = eligible_query_rows(meta, set(conflicts.row_id.astype(int)))
    chosen = queries[queries.role_seed.eq(0) & queries.view.eq("B") & queries.fold.isin(folds)]
    dev = np.array([stable_hash(c, DEV_SEED) % 100 < DEV_PERCENT for c in chosen.component_id])
    chosen = chosen[~dev]
    if args.sample:
        chosen = chosen.sample(min(args.sample, len(chosen)), random_state=seed + 6).sort_index()
    records = extra_bundles(chosen, meta, args.per_structure, seed)
    extras = pd.DataFrame.from_records(records)
    replicas = chosen.sample(min(args.replicas, len(chosen)), random_state=seed).sort_index()
    replicas = replicas.assign(query_id=replicas.query_id + ":r", extra_of=None, replica_of=replicas.query_id.to_numpy(), same_group=True)
    table = pd.concat([extras, replicas], ignore_index=True).sort_values(["fold", "query_id"], kind="stable").reset_index(drop=True)
    # every bundle is curated like the test, disjoint from its query and inside its structure
    eligible, key_of = meta.eligible.to_numpy(), meta.official_key.to_numpy(dtype=object)
    original = queries.set_index("query_id").row_ids
    for r in table.itertuples(index=False):
        rows = np.asarray(r.row_ids, np.int64)
        if not eligible[rows].all() or (key_of[rows] != r.official_key).any():
            raise AssertionError(f"{r.query_id}: a spectrum is not an eligible spectrum of its structure")
        if r.extra_of is not None and np.isin(rows, np.asarray(original[r.extra_of], np.int64)).any():
            raise AssertionError(f"{r.query_id}: shares spectra with its query")
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "queries.parquet", index=False)
    link = out / "structures.parquet"
    if not link.exists():
        os.symlink(dirs["cv"] / "structures.parquet", link)
    is_extra = table.extra_of.notna()
    summary = {"chosen_queries": int(len(chosen)), "dev_components_left_out": int(dev.sum()), "extras": int(is_extra.sum()),
               "replicas": int((~is_extra).sum()),
               "extras_by_fold": {str(k): int(v) for k, v in table[is_extra].fold.value_counts().sort_index().items()},
               "extras_pc_only": int(table[is_extra].pc_only.sum()),
               "extras_same_group": float(table[is_extra].same_group.mean()),
               "extras_by_instrument": {str(k): int(v) for k, v in table[is_extra].query_instrument.value_counts().items()},
               "chosen_with_extra": float(table[is_extra].extra_of.nunique() / max(len(chosen), 1)),
               "bundle_size": {str(k): int(v) for k, v in table[is_extra].n_spectra.value_counts().sort_index().items()}}
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(spec), "spec": spec, "cv_dir": str(dirs["cv"]),
                                              "library_dir": str(dirs["library"]), "ledgers": ledger_config()["ledger_hashes"],
                                              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                              "wall_seconds": round(time.monotonic() - started, 1), "summary": summary})
    print("Extra queries:", out, flush=True)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
