#!/usr/bin/env python
"""Check that the submission's model-C feature path reproduces the CV's C features (the per-fold ranker dumps made with each fold's C
scores: scripts/c_features.py, then scripts/train_m3.py --dump-ranker-inputs).

    python scripts/check_c_equivalence.py --folds 0,1,2,3,4 --per-stratum 50,15,15,15,15 --out <dir> [--workers 2]
    python scripts/check_c_equivalence.py ... --wide runs/widefp_<UTC> --dumps '<dir>/C_f{fold}/inputs.parquet'   # regenerated inputs
    (cwd: the repository whose runs/ and artifacts/ hold the CV inputs; read only)

For a stratified sample of fold k's view instances (view x E twin: A, A_x, B, B_pc, C_gen, E), the base queries' spectra are read
from train.parquet as test rows and go through the submission's own code: data.library.curate_lists, models.fpnet.Spectra.from_table,
query_logits with fold k's C model (the CV's per-fold model, bfloat16 autocast on the GPU), the candidate structures' canonical
tautomers as the channels' records hold them (chem.structures.structure_record for PubChem and generated structures, the pool's
stored taut_smiles, which the bundle ships), ranker.inference.c_candidate_bits and c_scores_from_bits (the two steps of
c_candidate_scores: wide bits with the fold's selection, logits . bits)
and ranker.features.replace_m2_family over every row of each instance. Compared with fold k's dump: m2 (the CV's C score), m2_gap,
m2_z (max |difference|) and m2_rank, m2_rank_src (rows that differ; each one is explained by the CV's own score gap to the
nearest other candidate of its group).

Readings of the logits: "fold" = every base query of fold k in qidx order, the CV's own batch composition (scripts/c_features.py),
which must reproduce the stored logits (runs/m2armC*/logits_fold<k>.npy) bit for bit on the GPU model that computed them; "sample" = only the sampled base
queries form the batches, as a test set does. Each in bfloat16 autocast (the CV's precision) and in float32. Comparisons:
bf16 fold vs the dump (code equivalence), bf16 sample vs the dump (what a test molecule's features look like against the CV's),
fp32 sample vs fp32 fold (whether float32 removes the dependence on the batch), fp32 fold vs the dump (float32 against the CV's bf16).
Checks on the way: the curated peaks of the test rows equal the library's arrays; the wide bits of every sampled structure equal the
CV's arrays (--wide: scripts/wide_fingerprints.py and scripts/select_wide_bits.py output; default runs/probes/m2_arms/wide).

--rankers DIR[,DIR...] (a ranker group trained on C features, its seeds: scripts/train_c_rankers.py's C_s0, C_s1, C_s2 with fold_<k>.txt,
oof_f<k>.npy and config.json): the group's score as the submission computes it (mean of the seeds) on the sampled rows, with the dump's
features (must reproduce the stored OOF) and with each reading's M2 family, against the stored OOF: score differences, changed answer
ranks and top candidates, MRR@25.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from casmi.assets import read_json
from casmi.chem.structures import init_worker, limit_child_threads, structure_record
from casmi.chem.wide_fp import N_RAW, unpack
from casmi.data.library import curate_lists
from casmi.models.fpnet import Spectra, load_fpnet, query_logits
from casmi.ranker.features import M2_FAMILY, replace_m2_family
from casmi.ranker.inference import c_candidate_bits, c_scores_from_bits

C_RUNS = {0: "runs/m2armC_20261105T185431Z", 1: "runs/m2armCf1_20261105T230815Z", 2: "runs/m2armCf2_20261106T012329Z",
          3: "runs/m2armCf3_20261106T024755Z", 4: "runs/m2armCf4_20261106T041253Z"}
WIDE = Path("runs/probes/m2_arms/wide")   # --wide
DUMPS = None                               # --dumps: a path with {fold}; None: the layout of the stored CV dumps
ROW_SOURCE = "runs/m3_20261025T083525Z"   # its oof.parquet is row-aligned with the per-fold C dumps (checked); source 0 pool, 1 PubChem, 2 generated
TRAIN_COLUMNS = ["adduct", "precursor_mz", "collision_energy_ev", "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]


def dump_path(fold):
    if DUMPS:
        return Path(DUMPS.format(fold=fold))
    return Path("runs/probes/m2_arms/C/inputs.parquet" if fold == 0 else f"runs/probes/m2_arms/C_f{fold}/inputs.parquet")


def read_train_rows(train_path, row_ids, columns):
    """Rows of train.parquet by position, in the order asked."""
    f = pq.ParquetFile(train_path)
    starts = np.cumsum([0] + [f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)])
    row_ids = np.asarray(row_ids, np.int64)
    order = np.argsort(row_ids, kind="stable")
    ordered = row_ids[order]
    parts = []
    for g in range(f.num_row_groups):
        lo, hi = np.searchsorted(ordered, [starts[g], starts[g + 1]])
        if hi > lo:
            parts.append(f.read_row_group(g, columns=columns).take(pa.array(ordered[lo:hi] - starts[g])))
    table = pa.concat_tables(parts).to_pandas()
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return table.iloc[inverse].reset_index(drop=True)


def _record_taut(smiles):
    return structure_record(smiles, False)["taut_smiles"]


def record_tauts(smiles, workers):
    """The channels' taut_smiles (structure_record, as RecordCache builds it) of output SMILES."""
    if workers <= 1:
        init_worker(2, 2048)
        return [_record_taut(s) for s in smiles]
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker,
                                                initargs=(2, 2048)) as ex:
        return list(ex.map(_record_taut, smiles, chunksize=256))


class StoredBits:
    """The CV's stored wide bits of fold k: pool rows (pool_sel), PubChem / generated raw rows (+ selection)."""

    def __init__(self, fold, selected):
        self.pool = np.load(WIDE / ("pool_sel.npy" if fold == 0 else f"pool_sel_f{fold}.npy"), mmap_mode="r")
        self.selected = selected
        self.raw = {}
        for name in ("pc", "gen"):
            self.raw[name] = [(np.load(WIDE / f"{name}{suffix}_ids.npy"), np.load(WIDE / f"{name}{suffix}_raw.npy", mmap_mode="r"))
                              for suffix in ("", "_rest") if (WIDE / f"{name}{suffix}_ids.npy").is_file()]

    def rows(self, name, ids):
        ids = np.asarray(ids, np.int64)
        if name == "pool":
            return np.asarray(self.pool[np.sort(ids)])[np.argsort(np.argsort(ids))]
        out = np.zeros((len(ids), (len(self.selected) + 7) // 8), np.uint8)
        found = np.zeros(len(ids), bool)
        for known, raw in self.raw[name]:
            at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
            hit = (known[at] == ids) & ~found
            for i in np.flatnonzero(hit):
                bits = unpack(np.asarray(raw[at[i]])[None, :], N_RAW)[0]
                out[i] = np.packbits(bits[self.selected], bitorder="little")
            found |= hit
        if not found.all():
            raise SystemExit(f"{int((~found).sum())} {name} structures without stored wide bits")
        return out


def explain_rank_mismatch(f, cv_m2, column):
    """For rows whose rank differs: the CV's own smallest score gap to another candidate of the row's group (query, or query and source)."""
    keys = ["qidx"] if column == "m2_rank" else ["qidx", "pubchem", "generated"]
    gaps = []
    for _, g in f.assign(cv=cv_m2).groupby(keys, sort=False):
        v = g.cv.to_numpy(np.float64)
        bad = g.index[g["_bad"].to_numpy()]
        for i in bad:
            others = np.delete(v, g.index.get_loc(i))
            gaps.append(float(np.min(np.abs(others - v[g.index.get_loc(i)]))) if len(others) else float("inf"))
    return gaps


def ranker_reading(fold, sample, rows, tables, rankers, keep, log):
    """A ranker group trained on C features (rankers: its seeds' directories, each with fold_<k>.txt, oof_f<k>.npy aligned with fold k's
    dump rows, config.json "features"), scored as the submission scores a group (mean of the seeds' predictions) on the sampled rows:
    with the dump's features (must reproduce the stored OOF) and with each reading's M2 family in place of the dump's. Reported against
    the group's stored OOF: max |score difference|, answers whose rank changes, instances whose top candidate changes, MRR@25 of the
    answers (rank = 1 + the instance's rows scored above the answer)."""
    import lightgbm as lgb
    used = read_json(rankers[0] / "config.json")["features"]
    if any(read_json(r / "config.json")["features"] != used for r in rankers):
        raise SystemExit("the rankers of the group use different features")
    models = [lgb.Booster(model_file=str(r / f"fold_{fold}.txt")) for r in rankers]
    oofs = [np.load(r / f"oof_f{fold}.npy") for r in rankers]
    if any(len(o) != len(keep) for o in oofs):
        raise SystemExit(f"fold {fold}: stored OOF not aligned with the dump's rows")
    oof = np.mean([o[keep].astype(np.float64) for o in oofs], axis=0)
    full = pq.read_table(dump_path(fold), columns=["qidx"] + used, filters=[("qidx", "in", sample.qidx.tolist())]).to_pandas()
    if not (full.qidx.to_numpy() == rows.qidx.to_numpy()).all():
        raise SystemExit(f"fold {fold}: the dump's sampled rows are not in the check's order")
    answer = rows.is_answer.to_numpy(bool)
    qidx = rows.qidx.to_numpy()

    def answer_ranks(score):
        """Rank of the answer per instance that has one: 1 + the instance's rows scored above it."""
        frame = pd.DataFrame({"q": qidx, "s": np.asarray(score, np.float64), "a": answer})
        best = frame[frame.a].groupby("q").s.max()
        above = frame.s.to_numpy() > best.reindex(frame.q).to_numpy()
        return (pd.Series(above).groupby(qidx).sum() + 1).reindex(best.index)

    def top_rows(score):
        frame = pd.DataFrame({"q": qidx, "s": np.asarray(score, np.float64), "i": np.arange(len(qidx))})
        return frame.sort_values(["q", "s"], ascending=[True, False], kind="stable").groupby("q").i.first()

    def mrr(ranks):
        r = ranks.to_numpy(np.float64)
        return float(np.where(r <= 25, 1.0 / r, 0.0).mean()) if len(r) else 0.0

    def group_score(x):
        return np.mean([m.predict(x[used]) for m in models], axis=0)

    base_ranks, base_top = answer_ranks(oof), top_rows(oof)
    dump_score = group_score(full)
    out = {"seeds": [str(r) for r in rankers], "instances": int(qidx.size and pd.Series(qidx).nunique()), "instances_with_answer": int(len(base_ranks)),
           "mrr25 stored OOF": mrr(base_ranks), "dump features vs stored OOF, max |score difference|": float(np.abs(dump_score - oof).max())}
    for name in [n for n in tables if n != "dump"]:
        x = full.copy()
        for column in M2_FAMILY:
            if column in x:
                x[column] = tables[name][column].to_numpy()
        score = group_score(x)
        ranks = answer_ranks(score)
        out[name] = {"max |score difference|": float(np.abs(score - oof).max()), "mrr25": mrr(ranks),
                     "answers whose rank changes": int((ranks != base_ranks).sum()), "instances whose top candidate changes": int((top_rows(score) != base_top).sum())}
    log(f"fold {fold} rankers: " + json.dumps(out))
    return out


def check_fold(fold, per_stratum, args, log):
    started = time.monotonic()
    m1 = Path(args.m1_run)
    stage1 = read_json(m1 / "stage1.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    run = Path(C_RUNS[fold])
    selected = np.load(WIDE / ("selected.npy" if fold == 0 else f"selected_f{fold}.npy"))
    q = pd.read_parquet(m1 / "queries.parquet").sort_values("qidx")
    q0 = q[q.fold.eq(fold)].reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows_of = [np.asarray(cv_rows[i], np.int64) for i in q0.query_id]
    dump = pq.read_table(dump_path(fold), columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
    oof = pq.read_table(Path(ROW_SOURCE) / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"],
                        filters=[("fold", "=", fold)]).to_pandas()
    if not (dump.qidx.to_numpy() == oof.qidx.to_numpy()).all() or not (dump.is_answer.to_numpy() == oof.is_answer.to_numpy()).all():
        raise SystemExit(f"fold {fold}: dump and {ROW_SOURCE}/oof.parquet are not row-aligned")
    res = pd.read_parquet(Path(ROW_SOURCE) / "results.parquet", columns=["qidx", "fold", "view", "pc_only"])
    res = res[res.fold.eq(fold)]
    stratum = res.view.astype(str) + np.where(res.pc_only.to_numpy(bool), "|E", "")
    sample = pd.concat([g.sample(min(per_stratum, len(g)), random_state=fold)
                        for _, g in res.assign(stratum=stratum.to_numpy()).groupby("stratum")]).sort_values("qidx")
    keep = oof.qidx.isin(sample.qidx).to_numpy()
    rows = oof[keep].reset_index(drop=True)
    sample = sample[sample.qidx.isin(rows.qidx)]
    cv = dump[keep].reset_index(drop=True)
    base_pos = pd.Series(np.arange(len(q0)), index=q0.qidx.to_numpy()).reindex(rows.qidx_base.to_numpy())
    if base_pos.isna().any():
        raise SystemExit(f"fold {fold}: {int(base_pos.isna().sum())} rows whose base query is not a fold-{fold} M1 query")
    base_pos = base_pos.to_numpy(np.int64)
    bases = np.unique(base_pos)
    report = {"fold": fold, "instances": int(len(sample)), "strata": sample.stratum.value_counts().to_dict(), "base_queries": int(len(bases)),
              "rows": int(len(rows)), "rows_by_source": {int(k): int(v) for k, v in rows.source.value_counts().sort_index().items()}}
    log(f"fold {fold}: {len(sample)} instances ({report['strata']}), {len(bases)} base queries, {len(rows):,} rows {report['rows_by_source']}")

    # test rows for every base query of the fold (the "fold" reading) and the sample's (the "sample" reading)
    all_rows = np.concatenate(rows_of)
    table = read_train_rows(args.train, all_rows, TRAIN_COLUMNS)
    precursor = pd.to_numeric(table.precursor_mz, errors="coerce").to_numpy(np.float64)
    mz, intensity, offsets, _, _ = curate_lists(table.ms2_mzs.tolist(), table.ms2_normalized_intensities.tolist(), precursor)
    lib_mz, lib_int = np.load(dirs["library"] / "mz.npy", mmap_mode="r"), np.load(dirs["library"] / "intensity.npy", mmap_mode="r")
    lib_off = np.load(dirs["library"] / "offsets.npy", mmap_mode="r")
    same_peaks = all(np.array_equal(mz[offsets[i]:offsets[i + 1]], lib_mz[lib_off[r]:lib_off[r + 1]])
                     and np.array_equal(intensity[offsets[i]:offsets[i + 1]], lib_int[lib_off[r]:lib_off[r + 1]]) for i, r in enumerate(all_rows))
    report["curated_peaks_equal_library"] = bool(same_peaks)
    spectra = Spectra.from_table(table, (mz, intensity, offsets, precursor))
    position = np.cumsum([0] + [len(r) for r in rows_of])
    query_rows = [list(range(position[i], position[i + 1])) for i in range(len(rows_of))]
    device = torch.device("cuda")
    c = load_fpnet(run / "final.pt", device)
    if c.n_bits != len(selected):
        raise SystemExit(f"fold {fold}: model {c.n_bits} bits, selection {len(selected)}")
    stored = np.asarray(np.load(run / f"logits_fold{fold}.npy", mmap_mode="r"))
    logits = {}
    for precision in ("bf16", "fp32"):
        logits[f"{precision}_fold"] = query_logits(c, spectra, query_rows, precision=precision)
        logits[f"{precision}_sample"] = np.zeros_like(logits[f"{precision}_fold"])
        logits[f"{precision}_sample"][bases] = query_logits(c, spectra, [query_rows[b] for b in bases], precision=precision)
    for name, ref_name in (("bf16_fold", "stored"), ("bf16_sample", "stored"), ("fp32_sample", "fp32_fold"), ("fp32_fold", "stored")):
        ref = stored[bases] if ref_name == "stored" else logits[ref_name][bases]
        d = np.abs(logits[name][bases] - ref)
        report[f"logits {name} vs {ref_name}"] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                                 "identical_queries": int((d.max(axis=1) == 0).sum()), "of": int(len(bases))}
    full = np.abs(logits["bf16_fold"] - stored)
    report["logits bf16_fold vs stored, every fold query"] = {"max_abs": float(full.max()), "identical_queries": int((full.max(axis=1) == 0).sum()),
                                                             "of": int(len(q0))}
    log(f"fold {fold}: logits {json.dumps({k: report[k] for k in report if k.startswith('logits')})}")
    del c
    torch.cuda.empty_cache()

    # candidate structures as the submission holds them
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["taut_smiles"])
    pool_taut = pool.taut_smiles.to_numpy(dtype=object)
    pc_struct = pd.read_parquet(Path(args.pubchem_run) / "structures.parquet", columns=["pc_id", "output_smiles"]).sort_values("pc_id")
    gen_struct = pd.read_parquet(Path(args.generated_run) / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id")
    if not (pc_struct.pc_id.to_numpy() == np.arange(len(pc_struct))).all() or not (gen_struct.gen_id.to_numpy() == np.arange(len(gen_struct))).all():
        raise SystemExit("structure tables are not indexed by id")
    extra = []
    for code, st, column in ((1, pc_struct, "pc_id"), (2, gen_struct, "gen_id")):
        need = np.unique(rows.id[rows.source.eq(code)].to_numpy(np.int64))
        t = time.monotonic()
        taut = np.full(len(st), None, dtype=object)
        taut[need] = record_tauts(st.output_smiles.to_numpy(dtype=object)[need].tolist(), args.workers)
        log(f"fold {fold}: {len(need):,} {'PubChem' if code == 1 else 'generated'} records in {time.monotonic() - t:.0f} s")
        extra.append(pd.DataFrame({"output_smiles": st.output_smiles.to_numpy(dtype=object), "taut_smiles": taut}))
    n_pool, n_pc = len(pool_taut), len(pc_struct)
    ext = rows.id.to_numpy(np.int64) + np.select([rows.source.eq(1), rows.source.eq(2)], [n_pool, n_pool + n_pc], 0)
    cand = pd.DataFrame({"qidx": base_pos, "pool_id": ext})
    packed, inverse, bits_info = c_candidate_bits(cand, pool_taut, extra, selected, workers=args.workers)
    report["c_candidate_bits"] = bits_info

    # bits: the submission's against the CV's stored arrays
    from casmi.chem.wide_fp import wide_rows
    bits_report, stored_bits = {}, StoredBits(fold, selected)
    for code, name in ((0, "pool"), (1, "pc"), (2, "gen")):
        ids = np.unique(rows.id[rows.source.eq(code)].to_numpy(np.int64))
        smiles = pool_taut[ids] if code == 0 else extra[code - 1].taut_smiles.to_numpy(dtype=object)[ids]
        ours, ok = wide_rows(smiles, selected, workers=args.workers)
        theirs = stored_bits.rows(name, ids)
        bits_report[name] = {"structures": int(len(ids)), "failed": int((~ok).sum()), "differ": int((ours != theirs).any(axis=1).sum())}
    report["bits"] = bits_report
    log(f"fold {fold}: bits {bits_report}")

    # scores and features of every reading, compared
    f = pd.DataFrame({"qidx": rows.qidx.to_numpy(), "pubchem": (rows.source.to_numpy() == 1).astype(np.int8),
                      "generated": (rows.source.to_numpy() == 2).astype(np.int8)})
    tables = {"dump": cv}
    for name, value in logits.items():
        tables[name] = replace_m2_family(f.copy(), c_scores_from_bits(value, base_pos, packed, inverse, device))
    for name, ref_name in (("bf16_fold", "dump"), ("bf16_sample", "dump"), ("fp32_sample", "fp32_fold"), ("fp32_fold", "dump")):
        g, ref = tables[name], tables[ref_name]
        out = {}
        for column in ("m2", "m2_gap", "m2_z"):
            d = np.abs(g[column].to_numpy(np.float64) - ref[column].to_numpy(np.float64))
            out[column] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "identical_rows": int((d == 0).sum())}
        for column in ("m2_rank", "m2_rank_src"):
            bad = g[column].to_numpy() != ref[column].to_numpy()
            gaps = explain_rank_mismatch(g.assign(_bad=bad), ref.m2.to_numpy(np.float64), column) if bad.any() else []
            out[column] = {"rows_differ": int(bad.sum()), "instances_with_a_difference": int(g.qidx[bad].nunique()),
                           "max_abs_rank_change": float(np.abs(g[column].to_numpy() - ref[column].to_numpy()).max()),
                           "reference_gap_to_nearest_max": float(max(gaps)) if gaps else None}
        answer = rows.is_answer.to_numpy(bool)
        out["answer_m2_rank_differs"] = int((g.m2_rank.to_numpy()[answer] != ref.m2_rank.to_numpy()[answer]).sum())
        out["answers"] = int(answer.sum())
        report[f"features {name} vs {ref_name}"] = out
        log(f"fold {fold} [{name} vs {ref_name}]: " + json.dumps(out))
    if args.rankers:
        report["rankers"] = ranker_reading(fold, sample, rows, tables, [Path(r) for r in args.rankers.split(",")], keep, log)
    report["minutes"] = round((time.monotonic() - started) / 60, 1)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", default="0")
    parser.add_argument("--per-stratum", default="50", help="instances per stratum, one value or one per fold")
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--pubchem-run", default="runs/pcx_20261014T172314Z")
    parser.add_argument("--generated-run", default="runs/gen_20261020T084817Z")
    parser.add_argument("--train", default="data/raw/train.parquet")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rankers", help="one ranker group trained on C features, its seeds' directories comma separated (fold_<k>.txt, "
                        "oof_f<k>.npy, config.json; scripts/train_c_rankers.py's runs): the readings against the group's stored OOF")
    parser.add_argument("--wide", help="wide-fingerprint directory with the folds' selections (default runs/probes/m2_arms/wide)")
    parser.add_argument("--dumps", help="the C dumps, a path with {fold} (default: the stored CV layout)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    global WIDE, DUMPS
    WIDE = Path(args.wide) if args.wide else WIDE
    DUMPS = args.dumps or DUMPS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = [int(x) for x in args.folds.split(",")]
    per = [int(x) for x in args.per_stratum.split(",")]
    per = per * len(folds) if len(per) == 1 else per
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    reports = {}
    for fold, n in zip(folds, per):
        reports[fold] = check_fold(fold, n, args, log)
        (out / "c_equivalence.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")
    log(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
