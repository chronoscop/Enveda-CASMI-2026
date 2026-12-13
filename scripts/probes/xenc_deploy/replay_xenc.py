#!/usr/bin/env python
"""XENC offline replay on the external sets with the submission's own code (casmi.submission.xenc; TUNE registration appendix R20
supplements 5 / 7, design_p2.md 4.1): the S_g6' run G6's candidate dumps (runs/probes/deploy5/ext6/G6_<batch>: the S arm's rows with
final / unshifted / veto / rank and the S slots' raw ll) and each batch's data_dir are turned into the objects v3.run hands to XENC:
  S lists     each molecule's dump rows in rank order (the S list: final descending, ties resolved by the run);
  S table     (qidx, pool_id) of every dump row; s_dump = final, unshifted, veto per row;
  spectra     test.parquet read by v3's own functions (_test_bundles: curate_lists; _forward_inputs: adducts, condition vectors);
  structures  pool rows from the bundle's pool.parquet / ecfp4_2048.npy / maccs167.npy; the listed PubChem (source 1) and generated
              (source 2) rows rebuilt from the dump's SMILES with casmi.chem.structures.structure_record(smiles, False) (status ok and
              official key = the dump's, checked) into extra tables in the run's layout (PubChem, then generated): the extended ids are
              renumbered (pool ids kept; listed extra rows get ids into the rebuilt tables; unlisted extra rows dummy ids, never read);
  references  the S slots' ll from the dump (gfwd = L24, gfwd768 = L768, ffwdl = FF-L24, fwd = ML48); the A path's MLP8 / FragForward
              production ll (not in the dump) by v3's forward_candidate_scores on the listed rows (the notebook's own scoring function);
  K_train     the overlay's key table, checked against bundle label_keys.parquet's unique keys (= the training library's: the overlay
              derivation checked them against the CV library asset).
Then casmi.submission.xenc.XencRun (strict) re-orders the lists: the same object and call the notebook makes (v3.run -> apply_gl_arm).
--evidence-from ROOT (the equivalence gate's level 1): the per-peak evidence is taken from the research export (x2_ext_export.py) instead
of the models, permuted into the submission code's layout by (molecule, spectrum, candidate): everything downstream (tokens, matchers,
re-ordering) is the submission code on the research evidence.
Outputs (--out): rows_f<b>.parquet (XencRun.rows_frame + batch, qidx, the dump's pool_id), lists_f<b>.parquet (per molecule: s*, gate
out, the first 25 official keys of the S list (W) and of XENC's S list (X)), replay.json (XencRun.info per batch, inputs' SHA256).
No answer is read; no RR or other statistic of X is computed here (the external reading is the main session's).

    .venv/bin/python -I -B /root/wt-xenc-deploy/scripts/probes/xenc_deploy/replay_xenc.py --overlay runs/probes/xenc/p2/deploy/overlay_standin \
        --allow-standin --out runs/probes/xenc/p2/deploy/equiv_standin/src_e2e
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from casmi.submission import xenc as X  # noqa: E402

BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")
EXT6 = ROOT / "runs/probes/deploy5/ext6"
BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p"
DUMMY = 1 << 30                 # unlisted PubChem / generated rows: ids above every real extended id, below 2**32 (XencRun keys (qidx << 32) | id)


def log(*a, **k):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class GpuLock:
    """The machine's GPU convention: wait while /tmp/casmi_gpu_priority exists (never created here), hold /tmp/casmi_gpu.lock (flock)."""

    def __enter__(self):
        import fcntl
        while True:
            if os.path.exists("/tmp/casmi_gpu_priority"):
                time.sleep(15)
                continue
            self.f = open("/tmp/casmi_gpu.lock", "a")
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.f.close()
                time.sleep(0.5)
                continue
            if os.path.exists("/tmp/casmi_gpu_priority"):
                fcntl.flock(self.f, fcntl.LOCK_UN)
                self.f.close()
                continue
            return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()
        return False


def _record(smiles):
    from casmi.chem import structures as ST
    return ST.structure_record(smiles, False)


def batch_objects(b, config, workers, sample=0, run_dir=None, data_dir=None):
    """Everything v3.run would hand XENC for batch b, rebuilt from G6's dump (see the module doc); run_dir / data_dir: another run's
    output folder (its candidate_dump and gl_gate_arm_s.csv; the integrated equivalence run) and its data folder instead."""
    from casmi.chem import structures as ST
    from casmi.retrieval.entropy import SearchParams
    from casmi.submission import v3 as V3
    name = BATCHES[b] if run_dir is None else Path(run_dir).name
    if run_dir is None:
        run = json.loads((EXT6 / f"run_G6_{name}.json").read_text())
        if Path(run["bundle"]).name != BUNDLE.name:
            raise SystemExit(f"G6_{name}: bundle {run['bundle']}")
        run_dir, data_dir = EXT6 / f"G6_{name}", ROOT / run["data_dir"]
    else:
        run_dir, data_dir = Path(run_dir), Path(data_dir)
        if json.loads((run_dir / "candidate_dump" / "dump.json").read_text()).get("bundle", "").rstrip("/").split("/")[-1] != BUNDLE.name:
            raise SystemExit(f"{run_dir}: the dump's bundle is not {BUNDLE.name}")
    cols = ["molecule_id", "qidx", "pool_id", "source", "official_key", "smiles", "veto", "unshifted", "final", "rank",
            "fwdl_ll", "gfwdl_ll", "gfwd768l_ll", "ffwdll_ll"]
    dump = pd.read_parquet(run_dir / "candidate_dump" / "candidates.parquet", columns=cols)
    queries_d = pd.read_parquet(run_dir / "candidate_dump" / "queries.parquet", columns=["molecule_id", "qidx", "s_star", "n_spectra"])
    test = pd.read_parquet(data_dir / "test.parquet")
    rows_by_molecule = test.reset_index(drop=True).groupby(test.molecule_id.astype(str).to_numpy()).indices
    mol_ids = list(rows_by_molecule.keys())
    if list(queries_d.molecule_id.astype(str)) != mol_ids or not (queries_d.qidx.to_numpy() == np.arange(len(mol_ids))).all():
        raise SystemExit(f"batch {b}: the dump's molecules are not test.parquet's sorted ids")
    _, _, _, curated = V3._test_bundles(test, SearchParams(**config["search_params"]))
    adducts, cond = V3._forward_inputs(test)
    molecule_rows = list(rows_by_molecule.values())
    if sample:
        keep = np.sort(np.random.default_rng(20261209).choice(len(mol_ids), min(sample, len(mol_ids)), replace=False))
        dump = dump[dump.qidx.isin(keep)].reset_index(drop=True)
    else:
        keep = np.arange(len(mol_ids))
    dump = dump.sort_values(["qidx", "rank"], kind="stable").reset_index(drop=True)
    pool = pd.read_parquet(BUNDLE / "pool.parquet", columns=["official_key", "formula", "output_smiles"])
    fingerprints = {"ecfp": np.load(BUNDLE / "ecfp4_2048.npy", mmap_mode="r"), "maccs": np.load(BUNDLE / "maccs167.npy", mmap_mode="r")}
    # the listed rows (top K non-vetoed by rank): only their structures are ever read
    nv = dump[~dump.veto.to_numpy(bool)]
    listed = nv.groupby("qidx", sort=False).head(X.K)
    src_all, pid_all = dump.source.to_numpy(np.int64), dump.pool_id.to_numpy(np.int64)
    new_id = np.where(src_all == 0, pid_all, DUMMY + pid_all)
    if (pid_all[src_all == 0] >= len(pool)).any() or (pid_all[src_all != 0] < len(pool)).any():
        raise SystemExit("the dump's extended ids do not split at the pool size")
    ST.init_worker()
    extra = []
    sm = dump.drop_duplicates("pool_id").set_index("pool_id")
    want = sorted(set(sm.smiles.reindex(np.unique(listed.pool_id.to_numpy(np.int64)[listed.source.to_numpy() != 0])).tolist()))
    if workers > 1 and len(want) > 200:              # big natural products: tautomer canonicalization dominates
        import concurrent.futures
        import multiprocessing
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                    initializer=ST.init_worker) as ex:
            records = dict(zip(want, ex.map(_record, want, chunksize=16)))
    else:
        records = {x: ST.structure_record(x, False) for x in want}
    for s in (1, 2):
        ids = np.unique(listed.pool_id.to_numpy(np.int64)[listed.source.to_numpy() == s])
        recs = []
        for pid in ids:
            smi, key = sm.smiles.at[pid], sm.official_key.at[pid]
            r = records[smi]
            if r["status"] != "ok" or r["official_key"] != key or r["output_smiles"] != smi:
                raise SystemExit(f"batch {b}: extended id {pid} does not rebuild ({r['status']}, {r['official_key']} vs {key})")
            recs.append({"official_key": key, "output_smiles": smi, "formula": r["formula"], "ecfp": r["ecfp"], "maccs": r["maccs"]})
        start = len(pool) + sum(len(e) for e in extra)
        mapping = dict(zip(ids.tolist(), range(start, start + len(ids))))
        m = src_all == s
        new_id[m] = [mapping.get(int(p), DUMMY + int(p)) for p in pid_all[m]]
        extra.append(pd.DataFrame(recs, columns=["official_key", "output_smiles", "formula", "ecfp", "maccs"]))
    if (pid_all >= DUMMY).any() or len(pool) + sum(len(e) for e in extra) >= DUMMY:
        raise SystemExit("extended ids reach the dummy range")
    table = pd.DataFrame({"qidx": dump.qidx.to_numpy(np.int64), "pool_id": new_id})
    s_dump = {"final": dump.final.to_numpy(np.float64), "unshifted": dump.unshifted.to_numpy(np.float64), "veto": dump.veto.to_numpy(bool)}
    bounds = np.searchsorted(dump.qidx.to_numpy(), np.r_[keep, keep[-1] + 1] if len(keep) else [0])
    s_lists = [new_id[bounds[j]:bounds[j + 1]] for j in range(len(keep))]
    queries = pd.DataFrame({"qidx": keep.astype(np.int64)})
    slot_ll = {"fwd": "fwdl_ll", "gfwd": "gfwdl_ll", "gfwd768": "gfwd768l_ll", "ffwdl": "ffwdll_ll"}
    slots = config["gnnlong"]["forwards"]
    slot_scores = [(dump[slot_ll[s["prefix"]]].to_numpy(np.float64), np.zeros(len(dump))) for s in slots]
    # the A path's MLP8 / FragForward production scores of the listed rows: v3's forward_candidate_scores (the notebook's function)
    from casmi.ranker.inference import forward_candidate_scores
    lrow = listed.index.to_numpy(np.int64)                         # dump has a RangeIndex: the listed rows' positions
    cand = pd.DataFrame({"qidx": dump.qidx.to_numpy(np.int64)[lrow], "pool_id": new_id[lrow]})
    cand["qidx"] = pd.Index(keep).get_indexer(cand.qidx)           # query positions 0..n-1 of the kept molecules
    mrows = [molecule_rows[q] for q in keep]
    refs = {}
    for fam_cfg in ("forward", "forward3"):
        ll, cos = forward_candidate_scores(V3._forward_scorer(BUNDLE, config[fam_cfg]), cand, mrows, curated, adducts, cond, pool, extra,
                                           fingerprints, workers=workers)
        full = np.full(len(dump), np.nan)
        full[lrow] = ll
        refs[fam_cfg] = (full, np.zeros(len(dump)))
    structures = X.structure_accessors(pool, extra, fingerprints)
    spectra_all = X.spectra_accessor(mrows, curated, adducts, cond)
    meta = {"name": name, "batch": b, "run_dir": str(run_dir), "data_dir": str(data_dir), "molecules": int(len(keep)), "dump_rows": int(len(dump)),
            "listed_rows": int(len(listed)), "extra_rebuilt": [int(len(e)) for e in extra],
            "dump_sha256": X.file_sha256(run_dir / "candidate_dump" / "candidates.parquet"), "test_sha256": X.file_sha256(data_dir / "test.parquet")}
    return {"keep": keep, "mol_ids": [mol_ids[q] for q in keep], "s_star": queries_d.s_star.to_numpy(np.float64)[keep], "table": table,
            "s_dump": s_dump, "s_lists": s_lists, "queries": queries, "slot_scores": slot_scores, "slots": slots, "references": refs,
            "structures": structures, "spectra": spectra_all, "new_to_dump": dict(zip(new_id.tolist(), pid_all.tolist())),
            "dump_keys": dict(zip(new_id.tolist(), dump.official_key.astype(str).tolist())), "source_of_new": dict(zip(new_id.tolist(), src_all.tolist())),
            "dump_smiles": dict(zip(new_id.tolist(), dump.smiles.astype(str).tolist())),
            "meta": meta}


def research_evidence_hook(export_root, b, obj):
    """Level 1: the research export's per-peak evidence, permuted into the submission code's layout (pairs (molecule, used spectrum j,
    list row r); per-peak values by pair)."""
    d = Path(export_root) / "export" / f"f{b}"
    cands = pd.read_parquet(d / "cands.parquet", columns=["qidx_base", "source", "id"])
    bases = pd.read_parquet(d / "bases.parquet").set_index("qidx_base")
    pairs = pd.read_parquet(d / "pairs.parquet")
    arrays = {f: {n: np.load(d / f"{f}_{n}.npy", mmap_mode="r") for n in (X.FWD_ARRAYS if f in X.FWD_FAMILIES else X.FF_ARRAYS)} for f in X.FAMILIES}
    ckey = pd.Index((cands.qidx_base.to_numpy(np.int64) << 26) | (cands.source.to_numpy(np.int64) << 24) | cands.id.to_numpy(np.int64))
    r_pk0, r_npk = pairs.pk0.to_numpy(), pairs.npk.to_numpy().astype(np.int64)

    def hook(group, lay):
        ev = X.empty_outputs(lay)
        src_p, res_p = [], []
        for bi, m in enumerate(group):
            q = int(obj["keep"][m["i"]])
            ids = np.asarray([obj["new_to_dump"][int(x)] for x in m["rows"]], np.int64)
            srcs = np.asarray([obj["source_of_new"][int(x)] for x in m["rows"]], np.int64)
            cpos = ckey.get_indexer((np.int64(q) << 26) | (srcs << 24) | ids)
            if (cpos < 0).any():
                raise X.XencError(f"molecule {q}: rows missing from the research export")
            rb = bases.loc[q]
            n = len(m["rows"])
            if int(rb.n_cand) != n or int(rb.n_used) != int(lay["n_used"][bi]):
                raise X.XencError(f"molecule {q}: the research export's list / spectra differ ({rb.n_cand} / {rb.n_used})")
            loc = cpos - int(rb.cand0)
            for j in range(int(rb.n_used)):
                src_p.append(int(lay["pair0"][bi]) + j * n + np.arange(n))
                res_p.append(int(rb.pair0) + j * n + loc)
        src_p = np.concatenate(src_p) if src_p else np.zeros(0, np.int64)
        res_p = np.concatenate(res_p) if res_p else np.zeros(0, np.int64)
        if not np.array_equal(lay["pair_npk"][src_p], r_npk[res_p]):
            raise X.XencError("research and submission layouts differ in peaks per pair")
        npk = lay["pair_npk"][src_p]
        s_pp = np.repeat(lay["pair_pk0"][src_p], npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
        r_pp = np.repeat(r_pk0[res_p], npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
        for f in X.FAMILIES:
            spec = X.FWD_ARRAYS if f in X.FWD_FAMILIES else X.FF_ARRAYS
            for n_, (kind, _) in spec.items():
                if kind == "peak":
                    ev[f][n_][s_pp] = arrays[f][n_][r_pp]
                else:
                    ev[f][n_][src_p] = arrays[f][n_][res_p]
        return ev
    return hook


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--allow-standin", action="store_true")
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--matcher-device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--evidence-from", help="level 1: the research export root (x2_ext_export.py) instead of the models")
    ap.add_argument("--run-dir", help="the integrated equivalence run: replay this run's own dump (its output folder) instead of G6's "
                    "(with --data-dir; --batches then names one output index)")
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((BUNDLE / "casmi_bundle.json").read_text())
    slots = config["gnnlong"]["forwards"]
    overlay = X.XencOverlay(args.overlay, BUNDLE, config, slots, torch.device(args.matcher_device), allow_standin=args.allow_standin)
    labels = pd.read_parquet(BUNDLE / "label_keys.parquet", columns=["official_key"]).official_key
    k_train = overlay.check_keys(labels.tolist())
    from casmi.submission import v3 as V3
    rec = {"overlay": overlay.summary(), "evidence_from": args.evidence_from, "matcher_device": args.matcher_device,
           "script_sha256": X.file_sha256(__file__), "xenc_py_sha256": X.file_sha256(WT / "src/casmi/submission/xenc.py"), "batches": {}}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for b in [int(x) for x in args.batches.split(",") if x != ""]:
        t0 = time.monotonic()
        with GpuLock():
            obj = batch_objects(b, config, args.workers, args.sample, args.run_dir, args.data_dir)
            t_inputs = time.monotonic() - t0
            run = X.XencRun(overlay, k_train, True, lambda cfg: V3._forward_scorer(BUNDLE, cfg), obj["structures"], obj["spectra"], obj["mol_ids"],
                            workers=args.workers, log=log)
            run.references, run.slots = obj["references"], obj["slots"]
            if args.evidence_from:
                run.evidence_hook = research_evidence_hook(args.evidence_from, b, obj)
            t1 = time.monotonic()
            new_lists = run(obj["s_lists"], obj["table"], obj["s_dump"], obj["slot_scores"], obj["queries"])
            t_xenc = time.monotonic() - t1
        rows = run.rows_frame()
        rows.insert(0, "batch", b)
        mpos = {m: i for i, m in enumerate(obj["mol_ids"])}
        rows.insert(1, "qidx", obj["keep"][rows.molecule_id.map(mpos).to_numpy()].astype(np.int64))
        rows["pool_id_dump"] = [obj["new_to_dump"][int(x)] for x in rows.pool_id]
        rows.to_parquet(out / f"rows_f{b}.parquet", index=False)
        lk = []
        for i, (w, x) in enumerate(zip(obj["s_lists"], new_lists)):
            kw = [obj["dump_keys"][int(v)] for v in w[:25]]
            kx = [obj["dump_keys"][int(v)] for v in x[:25]]
            lk.append(pd.DataFrame({"batch": b, "molecule_id": obj["mol_ids"][i], "qidx": int(obj["keep"][i]), "s_star": obj["s_star"][i],
                                    "gate_out": not (obj["s_star"][i] >= 0.8), "pos": np.arange(1, len(kw) + 1), "key_w": kw,
                                    "key_x": kx + [""] * (len(kw) - len(kx))}))
        pd.concat(lk, ignore_index=True).to_parquet(out / f"lists_f{b}.parquet", index=False)
        # KAT-W-S: the rebuilt S lists (dump rank order) = the G6 run's own S lists (gl_gate_arm_s.csv, top 25 SMILES), every molecule
        rd = Path(obj["meta"]["run_dir"])
        gate_s = pd.read_csv(rd / "gl_gate_arm_s_w.csv" if (rd / "gl_gate_arm_s_w.csv").is_file() else rd / "gl_gate_arm_s.csv")  # W's S lists
        gate_s = dict(zip(gate_s.molecule_id.astype(str), gate_s.smiles.astype(str)))
        smi_of = obj["dump_smiles"]
        kat_s = sum(";".join(smi_of[int(v)] for v in w[:25]) == gate_s.get(mid) for mid, w in zip(obj["mol_ids"], obj["s_lists"]))
        rec["batches"][b] = {**obj["meta"], "info": run.info, "kat_w_s_lists_equal_gl_gate_arm_s": [int(kat_s), len(obj["mol_ids"])],
                             "seconds_inputs": round(t_inputs, 1), "seconds_xenc": round(t_xenc, 1),
                             "rows_sha256": X.file_sha256(out / f"rows_f{b}.parquet"), "lists_sha256": X.file_sha256(out / f"lists_f{b}.parquet"),
                             "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None}
        log(f"batch {b}: {json.dumps({k: rec['batches'][b][k] for k in ('molecules', 'seconds_inputs', 'seconds_xenc', 'gpu_peak_gib')})}")
        del obj, run
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "replay.json").write_text(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
