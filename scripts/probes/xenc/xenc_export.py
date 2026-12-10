#!/usr/bin/env python
"""XENC P1, R20-b: per-peak evidence of the five forward families on the R20-a lists (fold k's base queries by fold k's models only).

Stages (one fold per call; <out>/f<k>/):
  prep   the candidates (R20-a triples: qidx_base, source, id -> SMILES, formula, packed ECFP4 / MACCS bits), each base query's spectra
         (forward_cv.py's reading: cv queries row_ids -> library mz / intensity, precursor_mz, adduct, cond.npy row; --shuffle-spectra
         with --donor-rule pairlab (L-e, critique N5, the default): each real spectrum keeps its precursor m/z, adduct and condition vector
         (the candidates' predictions stay those under the real query's conditions) and only its observed peaks are replaced by those of
         PAIRLAB's placebo donor spectrum (runs/probes/pairlab/pairs.parquet of the base instance, qidx = qidx_base: placebo_base = another
         component's base query of the same adduct set and instrument, nearest in mass; placebo_spec_pos maps each real spectrum to the
         donor's spectrum of the same adduct with the nearest condition vector), curated with the real precursor; legacy rules
         'registered' / 'forward_cv' swap whole spectra), the curated
         peaks (ForwardScorer._peaks itself: >= 1 % of the base peak, m/z < precursor - 0.5, the 64 strongest, normalized), and the pairs
         (base, used spectrum, candidate) with their per-peak offsets. CPU only.
  score  the five fold-k models (assets_forward.json: config fold = k, best.pt sha256 = the census) on every pair: MLP8 / L24 / L768 by
         xenc_detail.fwd_detail (ForwardScorer defaults, float32), FragForward production / FF-L24 by xenc_detail.ff_detail
         (FragForwardScorer defaults, float32). Structures are featurized once ((graph, v1 fragment sets) for the GNNs and FragForward;
         both FragForward families use support v1, checked) in --workers processes, one block ahead. Re-entrant: outputs are preallocated
         .npy memmaps; a block's marker is written after all five families have filled it; a restart skips marked blocks.
         GPU: waits while /tmp/casmi_gpu_priority exists (never creates it), holds /tmp/casmi_gpu.lock per block; blocked for more than
         --max-wait-min minutes in a row -> the rest runs on the CPU (--cpu-threads), recorded per block.
  placebo_check  (after scoring a --donor-rule pairlab export) the predicted side is unchanged against the real export: on every
         (base, spectrum j, candidate) used in both, the five families' ion-cannot-be-formed flags are equal and FragForward's p_null (a
         function of candidate and condition only) agrees (|d| <= 1e-5); writes <out>/f<k>/placebo_check.json (read_p1 --shuffle needs pass).
  kat3   KAT-3 from the written files: per (qidx_base, source, id) the ll recomputed from the exported per-peak values (MLP / GNN:
         sum_i y_i log(q_i + 1e-4); FragForward: sum_i y_i log_q_i), averaged over the used spectra (-inf if the ion cannot be formed
         under some spectrum, 0 without a used spectrum), against the five archived CV score files' fwd_ll: non-finite positions,
         median |d|, rows with |d| > 1e-3 per 100,000 (R20-b's draft caps: 5 on the GPU, 50 on the CPU), quantiles. Report only; the
         caller judges (--strict: exit 1 when a cap is exceeded).
  all    prep (unless done) + score + kat3.
Never exported (R20-b): vocabulary entry ids, candidate structures as model input of the matcher, source flags, priors.

    .venv/bin/python -I -B scripts/probes/xenc/xenc_export.py all --fold 0 --sample-bases 20 --out runs/probes/xenc/p1/smoke/export
    .venv/bin/python -I -B scripts/probes/xenc/xenc_export.py score --fold 3 --out runs/probes/xenc/p1/export --device cuda --workers 14
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "2")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402

sys.path.insert(0, str(xc.WT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

N_MISS = 8
CAND_COLS = ("ll", "bad")
FWD_ARRAYS = {"ll": ("pair", np.float32), "cos": ("pair", np.float32), "unm": ("pair", np.float32), "bad": ("pair", np.bool_),
              "miss_p": ("pair8", np.float32), "miss_mz": ("pair8", np.float32), "miss_loss": ("pair8", np.bool_), "q": ("peak", np.float32)}
FF_ARRAYS = {"ll": ("pair", np.float32), "pnull": ("pair", np.float32), "matched": ("pair", np.float32), "bad": ("pair", np.bool_),
             "logq": ("peak", np.float32), "expl": ("peak", np.float32), "hit": ("peak", np.bool_)}
KAT3_CAPS = {"median_abs": 1e-4, "big": 1e-3, "per_100k_gpu": 5, "per_100k_cpu": 50}
PAIRLAB_PAIRS = xc.ROOT / "runs/probes/pairlab/pairs.parquet"


def fold_dir(out, k):
    return Path(out) / f"f{k}"


def arrays_of(fam):
    return FWD_ARRAYS if fam in xc.FWD_FAMILIES else FF_ARRAYS


# ---------------------------------------------------------------------------------------------------------------------------------
_TABLES = {}


def _structure_table(run, col):
    """(arrow table formula / output_smiles / ecfp / maccs, row of each structure id) of a PubChem / generation run, loaded once."""
    if run not in _TABLES:
        sid = pq.read_table(run / "structures.parquet", columns=[col]).column(col).to_numpy()
        order = np.argsort(sid, kind="stable")
        if not np.array_equal(sid[order], np.arange(len(sid))):      # forward_cv / fwd_score_fold: ids are 0..n-1 after sorting
            raise SystemExit(f"{run}: structure ids are not 0..n-1")
        t = pq.read_table(run / "structures.parquet", columns=["formula", "output_smiles", "ecfp", "maccs"])
        _TABLES[run] = (t, order)
    return _TABLES[run]


def prep(args, k):
    import types
    from casmi.models.forward import ForwardScorer
    d = fold_dir(args.out, k)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "prep.json").is_file():
        xc.log(f"fold {k}: prep exists ({d / 'prep.json'})")
        return
    xc.check_model_sources()
    trip = pd.read_parquet(xc.OUT / "base" / f"triples_f{k}.parquet")
    base_json = xc.read_json(xc.OUT / "base" / "base.json")
    if not base_json.get("pass"):
        raise SystemExit("base.json: the base's known answers did not pass")
    all_bases = np.sort(trip.qidx_base.unique())
    bases = all_bases
    if args.sample_bases:
        rng = np.random.default_rng(args.sample_seed)
        bases = np.sort(rng.choice(all_bases, args.sample_bases, replace=False))
        trip = trip[trip.qidx_base.isin(bases)].reset_index(drop=True)
    queries = pd.read_parquet(xc.M1 / "queries.parquet", columns=["qidx", "query_id", "fold"]).set_index("qidx")
    if not (queries.fold.reindex(all_bases) == k).all():
        raise SystemExit(f"fold {k}: list bases outside the fold")
    qid = queries.query_id.reindex(bases).to_numpy()
    spec_map, placebo = None, None
    if args.shuffle_spectra and args.donor_rule == "pairlab":   # critique N5: PAIRLAB's placebo of the base instance; peaks only
        P = pd.read_parquet(PAIRLAB_PAIRS, columns=["qidx", "qidx_base", "placebo_base", "placebo_level", "placebo_ppm", "placebo_spec_pos",
                                                    "placebo_cond_exact"])
        Pb = P[P.qidx == P.qidx_base].set_index("qidx").reindex(bases)
        if Pb.placebo_base.isna().any() or (Pb.placebo_base < 0).any():
            raise SystemExit(f"fold {k}: base queries without a PAIRLAB placebo")
        qall = pd.read_parquet(xc.M1 / "queries.parquet", columns=["qidx", "query_id"]).set_index("qidx").query_id
        donor = qall.reindex(Pb.placebo_base.to_numpy(np.int64)).to_numpy(object)
        spec_map = [np.asarray(v, np.int64) for v in Pb.placebo_spec_pos]
        placebo = {"level_counts": {str(int(a)): int(c) for a, c in Pb.placebo_level.value_counts().items()}, "abs_ppm_median": float(Pb.placebo_ppm.abs().median()),
                   "cond_exact_share": float(Pb.placebo_cond_exact.mean()), "pairs_sha256": xc.sha256(PAIRLAB_PAIRS)}
    elif args.shuffle_spectra:
        if args.donor_rule == "registered":    # R20-e as registered: the fold's gate-out list bases, query_id in ascending qidx, rolled by half
            ids_all = queries.query_id.reindex(all_bases).to_numpy()
        else:                                  # forward_cv.py's literal rule: every M1 query of the fold (A and B, any gate), table order
            ids_all = queries[queries.fold == k].query_id.to_numpy()
        donor_of = dict(zip(ids_all, np.roll(ids_all, len(ids_all) // 2)))
        donor = np.asarray([donor_of[x] for x in qid], object)
    else:
        donor = qid.copy()
    dirs = {kk: Path(v) for kk, v in xc.read_json(xc.M1 / "stage1.json")["dirs"].items()}
    if dirs["library"].name != xc.LIB_ASSET or dirs["cv"].name != xc.CV_ASSET:
        raise SystemExit("library / cv assets differ from R20-b's")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {kk: np.load(dirs["library"] / f"{kk}.npy", mmap_mode="r") for kk in ("mz", "intensity", "offsets")}
    cond_all = np.load(xc.ROOT / "artifacts/binned" / xc.COND_ASSET / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    # ---- candidates
    src, ids = trip.source.to_numpy(np.int64), trip.id.to_numpy(np.int64)
    smiles = np.empty(len(trip), object)
    formula = np.empty(len(trip), object)
    ecfp = np.zeros((len(trip), 256), np.uint8)
    maccs = np.zeros((len(trip), 21), np.uint8)
    pool_dir = dirs["pool"]
    m = src == 0
    pool = pq.read_table(pool_dir / "pool.parquet", columns=["formula", "output_smiles"])
    smiles[m] = pool.column("output_smiles").take(pa.array(ids[m])).to_numpy(zero_copy_only=False)
    formula[m] = pool.column("formula").take(pa.array(ids[m])).to_numpy(zero_copy_only=False)
    del pool
    ecfp[m] = np.load(pool_dir / "ecfp4_2048.npy", mmap_mode="r")[ids[m]]
    maccs[m] = np.load(pool_dir / "maccs167.npy", mmap_mode="r")[ids[m]]
    for s, run, col in ((1, xc.PCX, "pc_id"), (2, xc.GEN, "gen_id")):
        m = src == s
        t, rows_of = _structure_table(run, col)
        take = pa.array(rows_of[ids[m]])
        smiles[m] = t.column("output_smiles").take(take).to_numpy(zero_copy_only=False)
        formula[m] = t.column("formula").take(take).to_numpy(zero_copy_only=False)
        e_b = t.column("ecfp").take(take).to_pylist()
        m_b = t.column("maccs").take(take).to_pylist()
        if any(len(x) != 256 for x in e_b) or any(len(x) != 21 for x in m_b):
            raise SystemExit(f"{run}: packed fingerprint widths differ from the pool's (256 / 21 bytes)")
        if len(e_b):
            ecfp[m] = np.frombuffer(b"".join(e_b), np.uint8).reshape(-1, 256)
            maccs[m] = np.frombuffer(b"".join(m_b), np.uint8).reshape(-1, 21)
    if pd.isna(smiles).any() or pd.isna(formula).any():
        raise SystemExit("candidates without SMILES / formula")
    cands = pd.DataFrame({"qidx_base": trip.qidx_base.to_numpy(np.int64), "source": src.astype(np.int8), "id": ids,
                          "formula": formula.astype(str), "smiles": smiles.astype(str)})
    # ---- spectra and curated peaks (ForwardScorer._peaks with the scorer defaults)
    curate = types.SimpleNamespace(floor=0.01, max_peaks=64)
    srow, sprow, sj, sbase, sprec, sadd, sused, snp, sp0, sord = [], [], [], [], [], [], [], [], [], []
    pk_mz, pk_y = [], []
    n_peak = 0
    for bi, (b, dq) in enumerate(zip(bases, donor)):
        used = 0
        if spec_map is not None:      # real rows (precursor, adduct, condition), donor rows for the peaks
            real = np.asarray(cv_rows[qid[bi]], np.int64)
            drows = np.asarray(cv_rows[dq], np.int64)
            if len(spec_map[bi]) != len(real):
                raise SystemExit(f"base {b}: placebo map of {len(spec_map[bi])} spectra, the query has {len(real)}")
            row_pairs = list(zip(real, drows[spec_map[bi]]))
        else:
            row_pairs = [(r, r) for r in np.asarray(cv_rows[dq], np.int64)]
        for j, (row, prow) in enumerate(row_pairs):
            a, e = int(lib["offsets"][prow]), int(lib["offsets"][prow + 1])
            pk = ForwardScorer._peaks(curate, lib["mz"][a:e], lib["intensity"][a:e], float(precursor[row]))
            srow.append(int(row))
            sprow.append(int(prow))
            sj.append(j)
            sbase.append(int(b))
            sprec.append(float(precursor[row]))
            sadd.append(str(adduct[row]))
            if pk is None:
                sused.append(False)
                snp.append(0)
                sp0.append(-1)
                sord.append(-1)
                continue
            sused.append(True)
            snp.append(len(pk[0]))
            sp0.append(n_peak)
            sord.append(used)
            used += 1
            n_peak += len(pk[0])
            pk_mz.append(pk[0])
            pk_y.append(pk[1])
    specs = pd.DataFrame({"qidx_base": np.asarray(sbase, np.int64), "j": np.asarray(sj, np.int16), "lib_row": np.asarray(srow, np.int64),
                          "peak_row": np.asarray(sprow, np.int64),
                          "precursor_mz": np.asarray(sprec), "adduct": sadd, "used": np.asarray(sused), "n_peaks": np.asarray(snp, np.int16),
                          "peak0": np.asarray(sp0, np.int64), "ordinal": np.asarray(sord, np.int16)})
    spec_cond = np.asarray(cond_all[specs.lib_row.to_numpy()], np.float32)
    spec_mz = np.concatenate(pk_mz) if pk_mz else np.zeros(0)
    spec_y = np.concatenate(pk_y) if pk_y else np.zeros(0)
    # ---- bases and pairs (base, used spectrum, candidate)
    cb = cands.qidx_base.to_numpy()
    cand0 = np.searchsorted(cb, bases)
    n_cand = np.searchsorted(cb, bases, side="right") - cand0
    sb = specs.qidx_base.to_numpy()
    spec0 = np.searchsorted(sb, bases)
    n_spec = np.searchsorted(sb, bases, side="right") - spec0
    used_cnt = np.add.reduceat(specs.used.to_numpy().astype(np.int64), spec0) if len(specs) else np.zeros(0, np.int64)
    pc, ps, pk0, pn = [], [], [], []
    pair0, npairs = [], []
    n_pk = 0
    used_rows = np.flatnonzero(specs.used.to_numpy())
    for bi, b in enumerate(bases):
        pair0.append(len(pc))
        urows = used_rows[(used_rows >= spec0[bi]) & (used_rows < spec0[bi] + n_spec[bi])]
        for r in urows:
            npk = int(specs.n_peaks.iat[r])
            for c in range(cand0[bi], cand0[bi] + n_cand[bi]):
                pc.append(c)
                ps.append(int(r))
                pk0.append(n_pk)
                pn.append(npk)
                n_pk += npk
        npairs.append(len(pc) - pair0[-1])
    pairs = pd.DataFrame({"cand": np.asarray(pc, np.int32), "spec": np.asarray(ps, np.int32), "pk0": np.asarray(pk0, np.int64),
                          "npk": np.asarray(pn, np.int16)})
    bt = pd.DataFrame({"qidx_base": bases.astype(np.int64), "query_id": qid, "donor_query_id": donor, "cand0": cand0, "n_cand": n_cand,
                       "spec0": spec0, "n_spec": n_spec, "n_used": used_cnt, "pair0": np.asarray(pair0, np.int64),
                       "n_pairs": np.asarray(npairs, np.int64)})
    cands.to_parquet(d / "cands.parquet", index=False)
    np.save(d / "cand_ecfp.npy", ecfp)
    np.save(d / "cand_maccs.npy", maccs)
    specs.to_parquet(d / "specs.parquet", index=False)
    np.save(d / "spec_cond.npy", spec_cond)
    np.save(d / "spec_mz.npy", spec_mz)
    np.save(d / "spec_y.npy", spec_y)
    pairs.to_parquet(d / "pairs.parquet", index=False)
    bt.to_parquet(d / "bases.parquet", index=False)
    rep = {"fold": k, "bases": int(len(bases)), "candidates": int(len(cands)), "spectra": int(len(specs)), "used_spectra": int(specs.used.sum()),
           "pairs": int(len(pairs)), "pair_peaks": int(n_pk), "spectrum_peaks": int(len(spec_mz)),
           "candidates_by_source": [int((src == s).sum()) for s in (0, 1, 2)], "sample_bases": args.sample_bases,
           "sample_seed": args.sample_seed if args.sample_bases else None, "shuffle_spectra": bool(args.shuffle_spectra),
           "donor_rule": args.donor_rule if args.shuffle_spectra else None, "placebo": placebo,
           "triples_sha256": xc.sha256(xc.OUT / "base" / f"triples_f{k}.parquet"), "base_json_sha256": xc.sha256(xc.OUT / "base" / "base.json"),
           "assets": {"library": str(dirs["library"]), "cv": str(dirs["cv"]), "cond": xc.COND_ASSET, "pool": str(pool_dir),
                      "pubchem": str(xc.PCX), "generated": str(xc.GEN)},
           "files_sha256": {f.name: xc.sha256(f) for f in sorted(d.iterdir()) if f.is_file()},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_sha256": xc.sha256(__file__)}
    xc.write_json(d / "prep.json", rep)
    xc.log(f"fold {k} prep: {rep['bases']:,} bases, {rep['candidates']:,} candidates {rep['candidates_by_source']}, {rep['spectra']:,} spectra "
           f"({rep['used_spectra']:,} used), {rep['pairs']:,} pairs, {rep['pair_peaks']:,} pair-peaks")


# ---------------------------------------------------------------------------------------------------------------------------------
def _featurize_chunk(smiles):
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    return [(featurize(s), fragment_sets(s, support="v1")) for s in smiles]


class GpuGate:
    """The machine's GPU convention: wait while the priority file exists; hold /tmp/casmi_gpu.lock (flock) per block."""

    def __init__(self, max_wait_min):
        self.max_wait = max_wait_min * 60.0
        self.f = None
        self.waited = 0.0

    def acquire(self):
        import fcntl
        t0 = time.monotonic()
        n = 0
        while True:
            if time.monotonic() - t0 > self.max_wait:
                return False
            if os.path.exists(xc.GPU_PRIORITY):
                if n % 20 == 0:
                    xc.log(f"GPU: waiting for {xc.GPU_PRIORITY} to disappear")
                n += 1
                time.sleep(15)
                continue
            f = open(xc.GPU_LOCK, "a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                time.sleep(0.5)
                continue
            if os.path.exists(xc.GPU_PRIORITY):
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
                continue
            self.f = f
            self.waited += time.monotonic() - t0
            return True

    def release(self):
        import fcntl
        if self.f is not None:
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()
            self.f = None


def load_models(k, device, fams):
    import torch
    from casmi.models.forward import ForwardScorer, load_forward
    from casmi.models.fragforward import FragForwardScorer, load_fragforward
    fa = xc.assets()
    scorers, info = {}, {}
    for fam in fams:
        rec = fa[fam]["folds"][str(k)]
        run = xc.ROOT / rec["run"]
        cfg = xc.read_json(run / "config.json")
        if int(cfg["fold"]) != k or int(rec["config_fold"]) != k:
            raise SystemExit(f"{fam} fold {k}: {run} config fold {cfg['fold']}")
        if xc.sha256(run / "best.pt") != rec["best_pt_sha256"]:
            raise SystemExit(f"{fam} fold {k}: best.pt sha256 differs from assets_forward.json")
        if Path(cfg["binned_dir"]).name != xc.COND_ASSET:
            raise SystemExit(f"{fam} fold {k}: binned asset {cfg['binned_dir']}")
        if fam in xc.FWD_FAMILIES:
            if xc.sha256(run / "vocab.npz") != rec["vocab_sha256"]:
                raise SystemExit(f"{fam} fold {k}: vocab.npz sha256 differs")
            model, vocab = load_forward(run, device)
            kind = getattr(model, "encoder_kind", "?")
            if kind != ("mlp" if fam == "mlp8" else "gnn"):
                raise SystemExit(f"{fam} fold {k}: encoder {kind}")
            scorers[fam] = ForwardScorer(model, vocab, device)
        else:
            model = load_fragforward(run, device)
            if model.support != "v1" or float(getattr(model, "weight_power", 1.0)) != 1.0:
                raise SystemExit(f"{fam} fold {k}: support {model.support}, weight power {getattr(model, 'weight_power', None)}")
            scorers[fam] = FragForwardScorer(model, device)
        epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
        info[fam] = {"run": str(run), "best_pt_sha256": rec["best_pt_sha256"], "epoch": epoch, "config_fold": int(cfg["fold"])}
    return scorers, info


def open_outputs(d, fams, n_pairs, n_pp, create):
    out = {}
    for fam in fams:
        out[fam] = {}
        for name, (shape_kind, dt) in arrays_of(fam).items():
            p = d / f"{fam}_{name}.npy"
            shape = {"pair": (n_pairs,), "pair8": (n_pairs, N_MISS), "peak": (n_pp,)}[shape_kind]
            if p.is_file():
                a = np.lib.format.open_memmap(p, mode="r+")
                if a.shape != shape or a.dtype != dt:
                    raise SystemExit(f"{p}: {a.dtype} {a.shape}, expected {np.dtype(dt)} {shape}")
            elif create:
                a = np.lib.format.open_memmap(p, mode="w+", dtype=dt, shape=shape)
            else:
                raise SystemExit(f"{p} missing")
            out[fam][name] = a
    return out


def score(args):
    import concurrent.futures
    import multiprocessing
    import torch
    from casmi.chem.structures import limit_child_threads
    from casmi.models.fingerprint import unpack_fingerprints
    k = args.fold
    d = fold_dir(args.out, k)
    if not (d / "prep.json").is_file():
        raise SystemExit(f"fold {k}: run prep first")
    if (d / "SCORED.json").is_file():
        xc.log(f"fold {k}: already scored")
        return
    xc.check_model_sources()
    fams = list(xc.FAMILIES)
    state_p = d / "score_state.json"
    state = xc.read_json(state_p) if state_p.is_file() else {"block": args.block, "runs": []}
    if state["block"] != args.block:
        raise SystemExit(f"fold {k}: resumed with block {args.block}, started with {state['block']}")
    state["runs"].append({"pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": args.device,
                          "workers": args.workers, "threads": args.threads})
    xc.write_json(state_p, state)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memfrac)
    gate = GpuGate(args.max_wait_min) if device.type == "cuda" else None
    scorers, model_info = load_models(k, device, fams)
    cands = pd.read_parquet(d / "cands.parquet")
    specs = pd.read_parquet(d / "specs.parquet")
    peak_row = (specs.peak_row if "peak_row" in specs else specs.lib_row).to_numpy(np.int64)
    pairs = pd.read_parquet(d / "pairs.parquet")
    bt = pd.read_parquet(d / "bases.parquet")
    ecfp, maccs = np.load(d / "cand_ecfp.npy"), np.load(d / "cand_maccs.npy")
    spec_cond, spec_mz, spec_y = np.load(d / "spec_cond.npy"), np.load(d / "spec_mz.npy"), np.load(d / "spec_y.npy")
    n_pairs, n_pp = len(pairs), int(pairs.pk0.iat[-1] + pairs.npk.iat[-1]) if len(pairs) else 0
    out = open_outputs(d, fams, n_pairs, n_pp, create=True)
    pk0 = pairs.pk0.to_numpy()
    dirs = {kk: Path(v) for kk, v in xc.read_json(xc.M1 / "stage1.json")["dirs"].items()}
    lib = {kk: np.load(dirs["library"] / f"{kk}.npy", mmap_mode="r") for kk in ("mz", "intensity", "offsets")}
    smiles = cands.smiles.to_numpy()
    formula = cands.formula.to_numpy()
    blocks = [(b0, min(b0 + args.block, len(bt))) for b0 in range(0, len(bt), args.block)]
    (d / "blocks").mkdir(exist_ok=True)
    todo = [i for i in range(len(blocks)) if not (d / "blocks" / f"b{i:05d}.json").is_file()]
    xc.log(f"fold {k}: {len(bt):,} bases in {len(blocks)} blocks ({len(todo)} to do), {n_pairs:,} pairs, {n_pp:,} pair-peaks; device {device}; "
           f"models " + ", ".join(f"{f} e{model_info[f]['epoch']}" for f in fams))
    limit_child_threads()
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(i):
        if i >= len(todo):
            return None
        b0, b1 = blocks[todo[i]]
        c0, c1 = int(bt.cand0.iat[b0]), int(bt.cand0.iat[b1 - 1] + bt.n_cand.iat[b1 - 1])
        uniq = pd.unique(smiles[c0:c1])
        chunks = [uniq[j:j + 200].tolist() for j in range(0, len(uniq), 200)]
        return uniq, [ex.submit(_featurize_chunk, c) for c in chunks]

    pending = submit(0)
    t_start = time.monotonic()
    for n_done, bi in enumerate(todo):
        b0, b1 = blocks[bi]
        uniq, futs = pending
        feats = dict(zip(uniq.tolist(), [g for f in futs for g in f.result()]))
        pending = submit(n_done + 1)
        tb = time.monotonic()
        block_fwd, block_ff = [], []
        for r in bt.iloc[b0:b1].itertuples(index=False):
            c0, c1 = int(r.cand0), int(r.cand0 + r.n_cand)
            srows = np.arange(r.spec0, r.spec0 + r.n_spec)
            used = srows[specs.used.to_numpy()[srows]]
            spectra = [(spec_mz[specs.peak0.iat[s]:specs.peak0.iat[s] + specs.n_peaks.iat[s]],
                        spec_y[specs.peak0.iat[s]:specs.peak0.iat[s] + specs.n_peaks.iat[s]], specs.adduct.iat[s], spec_cond[s]) for s in used]
            raw = []
            for s in srows:
                row = int(peak_row[s])                # the observed peaks' library row (= lib_row except for placebo exports)
                a, e = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                raw.append((lib["mz"][a:e], lib["intensity"][a:e], float(specs.precursor_mz.iat[s]), specs.adduct.iat[s], spec_cond[s]))
            pk = pk0[r.pair0:r.pair0 + r.n_pairs]
            fs = [feats[x] for x in smiles[c0:c1].tolist()]
            base = {"formulas": list(formula[c0:c1]), "spectra": spectra, "raw": raw, "pair0": int(r.pair0), "pk": pk, "c0": c0, "c1": c1}
            block_fwd.append(dict(base, graphs=[g for g, _ in fs]))
            block_ff.append(dict(base, structs=fs))
        on_gpu = device.type == "cuda"
        if on_gpu and not gate.acquire():
            xc.log(f"fold {k}: GPU blocked for more than {args.max_wait_min} min; the rest runs on the CPU ({args.cpu_threads} threads)")
            device = torch.device("cpu")
            torch.set_num_threads(args.cpu_threads)
            scorers, model_info = load_models(k, device, fams)
            on_gpu = False
            state["runs"][-1]["switched_to_cpu_at_block"] = bi
            xc.write_json(state_p, state)
        try:
            for fam in fams:
                sc = scorers[fam]
                if fam == "mlp8":
                    blk = [dict(b, structs=torch.as_tensor(unpack_fingerprints(ecfp[b["c0"]:b["c1"]], maccs[b["c0"]:b["c1"]]),
                                                           device=device).float()) for b in block_fwd]
                    from xenc_detail import fwd_detail
                    fwd_detail(sc, blk, out[fam], N_MISS)
                elif fam in xc.FWD_FAMILIES:
                    from xenc_detail import fwd_detail
                    fwd_detail(sc, [dict(b, structs=b["graphs"]) for b in block_fwd], out[fam], N_MISS)
                else:
                    from xenc_detail import ff_detail
                    ff_detail(sc, block_ff, out[fam], check_peaks=True)
            if on_gpu:
                torch.cuda.synchronize()
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                torch.cuda.empty_cache()
            else:
                peak_gib = 0.0
        finally:
            if on_gpu:
                gate.release()
        for fam in fams:
            for a in out[fam].values():
                a.flush()
        xc.write_json(d / "blocks" / f"b{bi:05d}.json", {"block": bi, "bases": [b0, b1], "device": str(device), "seconds": round(time.monotonic() - tb, 2),
                                                          "gpu_peak_gib": round(peak_gib, 3), "pid": os.getpid()})
        el = (time.monotonic() - t_start) / 60
        if n_done % 5 == 0 or n_done == len(todo) - 1:
            rss, shm = xc.cgroup_gb()
            xc.log(f"fold {k}: block {bi + 1}/{len(blocks)} done ({n_done + 1}/{len(todo)} this run, {el:.1f} min; block {time.monotonic() - tb:.1f} s; "
                   f"GPU peak {peak_gib:.2f} GiB; cgroup rss {rss:.1f} + shmem {shm:.1f} GB)")
        del feats, block_fwd, block_ff
    ex.shutdown()
    if all((d / "blocks" / f"b{i:05d}.json").is_file() for i in range(len(blocks))):
        devices = sorted({xc.read_json(d / "blocks" / f"b{i:05d}.json")["device"] for i in range(len(blocks))})
        rep = {"fold": k, "models": model_info, "devices": devices, "blocks": len(blocks), "block": args.block, "pairs": n_pairs, "pair_peaks": n_pp,
               "nan_in_arrays": {f"{fam}_{n}": int(np.isnan(a).sum()) for fam in fams for n, a in out[fam].items() if a.dtype.kind == "f"},
               "arrays_sha256": {f"{fam}_{n}.npy": xc.sha256(d / f"{fam}_{n}.npy") for fam in fams for n in arrays_of(fam)},
               "script_sha256": {"xenc_export.py": xc.sha256(__file__), "xenc_detail.py": xc.sha256(xc.HERE / "xenc_detail.py"),
                                 "xc.py": xc.sha256(xc.HERE / "xc.py")},
               "model_sources_sha256": xc.MODEL_SRC_PINS, "torch": torch.__version__,
               "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        xc.write_json(d / "SCORED.json", rep)
        xc.log(f"fold {k}: scored; devices {devices}; NaN cells {sum(rep['nan_in_arrays'].values())}")


# ---------------------------------------------------------------------------------------------------------------------------------
def archived_ll(fam, bases):
    fa = xc.assets()
    p = xc.ROOT / fa[fam]["cv_scores"]
    t = ds.dataset(str(p)).to_table(columns=["qidx", "source", "id", "fwd_ll"],
                                     filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    return t


def recompute_ll(d, fam, pairs, spec_y_pp, cands_n):
    """Per candidate row: (ll mean over used spectra, any bad, n used) from the exported per-peak values; pair ll stored by the scorer."""
    pk0, npk = pairs.pk0.to_numpy(), pairs.npk.to_numpy().astype(np.int64)
    owner = np.repeat(np.arange(len(pairs)), npk)
    if fam in xc.FWD_FAMILIES:
        q = np.load(d / f"{fam}_q.npy", mmap_mode="r")
        term = spec_y_pp * np.log(np.asarray(q, np.float64) + 1e-4)
    else:
        lq = np.load(d / f"{fam}_logq.npy", mmap_mode="r")
        term = spec_y_pp * np.asarray(lq, np.float64)
    ll_pair = np.bincount(owner, weights=term, minlength=len(pairs))
    bad = np.load(d / f"{fam}_bad.npy")
    stored = np.load(d / f"{fam}_ll.npy").astype(np.float64)
    c = pairs.cand.to_numpy()
    tot = np.bincount(c, weights=ll_pair, minlength=cands_n)
    used = np.bincount(c, minlength=cands_n)
    anybad = np.bincount(c, weights=bad, minlength=cands_n) > 0
    ll = np.where(used > 0, tot / np.maximum(used, 1), 0.0)
    ll = np.where(anybad, -np.inf, ll)
    good = ~bad
    pair_dev = float(np.abs(ll_pair[good] - stored[good]).max()) if good.any() else 0.0
    return ll, pair_dev, int(pk0.size)


def kat3(args):
    k = args.fold
    d = fold_dir(args.out, k)
    if not (d / "SCORED.json").is_file():
        raise SystemExit(f"fold {k}: not scored")
    pairs = pd.read_parquet(d / "pairs.parquet")
    cands = pd.read_parquet(d / "cands.parquet", columns=["qidx_base", "source", "id"])
    specs = pd.read_parquet(d / "specs.parquet", columns=["peak0"])
    spec_y = np.load(d / "spec_y.npy")
    # each pair's peaks are its spectrum's curated peaks: y per pair-peak
    npk = pairs.npk.to_numpy().astype(np.int64)
    sp0 = specs.peak0.to_numpy()[pairs.spec.to_numpy()]
    idx = np.repeat(sp0, npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
    y_pp = spec_y[idx].astype(np.float32).astype(np.float64)      # the scorers weight by float32 y
    devices = xc.read_json(d / "SCORED.json")["devices"]
    on_cpu = "cpu" in devices
    cap = KAT3_CAPS["per_100k_cpu"] if on_cpu else KAT3_CAPS["per_100k_gpu"]
    key = (cands.qidx_base.to_numpy(np.int64) << 26) | (cands.source.to_numpy(np.int64) << 24) | cands.id.to_numpy(np.int64)
    rep = {"fold": k, "devices": devices, "cap_per_100k": cap, "caps": KAT3_CAPS, "candidates": int(len(cands)), "families": {}}
    ok_all = True
    for fam in xc.FAMILIES:
        ll, pair_dev, _ = recompute_ll(d, fam, pairs, y_pp, len(cands))
        arch = archived_ll(fam, np.unique(cands.qidx_base))
        akey = (arch.qidx.to_numpy(np.int64) << 26) | (arch.source.to_numpy(np.int64) << 24) | arch.id.to_numpy(np.int64)
        pos = pd.Index(akey).get_indexer(key)
        missing = int((pos < 0).sum())
        a = np.where(pos >= 0, arch.fwd_ll.to_numpy(np.float32).astype(np.float64)[np.maximum(pos, 0)], np.nan)
        fin_r, fin_a = np.isfinite(ll), np.isfinite(a)
        both = fin_r & fin_a
        dlt = np.abs(ll[both] - a[both])
        big = int((dlt > KAT3_CAPS["big"]).sum())
        per100k = big / max(len(cands), 1) * 1e5
        r = {"archive": str(xc.assets()[fam]["cv_scores"]), "missing_in_archive": missing,
             "nonfinite_recomputed": int((~fin_r).sum()), "nonfinite_archived": int((~fin_a).sum()),
             "nonfinite_positions_equal": bool(np.array_equal(~fin_r, ~fin_a)),
             "neginf_positions_equal": bool(np.array_equal(np.isneginf(ll), np.isneginf(a))),
             "median_abs": float(np.median(dlt)) if len(dlt) else 0.0, "q99_abs": float(np.quantile(dlt, 0.99)) if len(dlt) else 0.0,
             "q999_abs": float(np.quantile(dlt, 0.999)) if len(dlt) else 0.0, "max_abs": float(dlt.max()) if len(dlt) else 0.0,
             "rows_abs_gt_1e-3": big, "per_100k": round(per100k, 3), "rows_abs_gt_1e-4": int((dlt > 1e-4).sum()),
             "rows_abs_gt_1e-2": int((dlt > 1e-2).sum()),
             "max_abs_pair_ll_recomputed_vs_scorer": pair_dev}
        r["pass"] = bool(missing == 0 and r["nonfinite_positions_equal"] and r["median_abs"] <= KAT3_CAPS["median_abs"] and per100k <= cap)
        ok_all = ok_all and r["pass"]
        rep["families"][fam] = r
        xc.log(f"fold {k} KAT-3 {fam}: median {r['median_abs']:.2e}, q99.9 {r['q999_abs']:.2e}, max {r['max_abs']:.2e}, |d|>1e-3 {big} "
               f"({per100k:.2f} / 100k), non-finite equal {r['nonfinite_positions_equal']} ({r['nonfinite_recomputed']} / {r['nonfinite_archived']}), "
               f"pair ll vs scorer {pair_dev:.1e} -> {'pass' if r['pass'] else 'FAIL'}")
    rep["pass"] = bool(ok_all)
    rep["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["script_sha256"] = xc.sha256(__file__)
    xc.write_json(d / "kat3.json", rep)
    if args.strict and not ok_all:
        raise SystemExit(1)


def placebo_check(args):
    """The placebo export's predicted side equals the real export's: per (base, spectrum j, candidate) used in both, every family's bad flag,
    and FragForward's p_null (candidate x condition only) within 1e-5."""
    k = args.fold
    dp, dr = fold_dir(args.out, k), fold_dir(args.real, k)
    if not (dp / "SCORED.json").is_file() or not xc.read_json(dp / "prep.json").get("donor_rule") == "pairlab":
        raise SystemExit(f"{dp}: not a scored --donor-rule pairlab export")

    def keyed(d):
        pairs = pd.read_parquet(d / "pairs.parquet", columns=["cand", "spec"])
        specs = pd.read_parquet(d / "specs.parquet", columns=["qidx_base", "j", "lib_row"])
        cands = pd.read_parquet(d / "cands.parquet", columns=["qidx_base", "source", "id"])
        c, sp = pairs.cand.to_numpy(), pairs.spec.to_numpy()
        key = ((cands.qidx_base.to_numpy(np.int64)[c] << 34) | (specs.j.to_numpy(np.int64)[sp] << 28)
               | (cands.source.to_numpy(np.int64)[c] << 26) | cands.id.to_numpy(np.int64)[c])
        return pd.Index(key), specs.lib_row.to_numpy(np.int64)[sp]
    kp, rowp = keyed(dp)
    kr, rowr = keyed(dr)
    pos = kr.get_indexer(kp)
    both = pos >= 0
    rep = {"fold": k, "pairs_placebo": int(len(kp)), "pairs_real": int(len(kr)), "pairs_in_both": int(both.sum()),
           "real_rows_equal": bool(np.array_equal(rowp[both], rowr[pos[both]])), "families": {}}
    ok = rep["real_rows_equal"]
    for fam in xc.FAMILIES:
        bp, br = np.load(dp / f"{fam}_bad.npy"), np.load(dr / f"{fam}_bad.npy")
        r = {"bad_equal": bool(np.array_equal(bp[both], br[pos[both]]))}
        if fam in xc.FF_FAMILIES:
            pp, pr = np.load(dp / f"{fam}_pnull.npy").astype(np.float64), np.load(dr / f"{fam}_pnull.npy").astype(np.float64)
            good = both & ~bp
            dlt = np.abs(pp[good] - pr[pos[good]])
            r.update({"pnull_max_abs": float(dlt.max()) if len(dlt) else 0.0, "pnull_ok": bool((dlt <= 1e-5).all())})
            ok = ok and r["pnull_ok"]
        ok = ok and r["bad_equal"]
        rep["families"][fam] = r
    rep["pass"] = bool(ok and both.sum() > 0)
    rep["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(dp / "placebo_check.json", rep)
    xc.log(f"fold {k} placebo check: {rep}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("prep", "score", "kat3", "all", "placebo_check"))
    ap.add_argument("--fold", required=True, help="prep: one or several folds (comma separated); other stages: one")
    ap.add_argument("--out", default=str(xc.OUT / "export"))
    ap.add_argument("--sample-bases", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=20261209)
    ap.add_argument("--shuffle-spectra", action="store_true")
    ap.add_argument("--donor-rule", choices=("pairlab", "registered", "forward_cv"), default="pairlab",
                    help="--shuffle-spectra donors: PAIRLAB's placebo, observed peaks only (L-e after critique N5; default), or the legacy "
                         "whole-spectrum swaps (R20-e's first text: gate-out list bases, ascending qidx; forward_cv.py's literal rule)")
    ap.add_argument("--real", default=str(xc.OUT / "export"), help="placebo_check: the real export to compare with")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memfrac", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=2, help="torch threads of this process on the GPU path")
    ap.add_argument("--cpu-threads", type=int, default=6, help="torch threads after a switch to the CPU (and with --device cpu)")
    ap.add_argument("--block", type=int, default=64, help="base queries per block (fixed for a fold's run)")
    ap.add_argument("--max-wait-min", type=float, default=60.0)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    if args.device == "cpu":
        args.threads = args.cpu_threads
    folds = [int(f) for f in str(args.fold).split(",") if f != ""]
    if args.stage in ("score", "kat3", "all", "placebo_check") and len(folds) != 1:
        raise SystemExit("score / kat3 / placebo_check take one fold")
    if args.stage == "placebo_check":
        args.fold = folds[0]
        placebo_check(args)
        return
    if args.stage in ("prep", "all"):
        for k in folds:
            prep(args, k)
    args.fold = folds[0]
    if args.stage in ("score", "all"):
        score(args)
    if args.stage in ("kat3", "all"):
        kat3(args)


if __name__ == "__main__":
    main()
