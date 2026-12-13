"""FWDARCH / MassFormer step 3 (GPU): MassFormer scores of every fold-0 candidate of runs/m3_20261025T063530Z (pool, PubChem,
generated; the lists the stack probe and the exam read), against the base query's spectra (scripts/forward_cv.py's reading of the
query: m1 queries -> cv row_ids -> library spectra, precursor, condition vector), and the same with the spectra of a donor query
(forward_cv.py --shuffle-spectra: np.roll of the fold's m1 query ids by half).
Query spectrum: peaks >= 1% of the base peak and below precursor - .5 (the training targets' and ForwardScorer's filter), MassFormer
binning (1 Da, max per bin, mz_max of the model) + log10over3 + L1. Candidate: output_smiles, stereo removed, Graphormer embedding
(eval, bf16 autocast as trained), head in fp32 with the spectrum's condition vector and precursor bin. Score = cosine(prediction,
query spectrum) averaged over the query's usable spectra (fwd_ll column, for the stack probe's reader); NaN if the SMILES does not parse.
Writes <out>/real/{scores.parquet,config.json} and <out>/shuf/{...}.

    NUMBA_CACHE_DIR=/root/ext/massformer/numba_cache /root/ext/massformer/.venv/bin/python mf_score.py --run <run> --out <dir>
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_common as C  # noqa: E402
from mf_train import GraphBatches, atom_counts, make_batches, worker_init  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
HOT0 = ROOT / "runs" / "m3_20261025T063530Z"
COND = ROOT / "artifacts" / "binned" / "394d5b4a3af8a385" / "cond.npy"
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


def query_spectrum(mz, intensity, precursor, res, n_bins):
    """(dense processed spectrum [n_bins] float32, precursor bin) or None (ForwardScorer's peak filter; process_spec)."""
    mz, it = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    if not len(mz) or it.max() <= 0:
        return None
    keep = (it >= 0.01 * it.max()) & (mz < precursor - 0.5)
    if not keep.any():
        return None
    b = C.bin_index(mz[keep], res)
    y = it[keep]
    ok = b < n_bins
    spec = np.zeros(n_bins, np.float64)
    np.maximum.at(spec, b[ok], y[ok])
    if spec.max() <= 0:
        spec[-1] = 1.0
    spec = spec / (spec.max() + 1e-9) * 1000.0
    spec = np.log10(spec + 1) / 3
    spec = spec / spec.sum()
    return spec.astype(np.float32), int(min(C.bin_index([precursor], res)[0], n_bins - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-queries", type=int, default=0, help="smoke: only this many base queries")
    ap.add_argument("--fold", type=int, required=True, help="MFG1: the CV fold whose held-out queries are scored (the run is that fold's model)")
    ap.add_argument("--arms", default="real", help="MFG1: real and/or shuf (comma separated)")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.8)   # stay under the 20 GB cap (peak allocated is ~8 GB; the cache is what grows)
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    n_bins, res = int(ckpt["n_bins"]), float(cfg["res"])
    model = C.MassFormer(ckpt["g_dim"], n_bins, gf_model_name=f"graphormer_{cfg['gf']}").to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"precision {cfg.get('precision', 'bf16')}")
    log(f"model {run.name} epoch {ckpt['epoch']} (graphormer_{cfg['gf']}, {n_bins} bins)")
    m3 = json.loads((HOT0 / "config.json").read_text())
    m1_run = ROOT / m3["m1_run"]
    dirs = {k: Path(v) for k, v in json.loads((m1_run / "stage1.json").read_text())["dirs"].items()}
    pairs = pq.read_table(HOT0 / "oof.parquet", columns=["qidx_base", "source", "id"], filters=[("fold", "==", args.fold)]).to_pandas()
    pairs = pairs.drop_duplicates().sort_values(["qidx_base", "source", "id"]).reset_index(drop=True)
    if args.max_queries:
        keep_q = np.sort(pairs.qidx_base.unique())[:args.max_queries]
        pairs = pairs[pairs.qidx_base.isin(keep_q)].reset_index(drop=True)
    uniq = pairs[["source", "id"]].drop_duplicates().sort_values(["source", "id"]).reset_index(drop=True)
    uniq["u"] = np.arange(len(uniq))
    pairs = pairs.merge(uniq, on=["source", "id"], how="left")
    log(f"{len(pairs):,} (base query, candidate) pairs over {pairs.qidx_base.nunique():,} base queries; {len(uniq):,} structures "
        + str(uniq.source.value_counts().sort_index().to_dict()))
    smiles = np.empty(len(uniq), object)
    tabs = {0: pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy(object),
            1: pq.read_table(ROOT / m3["pubchem"]["run"] / "structures.parquet", columns=["output_smiles"]).column(0).to_numpy(zero_copy_only=False),
            2: pq.read_table(Path(m3["generated"]["run"]) / "structures.parquet", columns=["output_smiles"]).column(0).to_numpy(zero_copy_only=False)}
    for s, tab in tabs.items():
        m = uniq.source.to_numpy() == s
        smiles[m] = tab[uniq.id.to_numpy()[m]]
    del tabs
    smiles = [x if isinstance(x, str) else "" for x in smiles.tolist()]
    t = time.monotonic()
    n_atoms = atom_counts(smiles, args.workers)
    log(f"atom counts in {time.monotonic() - t:.0f} s: median {int(np.median(n_atoms))}, max {int(n_atoms.max())}, unparseable {int((n_atoms == 0).sum()):,}")
    # phase 1: embeddings (GPU resident, fp16)
    emb = torch.zeros((len(uniq), model.embed_dim), dtype=torch.float16, device=device)
    have = torch.zeros(len(uniq), dtype=torch.bool, device=device)
    ok_ids = np.flatnonzero(n_atoms > 0)
    batches = make_batches(ok_ids, n_atoms, None, 256, 256 * 61 ** 2, noise=False)
    dl = torch.utils.data.DataLoader(GraphBatches(smiles, batches), batch_size=None, shuffle=False, num_workers=args.workers,
                                     prefetch_factor=4, worker_init_fn=worker_init, pin_memory=True)
    t = time.monotonic()
    done = 0
    with torch.no_grad():
        for k, (ids, gb) in enumerate(dl):
            if gb is None:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.get("precision", "bf16") == "bf16"):
                e = model.embed(C.to_device(gb, device))
            ids_t = torch.as_tensor(ids, device=device)
            emb[ids_t] = e.to(torch.float16)
            have[ids_t] = True
            done += len(ids)
            if k % 500 == 0:
                log(f"  embedded {done:,}/{len(ok_ids):,} ({done / max(time.monotonic() - t, 1e-9):.0f}/s)")
    torch.cuda.empty_cache()
    log(f"embeddings: {int(have.sum()):,} structures in {(time.monotonic() - t) / 60:.1f} min; GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    # phase 2: query spectra (real and donor)
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold"])
    fold_q = queries[queries.fold.eq(args.fold)]
    ids = fold_q.query_id.to_numpy()
    donor = dict(zip(ids, np.roll(ids, len(ids) // 2)))
    qid_of = dict(zip(fold_q.qidx.to_numpy(), fold_q.query_id.to_numpy()))
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz"])
    precursor = meta.precursor_mz.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(COND, mmap_mode="r")

    def spectra_of(query_id):
        out = []
        for r in np.asarray(cv_rows[query_id], np.int64):
            a, b = int(lib["offsets"][r]), int(lib["offsets"][r + 1])
            qs = query_spectrum(lib["mz"][a:b], lib["intensity"][a:b], float(precursor[r]), res, n_bins)
            if qs is not None:
                out.append((qs[0], qs[1], np.asarray(cond_all[r], np.float32)))
        return out

    bases = np.sort(pairs.qidx_base.unique())
    starts = np.flatnonzero(np.r_[True, pairs.qidx_base.to_numpy()[1:] != pairs.qidx_base.to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(pairs)]
    u_all = pairs.u.to_numpy()
    results = {a: np.full(len(pairs), np.nan, np.float32) for a in ("real", "shuf") if a in args.arms.split(",")}
    n_spec = {"real": [], "shuf": []}
    t = time.monotonic()
    with torch.no_grad():
        for arm in [a for a in ("real", "shuf") if a in args.arms.split(",")]:
            buf = []

            def flush():
                if not buf:
                    return
                cand = torch.as_tensor(np.concatenate([b[0] for b in buf]), device=device)
                spec = torch.as_tensor(np.stack([s for b in buf for s in b[1]]), device=device)
                pidx = torch.as_tensor(np.concatenate([b[2] for b in buf]), device=device).long()
                cnd = torch.as_tensor(np.stack([c for b in buf for c in b[3]]), device=device)
                rows_c, rows_s, owner_pair = [], [], []
                s0, c0 = 0, 0
                for b in buf:
                    nc, ns = len(b[0]), len(b[1])
                    cc = np.repeat(np.arange(c0, c0 + nc), ns)
                    ss = np.tile(np.arange(s0, s0 + ns), nc)
                    rows_c.append(cc)
                    rows_s.append(ss)
                    s0 += ns
                    c0 += nc
                rc = torch.as_tensor(np.concatenate(rows_c), device=device)
                rs = torch.as_tensor(np.concatenate(rows_s), device=device)
                sims = torch.empty(len(rc), device=device)
                for s in range(0, len(rc), 32768):
                    c_, s_ = rc[s:s + 32768], rs[s:s + 32768]
                    pred = model.head(emb[cand[c_]].float(), cnd[s_], pidx[s_])
                    sims[s:s + 32768] = (F.normalize(pred, dim=1) * F.normalize(spec[s_], dim=1)).sum(dim=1)
                sims = sims.cpu().numpy()
                pos, c0 = 0, 0
                for b in buf:
                    nc, ns = len(b[0]), len(b[1])
                    v = sims[pos:pos + nc * ns].reshape(nc, ns).mean(axis=1)
                    v[~b[5]] = np.nan
                    results[arm][b[4]] = v
                    pos += nc * ns
                buf.clear()

            rows_in_buf = 0
            for k, (a, b) in enumerate(zip(starts, ends)):
                qb = int(pairs.qidx_base.iat[a])
                qid = qid_of[qb]
                sp = spectra_of(donor[qid] if arm == "shuf" else qid)
                n_spec[arm].append(len(sp))
                if not sp:
                    continue
                u = u_all[a:b]
                valid = have[torch.as_tensor(u, device=device)].cpu().numpy()
                buf.append((u, [x[0] for x in sp], np.array([x[1] for x in sp]), [x[2] for x in sp], np.arange(a, b), valid))
                rows_in_buf += len(u) * len(sp)
                if rows_in_buf > 400_000:
                    flush()
                    rows_in_buf = 0
                if k % 1000 == 0:
                    log(f"  {arm}: {k:,}/{len(starts):,} base queries; {(time.monotonic() - t) / 60:.1f} min")
            flush()
            ns = np.array(n_spec[arm])
            log(f"{arm}: done; base queries without usable spectra {int((ns == 0).sum())}, spectra per query median {np.median(ns):.0f}")
    for arm, v in results.items():
        d = out / arm
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"qidx": pairs.qidx_base.to_numpy(), "source": pairs.source.to_numpy().astype(np.int8), "id": pairs.id.to_numpy(),
                      "fwd_ll": v, "fwd_cos": v}).to_parquet(d / "scores.parquet", index=False)
        (d / "config.json").write_text(json.dumps({"models": {"0": str(run)}, "arm": arm, "m3": str(HOT0), "epoch": int(ckpt["epoch"]),
                                                   "shuffle_spectra": arm == "shuf", "fold": args.fold}, indent=1))
        log(f"{arm}: {len(v):,} scores, NaN {int(np.isnan(v).sum()):,}")
    log("done")


if __name__ == "__main__":
    main()
