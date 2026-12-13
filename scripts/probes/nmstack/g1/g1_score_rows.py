"""NMSTACK build (registration runs/probes/nmstack/registration.md 2.4; gate E8): g1 scores of the C_strict residual generated rows.

The C_strict lists (runs/probes/c_strict/work/batch/cgen_base_f<k>.parquet) reuse the production g1 score of every pool / PubChem row
and of every generated row the production generation run also listed (same base query and official key); the rest, the residual
generated rows (the candidates of the masked low-branch generation run's residual, runs/probes/c_strict/work/batch/res_low: base qidx,
gen_id in res_low/structures.parquet), are scored here with fold k's g1 model, against the base query's spectra, by mf_score.py's
procedure (same code: query_spectrum, the Graphormer embedding in size-bucketed batches with bf16 autocast stored as fp16, the head in
fp32 per (structure, spectrum), cosine averaged over the query's usable spectra; NaN if the SMILES does not parse).
Gate E8 rows: the stored template rows (pool, PubChem, GEN3 generated: runs/m3_20261025T063530Z/oof.parquet, fold k) of the
--e8-bases smallest residual base queries of fold k, scored in the same run; compared with fold k's stored g1 scores
(runs/probes/nmstack/assets/g1_scores/f<k>/scores.parquet).
Writes <out>/f<k>/scores.parquet (qidx = base query, source, id, part 'res' or 'e8', fwd_ll) and <out>/f<k>/summary.json.

    NUMBA_CACHE_DIR=/root/ext/massformer/numba_cache /root/ext/massformer/.venv/bin/python g1_score_rows.py --fold k --out <dir>
"""
import argparse
import hashlib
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
from mf_score import query_spectrum  # noqa: E402
from mf_train import GraphBatches, atom_counts, make_batches, worker_init  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
HOT0 = ROOT / "runs" / "m3_20261025T063530Z"
COND = ROOT / "artifacts" / "binned" / "394d5b4a3af8a385" / "cond.npy"
RES_LOW = ROOT / "runs/probes/c_strict/work/batch/res_low"
ASSETS = ROOT / "runs/probes/nmstack/assets"
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--e8-bases", type=int, default=8, help="gate E8: this many residual base queries of the fold (smallest qidx)")
    args = ap.parse_args()
    k = args.fold
    out = Path(args.out) / f"f{k}"
    run = ASSETS / f"g1_models/f{k}"
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.8)
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    n_bins, res = int(ckpt["n_bins"]), float(cfg["res"])
    model = C.MassFormer(ckpt["g_dim"], n_bins, gf_model_name=f"graphormer_{cfg['gf']}").to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"model {run} epoch {ckpt['epoch']} (graphormer_{cfg['gf']}, {n_bins} bins, precision {cfg.get('precision', 'bf16')})")
    m3 = json.loads((HOT0 / "config.json").read_text())
    m1_run = ROOT / m3["m1_run"]
    dirs = {kk: Path(v) for kk, v in json.loads((m1_run / "stage1.json").read_text())["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold"])
    fold_q = queries[queries.fold.eq(k)]
    qid_of = dict(zip(fold_q.qidx.to_numpy(), fold_q.query_id.to_numpy()))
    # residual rows of fold k's base queries
    rc = pd.read_parquet(RES_LOW / "candidates.parquet", columns=["qidx", "gen_id"])
    rc = rc[rc.qidx.isin(fold_q.qidx)].drop_duplicates().rename(columns={"qidx": "qidx_base", "gen_id": "id"})
    rs = pd.read_parquet(RES_LOW / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id")
    if not np.array_equal(rs.gen_id.to_numpy(), np.arange(len(rs))):
        raise SystemExit("res_low gen ids are not 0..n-1")
    res_smiles = rs.output_smiles.to_numpy(object)
    del rs
    resid = pd.DataFrame({"qidx_base": rc.qidx_base.to_numpy(np.int64), "source": np.int8(2), "id": rc.id.to_numpy(np.int64),
                          "part": "res", "smiles": res_smiles[rc.id.to_numpy(np.int64)]})
    # gate E8 rows: the stored template rows of the smallest residual base queries
    e8_bases = np.sort(resid.qidx_base.unique())[:args.e8_bases]
    tpl = pq.read_table(HOT0 / "oof.parquet", columns=["qidx_base", "source", "id"], filters=[("fold", "==", k)]).to_pandas()
    tpl = tpl[tpl.qidx_base.isin(e8_bases)].drop_duplicates()
    tabs = {0: pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy(object),
            1: pq.read_table(ROOT / m3["pubchem"]["run"] / "structures.parquet", columns=["output_smiles"]).column(0).to_numpy(zero_copy_only=False),
            2: pq.read_table(Path(m3["generated"]["run"]) / "structures.parquet", columns=["output_smiles"]).column(0).to_numpy(zero_copy_only=False)}
    e8_smiles = np.empty(len(tpl), object)
    for s, tab in tabs.items():
        m = tpl.source.to_numpy() == s
        e8_smiles[m] = tab[tpl.id.to_numpy()[m]]
    del tabs
    e8 = pd.DataFrame({"qidx_base": tpl.qidx_base.to_numpy(np.int64), "source": tpl.source.to_numpy().astype(np.int8),
                       "id": tpl.id.to_numpy(np.int64), "part": "e8", "smiles": e8_smiles})
    pairs = pd.concat([resid, e8], ignore_index=True).sort_values(["qidx_base", "part", "source", "id"]).reset_index(drop=True)
    pairs["space"] = np.where(pairs.part.eq("res"), 3, pairs.source.to_numpy().astype(np.int64))   # structure id spaces: pool, PubChem, GEN3, res_low
    uniq = pairs[["space", "id"]].drop_duplicates().sort_values(["space", "id"]).reset_index(drop=True)
    uniq["u"] = np.arange(len(uniq))
    pairs = pairs.merge(uniq, on=["space", "id"], how="left")
    first = pairs.drop_duplicates("u").set_index("u").smiles
    smiles = [x if isinstance(x, str) else "" for x in first.reindex(uniq.u).tolist()]
    log(f"fold {k}: {len(resid):,} residual rows over {resid.qidx_base.nunique():,} base queries; E8 {len(e8):,} rows over "
        f"{len(e8_bases)} base queries; {len(uniq):,} structures")
    t = time.monotonic()
    n_atoms = atom_counts(smiles, args.workers)
    log(f"atom counts in {time.monotonic() - t:.0f} s: median {int(np.median(n_atoms))}, max {int(n_atoms.max())}, unparseable {int((n_atoms == 0).sum()):,}")
    emb = torch.zeros((len(uniq), model.embed_dim), dtype=torch.float16, device=device)
    have = torch.zeros(len(uniq), dtype=torch.bool, device=device)
    ok_ids = np.flatnonzero(n_atoms > 0)
    batches = make_batches(ok_ids, n_atoms, None, 256, 256 * 61 ** 2, noise=False)
    dl = torch.utils.data.DataLoader(GraphBatches(smiles, batches), batch_size=None, shuffle=False, num_workers=args.workers,
                                     prefetch_factor=4, worker_init_fn=worker_init, pin_memory=True)
    t = time.monotonic()
    with torch.no_grad():
        for ids, gb in dl:
            if gb is None:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.get("precision", "bf16") == "bf16"):
                e = model.embed(C.to_device(gb, device))
            ids_t = torch.as_tensor(ids, device=device)
            emb[ids_t] = e.to(torch.float16)
            have[ids_t] = True
    torch.cuda.empty_cache()
    log(f"embeddings: {int(have.sum()):,} structures in {(time.monotonic() - t) / 60:.1f} min; GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    precursor = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz"]).precursor_mz.to_numpy()
    lib = {kk: np.load(dirs["library"] / f"{kk}.npy", mmap_mode="r") for kk in ("mz", "intensity", "offsets")}
    cond_all = np.load(COND, mmap_mode="r")

    def spectra_of(query_id):
        got = []
        for r in np.asarray(cv_rows[query_id], np.int64):
            a, b = int(lib["offsets"][r]), int(lib["offsets"][r + 1])
            qs = query_spectrum(lib["mz"][a:b], lib["intensity"][a:b], float(precursor[r]), res, n_bins)
            if qs is not None:
                got.append((qs[0], qs[1], np.asarray(cond_all[r], np.float32)))
        return got

    starts = np.flatnonzero(np.r_[True, pairs.qidx_base.to_numpy()[1:] != pairs.qidx_base.to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(pairs)]
    u_all = pairs.u.to_numpy()
    result = np.full(len(pairs), np.nan, np.float32)
    n_spec = []
    t = time.monotonic()
    buf = []

    def flush():
        if not buf:
            return
        cand = torch.as_tensor(np.concatenate([b[0] for b in buf]), device=device)
        spec = torch.as_tensor(np.stack([s for b in buf for s in b[1]]), device=device)
        pidx = torch.as_tensor(np.concatenate([b[2] for b in buf]), device=device).long()
        cnd = torch.as_tensor(np.stack([c for b in buf for c in b[3]]), device=device)
        rows_c, rows_s = [], []
        s0, c0 = 0, 0
        for b in buf:
            nc, ns = len(b[0]), len(b[1])
            rows_c.append(np.repeat(np.arange(c0, c0 + nc), ns))
            rows_s.append(np.tile(np.arange(s0, s0 + ns), nc))
            s0 += ns
            c0 += nc
        rc_ = torch.as_tensor(np.concatenate(rows_c), device=device)
        rs_ = torch.as_tensor(np.concatenate(rows_s), device=device)
        sims = torch.empty(len(rc_), device=device)
        for s in range(0, len(rc_), 32768):
            c_, s_ = rc_[s:s + 32768], rs_[s:s + 32768]
            pred = model.head(emb[cand[c_]].float(), cnd[s_], pidx[s_])
            sims[s:s + 32768] = (F.normalize(pred, dim=1) * F.normalize(spec[s_], dim=1)).sum(dim=1)
        sims = sims.cpu().numpy()
        pos = 0
        for b in buf:
            nc, ns = len(b[0]), len(b[1])
            v = sims[pos:pos + nc * ns].reshape(nc, ns).mean(axis=1)
            v[~b[5]] = np.nan
            result[b[4]] = v
            pos += nc * ns
        buf.clear()

    with torch.no_grad():
        rows_in_buf = 0
        for a, b in zip(starts, ends):
            qb = int(pairs.qidx_base.iat[a])
            sp = spectra_of(qid_of[qb])
            n_spec.append(len(sp))
            if not sp:
                continue
            u = u_all[a:b]
            valid = have[torch.as_tensor(u, device=device)].cpu().numpy()
            buf.append((u, [x[0] for x in sp], np.array([x[1] for x in sp]), [x[2] for x in sp], np.arange(a, b), valid))
            rows_in_buf += len(u) * len(sp)
            if rows_in_buf > 400_000:
                flush()
                rows_in_buf = 0
        flush()
    log(f"scored {len(starts):,} base queries in {(time.monotonic() - t) / 60:.1f} min; without usable spectra {int((np.array(n_spec) == 0).sum())}")
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"qidx": pairs.qidx_base.to_numpy(), "source": pairs.source.to_numpy().astype(np.int8), "id": pairs.id.to_numpy(),
                          "part": pairs.part.to_numpy(), "fwd_ll": result})
    frame.to_parquet(out / "scores.parquet", index=False)
    # gate E8 against the stored scores
    stored = pd.read_parquet(ASSETS / f"g1_scores/f{k}/scores.parquet")
    e8r = frame[frame.part.eq("e8")]
    pos = pd.Index(key(stored.qidx, stored.source, stored.id)).get_indexer(key(e8r.qidx, e8r.source, e8r.id))
    if (pos < 0).any():
        raise SystemExit("E8 rows without a stored score")
    old = stored.fwd_ll.to_numpy(np.float64)[pos]
    new = e8r.fwd_ll.to_numpy(np.float64)
    both = np.isfinite(old) & np.isfinite(new)
    rres = frame[frame.part.eq("res")].fwd_ll.to_numpy()
    summary = {"fold": k, "model": str(run / "best.pt"), "model_sha256": sha(run / "best.pt"), "epoch": int(ckpt["epoch"]),
               "residual_rows": int(len(rres)), "residual_bases": int(resid.qidx_base.nunique()),
               "residual_finite_share": float(np.isfinite(rres).mean()),
               "e8_bases": [int(x) for x in e8_bases], "e8_rows": int(len(e8r)),
               "e8_nan_pattern_equal": bool(np.array_equal(np.isfinite(old), np.isfinite(new))),
               "e8_max_abs_diff": float(np.abs(old[both] - new[both]).max()) if both.any() else None,
               "e8_p999_abs_diff": float(np.quantile(np.abs(old[both] - new[both]), 0.999)) if both.any() else None,
               "e8_bit_equal_share": float((old[both] == new[both]).mean()) if both.any() else None,
               "e8_finite_share_new": float(np.isfinite(new).mean()), "e8_finite_share_stored": float(np.isfinite(old).mean()),
               "minutes": round((time.monotonic() - T0) / 60, 1), "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "config.json").write_text(json.dumps({"fold": k, "model": str(run), "res_low": str(RES_LOW), "e8_bases": args.e8_bases,
                                                 "m3": str(HOT0), "arm": "real"}, indent=1))
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
