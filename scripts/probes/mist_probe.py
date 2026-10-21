#!/usr/bin/env python
"""MIST-style formula inputs for the M2 peak transformer, fold-0 probe (registered in docs/experiments.md 2026-10-21 11:21 UTC;
Fable round 29 C; Goldman et al., MIST, Nat. Mach. Intell. 2023).

One variable against the production M2 (runs/m2_20261011T051116Z, arch transformer): the same peak lists (the 64 most intense
peaks above 1% of the base peak), condition vectors, fold-0 training rows (train_m2.fold_rows), dev split, hyperparameters and
training loop (models/fingerprint.train_model); each peak token also gets 31 formula features: log1p of the element counts of its
first annotated sub-formula of the precursor ion (runs/annot_full_20261010T012540Z, 10 ppm / 2 mDa), log1p of the counts of the
matching neutral loss (precursor ion - sub-formula) and an annotated flag (0 and zeros for unannotated peaks and rows). The
training's own dev MRR mixes formulas inside the ±10 ppm windows, where the true formula leaks through the inputs, so it only
selects the epoch. The verdict is same-formula isomer retrieval on fold-0 structures held out completely (no training row in
fold 0 under either role seed): up to two annotated spectra per structure, up to 6,000; candidates = the structure and up to 49
same-formula pool structures; z . logit scores of the M2 fold-0 model and of this model; MRR and top-1, structure bootstrap.

    python scripts/probes/mist_probe.py [--resume runs/mist_<UTC>] [--epochs 20]

Writes runs/mist_<UTC>/fold_0/{best.pt,last.pt,history.json}, runs/probes/mist_probe.md and .parquet.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_m2 as T2  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import read_json  # noqa: E402
from casmi.chem.decompose import LIMITS, SHIFTS  # noqa: E402
from casmi.models import fingerprint as FP  # noqa: E402
from casmi.models.transformer import PeakInputs, PeakTransformer, peak_arrays  # noqa: E402

M2_RUN = "runs/m2_20261011T051116Z"
ANNOT = "runs/annot_full_20261010T012540Z"
N_FORMULA = 31


class MistInputs(PeakInputs):
    """PeakInputs plus per-peak annotation codes [n, k] (packed sub-formula, -1 = none) and precursor ion counts [n, 15]."""

    def __init__(self, mz, intensity, count, precursor, cond, codes, ion, device):
        super().__init__(mz, intensity, count, precursor, cond, device)
        self.codes = torch.as_tensor(codes, device=device)
        self.ion = torch.as_tensor(ion, device=device)

    def inputs(self, rows):
        mz, intensity, count, precursor, cond = super().inputs(rows)
        return mz, intensity, count, precursor, cond, self.codes[rows, :mz.shape[1]], self.ion[rows]


class MistTransformer(PeakTransformer):
    def __init__(self, n_cond, n_out, d_model=256, layers=4, heads=8, hidden=1024, dropout=0.1, n_freq=32):
        super().__init__(n_cond, n_out, d_model, layers, heads, hidden, dropout, n_freq, 0)
        self.peak = nn.Sequential(nn.Linear(4 * n_freq + 1 + N_FORMULA, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.register_buffer("shifts", torch.as_tensor(SHIFTS, dtype=torch.int64), persistent=False)
        self.register_buffer("limits", torch.as_tensor(LIMITS, dtype=torch.int64), persistent=False)

    def forward(self, mz, intensity, count, precursor, cond, codes, ion):
        batch, k = mz.shape
        known = codes >= 0
        counts = ((codes.clamp_min(0).unsqueeze(-1) >> self.shifts) & self.limits).float() * known.unsqueeze(-1)
        loss = (ion.unsqueeze(1).float() - counts).clamp_min(0.0) * known.unsqueeze(-1)
        formula = torch.cat([torch.log1p(counts), torch.log1p(loss), known.float().unsqueeze(-1)], dim=-1)
        with torch.autocast(device_type=mz.device.type, enabled=False):
            mz32, prec32 = mz.float(), precursor.float()
            peak_in = torch.cat([self.fourier(mz32), self.fourier((prec32.unsqueeze(1) - mz32).clamp_min(0.0)),
                                 intensity.float().unsqueeze(-1), formula], dim=-1)
            prec_in = torch.cat([self.fourier(prec32), cond.float()], dim=-1)
        tokens = torch.cat([self.prec(prec_in).unsqueeze(1), self.peak(peak_in)], dim=1)
        padding = torch.arange(k, device=mz.device)[None, :] >= count[:, None]
        mask = torch.cat([torch.zeros((batch, 1), dtype=torch.bool, device=mz.device), padding], dim=1)
        return self.head(self.norm(self.encoder(tokens, src_key_padding_mask=mask)[:, 0]))


_build = FP.build_model


def build_model(n_bins, n_cond, params):
    if params.arch == "mist":
        return MistTransformer(n_cond, FP.N_TARGETS, params.d_model, params.layers, params.heads, params.hidden, params.dropout, params.n_freq)
    return _build(n_bins, n_cond, params)


FP.build_model = build_model   # train_model / load_model look it up at call time


@numba.njit(cache=True, parallel=True)
def _align(rows, peak_start, n_peaks, ann_mz, ann_start, product, m2_mz, m2_count, out):
    """out[row, t] = the first annotation code of the annotated peak whose m/z equals M2's t-th peak of that row."""
    for i in numba.prange(rows.shape[0]):
        r = rows[i]
        a, b = peak_start[i], peak_start[i] + n_peaks[i]
        for t in range(m2_count[r]):
            j = np.searchsorted(ann_mz[a:b], m2_mz[r, t]) + a
            if j < b and ann_mz[j] == m2_mz[r, t] and ann_start[j + 1] > ann_start[j]:
                out[r, t] = product[ann_start[j]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", help="continue this runs/mist_<UTC> (its fold_0/last.pt)")
    parser.add_argument("--epochs", type=int, default=0, help="default: the M2 run's max_epochs")
    parser.add_argument("--eval-max", type=int, default=6000)
    parser.add_argument("--decoys", type=int, default=49)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    m2_cfg = read_json(Path(M2_RUN) / "config.json")
    dirs = {k: Path(v) for k, v in m2_cfg["dirs"].items()}
    binned_dir = Path(m2_cfg["binned_dir"])
    m2_params = FP.TrainParams(**m2_cfg["train_params"])
    params = dataclasses.replace(m2_params, arch="mist", max_epochs=args.epochs or m2_params.max_epochs)
    out = Path(args.resume) if args.resume else paths.new_run_dir("mist")
    print("Run directory:", out, flush=True)
    (out / "config.json").write_text(json.dumps({"m2_run": M2_RUN, "annot": ANNOT, "params": dataclasses.asdict(params)}, indent=1))

    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct_n", "is_test_adduct", "precursor_neutral_mass",
                                                                         "ingest_lib", "instrument_family", "precursor_mz"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "exact_mass", "in_coconut", "formula"])
    pool_bits = torch.as_tensor(FP.unpack_fingerprints(np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy")), device=device)
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    indptr = np.load(binned_dir / "indptr.npy")
    cond = torch.as_tensor(np.load(binned_dir / "cond.npy"), device=device)
    floor = m2_params.peak_floor if m2_params.peak_floor >= 0 else read_json(binned_dir / "manifest.json")["spec"]["params"]["floor"]
    mz, intensity, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                       np.load(dirs["library"] / "offsets.npy"), m2_params.max_peaks, floor)
    ann = pd.read_parquet(Path(ANNOT) / "spectra.parquet")
    with np.load(Path(ANNOT) / "peaks.npz") as z:
        ann_mz, ann_start = z["mz"], z["ann_start"]
    with np.load(Path(ANNOT) / "ann.npz") as z:
        product = z["product"]
    codes = np.full(mz.shape, -1, np.int64)
    _align(ann.row.to_numpy(np.int64), ann.peak_start.to_numpy(np.int64), ann.n_peaks.to_numpy(np.int64), ann_mz, ann_start, product, mz,
           count.astype(np.int64), codes)
    ion = np.zeros((len(meta), 15), np.int16)
    ion[ann.row.to_numpy(np.int64)] = ann[[f"ion_{i}" for i in range(15)]].to_numpy(np.int16)
    annotated = np.zeros(len(meta), bool)
    annotated[ann.row.to_numpy(np.int64)] = True
    used = count > 0
    print(f"annotated rows {annotated.mean():.3f}; M2 peaks with an annotation {(codes >= 0).sum() / max(count[annotated].sum(), 1):.3f} of the "
          f"annotated rows' peaks; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    inputs = MistInputs(mz, intensity, count, meta.precursor_mz.to_numpy(), cond, codes, ion, device)
    del mz, intensity, codes, ann_mz, ann_start, product
    row_target = torch.as_tensor(np.maximum(lib_pool, 0), device=device)
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(indptr) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    dev_rows_flag = T2.dev_components(meta, structures)
    allowed, train_rows = T2.fold_rows(dirs, structures, usable, dev_rows_flag, 0)
    dev = T2.build_dev(meta, allowed & dev_rows_flag, lib_pool, pool, m2_cfg["dev_per_stratum"], seed=T2.DEV_SEED + 0)
    job = out / "fold_0"
    if not (job / "done.json").is_file():
        print(f"training on {len(train_rows):,} spectra; dev {len(dev.rows):,}", flush=True)
        FP.train_model(inputs, cond, row_target, pool_bits, train_rows, dev, pool_bits, params, job, resume=bool(args.resume),
                       log=lambda s: print(s, flush=True))
        (job / "done.json").write_text("{}")

    # verdict: same-formula isomers of completely held-out fold-0 structures
    allowed_struct = np.zeros(len(pool), bool)
    allowed_struct[lib_pool[allowed & (lib_pool >= 0)]] = True
    cand_rows = np.flatnonzero(usable & ~allowed & annotated & used & (lib_pool >= 0) & ~allowed_struct[np.maximum(lib_pool, 0)])
    rng = np.random.default_rng(0)
    rows_df = pd.DataFrame({"row": cand_rows, "pid": lib_pool[cand_rows]}).sample(frac=1.0, random_state=0)
    rows_df = rows_df.groupby("pid").head(2)
    formula = pool.formula.to_numpy()
    by_formula = pd.Series(np.arange(len(pool))).groupby(formula).apply(np.asarray).to_dict()
    eval_rows, owner, cands, answers = [], [], [], []
    for r, pid in zip(rows_df.row, rows_df.pid):
        same = by_formula.get(formula[pid], np.empty(0, np.int64))
        same = same[same != pid]
        if not len(same):
            continue
        same = rng.choice(same, min(args.decoys, len(same)), replace=False)
        k = len(eval_rows)
        eval_rows.append(r)
        ids = np.concatenate([[pid], same])
        cands.append(ids)
        owner.append(np.full(len(ids), k))
        answers.append(pid)
        if len(eval_rows) >= args.eval_max:
            break
    eval_rows = np.asarray(eval_rows, np.int64)
    owner, cands = np.concatenate(owner), np.concatenate(cands)
    print(f"verdict set: {len(eval_rows):,} spectra of {len(set(answers)):,} held-out structures, {len(cands):,} candidates", flush=True)
    m2_inputs = PeakInputs(inputs.mz.cpu().numpy(), inputs.intensity.cpu().numpy(), inputs.count.cpu().numpy(), meta.precursor_mz.to_numpy(), cond, device)
    results = {}
    for name, model, src in (("M2", FP.load_model(Path(M2_RUN) / "fold_0" / "best.pt", 0, cond.shape[1], m2_params, device), m2_inputs),
                             ("MIST", FP.load_model(job / "best.pt", 0, cond.shape[1], params, device), inputs)):
        logits = FP.predict_logits(model, src, cond, eval_rows, batch_size=2048)
        s = FP.score_candidates(logits, owner, cands, pool_bits).cpu().numpy()
        frame = pd.DataFrame({"q": owner, "s": s, "a": cands == np.repeat(np.asarray(answers), np.bincount(owner))})
        mine = frame[frame.a].set_index("q").s
        rank = 1 + frame.assign(m=mine.reindex(frame.q).to_numpy()).query("s > m").groupby("q").size().reindex(range(len(eval_rows))).fillna(0).to_numpy()
        results[name] = rank
        del model
    table = pd.DataFrame({"row": eval_rows, "pid": answers, "rank_m2": results["M2"], "rank_mist": results["MIST"]})
    table.to_parquet(paths.repo_root() / "runs" / "probes" / "mist_probe.parquet", index=False)
    rr = {k: 1.0 / table[f"rank_{k}"].to_numpy() for k in ("m2", "mist")}
    d = rr["mist"] - rr["m2"]
    codes_s, inv = np.unique(table.pid.to_numpy(), return_inverse=True)
    num, den = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    boots = []
    for _ in range(2000):
        c = np.bincount(rng.integers(0, len(codes_s), len(codes_s)), minlength=len(codes_s))
        boots.append((c * num).sum() / (c * den).sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    hist = json.loads((job / "history.json").read_text())
    lines = [f"# MIST-style formula inputs vs M2, fold 0 ({out})", "",
             f"Same-formula isomer retrieval on {len(table):,} spectra of {len(codes_s):,} completely held-out fold-0 structures "
             f"(true structure + up to {args.decoys} same-formula pool structures; median candidates {np.median(np.bincount(owner)):.0f}).", "",
             "| model | MRR | top-1 |", "|---|---|---|",
             f"| M2 (fold 0 best.pt) | {rr['m2'].mean():.4f} | {(table.rank_m2 == 1).mean():.4f} |",
             f"| MIST-style (best.pt) | {rr['mist'].mean():.4f} | {(table.rank_mist == 1).mean():.4f} |", "",
             f"Difference in MRR: {d.mean():+.4f} ({lo:+.4f}..{hi:+.4f}, structure bootstrap). Training dev (formula-mixed windows, epoch selection only): "
             f"best selection {max(h['selection'] for h in hist):.4f} at epoch {max(hist, key=lambda h: h['selection'])['epoch']} of {len(hist)}."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "mist_probe.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
