#!/usr/bin/env python
"""Train the forward model (models/forward.py, GrAFF-MS formulation, MLP encoder) for one CV fold or final.

    python scripts/train_forward.py --annot runs/annot_full_<UTC> --fold 0            # probe model of fold 0
    python scripts/train_forward.py --annot runs/annot_full_<UTC> --fold 0 --max-steps 200   # smoke test
    python scripts/train_forward.py --init runs/fwd_<UTC> --rank-weight 1 --lr 1e-4 --epochs 3 --batch-size 256   # ranking fine-tune

Training rows: annotated library spectra (scripts/annotate_library.py: monomer adducts, high-resolution
instruments) whose structure is in the pool, with at least --min-explained of the kept intensity carrying a
formula, usable in the fold under both role seeds (cv.design.library_mask, as train_m2.py) and outside the
dev components (train_m2.dev_components); the dev rows of those components (same mask) choose the epoch.
--fold -1 trains on all usable rows (submission). The vocabulary (top --k product-ion and neutral-loss
formulas by summed peak intensity) is built from the training rows only.

Ranking fine-tune (--init with --rank-weight > 0; the contrastive fine-tuning of ICEBERG, bioRxiv 2025.05.28.656653,
which with its other changes raised NIST'20 top-1 retrieval from 25% to 40%): start from a trained run (its weights,
vocabulary, data settings and fold) and add to each training spectrum's NLL a softmax cross entropy over its structure
and --decoys same-formula pool isomers, each scored by the peak-marginal log-likelihood of the spectrum under that
candidate's prediction (same formula, so the same annotated vocabulary entries) divided by --tau. Decoys come from the
whole pool, as the final model would draw them (a decoy contributes its structure, never its spectra). The epoch is
then chosen by the dev MRR of each dev spectrum's structure among up to --dev-decoys fixed same-formula pool isomers
(ties count half).

Outputs runs/fwd_<UTC>/: best.pt, last.pt (every epoch; --resume continues it), vocab.npz, history.json, config.json.

TUNE-1206 wave 2 (branch tune1206w2; registration runs/probes/tune1206/registration.md): --sched constant (the 1,000-step warm-up,
then --lr), --struct-cap N (draws by min(1, N / n) with n = the training spectra of the same (structure, library)), --struct-power p
(draws by n^-p with n = the structure's training spectra over all libraries), --pin-lib-shares (--lib-shares with this fold's own
spectrum shares), --encoder-dropout / --head-dropout (gnn: one part's Dropout p), --all-structures (--fold -1 without a dev set),
--check-setup (CPU: the setup's evidence, no training). At their defaults the trainer is regaudit's 9d509591 (same rows, sampler,
model, optimizer, schedule and loop; config.json gains the new keys at their defaults).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.chem.decompose import pack
from casmi.cv.design import library_mask
from casmi.utils import stable_hash
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import (ForwardFragGNN, ForwardGNN, ForwardMLP, Vocabulary, masked_log_softmax, match_peaks, matched_cosine,
                                  peak_marginal_ll, peak_marginal_nll, valid_entries)
from train_m2 import dev_components

M1_RUN = "runs/m1_20261008T190411Z"
M2_RUN = "runs/m2_20261009T031250Z"   # for the binned asset's condition vectors (cond.npy), shared by all M2 runs


def ragged(starts, counts, device):
    """Flat indices of the ranges [start, start + count) and the position of each range they come from."""
    owner = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
    offsets = torch.cumsum(counts, 0) - counts
    return starts[owner] + (torch.arange(int(counts.sum()), device=device) - offsets[owner]), owner


class Batches:
    """GPU-side annotated spectra: per spectrum its peaks, per peak its vocabulary entries."""

    def __init__(self, spec, peaks, ann_p, ann_l, device):
        self.device = device
        self.peak_start = torch.as_tensor(spec.peak_start.to_numpy(), device=device)
        self.n_peaks = torch.as_tensor(spec.n_peaks.to_numpy(), device=device)
        self.weight = torch.as_tensor(peaks["intensity"], device=device)
        self.ann_start = torch.as_tensor(peaks["ann_start"], device=device)
        self.ann_p = torch.as_tensor(ann_p, device=device)
        self.ann_l = torch.as_tensor(ann_l, device=device)
        self.mz = torch.as_tensor(peaks["mz"], device=device)

    def targets(self, b):
        """(entry sample, entry vocab, entry peak, peak weight) for spectrum positions b (peaks without a vocabulary
        entry dropped; weights renormalized per spectrum)."""
        peak_ids, sample_of_peak = ragged(self.peak_start[b], self.n_peaks[b], self.device)
        a0 = self.ann_start[peak_ids]
        ann_ids, peak_of_ann = ragged(a0, self.ann_start[peak_ids + 1] - a0, self.device)
        vocab = torch.cat([self.ann_p[ann_ids], self.ann_l[ann_ids]])
        peak = torch.cat([peak_of_ann, peak_of_ann])
        keep = vocab >= 0
        vocab, peak = vocab[keep], peak[keep]
        has = torch.zeros(len(peak_ids), dtype=torch.bool, device=self.device)
        has[peak] = True
        new = torch.cumsum(has.long(), 0) - 1
        weight = self.weight[peak_ids][has]
        sample = sample_of_peak[has]
        total = torch.zeros(len(b), device=self.device).index_add_(0, sample, weight)
        weight = weight / total[sample].clamp_min(1e-12)
        return sample_of_peak[peak], vocab.long(), new[peak], weight


def isomer_sampler(formula, device):
    """sample(ids, k, generator=None) -> ([n, k] pool ids, [n, k] valid): k draws with replacement among each pool
    structure's same-formula pool structures (itself excluded); repeats and structures without isomers are invalid."""
    formula = np.array([f if isinstance(f, str) and f else f"?{i}" for i, f in enumerate(formula)], dtype=object)
    _, inv = np.unique(formula.astype(str), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    size = np.bincount(inv)
    start = np.concatenate(([0], np.cumsum(size)[:-1]))
    position = np.empty(len(inv), np.int64)
    position[order] = np.arange(len(inv)) - start[inv[order]]
    order_t, start_t, size_t, position_t = (torch.as_tensor(a, device=device) for a in (order, start[inv], size[inv], position))

    def sample(ids, k, generator=None):
        n_iso = size_t[ids] - 1
        r = (torch.rand((len(ids), k), device=device, generator=generator) * n_iso[:, None].clamp_min(1)).long()
        r = r + (r >= position_t[ids][:, None]).long()
        picked = order_t[start_t[ids][:, None] + torch.minimum(r, n_iso[:, None])]
        valid = (n_iso > 0)[:, None].expand(-1, k).clone()
        for j in range(1, k):
            valid[:, j] &= ~(picked[:, j:j + 1] == picked[:, :j]).any(dim=1)
        return picked, valid
    return sample


def candidate_ll(logp, targets, n, m):
    """[n, m] peak-marginal log-likelihood of n spectra (targets: Batches.targets) under m candidate predictions each,
    logp [m * n, K] in candidate-major blocks of n rows."""
    es, ev, ep, w = targets
    rep = torch.arange(m, device=logp.device)[:, None]
    return peak_marginal_ll(logp, (es[None] + rep * n).reshape(-1), ev.repeat(m), (ep[None] + rep * len(w)).reshape(-1),
                            w.repeat(m)).view(m, n).T


def structure_weights(struct, lib, cap, power):
    """TUNE-1206 sampling weight of each training spectrum: cap > 0: min(1, cap / n), n = the training spectra of the same
    (structure, library) (MS2); else n^-power, n = the training spectra of the structure over all libraries (MS3: power 1)."""
    if cap > 0:
        n = pd.DataFrame({"s": struct, "lib": lib}).groupby(["s", "lib"]).s.transform("size").to_numpy(np.float64)
        return np.minimum(1.0, cap / n)
    _, inv, cnt = np.unique(struct, return_inverse=True, return_counts=True)
    return cnt[inv].astype(np.float64) ** -power


def sampling_evidence(w, struct, lib, args):
    """What a sampler does (printed as evidence): library shares of the draws, Kish effective number of structures (1 / sum of the
    squared structure probabilities) against uniform spectrum sampling, the weight range and, for --struct-cap, the capped rows."""
    p = w / w.sum()
    ps = pd.Series(p).groupby(struct).sum().to_numpy()
    _, cnt = np.unique(struct, return_counts=True)
    ev = {"rows": int(len(w)), "structures": int(len(cnt)),
          "shares": {k: round(float(v), 6) for k, v in pd.Series(p).groupby(lib).sum().sort_values(ascending=False).items()},
          "spectrum_shares": {k: round(float(v), 6) for k, v in pd.Series(lib).value_counts(normalize=True).items()},
          "kish_structures": round(float(1.0 / np.sum(ps ** 2)), 1),
          "kish_structures_uniform": round(float(cnt.sum() ** 2 / np.sum(cnt.astype(np.float64) ** 2)), 1),
          "weight_min_max": [float(w.min()), float(w.max())]}
    if args.struct_cap > 0:
        ev.update({"cap": args.struct_cap, "capped_rows_share": round(float(np.mean(w < 1.0)), 6), "sum_w": round(float(w.sum()), 1)})
    if args.struct_power > 0:
        ev["power"] = args.struct_power
    return ev


def dropout_map(model):
    """{top-level part: {p: number of Dropout modules}}."""
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            d = out.setdefault(name.split(".")[0], {})
            d[str(module.p)] = d.get(str(module.p), 0) + 1
    return out


def state_sha(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_setup_record(out, args, model, opt, sched, ema, total, steps_per_epoch, train_idx, dev_idx, rows, lib_pool, meta, w, sample_w,
                       lib_shares):
    """--check-setup: out/check_setup.json (the run's setup as the training loop would use it) and out/check_rows.npz (training rows,
    their structures and libraries, the dev rows, the sampling probabilities as the GPU would get them)."""
    lam = sched.lr_lambdas[0]
    lam_all = np.array([lam(s) for s in range(total + 1)], np.float64)
    initial = [g["initial_lr"] for g in opt.param_groups]
    steps = sorted({0, 999, 1000, steps_per_epoch, total // 2, total - 1, total})
    probs = sample_w.numpy() if sample_w is not None else None
    lib = meta.ingest_lib.to_numpy()[rows[train_idx]].astype(str)
    rec = {"args": vars(args), "train_rows": int(len(train_idx)), "train_structures": int(len(np.unique(lib_pool[rows[train_idx]]))),
           "dev_rows": int(len(dev_idx)), "train_rows_sha256": hashlib.sha256(np.ascontiguousarray(rows[train_idx]).tobytes()).hexdigest(),
           "dev_rows_sha256": hashlib.sha256(np.ascontiguousarray(rows[dev_idx]).tobytes()).hexdigest(),
           "steps_per_epoch": int(steps_per_epoch), "total_steps": int(total), "sched": args.sched,
           "lr_at_step": {str(s): [b * lam(s) for b in initial] for s in steps}, "lambda_all_sha256": hashlib.sha256(lam_all.tobytes()).hexdigest(),
           "optimizer": [{"lr": g["lr"], "initial_lr": g["initial_lr"], "weight_decay": g["weight_decay"],
                          "n_params": int(sum(p.numel() for p in g["params"]))} for g in opt.param_groups],
           "ema_decay": (args.ema_decay if ema is not None else None),
           "model": {"class": type(model).__name__, "parameters": int(sum(p.numel() for p in model.parameters())),
                     "state_sha256": state_sha(model.state_dict()), "training_mode": bool(model.training)},
           "dropout": dropout_map(model), "lib_shares_used": lib_shares,
           "sampler": ("uniform permutation (default)" if sample_w is None else
                       dict(sampling_evidence(w, lib_pool[rows[train_idx]], lib, args),
                            probs_float32_sha256=hashlib.sha256(np.ascontiguousarray(probs).tobytes()).hexdigest()))}
    np.savez(out / "check_rows.npz", rows=rows[train_idx], struct=lib_pool[rows[train_idx]], lib=lib, dev_rows=rows[dev_idx],
             probs=(probs if probs is not None else np.zeros(0, np.float32)), lambda_all=lam_all)
    (out / "check_setup.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print("CHECK_SETUP", json.dumps({k: rec[k] for k in ("train_rows", "train_structures", "dev_rows", "total_steps", "sched", "dropout",
                                                         "ema_decay", "lib_shares_used")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annot")
    parser.add_argument("--m1-run", default=M1_RUN, help="M1 run whose CV design (stage1.json dirs) defines the fold masks")
    parser.add_argument("--m2-run", default=M2_RUN, help="M2 run whose config.json names the binned features (their cond.npy: the "
                        "spectra's condition vectors); the default is the published final M2 run")
    parser.add_argument("--fold", type=int, default=0, help="CV fold whose structures are held out; -1 = final")
    parser.add_argument("--k", type=int, default=30000)
    parser.add_argument("--encoder", choices=("mlp", "gnn", "gnnfrag"), default="mlp", help="structure encoder: ECFP4 + MACCS bits or a graph network")
    parser.add_argument("--dim", type=int, default=384, help="gnn: node / embedding width")
    parser.add_argument("--gnn-layers", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (1e-4 = the long-standing default)")
    parser.add_argument("--wd-matrix-only", action="store_true", help="apply --weight-decay to weight matrices only (ndim >= 2), "
                        "not to biases or LayerNorm weights (the plain encoders' optimizer; off = the long-standing all-parameter decay)")
    parser.add_argument("--input-dropout", type=float, default=0.0, help="mlp encoder: during training only, clear each set "
                        "structure bit with this probability, without rescaling (0 = off, the long-standing default)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="also keep an exponential moving average of the weights "
                        "(per optimizer step) and save it as ema.pt after every epoch (0 = off); best.pt is unchanged")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--min-explained", type=float, default=0.5)
    parser.add_argument("--min-vocab-share", type=float, default=0.3, help="training spectra need this share of intensity in vocabulary peaks")
    parser.add_argument("--dev-max", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--init", help="fine-tune this forward run (its weights, vocabulary, data settings and fold)")
    parser.add_argument("--rank-weight", type=float, default=0.0, help="weight of the isomer ranking loss (0 = off)")
    parser.add_argument("--decoys", type=int, default=7, help="same-formula pool isomers per training spectrum")
    parser.add_argument("--tau", type=float, default=1.0, help="temperature of the ranking softmax over log-likelihoods")
    parser.add_argument("--dev-decoys", type=int, default=49)
    parser.add_argument("--resume", help="continue runs/fwd_<UTC> from its last.pt (its saved settings)")
    parser.add_argument("--stage2-only", action="store_true", help="with --init of a run trained with --stage2-share: fine-tune on "
                        "the spectra of the structures that run left out (the ranking stage of the two-stage scheme)")
    parser.add_argument("--standardize", action="store_true", help="ranking loss on the candidates' log-likelihoods standardised "
                        "within each spectrum's candidate set (they differ by 1-10 nats: the softmax at tau 1 saturates)")
    parser.add_argument("--stage2-share", type=float, default=0.0, help="two-stage fine-tuning: this share "
                        "of the training structures (by a stable hash of the pool id) stays out of the generative stage, so that "
                        "the ranking stage can fine-tune on structures the model has not memorised")
    parser.add_argument("--save-epochs", action="store_true", help="also keep every epoch's weights (epoch_<k>.pt, half precision)")
    parser.add_argument("--lib-shares", default="", help="sample training spectra with replacement by w = w_lib * n_structure^-0.5 so "
                        "that libraries get these shares, e.g. enveda-180=0.40,pluskal_ms2=0.11,rest=0.49 (rest: the other libraries)")
    parser.add_argument("--frag", action="store_true",
                        help="gnn encoder plus the fragment route (models/forward.ForwardFragGNN); with --init from a gnn run")
    parser.add_argument("--route-lr-mult", type=float, default=0.3, help="--frag: learning-rate factor of the fragment route")
    parser.add_argument("--freeze-base", action="store_true",
                        help="--frag with --init: train the fragment route only (graph encoder and formula head fixed)")
    parser.add_argument("--seed", type=int, default=None, help="torch / numpy seed of a further seed run (2026-10-21, forward-model "
                        "seed averaging for the final fusion); default unseeded, as the production runs")
    # TUNE-1206 wave 2 (branch tune1206w2; registration runs/probes/tune1206/registration.md section 1): at their defaults the trainer
    # is regaudit's 9d509591 unchanged
    parser.add_argument("--sched", choices=("cosine", "constant"), default="cosine", help="learning rate after the 1,000-step linear "
                        "warm-up: cosine to 0 over the run (the long-standing default) or constant at --lr")
    parser.add_argument("--struct-cap", type=int, default=0, help="sample training spectra with replacement by w = min(1, N / n), n = the "
                        "training spectra of the same (structure, library); 0 = off")
    parser.add_argument("--struct-power", type=float, default=0.0, help="sample training spectra with replacement by w = n^-p, n = the "
                        "training spectra of the structure over all libraries; 0 = off")
    parser.add_argument("--pin-lib-shares", action="store_true", help="--lib-shares with this fold's own training-spectrum share of every "
                        "library (5 decimals), computed from the training rows (structure-balanced n^-0.5 inside the libraries)")
    parser.add_argument("--encoder-dropout", type=float, default=None, help="gnn: p of the graph encoder's Dropout modules only "
                        "(default: --dropout)")
    parser.add_argument("--head-dropout", type=float, default=None, help="gnn: p of the head MLP's Dropout modules only (default: --dropout)")
    parser.add_argument("--all-structures", action="store_true", help="with --fold -1: the dev components train too (no dev set and no "
                        "dev evaluation; best.pt = the weights of every epoch); the vocabulary is still built from the non-dev rows")
    parser.add_argument("--check-setup", action="store_true", help="CPU check: build the training rows, the sampler, the model, the "
                        "optimizer and the schedule, write check_setup.json / check_rows.npz to the run directory, exit before any training")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cpu" if args.check_setup else "cuda")
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        for key in vars(args):
            if key != "resume" and key in saved:
                setattr(args, key, saved[key])
    else:
        if args.init:
            base = read_json(Path(args.init) / "config.json")
            for key in ("annot", "fold", "k", "encoder", "dim", "gnn_layers", "hidden", "layers", "dropout", "min_explained",
                        "min_vocab_share", "dev_max"):
                setattr(args, key, base[key])
            args.m1_run = base.get("m1_run", M1_RUN)
        if args.frag:
            if args.encoder not in ("gnn", "gnnfrag"):
                parser.error("--frag needs a gnn encoder")
            args.encoder = "gnnfrag"
        samplers = [name for name, on in (("--lib-shares", bool(args.lib_shares)), ("--pin-lib-shares", args.pin_lib_shares),
                                          ("--struct-cap", args.struct_cap != 0), ("--struct-power", args.struct_power != 0)) if on]
        if len(samplers) > 1:
            parser.error(f"one sampler at a time: {', '.join(samplers)}")
        if args.struct_cap < 0 or args.struct_power < 0:
            parser.error("--struct-cap and --struct-power must be >= 0")
        for name in ("encoder_dropout", "head_dropout"):
            p = getattr(args, name)
            if p is not None and (args.encoder not in ("gnn", "gnnfrag") or not 0.0 <= p < 1.0):
                parser.error(f"--{name.replace('_', '-')} needs a gnn encoder and 0 <= p < 1")
        if args.all_structures and (args.fold != -1 or args.rank_weight > 0 or args.stage2_share > 0 or args.stage2_only):
            parser.error("--all-structures needs --fold -1 (final) and no ranking or two-stage fine-tuning")
        if not args.annot:
            parser.error("--annot is required (or --init / --resume)")
        out = paths.new_run_dir("fwd")
    print("Run directory:", out, flush=True)
    rank = args.rank_weight > 0
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    m2_config = read_json(Path(args.m2_run) / "config.json")
    if not args.resume:
        write_json_atomic(out / "config.json", {**vars(args), "binned_dir": m2_config["binned_dir"], **run_cv.git_state()})
    annot = Path(args.annot)
    spec = pd.read_parquet(annot / "spectra.parquet")
    peaks = dict(np.load(annot / "peaks.npz"))
    product = np.load(annot / "ann.npz")["product"]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    allowed = np.ones(len(meta), bool)
    if args.fold >= 0:
        for seed in (0, 1):
            keep, _ = library_mask(meta, structures, args.fold, seed)
            allowed &= keep
    dev_flag = dev_components(meta, structures)
    rows = spec.row.to_numpy()
    ion = spec[[f"ion_{j}" for j in range(15)]].to_numpy(np.int64)
    ion_code = pack(ion)
    usable = allowed[rows] & (lib_pool[rows] >= 0) & (spec.explained.to_numpy() >= args.min_explained) & (ion_code >= 0)
    spec_of_ann = np.repeat(np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy()), np.diff(peaks["ann_start"]))
    train_spec = usable & ~dev_flag[rows]
    stage_share = (read_json(Path(args.init) / "config.json").get("stage2_share", 0.0) if args.stage2_only else args.stage2_share)
    if args.stage2_only and not stage_share:
        raise SystemExit("--stage2-only needs --init of a run trained with --stage2-share")
    if stage_share > 0:
        structure = lib_pool[rows]
        ids = np.unique(structure[train_spec])
        held = ids[[stable_hash(f"stage2|{i}", 20261013) % 10000 < stage_share * 10000 for i in ids]]
        train_spec &= np.isin(structure, held) if args.stage2_only else ~np.isin(structure, held)
        print(f"Stage 2 structures: {len(held):,} of {len(ids):,} training structures; this run trains "
              f"{'on them only' if args.stage2_only else 'without them (generative stage)'}", flush=True)
    in_train = train_spec[spec_of_ann]
    weight = peaks["intensity"][np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))]
    loss_codes = ion_code[spec_of_ann] - product
    if args.init:
        v = np.load(Path(args.init) / "vocab.npz")
        vocab = Vocabulary(v["product"], v["loss"])
    else:
        vocab = Vocabulary.build(product[in_train], loss_codes[in_train], weight[in_train], args.k)
    ann_p = vocab.index(product, 0).astype(np.int32)
    ann_l = vocab.index(loss_codes, 1).astype(np.int32)
    whole = (product == ion_code[spec_of_ann]) | (ion_code[spec_of_ann] < 0)   # the precursor itself (precursor m/z off) or an unpackable ion
    ann_p[whole], ann_l[whole] = -1, -1
    np.savez(out / "vocab.npz", product=vocab.product, loss=vocab.loss)
    # share of each spectrum's intensity in peaks with a vocabulary entry
    peak_has = np.zeros(len(peaks["intensity"]), bool)
    peak_of_ann = np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))
    peak_has[peak_of_ann[(ann_p >= 0) | (ann_l >= 0)]] = True
    spec_of_peak = np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy())
    share = np.bincount(spec_of_peak, weights=peaks["intensity"] * peak_has, minlength=len(spec))
    ok = share >= args.min_vocab_share
    train_idx = np.flatnonzero(train_spec & ok)
    dev_idx = np.flatnonzero(usable & dev_flag[rows] & ok)
    rng = np.random.default_rng(0)
    dev_idx = np.sort(rng.permutation(dev_idx)[:args.dev_max])
    if args.all_structures:   # final on every usable row: the dev components' rows train too (the vocabulary stays the non-dev one)
        train_idx = np.flatnonzero((train_spec | (usable & dev_flag[rows])) & ok)
        dev_idx = dev_idx[:0]
    print(f"{len(spec):,} annotated spectra; train {len(train_idx):,} ({len(np.unique(lib_pool[rows[train_idx]])):,} structures), "
          f"dev {len(dev_idx):,}; vocabulary {vocab.n_product:,} products + {len(vocab.loss):,} losses; vocabulary share of "
          f"intensity: train mean {share[train_idx].mean():.3f}", flush=True)
    del product, loss_codes, spec_of_ann, weight, peak_of_ann

    if args.encoder == "mlp":
        ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy")
        maccs = np.load(dirs["pool"] / "maccs167.npy")
        pool_bits = torch.as_tensor(unpack_fingerprints(ecfp, maccs), device=device)
        del ecfp, maccs
    elif not args.check_setup:   # graphs of the structures the training and dev rows use (all pool structures for decoys), by a compact id
        from casmi.chem.structures import limit_child_threads
        from casmi.models.graph import GraphStore, featurize
        import concurrent.futures, multiprocessing
        t_graph = time.monotonic()
        if rank:   # scripts/build_pool_graphs.py
            import pickle
            with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:
                graphs = pickle.load(handle)
            used_pool = np.arange(len(pool))
        else:
            used_pool = np.unique(lib_pool[rows[np.concatenate([train_idx, dev_idx])]])
            limit_child_threads()
            with concurrent.futures.ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as ex:
                graphs = list(ex.map(featurize, pool.output_smiles.to_numpy()[used_pool].tolist(), chunksize=2000))
        store = GraphStore(graphs, device)
        compact = np.full(len(pool), -1, np.int64)
        compact[used_pool] = np.arange(len(used_pool))
        struct_index = torch.as_tensor(compact, device=device)
        print(f"Graphs of {len(used_pool):,} structures in {time.monotonic() - t_graph:.0f} s "
              f"({sum(g is None for g in graphs)} unparseable)", flush=True)
        del graphs
        if args.encoder == "gnnfrag":   # fragment sets of the same structures, in the same compact order
            from casmi.chem.fragments import fragment_sets
            from casmi.models.graph import FragmentStore
            import hashlib
            t_frag = time.monotonic()
            # one cache for every library structure of the pool (all folds and the final model take subsets of it)
            library = np.unique(np.r_[lib_pool[lib_pool >= 0], used_pool])
            cache = (paths.repo_root() / "artifacts" / "fragment_sets"
                     / f"{dirs['pool'].name}_{hashlib.sha256(library.astype(np.int64).tobytes()).hexdigest()[:16]}.npz")
            if cache.is_file():
                z = np.load(cache)
                flat = (z["n_frag"], z["sizes"], z["atoms"], z["counts"])
            else:
                limit_child_threads()
                with concurrent.futures.ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as ex:
                    flat = FragmentStore.flatten(list(ex.map(fragment_sets, pool.output_smiles.to_numpy()[library].tolist(),
                                                             chunksize=2000)))
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache.with_suffix(".tmp.npz"), n_frag=flat[0], sizes=flat[1], atoms=flat[2], counts=flat[3])
                cache.with_suffix(".tmp.npz").rename(cache)
            flat = FragmentStore.subset(flat, np.searchsorted(library, used_pool))
            fstore = FragmentStore(None, device, flat=flat)
            print(f"Fragments of {len(used_pool):,} structures in {time.monotonic() - t_frag:.0f} s: {len(flat[1]):,} pieces "
                  f"(median {float(np.median(flat[0])):.0f} per structure; cache {cache.name})", flush=True)
            del flat
    cond_all = torch.as_tensor(np.load(Path(m2_config["binned_dir"]) / "cond.npy"), device=device).float()
    spec_pool = torch.as_tensor(lib_pool[rows], device=device)
    spec_row = torch.as_tensor(rows, device=device)
    spec_ion = torch.as_tensor(ion, device=device)
    spec_z = torch.as_tensor(spec.z.to_numpy().astype(np.int64), device=device)
    data = Batches(spec, peaks, ann_p, ann_l, device)
    v_counts, v_masses, v_loss = vocab.tensors(device)
    v_counts = v_counts.long()
    n_extra = ion.shape[1] + cond_all.shape[1]
    if args.encoder == "mlp":
        n_in = pool_bits.shape[1] + n_extra
        model = ForwardMLP(n_in, len(vocab), args.hidden, args.layers, args.dropout).to(device)
        meta_ckpt = {"encoder": "mlp", "n_in": n_in}
    elif args.encoder == "gnnfrag":
        model = ForwardFragGNN(n_extra, len(vocab), args.dim, args.gnn_layers, args.hidden, args.layers, args.dropout).to(device)
        model.set_vocab(vocab)
        meta_ckpt = {"encoder": "gnnfrag", "n_extra": n_extra, "dim": args.dim, "gnn_layers": args.gnn_layers, "frag_dim": 128,
                     "frag_hidden": 512}
    else:
        model = ForwardGNN(n_extra, len(vocab), args.dim, args.gnn_layers, args.hidden, args.layers, args.dropout).to(device)
        meta_ckpt = {"encoder": "gnn", "n_extra": n_extra, "dim": args.dim, "gnn_layers": args.gnn_layers}
    if args.init:
        state = torch.load(Path(args.init) / "best.pt", map_location=device, weights_only=False)["model"]
        if args.encoder == "gnnfrag" and not any(k.startswith("frag_mlp.") for k in state):   # a gnn run: the route starts fresh
            missing, unexpected = model.load_state_dict(state, strict=False)
            assert not unexpected and all(not k.startswith(("encoder.", "mlp.")) for k in missing), (missing, unexpected)
        else:
            model.load_state_dict(state)
    for part, p in (("encoder", args.encoder_dropout), ("mlp", args.head_dropout)):   # TUNE-1206 GC4: one part's dropout p only
        if p is not None:
            for module in getattr(model, part).modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = p
    if args.encoder_dropout is not None or args.head_dropout is not None:
        print("dropout p:", json.dumps(dropout_map(model)), flush=True)
    if args.encoder == "gnnfrag" and args.init and args.freeze_base:   # the route learns on top of the fixed gnn model
        route = {id(p) for p in model.route_parameters()}
        for p in model.parameters():
            p.requires_grad_(id(p) in route)
        # the fixed part runs without dropout, as at test time: its dropout noise left the route's gradients so noisy that
        # Adam random-walked away from the gnn model (training NLL 2.507 -> 2.529 -> 2.559 per 1,000 steps at lr 1e-4)
        base_train = model.train

        def train_route_only(mode=True):
            base_train(mode)
            model.encoder.eval()
            model.mlp.eval()
            return model
        model.train = train_route_only
        model.train()
        opt = torch.optim.AdamW(model.route_parameters(), lr=args.lr * args.route_lr_mult, weight_decay=args.weight_decay)
    elif args.encoder == "gnnfrag":   # trained with the encoder (from a gnn run or from scratch); the route at its own rate
        route = {id(p) for p in model.route_parameters()}
        opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in route]},
                                 {"params": model.route_parameters(), "lr": args.lr * args.route_lr_mult}], lr=args.lr, weight_decay=args.weight_decay)
    elif args.wd_matrix_only:
        opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": args.weight_decay},
                                 {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema_decay))
           if args.ema_decay > 0 else None)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    total = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    if args.sched == "constant":   # TUNE-1206 MC / GC2: the same warm-up, then --lr to the end (read with the EMA)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    print(f"Model {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters; GPU memory "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB; loaded in {time.monotonic() - started:.0f} s", flush=True)

    def logits_of(b, ids=None):
        """Logits of spectra b for their own structures, or for pool structures ids (m blocks of len(b), block j for
        the spectra b in order)."""
        ids = spec_pool[b] if ids is None else ids
        m = len(ids) // len(b)
        if args.encoder == "mlp":
            structs = pool_bits[ids].float()
            if args.input_dropout > 0 and model.training:
                structs = structs * (torch.rand_like(structs) >= args.input_dropout).to(structs.dtype)
        elif args.encoder == "gnnfrag":
            structs = (store, fstore, struct_index[ids])
        else:
            structs = (store, struct_index[ids])
        return model.head_logits(model.embed(structs), spec_ion[b].repeat(m, 1), cond_all[spec_row[b]].repeat(m, 1),
                                 z=spec_z[b].repeat(m))

    sample = isomer_sampler(pool.formula.to_numpy(), device) if rank else None
    if rank:
        dev_t = torch.as_tensor(dev_idx, device=device)
        dev_dec, dev_ok = sample(spec_pool[dev_t], args.dev_decoys, torch.Generator(device=device).manual_seed(12345))
        print(f"dev spectra with same-formula pool isomers: {int(dev_ok.any(dim=1).sum()):,}/{len(dev_idx):,}, "
              f"median isomers used {float(dev_ok.sum(dim=1).float().median()):.0f}", flush=True)

    def candidates(b, dec, ok):
        """Pool ids [own structures, decoy slot 1, ...] and [n, 1 + k] slot validity (invalid slots repeat the own)."""
        pos = spec_pool[b]
        dec = torch.where(ok, dec, pos[:, None])
        valid = torch.cat([torch.ones((len(b), 1), dtype=torch.bool, device=device), ok], dim=1)
        return torch.cat([pos, dec.T.reshape(-1)]), valid

    @torch.no_grad()
    def evaluate_rank():
        """Dev MRR@25 of the own structure among the fixed same-formula isomers (spectra that have any)."""
        model.eval()
        keep = torch.nonzero(dev_ok.any(dim=1)).squeeze(1)
        rr = []
        for s in range(0, len(keep), 32):
            j = keep[s:s + 32]
            b = dev_t[j]
            ids, valid_slot = candidates(b, dev_dec[j], dev_ok[j])
            m = valid_slot.shape[1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = logits_of(b, ids)
            logp = masked_log_softmax(logits, valid_entries(v_counts, v_loss, spec_ion[b]).repeat(m, 1))
            ll = candidate_ll(logp, data.targets(b), len(b), m)
            own, other = ll[:, :1], ll[:, 1:]
            ok = valid_slot[:, 1:]
            r = 1 + ((other > own) & ok).sum(dim=1) + 0.5 * ((other == own) & ok).sum(dim=1)
            rr.append(torch.where(r <= 25, 1.0 / r, torch.zeros_like(r)))
        model.train()
        return float(torch.cat(rr).mean()) if rr else 0.0

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        nll, cos, n = 0.0, 0.0, 0
        for s in range(0, len(idx), 512):
            b = torch.as_tensor(idx[s:s + 512], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = logits_of(b)
            valid = valid_entries(v_counts, v_loss, spec_ion[b])
            logp = masked_log_softmax(logits, valid)
            nll += float(peak_marginal_nll(logp, *data.targets(b))) * len(b)
            peak_ids, owner = ragged(data.peak_start[b], data.n_peaks[b], device)
            width = int(data.n_peaks[b].max())
            pos = torch.arange(len(peak_ids), device=device) - (torch.cumsum(data.n_peaks[b], 0) - data.n_peaks[b])[owner]
            obs_mz = torch.zeros((len(b), width), dtype=torch.float64, device=device)
            obs_y = torch.zeros((len(b), width), device=device)
            tol = torch.full((len(b), width), -1.0, dtype=torch.float64, device=device)
            mz = data.mz[peak_ids].double()
            obs_mz[owner, pos], obs_y[owner, pos] = mz, data.weight[peak_ids]
            tol[owner, pos] = torch.clamp(mz * 10e-6, min=0.002)
            from casmi.models.forward import fragment_mz
            frag = fragment_mz(v_counts, v_masses, v_loss, spec_ion[b], spec_z[b])
            q = match_peaks(logp.exp().double(), frag, obs_mz, tol).float()
            cos += float(matched_cosine(q, obs_y).sum())
            n += len(b)
        model.train()
        return nll / n, cos / n

    sample_w = None
    lib_shares = args.lib_shares
    if args.pin_lib_shares:   # TUNE-1206: MS1 / GC3's sampler on any fold = each library pinned at this fold's own spectrum share
        lib_shares = ",".join(f"{k}={v:.5f}" for k, v in pd.Series(meta.ingest_lib.to_numpy()[rows[train_idx]].astype(str))
                              .value_counts(normalize=True).items())
        print("pinned library shares:", lib_shares, flush=True)
    w = None
    if lib_shares:   # structure-balanced (n^-0.5) sampling with library shares moved towards natural-product chemistry
        _, inv, cnt = np.unique(lib_pool[rows[train_idx]], return_inverse=True, return_counts=True)
        base = cnt[inv] ** -0.5
        lib = pd.Series(meta.ingest_lib.to_numpy()[rows[train_idx]].astype(str))
        target = {k: float(v) for k, v in (pair.split("=") for pair in lib_shares.split(","))}
        rest = target.pop("rest", 0.0)
        mass = pd.Series(base).groupby(lib.to_numpy()).sum()
        others = [name for name in mass.index if name not in target]
        w_lib = {name: target[name] / mass[name] for name in target if name in mass.index}
        w_lib.update({name: rest / mass[others].sum() for name in others})
        w = base * lib.map(w_lib).to_numpy()
        sample_w = torch.as_tensor(w / w.sum(), device=device, dtype=torch.float)
        print("sampling shares:", (pd.Series(w / w.sum()).groupby(lib.to_numpy()).sum().round(3).to_dict()),
              "(spectrum shares:", lib.value_counts(normalize=True).round(3).to_dict(), ")", flush=True)
    elif args.struct_cap > 0 or args.struct_power > 0:   # TUNE-1206 MS2 (cap by (structure, library) count) / MS3 (global n^-p)
        w = structure_weights(lib_pool[rows[train_idx]], meta.ingest_lib.to_numpy()[rows[train_idx]].astype(str), args.struct_cap,
                              args.struct_power)
        sample_w = torch.as_tensor(w / w.sum(), device=device, dtype=torch.float)
        lib = pd.Series(meta.ingest_lib.to_numpy()[rows[train_idx]].astype(str))
        print("sampling shares:", (pd.Series(w / w.sum()).groupby(lib.to_numpy()).sum().round(3).to_dict()),
              "(spectrum shares:", lib.value_counts(normalize=True).round(3).to_dict(), ")", flush=True)
    if w is not None:
        print("sampling evidence:", json.dumps(sampling_evidence(w, lib_pool[rows[train_idx]], meta.ingest_lib.to_numpy()[rows[train_idx]]
                                                                 .astype(str), args)), flush=True)
    if args.check_setup:   # CPU check of the setup (scripts/probes/tune1206/check_switches_w2.py): evidence, then exit
        check_setup_record(out, args, model, opt, sched, ema, total, steps_per_epoch, train_idx, dev_idx, rows, lib_pool, meta, w,
                           sample_w, lib_shares)
        return
    history, best, step, start_epoch = [], (-1.0 if rank else float("inf")), 0, 0
    if args.resume and (out / "last.pt").is_file():
        state = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        history, best, step, start_epoch = state["history"], state["best"], state["step"], state["epoch"] + 1
        print(f"Resumed after epoch {state['epoch']} (best {best:.4f})", flush=True)
    elif args.init and not args.all_structures:
        dev_nll, dev_cos = evaluate(dev_idx)
        record = {"epoch": -1, "dev_nll": dev_nll, "dev_cosine": dev_cos}
        if rank:
            record["dev_mrr"] = evaluate_rank()
        history.append(record)
        print(f"initial model: dev NLL {dev_nll:.4f}, dev matched cosine {dev_cos:.4f}"
              + (f", dev isomer MRR {record['dev_mrr']:.4f}" if rank else ""), flush=True)
    for epoch in range(start_epoch, args.epochs):
        t = time.monotonic()
        pick = (torch.multinomial(sample_w, len(train_idx), replacement=True) if sample_w is not None
                else torch.randperm(len(train_idx), device=device))
        order = torch.as_tensor(train_idx, device=device)[pick]
        run_loss, run_rank, n_batches, block = 0.0, 0.0, 0, []
        for s in range(0, len(order), args.batch_size):
            b = order[s:s + args.batch_size]
            if rank:
                ids, valid_slot = candidates(b, *sample(spec_pool[b], args.decoys))
                m = valid_slot.shape[1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = logits_of(b, ids)
                logp = masked_log_softmax(logits, valid_entries(v_counts, v_loss, spec_ion[b]).repeat(m, 1))
                ll = candidate_ll(logp, data.targets(b), len(b), m)
                nll = -ll[:, 0].mean()
                has = valid_slot[:, 1:].any(dim=1)
                slot_scores, slots = ll[has], valid_slot[has]
                if args.standardize and len(slot_scores):
                    count = slots.sum(dim=1, keepdim=True)
                    mean = (slot_scores * slots).sum(dim=1, keepdim=True) / count
                    spread = ((((slot_scores - mean) ** 2) * slots).sum(dim=1, keepdim=True) / count).sqrt().clamp_min(1e-3)
                    slot_scores = (slot_scores - mean) / spread
                scores = (slot_scores / args.tau).masked_fill(~slots, float("-inf"))
                rank_loss = (torch.nn.functional.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=device))
                             if len(scores) else nll * 0.0)
                loss = nll + args.rank_weight * rank_loss
                run_rank += float(rank_loss.detach())
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = logits_of(b)
                valid = valid_entries(v_counts, v_loss, spec_ion[b])
                loss = nll = peak_marginal_nll(masked_log_softmax(logits, valid), *data.targets(b))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            run_loss += float(nll.detach())
            block.append(float(nll.detach()))
            n_batches += 1
            step += 1
            if step % 1000 == 0:
                print(f"  step {step}: train NLL {run_loss / n_batches:.4f} (last 1,000 steps {np.mean(block):.4f}); "
                      f"{(time.monotonic() - t) / 60:.1f} min into the epoch", flush=True)
                block = []
            if args.max_steps and step >= args.max_steps:
                break
        dev_nll, dev_cos = evaluate(dev_idx) if not args.all_structures else (None, None)
        record = {"epoch": epoch, "train_nll": run_loss / max(n_batches, 1), "dev_nll": dev_nll, "dev_cosine": dev_cos,
                  "seconds": round(time.monotonic() - t, 1)}
        if rank:
            record["train_rank_loss"] = run_rank / max(n_batches, 1)
            record["dev_mrr"] = evaluate_rank()
        history.append(record)
        if args.all_structures:   # no dev set: best.pt = this epoch's weights (fixed epoch count, the last one is read)
            improved = True
        else:
            improved = record["dev_mrr"] > best if rank else dev_nll < best
        if improved and not args.all_structures:
            best = record["dev_mrr"] if rank else dev_nll
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "k": len(vocab), "hidden": args.hidden,
                        "layers": args.layers, "dropout": args.dropout, **meta_ckpt}, out / "best.pt")
        if args.save_epochs:
            torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, "epoch": epoch,
                        "k": len(vocab), "hidden": args.hidden, "layers": args.layers, "dropout": args.dropout, **meta_ckpt},
                       out / f"epoch_{epoch}.pt")
        if ema is not None:   # report-only weights: the moving average at the end of this epoch (not restored by --resume)
            torch.save({"model": ema.module.state_dict(), "epoch": epoch, "k": len(vocab), "hidden": args.hidden,
                        "layers": args.layers, "dropout": args.dropout, "ema_decay": args.ema_decay, **meta_ckpt}, out / "ema.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                    "best": best, "step": step, "epoch": epoch}, out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        dev_text = (f"dev NLL {dev_nll:.4f}, dev matched cosine {dev_cos:.4f}" if not args.all_structures
                    else "no dev set (--all-structures)")
        print(f"epoch {epoch}: train NLL {record['train_nll']:.4f}, {dev_text}"
              + (f", train rank loss {record['train_rank_loss']:.4f}, dev isomer MRR {record['dev_mrr']:.4f}" if rank else "")
              + f", {record['seconds']} s{' *' if improved else ''}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
