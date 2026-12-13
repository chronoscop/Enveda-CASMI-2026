"""FWDARCH / MassFormer step 2 (GPU): train MassFormer from scratch on the GNN fold-0 training spectra (mf_prep.py).

Recipe (config/mh_prec_type/nist_inchikey_mh_MF.yml, from scratch as config/ablations/ablations_small.yml): Graphormer encoder
(graphormer_base unless --gf small), NEIMS head 1000 x 4 with skip, dropout .4, bidirectional + gate, ReLU, L1; 1-Da bins; target
log10over3 + L1; cosine loss; AdamW weight decay 1e-3; polynomial LR (peak 2e-4, warm-up 10% of updates, power 1, end 1e-9);
clip 5; FLAG (m 3, step 1e-3, mag 1e-3) with their flag_bounded. Effective batch ~400 spectra per update (their 100 x grad_acc 4).
Adaptations: (1) batches are groups of structures with ALL their training spectra in this epoch (the encoder runs once per
structure; every spectrum is still seen once per epoch with the same per-spectrum weight in the mean loss), size-bucketed;
(2) bf16 autocast; (3) mz_max 1600 (no spectrum dropped; theirs 1000 drops spectra with peaks >= 1000); (4) metadata = the
project's 23-d condition vector; (5) no 128-atom filter (theirs drops larger molecules; here all GNN training rows are kept).
Epoch choice: lowest dev cosine loss on the 5,000 nested dev spectra (as the GNN's dev NLL). Checkpoint every epoch; --resume.

    NUMBA_CACHE_DIR=/root/ext/massformer/numba_cache /root/ext/massformer/.venv/bin/python mf_train.py --out <run dir> [--resume]
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_common as C  # noqa: E402

PREP = None   # MFG1: --prep (fold 0 was .../fwdarch/massformer/data/prep.npz)
COND = Path("/root/Enveda-CASMI-2026/artifacts/binned/394d5b4a3af8a385/cond.npy")
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


class GraphBatches(torch.utils.data.Dataset):
    """Item i = (compact structure ids of batch i, collated Graphormer batch); featurised in the worker."""

    def __init__(self, smiles, batches):
        self.smiles, self.batches = smiles, batches

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        ids = self.batches[i]
        feats = [C.featurize(self.smiles[j]) for j in ids]
        keep = np.array([f is not None for f in feats])
        ids = ids[keep]
        feats = [f for f in feats if f is not None]
        return ids, (C.collate(feats) if feats else None)


def worker_init(_):
    torch.set_num_threads(1)


def atom_counts(smiles, workers):
    import concurrent.futures
    import multiprocessing
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
        return np.fromiter(ex.map(_n_atoms, smiles, chunksize=4000), np.int64, len(smiles))


def _n_atoms(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s) if s else None
    return m.GetNumAtoms() if m is not None else 0


def make_batches(ids, n_atoms, rng, max_s, budget, noise=True):
    """Size-bucketed batches: sort by atom count (+ uniform noise in [0, 3) so batches differ between epochs), cut greedily so that
    a batch has <= max_s structures and <= budget tokens^2 (S x (N_max + 1)^2); batch order shuffled."""
    key = n_atoms[ids] + (rng.uniform(0, 3, len(ids)) if noise else 0)
    order = ids[np.argsort(key, kind="stable")]
    out, cur, nmax = [], [], 0
    for j in order:
        n = int(n_atoms[j])
        nm = max(nmax, n)
        if cur and (len(cur) + 1 > max_s or (len(cur) + 1) * (nm + 1) ** 2 > budget):
            out.append(np.array(cur))
            cur, nm = [], n
        cur.append(j)
        nmax = nm
    if cur:
        out.append(np.array(cur))
    if noise:
        rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gf", choices=("base", "small"), default="base")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--flag", type=int, default=1)
    ap.add_argument("--max-structs", type=int, default=64, help="structures per batch (~6.75 spectra each: ~430 spectra per update)")
    ap.add_argument("--budget", type=int, default=64 * 61 ** 2, help="S x (N_max + 1)^2 per batch")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=5585)   # their train_seed
    ap.add_argument("--mz-max", type=float, default=1600.0)
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--peak-lr", type=float, default=2e-4)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16", help="fp32 = their amp False (TF32 matmuls allowed)")
    ap.add_argument("--bench", type=int, default=0, help="time this many updates and stop (no checkpoint)")
    ap.add_argument("--smoke", action="store_true", help="1% of the structures, 1 epoch")
    ap.add_argument("--prep", required=True, help="MFG1: mf_prep_fold.py output (prep.npz) of the fold")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        saved = json.loads((out / "config.json").read_text())
        for k, v in saved.items():
            if k not in ("resume", "out", "workers", "prep"):
                setattr(args, k, v)
    elif not args.bench:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.8)   # MFG1: GPU cap (one GPU job at a time)
    args.precision = getattr(args, "precision", "bf16")
    use_bf16 = args.precision == "bf16"
    torch.backends.cuda.matmul.allow_tf32 = os.environ.get("MF_TF32", "0") == "1"   # fp32 runs: exact fp32 unless MF_TF32=1
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    z = np.load(args.prep)
    n_train = int(z["n_train"])
    struct_pid = z["struct_pool_id"]
    smiles = z["struct_smiles"].tolist()
    spec_struct = np.searchsorted(struct_pid, z["pool_id"])
    assert np.array_equal(struct_pid[spec_struct], z["pool_id"])
    n_bins = int(round(args.mz_max / args.res))
    t = time.monotonic()
    n_atoms = atom_counts(smiles, args.workers)
    log(f"{n_train:,} training + {len(spec_struct) - n_train:,} dev spectra; {len(smiles):,} structures; atoms median "
        f"{int(np.median(n_atoms))}, max {int(n_atoms.max())}, > 128: {int((n_atoms > 128).sum())}, unparseable "
        f"{int((n_atoms == 0).sum())} ({time.monotonic() - t:.0f} s)")
    # per-spectrum GPU arrays: condition vector, precursor bin, peaks (bin, intensity)
    cond = torch.as_tensor(np.load(COND)[z["lib_row"]], device=device).float()
    prec_idx = torch.as_tensor(np.minimum(C.bin_index(z["prec_mz"], args.res), n_bins - 1), device=device).long()
    pk_bin = C.bin_index(z["pk_mz"], args.res)
    pk_keep = pk_bin < n_bins
    log(f"peaks at or above mz_max {args.mz_max:g}: {int((~pk_keep).sum()):,} of {len(pk_bin):,} (dropped from the targets)")
    pk_off = torch.as_tensor(z["pk_off"], device=device)
    pk_bin_t = torch.as_tensor(np.where(pk_keep, pk_bin, 0), device=device).long()
    pk_int_t = torch.as_tensor(np.where(pk_keep, z["pk_int"], 0.0), device=device).float()
    # structure -> its training spectra (CSR)
    tr_struct = spec_struct[:n_train]
    order = np.argsort(tr_struct, kind="stable")
    cnt = np.bincount(tr_struct, minlength=len(smiles))
    s_off = np.concatenate(([0], np.cumsum(cnt)))
    s_off_t = torch.as_tensor(s_off, device=device)
    s_spec_t = torch.as_tensor(order, device=device)
    train_structs = np.flatnonzero(cnt > 0)
    dev_spec = np.arange(n_train, len(spec_struct))
    dev_structs = np.unique(spec_struct[dev_spec])
    if args.smoke:
        train_structs = np.sort(np.random.default_rng(1).permutation(train_structs)[:len(train_structs) // 100])
        dev_spec = dev_spec[:500]
        dev_structs = np.unique(spec_struct[dev_spec])
        args.epochs = 1
    log(f"train structures {len(train_structs):,}, dev spectra {len(dev_spec):,} ({len(dev_structs):,} structures)")

    model = C.MassFormer(cond.shape[1], n_bins, gf_model_name=f"graphormer_{args.gf}").to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.embedder.parameters())
    log(f"MassFormer graphormer_{args.gf}: {n_par / 1e6:.1f} M parameters (encoder {n_enc / 1e6:.1f} M); bins {n_bins}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=1e-3)
    rng = np.random.default_rng(args.seed)
    n_batches = len(make_batches(train_structs, n_atoms, np.random.default_rng(0), args.max_structs, args.budget))
    total = n_batches * args.epochs
    warmup = int(0.1 * total)
    log(f"{n_batches:,} batches per epoch, {total:,} updates, warm-up {warmup:,}")

    def rows_of(ids_t):
        """training spectra of compact structures ids_t: (spectrum ids, position of their structure in the batch)."""
        a, b = s_off_t[ids_t], s_off_t[ids_t + 1]
        n = b - a
        owner = torch.repeat_interleave(torch.arange(len(ids_t), device=device), n)
        pos = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        return s_spec_t[a[owner] + pos], owner

    def targets(spec_ids):
        a, b = pk_off[spec_ids], pk_off[spec_ids + 1]
        n = b - a
        owner = torch.repeat_interleave(torch.arange(len(spec_ids), device=device), n)
        pos = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        p = a[owner] + pos
        return C.dense_targets(len(spec_ids), owner, pk_bin_t[p], pk_int_t[p], n_bins, device)

    def loader(batches, shuffle_workers=True):
        ds = GraphBatches(smiles, batches)
        return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=4,
                                           worker_init_fn=worker_init, persistent_workers=False, pin_memory=True)

    @torch.no_grad()
    def dev_loss():
        model.eval()
        emb = {}
        for ids, gb in loader(make_batches(dev_structs, n_atoms, None, 128, 128 * 61 ** 2, noise=False)):
            if gb is None:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                e = model.embed(C.to_device(gb, device)).float()
            for j, k in enumerate(ids.tolist()):
                emb[k] = e[j]
        ds_ = torch.as_tensor(dev_spec, device=device)
        ok = torch.as_tensor([int(spec_struct[s]) in emb for s in dev_spec], device=device)
        tot, n = 0.0, 0
        for s in range(0, len(dev_spec), 1024):
            b = ds_[s:s + 1024][ok[s:s + 1024]]
            e = torch.stack([emb[int(spec_struct[int(i)])] for i in b.tolist()])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model.head(e, cond[b], prec_idx[b])
            tot += float(C.cos_loss(pred, targets(b)).sum())
            n += len(b)
        model.train()
        return tot / max(n, 1), int(n)

    class NoScaler:
        def scale(self, x):
            return x

    history, best, step, start = [], float("inf"), 0, 0
    if args.resume and (out / "last.pt").is_file():
        st = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        history, best, step, start = st["history"], st["best"], st["step"], st["epoch"] + 1
        rng = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        log(f"resumed after epoch {st['epoch']} (best dev loss {best:.5f}, step {step})")
    model.train()
    for epoch in range(start, args.epochs):
        t = time.monotonic()
        batches = make_batches(train_structs, n_atoms, rng, args.max_structs, args.budget)
        run, nb, nspec, block = 0.0, 0, 0, []
        for ids, gb in loader(batches):
            if gb is None:
                continue
            g = C.to_device(gb, device)
            ids_t = torch.as_tensor(ids, device=device)
            spec_ids, owner = rows_of(ids_t)
            targ = targets(spec_ids)
            meta, pidx = cond[spec_ids], prec_idx[spec_ids]
            for group in opt.param_groups:
                group["lr"] = C.polynomial_lr(step, warmup, total, args.peak_lr)

            def forward(perturb):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    emb = model.embed(g, perturb=perturb)
                    return model.head(emb[owner], meta, pidx)

            def criterion(pred, y):
                return C.cos_loss(pred, y).mean()

            if args.flag:
                loss, _ = C.flag_bounded((model, forward, lambda l: l.backward()), (g["x"].shape[0], g["x"].shape[1], model.embed_dim),
                                         targ, opt, device, criterion, NoScaler(), m=3, step_size=1e-3, mag=1e-3)
                loss.backward()
                loss_val = float(loss.detach()) * 3
            else:
                opt.zero_grad(set_to_none=True)
                loss = criterion(forward(None), targ)
                loss.backward()
                loss_val = float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            nb += 1
            nspec += len(spec_ids)
            run += loss_val
            block.append(loss_val)
            if step % 500 == 0 or (args.bench and nb % 50 == 0):
                el = time.monotonic() - t
                log(f"  step {step}: train cos loss {run / nb:.4f} (last {len(block)}: {np.mean(block):.4f}); {nb:,}/{len(batches):,} "
                    f"batches, {nspec / el:.0f} spectra/s, {nb / el:.2f} batches/s; GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                block = []
            if args.bench and nb >= args.bench:
                el = time.monotonic() - t
                log(f"BENCH {nb} updates in {el:.1f} s: {el / nb:.3f} s/update; epoch estimate {el / nb * len(batches) / 60:.1f} min; "
                    f"GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                return
            if args.smoke and nb >= 60:
                break
        d, nd = dev_loss()
        rec = {"epoch": epoch, "train_loss": run / max(nb, 1), "dev_loss": d, "dev_n": nd, "updates": nb,
               "seconds": round(time.monotonic() - t, 1), "lr_end": opt.param_groups[0]["lr"]}
        history.append(rec)
        improved = d < best
        if improved:
            best = d
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": vars(args), "g_dim": int(cond.shape[1]),
                        "n_bins": n_bins}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "history": history, "best": best, "step": step,
                    "epoch": epoch, "rng": rng, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
                   out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")
        torch.cuda.empty_cache()   # MFG1
        (out / "history.json").write_text(json.dumps(history, indent=1))
        log(f"epoch {epoch}: train cos loss {rec['train_loss']:.4f}, dev cos loss {d:.5f} (n {nd:,}), {rec['seconds']} s"
            f"{' *' if improved else ''}")
    log(f"done; best dev cos loss {best:.5f}")
    (out / "done").write_text("ok\n")


if __name__ == "__main__":
    main()
