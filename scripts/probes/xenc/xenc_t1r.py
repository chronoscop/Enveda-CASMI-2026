#!/usr/bin/env python
"""XENC P1, R20-c: T1r, the attention matcher of the second look (trained only when look 1 had 0 <= D1 and did not pass).

Per list row (candidate) one sequence: CLS, the query's observed-peak tokens (the 59-dimensional S0r tokens of this candidate; at most
128 per query: when the query's spectra hold more, each spectrum gets a quota proportional to its peak count (floors, the remainder by the
largest fractional parts, ties by spectrum order) and keeps its strongest peaks; the same peaks for every candidate of the list), and per
vocabulary family (MLP8, L24, L768) the 8 most probable predicted entries that lie within tolerance of no observed peak, taken across the
candidate's spectra by p (missed-peak tokens: log10(p + 1e-4), m/z / precursor, (precursor - m/z) / precursor, log1p(precursor - m/z),
precursor / 1000, neutral-loss entry, the spectrum's condition vector = 29 values, their own linear map). Every token is mapped linearly to
d and gets a type embedding (observed peak, missed peak x 3 families, CLS). Peak axis: pre-norm Transformer encoder (2 layers, 4 heads,
FFN 4d, dropout .3) with a padding mask; CLS output ++ a_c ++ the candidate's LP scalars averaged over its spectra -> linear -> d ->
candidate axis: one pre-norm self-attention layer (4 heads, padding mask) over the list's K candidates -> linear -> e_c (output layer
initialised at zero: e = 0 at the start = "epoch 0"); logit = alpha a_c + e_c as S0r. AdamW lr 5e-4, weight decay 1e-2 (not on rho), 16
lists per batch, cosine over 30 epochs, seed 0, the same early stopping; training under bf16 autocast on the GPU, scoring in float32.
Budget rule (R20-c; no dev number is looked at): a timing smoke extrapolates one training run; > 40 min -> d 64; still > 40 min -> one peak
layer. `timing` measures it (writes timing.json); the values used are written into the R20 supplement before the second look.
Continuous inputs standardised with the training rows' statistics (S0r's rule).
XENC-U (R20 supplement 1): the list's pinned rows (base/pins_f<k>.parquet) stay in the candidate-axis attention as context (the flag is not
an input), but the softmax of the loss runs over the movable rows only and lists whose answer is pinned leave training (XT.Data.population);
at reading the pinned rows keep their W1 positions (read_p1.py).

    .venv/bin/python -I -B scripts/probes/xenc/xenc_t1r.py timing --d 96 --peak-layers 2       (folds 1-4 only, a few hundred steps)
    .venv/bin/python -I -B scripts/probes/xenc/xenc_t1r.py fit --seed 0 --d 96 --peak-layers 2 --out runs/probes/xenc/p1/models
"""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402

import numpy as np  # noqa: E402

HP = dict(XT.HP["t1r"])
N_MISS_TOK = 8
N_MISS_FEAT = 6 + 23
MISS_FAMS = ("mlp8", "l24", "l768")


def select_offsets(npk, cap):
    """Offsets (within a row's token block) of the observed-peak tokens kept for a query whose used spectra have npk peaks; per spectrum
    the strongest by y need the peaks' y, so this returns (quota per spectrum); the caller picks the strongest."""
    npk = np.asarray(npk, np.int64)
    tot = int(npk.sum())
    if tot <= cap:
        return npk.copy()
    raw = cap * npk / tot
    q = np.floor(raw).astype(np.int64)
    rem = cap - int(q.sum())
    frac = raw - q
    order = np.lexsort((np.arange(len(npk)), -frac))
    q[order[:rem]] += 1
    return np.minimum(q, npk)


class T1Data:
    """XT.Data plus, per list, the kept observed-token offsets and, per list row, its 24 missed-peak tokens (host arrays)."""

    def __init__(self, D, export_dir, cap=HP["max_peak_tokens"]):
        import pandas as pd
        self.D = D
        I = D.inst
        n = D.n
        self.sel = np.zeros((n, cap), np.int64)
        self.n_sel = np.zeros(n, np.int64)
        R = len(D.rows["a"])
        self.miss = np.zeros((R, len(MISS_FAMS) * N_MISS_TOK, N_MISS_FEAT), np.float16)
        self.miss_ok = np.zeros((R, len(MISS_FAMS) * N_MISS_TOK), bool)
        # observed-peak tokens kept per list (every row of a list has the same spectra and peaks: the first row's LP entries)
        for i in range(n):
            r = I["row0"][i]
            lp0, nl = D.rows["lp0"][r], D.rows["n_lp"][r]
            offs, base = [], 0
            if nl:
                lps = np.arange(lp0, lp0 + nl)
                npk = D.lps["n_tok"][lps]
                quota = select_offsets(npk, cap)
                for j, l in enumerate(lps):
                    t0 = D.lps["tok0"][l]
                    yv = D.tok_y[t0:t0 + npk[j]]
                    offs.append(base + np.sort(np.argsort(-yv, kind="stable")[:quota[j]]))
                    base += int(npk[j])
            offs = np.concatenate(offs) if offs else np.zeros(0, np.int64)
            self.sel[i, :len(offs)] = offs
            self.n_sel[i] = len(offs)
        # missed-peak tokens per row (vectorised per fold and family): the 8 largest p over the row's spectra' entries
        row_base = 0
        for p_ in D.parts:
            d = Path(export_dir) / f"f{p_.k}"
            prec = pd.read_parquet(d / "specs.parquet", columns=["precursor_mz"]).precursor_mz.to_numpy(np.float64)
            cond = np.load(d / "spec_cond.npy")
            L = p_.n_lp
            row_of = np.repeat(p_.lp_row, N_MISS_TOK) + row_base
            spec_of = np.repeat(p_.lp_spec, N_MISS_TOK)
            order_in = np.arange(L * N_MISS_TOK)
            for fi, f in enumerate(MISS_FAMS):
                pv = np.load(d / f"{f}_miss_p.npy", mmap_mode="r")[p_.lp_pair].astype(np.float64).reshape(-1)
                mz = np.load(d / f"{f}_miss_mz.npy", mmap_mode="r")[p_.lp_pair].astype(np.float64).reshape(-1)
                ls = np.load(d / f"{f}_miss_loss.npy", mmap_mode="r")[p_.lp_pair].reshape(-1)
                ok = np.flatnonzero(pv > 0)
                o = ok[np.lexsort((order_in[ok], -pv[ok], row_of[ok]))]
                rr = row_of[o]
                first = np.r_[True, rr[1:] != rr[:-1]] if len(rr) else np.zeros(0, bool)
                grp_first = np.maximum.accumulate(np.where(first, np.arange(len(rr)), 0)) if len(rr) else np.zeros(0, np.int64)
                slot = np.arange(len(rr)) - grp_first
                keep = slot < N_MISS_TOK
                o, rr, slot = o[keep], rr[keep], slot[keep]
                sp = spec_of[o]
                pr = prec[sp]
                loss = pr - mz[o]
                feat = np.concatenate([np.stack([np.log10(pv[o] + 1e-4), mz[o] / pr, loss / pr, np.log1p(np.maximum(loss, 0.0)), pr / 1000.0,
                                                 ls[o].astype(np.float64)], axis=1), cond[sp]], axis=1)
                self.miss[rr, fi * N_MISS_TOK + slot] = feat
                self.miss_ok[rr, fi * N_MISS_TOK + slot] = True
            row_base += p_.n_rows

    def batch(self, lists, labels=None):
        D = self.D
        b = D.batch(lists, labels, tokens=False)
        I = D.inst
        rows = np.concatenate([np.arange(I["row0"][i], I["row0"][i] + I["n_rows"][i]) for i in lists])
        S = int(self.n_sel[lists].max()) if len(lists) else 0
        Xo = np.zeros((len(rows), S, XF.N_TOK), np.float16)
        mo = np.zeros((len(rows), S), bool)
        at = 0
        for i in lists:
            nr, ns = I["n_rows"][i], self.n_sel[i]
            part = I["part"][i]
            X = D.Xs[part]
            q_row = I["n_tok"][i] // max(nr, 1)                     # tokens per row (equal for every row of a list)
            base = I["tok0_local"][i] + np.arange(nr)[:, None] * q_row
            idx = base + self.sel[i, :ns][None, :]
            Xo[at:at + nr, :ns] = X[idx.reshape(-1)].reshape(nr, ns, XF.N_TOK)
            mo[at:at + nr, :ns] = True
            at += nr
        lp_sc = np.zeros((len(rows), XF.N_SC), np.float32)
        cnt = np.zeros(len(rows))
        np.add.at(lp_sc, b["lp_row"], b["sc"])
        np.add.at(cnt, b["lp_row"], 1.0)
        b["cand_sc"] = (lp_sc / np.maximum(cnt, 1.0)[:, None]).astype(np.float32)
        b["Xo"], b["mo"] = Xo, mo
        b["Xm"], b["mm"] = self.miss[rows], self.miss_ok[rows]
        return b


def make_t1r(d, peak_layers, rho0, dropout):
    import torch
    from torch import nn

    class T1R(nn.Module):
        def __init__(self):
            super().__init__()
            self.obs = nn.Linear(XF.N_TOK, d)
            self.mis = nn.Linear(N_MISS_FEAT, d)
            self.ttype = nn.Embedding(5, d)                     # 0 observed, 1-3 missed (MLP8, L24, L768), 4 CLS
            self.cls = nn.Parameter(torch.zeros(d))
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout, batch_first=True, norm_first=True)
            self.peak = nn.TransformerEncoder(layer, peak_layers, enable_nested_tensor=False)
            self.proj = nn.Linear(d + 1 + XF.N_SC, d)
            self.cand = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout, batch_first=True, norm_first=True)
            self.out = nn.Linear(d, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            self.rho = nn.Parameter(torch.tensor(float(rho0)))
            self.residual = True

        def alpha(self):
            return torch.nn.functional.softplus(self.rho)

        def forward(self, t):
            n = t["Xo"].shape[0]
            typ_m = torch.arange(len(MISS_FAMS), device=t["Xo"].device).repeat_interleave(N_MISS_TOK) + 1
            h = torch.cat([self.cls.expand(n, 1, -1) + self.ttype.weight[4],
                           self.obs(t["Xo"]) + self.ttype.weight[0],
                           self.mis(t["Xm"]) + self.ttype(typ_m)[None, :, :]], dim=1)
            pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=h.device), ~t["mo"], ~t["mm"]], dim=1)
            h = self.peak(h, src_key_padding_mask=pad)[:, 0]
            c = self.proj(torch.cat([h, t["a"][:, None], t["cand_sc"]], dim=1))
            L = t["n_lists"]
            K = int(t["nr"].max())
            grid = torch.zeros(L, K, c.shape[1], device=c.device, dtype=c.dtype)
            li, slot = t["row_list"], t["slot"]
            grid[li, slot] = c
            cpad = torch.ones(L, K, dtype=torch.bool, device=c.device)
            cpad[li, slot] = False
            g = self.cand(grid, src_key_padding_mask=cpad)
            e = self.out(g[li, slot]).squeeze(1)
            return self.alpha() * t["a"] + e, e
    return T1R()


def to_dev(b, norm, mnorm, device):
    import torch
    mu, sd, mus, sds = norm
    mmu, msd = mnorm
    t = {"Xo": (torch.as_tensor(b["Xo"], device=device).float() - mu) / sd, "mo": torch.as_tensor(b["mo"], device=device),
         "Xm": (torch.as_tensor(b["Xm"], device=device).float() - mmu) / msd, "mm": torch.as_tensor(b["mm"], device=device),
         "cand_sc": (torch.as_tensor(b["cand_sc"], device=device) - mus) / sds, "a": torch.as_tensor(b["a"], device=device).float(),
         "row_list": torch.as_tensor(b["row_list"], device=device), "ans_row": torch.as_tensor(b["ans_row"], device=device),
         "w": torch.as_tensor(b["w"], device=device).float(), "n_lists": b["n_lists"], "nr": torch.as_tensor(b["nr"], device=device),
         "mv": torch.as_tensor(b["mv"], device=device)}
    t["slot"] = torch.as_tensor(b["pos"] - 1, device=device)
    return t


def miss_norm(T, train_rows, device):
    import torch
    x = T.miss[train_rows][T.miss_ok[train_rows]].astype(np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    is01 = np.all((x == 0) | (x == 1), axis=0)
    keep = is01 | (sd <= 0)
    mu, sd = np.where(keep, 0.0, mu), np.where(keep, 1.0, sd)
    return (torch.as_tensor(mu, dtype=torch.float32, device=device), torch.as_tensor(sd, dtype=torch.float32, device=device)), \
        {"miss_mean": mu.tolist(), "miss_sd": sd.tolist()}


def evaluate(model, T, lists, norm, mnorm, device, labels=None, batch=64):
    import torch
    model.eval()
    num, den, es = 0.0, 0.0, []
    with torch.no_grad():
        for s in range(0, len(lists), batch):
            t = to_dev(T.batch(lists[s:s + batch], labels), norm, mnorm, device)
            logit, e = model(t)
            _, ce = XT.list_ce(logit, t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            num += float((t["w"] * ce).sum())
            den += float(t["w"].sum())
            es.append(e.cpu().numpy())
    return num / max(den, 1e-12), (np.concatenate(es) if es else np.zeros(0))


def build(args, log):
    import torch
    w_hot, wrec = XT.w_hot_table()
    D = XT.Data(XT.TRAIN_FOLDS, args.export, build_tokens=True, w_hot=w_hot)
    tr, dv = D.population()
    if XT.pop_counts(D, tr | dv) != XT.TRAIN_POP_U:
        raise SystemExit(f"XENC-U training population {XT.pop_counts(D, tr | dv)} differs from {XT.TRAIN_POP_U}")
    train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
    T = T1Data(D, args.export)
    device, gate = XT.gpu_device(args, log)
    norm, norm_rec = XT.norm_stats(D, train_l, device)
    train_rows = np.concatenate([np.arange(D.inst["row0"][i], D.inst["row0"][i] + D.inst["n_rows"][i]) for i in train_l])
    mnorm, mrec = miss_norm(T, train_rows, device)
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    return D, T, train_l, dev_l, device, gate, norm, norm_rec, mnorm, mrec, wrec


def fit(args):
    import torch
    log = xc.log
    out = Path(args.out) / f"t1r_seed{args.seed}_d{args.d}_L{args.peak_layers}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").is_file():
        log("done already")
        return
    code_start = {f: xc.sha256(xc.HERE / f) for f in ("xenc_t1r.py", "xenc_train.py", "xenc_feats.py", "xc.py", "xenc_pins.py")}
    D, T, train_l, dev_l, device, gate, norm, norm_rec, mnorm, mrec, wrec = build(args, log)
    try:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        a0, ce0 = XT.alpha0_search(D, train_l)
        model = make_t1r(args.d, args.peak_layers, math.log(math.expm1(a0)), HP["dropout"]).to(device)
        decay = [p for n, p in model.named_parameters() if n != "rho"]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": HP["wd"]}, {"params": [model.rho], "weight_decay": 0.0}], lr=HP["lr"])
        spe = math.ceil(len(train_l) / HP["batch"])
        total = spe * args.epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1.0 + math.cos(math.pi * min(st, total) / total)))
        dev0, e0 = evaluate(model, T, dev_l, norm, mnorm, device)
        bdev = D.batch(dev_l, tokens=False)
        ref = XT.base_ce_np(bdev["a"], bdev["row_list"], bdev["ans_row"], bdev["w"], a0, bdev["mv"])
        selfcheck = {"max_abs_e_at_start_dev": float(np.abs(e0).max()), "dev_loss_model_at_start": dev0, "dev_loss_base_only_numpy": ref,
                     "pass": bool(abs(dev0 - ref) <= 1e-5 and float(np.abs(e0).max()) == 0.0)}
        log(f"[t1r seed {args.seed}] alpha0 {a0:.4f}; epoch 0 dev {dev0:.6f}; self-check {selfcheck}")
        best, best_ep, best_state = dev0, 0, copy.deepcopy(model.state_dict())
        hist = [{"epoch": 0, "dev": dev0, "train": ce0, "alpha": a0}]
        bf16 = device.type == "cuda" and not args.no_bf16
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(train_l)
            tl, tw, t1 = 0.0, 0.0, time.monotonic()
            for s in range(0, len(perm), HP["batch"]):
                t = to_dev(T.batch(perm[s:s + HP["batch"]]), norm, mnorm, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    logit, _ = model(t)
                loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tl += loss.item() * float(t["w"].sum())
                tw += float(t["w"].sum())
            dv, _ = evaluate(model, T, dev_l, norm, mnorm, device)
            hist.append({"epoch": ep, "dev": dv, "train": tl / max(tw, 1e-12), "alpha": float(model.alpha().detach()),
                         "seconds": round(time.monotonic() - t1, 1)})
            if dv < best:
                best, best_ep, best_state = dv, ep, copy.deepcopy(model.state_dict())
            log(f"[t1r seed {args.seed}] epoch {ep}: train {hist[-1]['train']:.6f}, dev {dv:.6f}, alpha {hist[-1]['alpha']:.4f} "
                f"({hist[-1]['seconds']} s)")
        model.load_state_dict(best_state)
        pins = XT.pins_record()
        torch.save({"state_dict": model.state_dict(), "arch": "t1r", "mode": "residual", "seed": args.seed, "d": args.d,
                    "peak_layers": args.peak_layers, "norm": norm_rec, "miss_norm": mrec, "alpha": float(model.alpha().detach()), "hp": HP,
                    "xenc_u": True, "pins": pins}, out / "model.pt")
        xc.write_json(out / "DONE.json", {"arch": "t1r", "mode": "residual", "seed": args.seed, "epochs": args.epochs, "d": args.d,
                                          "peak_layers": args.peak_layers, "hp": HP, "alpha0": a0, "selected_epoch": best_ep,
                                          "selected_dev": best, "history": hist, "selfcheck": selfcheck, "w_hot": wrec,
                                          "alpha_selected": float(model.alpha().detach()), "model_sha256": xc.sha256(out / "model.pt"),
                                          "xenc_u": True, "pins": pins, "population": XT.pop_counts(D, np.isin(np.arange(D.n), np.r_[train_l, dev_l])),
                                          "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)), "device": str(device),
                                          "bf16_training": bool(bf16), "code_sha256_at_start": code_start, "shuffle_labels": False,
                                          "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        log(f"[t1r seed {args.seed}] selected epoch {best_ep} (dev {best:.6f})")
    finally:
        if gate is not None:
            gate.release()


def timing(args):
    """The budget rule's smoke: seconds per training step on the training lists (no dev number), extrapolated to 30 epochs."""
    import torch
    log = xc.log
    D, T, train_l, dev_l, device, gate, norm, norm_rec, mnorm, mrec, wrec = build(args, log)
    try:
        torch.manual_seed(0)
        model = make_t1r(args.d, args.peak_layers, 0.0, HP["dropout"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
        rng = np.random.default_rng(0)
        perm = rng.permutation(train_l)[:HP["batch"] * (args.steps + 10)]
        bf16 = device.type == "cuda" and not args.no_bf16
        times = []
        for k, s in enumerate(range(0, len(perm), HP["batch"])):
            t0 = time.monotonic()
            t = to_dev(T.batch(perm[s:s + HP["batch"]]), norm, mnorm, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logit, _ = model(t)
            loss, _ = XT.list_ce(logit.float(), t["row_list"], t["ans_row"], t["w"], t["n_lists"], t["mv"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if k >= 10:
                times.append(time.monotonic() - t0)
        sec = float(np.median(times))
        steps = math.ceil(len(train_l) / HP["batch"]) * 30
        dev_steps = math.ceil(len(dev_l) / 64) * 30
        est = (steps * sec + dev_steps * sec * 2) / 60
        rec = {"d": args.d, "peak_layers": args.peak_layers, "device": str(device), "bf16": bool(bf16), "sec_per_step_median": sec,
               "train_steps_30_epochs": steps, "estimated_minutes_one_run": round(est, 1), "budget_minutes": 40,
               "within_budget": bool(est <= 40), "measured_steps": len(times)}
        xc.write_json(Path(args.out) / f"t1r_timing_d{args.d}_L{args.peak_layers}.json", rec)
        log(f"T1r timing d {args.d} L {args.peak_layers}: {sec * 1000:.0f} ms / step -> {est:.0f} min for one run ({'within' if est <= 40 else 'over'} 40)")
    finally:
        if gate is not None:
            gate.release()


def load_model(path, device):
    """(model in eval mode, token / scalar norm tensors, missed-token norm tensors, checkpoint) of a T1r run."""
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["arch"] != "t1r":
        raise SystemExit(f"{path}: arch {ck['arch']}")
    model = make_t1r(ck["d"], ck["peak_layers"], 0.0, ck["hp"]["dropout"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    t = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)  # noqa: E731
    n, m = ck["norm"], ck["miss_norm"]
    return model, (t(n["token_mean"]), t(n["token_sd"]), t(n["scalar_mean"]), t(n["scalar_sd"])), (t(m["miss_mean"]), t(m["miss_sd"])), ck


def predict_rows(model, norm, mnorm, T, lists, device, batch=64):
    """(logit, e) per row of these lists in their row order (eval mode, float32)."""
    import torch
    lo, es = [], []
    with torch.no_grad():
        for s in range(0, len(lists), batch):
            t = to_dev(T.batch(lists[s:s + batch]), norm, mnorm, device)
            logit, e = model(t)
            lo.append(logit.double().cpu().numpy())
            es.append(e.double().cpu().numpy())
    return np.concatenate(lo), np.concatenate(es)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "timing"))
    ap.add_argument("--export", default=str(xc.OUT / "export"))
    ap.add_argument("--out", default=str(xc.OUT / "models"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=HP["d"])
    ap.add_argument("--peak-layers", type=int, default=HP["peak_layers"])
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()
    if args.stage == "fit":
        fit(args)
    else:
        timing(args)


if __name__ == "__main__":
    main()
