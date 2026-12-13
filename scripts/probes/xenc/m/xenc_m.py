"""XENC-M, the full peak-aligned matcher (implementer A; registration appendix R22-c with R22 supplement 1 items 1-2; design_m.md 4.2).

Unit u = (list l, used spectrum s). Grid per unit: Km movable-row slots (pinned rows never enter: XENC-U, design 3.9 item 3) x a token
sequence [CLS, P_s observed peaks, M = 3 x 8 missed-peak slots] (pad to a multiple of 8; padding / pinned / empty slots masked).
Embeddings (d = 64): observed token = LN(E_pk(PEAK38) + E_cond(COND13) + E_ev(EV35) + type_obs); missed token = LN(E_miss(MISS19) +
E_cond + type_family); CLS = LN(E_cls(CLS22) + E_cond + type_cls) (S2: candidate-level quantities, a^u included, only in CLS). E_* = two
layer MLPs (-> 64 -> d, SiLU), E_cond one linear layer. Inputs standardised with the training cells' mean / SD (binary and constant
columns kept), then zeroed where invalid (KAT-Mpad).
Axial layer x layers (pre-norm): row attention over each (u, row)'s tokens (4 heads; additive relation bias
b_h(i, j) = sum_r w[dir(i, j), r, h] bit_r(i, j) on observed <-> observed pairs only, w zero-initialised, dir = 0 when the query peak is
the lighter one; one w shared by the layers: 2 x 19 x 4 = 152 parameters) -> column attention over the movable rows for the CLS and every
observed-peak column (M-row: CLS only; keys = valid movable rows only) -> FFN 4d SiLU. Attention dropout .1, FFN dropout .2.
Read-out: E_(u,r) = sum_i valid (o1_i + y_i o2_i) + o_CLS (output layers zero-initialised); pi_(l,s) = softmax_s(beta g_s), g_s = n peaks / 64
(R22 supplement 1 item 2), beta zero-initialised (no pi: the mean); e_(l,r) = sum_s pi E; logit = alpha_l a_lin + e, alpha_l =
softplus(rho + v . phi~_l) (phi~ = standardised PHI4), rho0 = the 1-D minimiser of the base-only training CE, v zero-initialised: the
start is e = 0 exactly and X = W. a_lin = a^u + o / sigma_K (CONTRACT.md; = names.a). Inactive lists (no used spectrum or < 2 movable rows):
e = 0. Loss = weighted listwise softmax CE over the movable rows (weight w_train = MD.w_train: w_hot x c, R22 supplement 2, set by
m_train) + lambda (.2) x per-peak column softmax CE (independent linear head on the last observed tokens; target = the answer row; weight
w_train y_i / n spectra); the nested-dev CE (epoch and configuration selection) uses the same w_train. AdamW lr 4e-4, weight decay .05 on the linear
weights only (rho, v, beta, biases, LayerNorm, type embeddings and the relation-bias weights undecayed), warm-up 300 steps then cosine to
the end of epoch 16, 16 lists per batch (bucketed by the list's largest peak count), gradient clipping 1.0, EMA .999 (evaluated each epoch),
bf16 autocast in training on the GPU, float32 in evaluation and scoring. Epoch selection by the EMA weights' nested-dev weighted list CE,
epoch 0 (the start: e = 0) included. Checkpoint every epoch (model, EMA, optimiser, scheduler, numpy / torch CPU / CUDA RNG, best state,
history) and --resume.
Configurations (R22-d / R22-c): M-full; M-row (column attention on the CLS only); M-noaux (lambda 0); M-norel (no relation bias, no
precursor-loss flags); M-nomiss (no missed-peak tokens); '<name>+nomiss'; v1-lite: lite (no relation bias, lambda 0, no pi), lite-row,
lite-nomiss.
"""
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as TF

import mc
import m_feats as F
import m_data as MDM

HP = {"d": 64, "heads": 4, "layers": 2, "ffn_mult": 4, "attn_dropout": 0.1, "ffn_dropout": 0.2, "lr": 4e-4, "wd": 0.05, "warmup": 300,
      "epochs": 16, "batch": 16, "clip": 1.0, "ema": 0.999, "n_miss": 8, "aux_lambda": 0.2, "eval_batch": 32}
BASE_SWITCHES = {"col_peaks": True, "aux": True, "rel_bias": True, "loss_flags": True, "miss": True, "pi": True}
_CFG = {"M-full": {}, "M-row": {"col_peaks": False}, "M-noaux": {"aux": False}, "M-norel": {"rel_bias": False, "loss_flags": False},
        "M-nomiss": {"miss": False}, "lite": {"rel_bias": False, "aux": False, "pi": False},
        "lite-row": {"rel_bias": False, "aux": False, "pi": False, "col_peaks": False},
        "lite-nomiss": {"rel_bias": False, "aux": False, "pi": False, "miss": False}}
SELECT_CONFIGS = ("M-full", "M-row", "M-noaux", "M-norel", "M-nomiss")
LITE_CONFIGS = ("lite", "lite-row", "lite-nomiss")
SELFCHECK_B_FLOOR = 1e-3


def switches(config):
    """Switches of a configuration name; '<name>+nomiss' adds miss = False."""
    base, _, extra = config.partition("+")
    if base not in _CFG or extra not in ("", "nomiss"):
        raise ValueError(f"unknown configuration {config}")
    sw = dict(BASE_SWITCHES)
    sw.update(_CFG[base])
    if extra == "nomiss":
        sw["miss"] = False
    return sw


CONFIGS = {n: switches(n) for n in list(_CFG) + [f"{n}+nomiss" for n in _CFG if switches(n)["miss"]]}


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class AxialLayer(nn.Module):
    def __init__(self, d, H, p_attn, p_ffn, ffn_mult):
        super().__init__()
        self.H, self.dh, self.p_attn = H, d // H, p_attn
        self.ln_r, self.qkv_r, self.o_r = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln_c, self.qkv_c, self.o_c = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln_f, self.f1, self.f2 = nn.LayerNorm(d), nn.Linear(d, ffn_mult * d), nn.Linear(ffn_mult * d, d)
        self.drop_f = nn.Dropout(p_ffn)

    def _attn(self, x, qkv, o, mask):
        """x [B, L, d] -> attention over L (mask broadcastable to [B, H, L, L]: bool True = attend, or additive float)."""
        B, L, d = x.shape
        q, k, v = qkv(x).view(B, L, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        if mask.dtype != torch.bool:
            mask = mask.to(q.dtype)
        a = TF.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p_attn if self.training else 0.0)
        return o(a.transpose(1, 2).reshape(B, L, d))

    def forward(self, x, row_mask, col_mask, n_col):
        U, K, L, d = x.shape
        x = x + self._attn(self.ln_r(x).reshape(U * K, L, d), self.qkv_r, self.o_r, row_mask).view(U, K, L, d)
        xc = x[:, :, :n_col].permute(0, 2, 1, 3).reshape(U * n_col, K, d)
        dc = self._attn(self.ln_c(xc), self.qkv_c, self.o_c, col_mask).view(U, n_col, K, d).permute(0, 2, 1, 3)
        x = torch.cat([x[:, :, :n_col] + dc, x[:, :, n_col:]], dim=2)
        return x + self.f2(self.drop_f(TF.silu(self.f1(self.ln_f(x)))))


class XencM(nn.Module):
    def __init__(self, sw, rho0, d=HP["d"], heads=HP["heads"], layers=HP["layers"], p_attn=HP["attn_dropout"], p_ffn=HP["ffn_dropout"],
                 ffn_mult=HP["ffn_mult"]):
        super().__init__()
        self.sw, self.d, self.H = dict(sw), d, heads
        self.e_pk, self.e_ev = _mlp(F.N_PEAK, 64, d), _mlp(F.N_EV, 64, d)
        self.e_miss, self.e_cls = _mlp(F.N_MISSF, 64, d), _mlp(F.N_CLS, 64, d)
        self.e_cond = nn.Linear(F.N_COND, d)
        self.type_emb = nn.Parameter(torch.randn(5, d) * 0.02)               # observed, missed x 3 families, CLS
        self.ln_obs, self.ln_miss, self.ln_cls = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.rel_w = nn.Parameter(torch.zeros(2, F.N_REL, heads)) if sw["rel_bias"] else None
        self.layers = nn.ModuleList([AxialLayer(d, heads, p_attn, p_ffn, ffn_mult) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(d)
        self.out_obs, self.out_cls = nn.Linear(d, 2), nn.Linear(d, 1)
        for m in (self.out_obs, self.out_cls):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.aux = nn.Linear(d, 1) if sw["aux"] else None
        self.beta = nn.Parameter(torch.zeros(1)) if sw["pi"] else None
        self.rho = nn.Parameter(torch.tensor(float(rho0)))
        self.v = nn.Parameter(torch.zeros(F.N_PHI))

    def alpha(self, phi):
        """alpha_l = softplus(rho + v . phi~_l) in float32 (outside any autocast: bf16 would round rho)."""
        with torch.autocast(device_type=phi.device.type, enabled=False):
            return TF.softplus(self.rho.float() + (phi.float() * self.v.float()).sum(dim=-1))

    def forward(self, t, want_aux=False):
        """t: to_device() output. Returns (e [Lb, K] float32, alpha [Lb] float32, aux logits [U, K, Pm] float32 or None)."""
        Lb, K = t["a_lin"].shape
        U, Pm, M = t["U"], t["Pm"], t["M"]
        alpha = self.alpha(t["phi"]).float()
        if U == 0:
            return torch.zeros(Lb, K, device=t["a_lin"].device), alpha, None
        d = self.d
        cond = self.e_cond(t["cond"])                                                   # [U, d]
        obs = self.e_pk(t["peak"])[:, None] + self.e_ev(t["ev"]) + cond[:, None, None] + self.type_emb[0]
        obs = self.ln_obs(obs)                                                          # [U, K, Pm, d]
        cls = self.ln_cls(self.e_cls(t["cls"]) + cond[:, None] + self.type_emb[4])[:, :, None]   # [U, K, 1, d]
        parts = [cls, obs]
        if M:
            fam = torch.arange(M, device=obs.device) // (M // 3)
            miss = self.ln_miss(self.e_miss(t["miss"]) + cond[:, None, None] + self.type_emb[1 + fam])
            parts.append(miss)
        L = 1 + Pm + M
        Lp = -(-L // 8) * 8
        if Lp > L:
            parts.append(torch.zeros(U, K, Lp - L, d, device=obs.device, dtype=obs.dtype))
        x = torch.cat([p.to(obs.dtype) for p in parts], dim=2)                         # [U, K, Lp, d]
        keyv = torch.zeros(U, K, Lp, dtype=torch.bool, device=x.device)
        keyv[:, :, 0] = True
        keyv[:, :, 1:1 + Pm] = t["peak_valid"][:, None, :]
        if M:
            keyv[:, :, 1 + Pm:1 + Pm + M] = t["miss_valid"]
        if self.rel_w is not None:
            bits = ((t["rel"][..., None] >> torch.arange(F.N_REL, device=x.device)) & 1).float()      # [U, Pm, Pm, 19]
            b0, b1 = bits @ self.rel_w[0], bits @ self.rel_w[1]                         # [U, Pm, Pm, H]
            ii = torch.arange(Pm, device=x.device)
            bias = torch.where((ii[:, None] < ii[None, :])[None, :, :, None], b0, b1).permute(0, 3, 1, 2)   # [U, H, Pm, Pm]
            full = torch.zeros(U, self.H, Lp, Lp, device=x.device, dtype=torch.float32)
            full[:, :, 1:1 + Pm, 1:1 + Pm] = bias
            neg = torch.where(keyv, 0.0, float("-inf"))                                # [U, K, Lp]
            row_mask = (full[:, None] + neg[:, :, None, None, :]).reshape(U * K, self.H, Lp, Lp)
        else:
            row_mask = keyv.reshape(U * K, 1, 1, Lp)
        n_col = 1 + Pm if self.sw["col_peaks"] else 1
        rv = t["urow_valid"]                                                            # [U, K]
        col_mask = rv[:, None, None, None, :].expand(U, n_col, 1, 1, K).reshape(U * n_col, 1, 1, K)
        for layer in self.layers:
            x = layer(x, row_mask, col_mask, n_col)
        h = self.ln_out(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            ho = h[:, :, 1:1 + Pm].float()
            o = self.out_obs(ho)                                                        # [U, K, Pm, 2]
            cv = t["cell_valid"]
            E = torch.where(cv, o[..., 0] + t["y"][:, None, :] * o[..., 1], 0.0).sum(dim=2) + self.out_cls(h[:, :, 0].float())[..., 0]
            E = torch.where(rv, E, 0.0)                                                 # [U, K]
            ul = t["unit_list"]
            if self.beta is not None:
                z = self.beta * t["gs"]                                                  # [U]
                zmax = torch.full((Lb,), float("-inf"), device=z.device).scatter_reduce(0, ul, z, reduce="amax")
                ez = torch.exp(z - zmax[ul])
                den = torch.zeros(Lb, device=z.device).index_add_(0, ul, ez)
                pi = ez / den[ul]
            else:
                pi = 1.0 / t["n_spec"][ul].float()
            e = torch.zeros(Lb, K, device=E.device).index_add_(0, ul, pi[:, None] * E)
            e = torch.where(t["row_valid"], e, 0.0)
            aux = None
            if want_aux and self.aux is not None:
                aux = self.aux(ho)[..., 0]                                              # [U, K, Pm]
        return e, alpha, aux


# ---------------------------------------------------------------------------------------------------------------------------------
GROUPS = (("peak", F.N_PEAK), ("ev", F.N_EV), ("miss", F.N_MISSF), ("cls", F.N_CLS), ("cond", F.N_COND), ("phi", F.N_PHI))


def norm_stats(MD, lists, n_miss=HP["n_miss"], batch=64, log=mc.log):
    """Mean / population SD per input column over the training cells (float64 from the host batches; device independent): PEAK over
    (unit, peak) weighted by the unit's valid rows, EV over valid cells, MISS over valid slots, CLS over valid (unit, row), COND over units
    weighted by valid rows, PHI over lists. Binary ({0, 1}) and constant columns keep (0, 1)."""
    acc = {g: [0.0, np.zeros(n), np.zeros(n), np.ones(n, bool)] for g, n in GROUPS}

    def add(g, x, w=None):
        x = np.asarray(x, np.float64)
        if len(x) == 0:
            return
        a = acc[g]
        if w is None:
            a[0] += len(x)
            a[1] += x.sum(axis=0)
            a[2] += (x * x).sum(axis=0)
        else:
            w = np.asarray(w, np.float64)
            a[0] += w.sum()
            a[1] += (w[:, None] * x).sum(axis=0)
            a[2] += (w[:, None] * x * x).sum(axis=0)
        a[3] &= np.all((x == 0) | (x == 1), axis=0)

    lists = np.asarray(lists, np.int64)
    order = lists[np.argsort(MD.pmax[lists], kind="stable")]
    t0 = time.monotonic()
    for s in range(0, len(order), batch):
        b = MDM.make_batch(MD, order[s:s + batch], miss=True, n_miss=n_miss)
        nrow = b["unit_row_valid"].sum(axis=1)
        pv = b["peak_valid"]
        add("peak", b["peak38"][pv], np.repeat(nrow, pv.sum(axis=1)))
        add("ev", b["ev35"][b["cell_valid"]])
        add("miss", b["miss"][b["miss_valid"]])
        add("cls", b["cls"][b["unit_row_valid"]])
        add("cond", b["cond"], nrow)
        add("phi", b["phi_raw"])
    out = {"cells": {}, "n_miss": n_miss, "lists": int(len(lists)), "seconds": round(time.monotonic() - t0, 1)}
    for g, n in GROUPS:
        cnt, s1, s2, is01 = acc[g]
        mu = s1 / max(cnt, 1e-12)
        sd = np.sqrt(np.maximum(s2 / max(cnt, 1e-12) - mu * mu, 0.0))
        keep = is01 | (sd <= 1e-12)
        out[g] = {"mean": np.where(keep, 0.0, mu).tolist(), "sd": np.where(keep, 1.0, sd).tolist(), "binary": is01.tolist()}
        out["cells"][g] = float(cnt)
    log(f"norm stats over {len(lists):,} lists: {out['cells']}; {out['seconds']} s")
    return out


def identity_norm():
    return {g: {"mean": [0.0] * n, "sd": [1.0] * n, "binary": [False] * n} for g, n in GROUPS}


def norm_tensors(norm, device):
    return {g: (torch.tensor(norm[g]["mean"], dtype=torch.float32, device=device), torch.tensor(norm[g]["sd"], dtype=torch.float32, device=device))
            for g, _ in GROUPS}


def to_device(b, nt, device, pin=False):
    """Host batch -> device tensors, standardised (float32) and zeroed where invalid."""
    def T(x, dtype=None):
        x = torch.as_tensor(x)
        if pin and device.type == "cuda":
            x = x.pin_memory()
        return x.to(device, dtype=dtype, non_blocking=pin)

    def std(name, x, valid):
        mu, sd = nt[name]
        z = (T(x, torch.float32) - mu) / sd
        return torch.where(T(valid)[..., None], z, 0.0) if valid is not None else z
    t = {"U": b["U"], "Pm": b["Pm"], "M": b["M"], "n_lists": b["n_lists"]}
    t["peak"] = std("peak", b["peak38"], b["peak_valid"])
    t["ev"] = std("ev", b["ev35"], b["cell_valid"])
    t["miss"] = std("miss", b["miss"], b["miss_valid"])
    t["cls"] = std("cls", b["cls"], b["unit_row_valid"])
    t["cond"] = std("cond", b["cond"], None)
    t["phi"] = std("phi", b["phi_raw"], None)
    for n in ("peak_valid", "cell_valid", "miss_valid", "row_valid", "active"):
        t[n] = T(b[n])
    t["urow_valid"] = T(b["unit_row_valid"])
    t["y"] = T(b["y"], torch.float32)
    t["rel"] = T(b["rel"], torch.int32)
    t["gs"] = T(b["gs"], torch.float32)
    t["unit_list"] = T(b["unit_list"], torch.int64)
    t["n_spec"] = T(b["n_spec"], torch.int64)
    t["a_lin"] = T(b["a_lin"], torch.float32)
    t["ans"] = T(b["ans"], torch.int64)
    t["w"] = T(b["w"], torch.float32)
    return t


def list_ce(e, alpha, t):
    """Weighted listwise softmax CE over the movable rows (float32): (loss, per-list CE)."""
    logit = alpha[:, None] * t["a_lin"] + e
    z = torch.where(t["row_valid"], logit, float("-inf"))
    lse = torch.logsumexp(z, dim=1)
    ans = t["ans"].clamp_min(0)
    ce = lse - logit.gather(1, ans[:, None])[:, 0]
    w = t["w"]
    return (w * ce).sum() / w.sum(), ce


def aux_ce(aux, t):
    """Per-peak column softmax CE over the movable rows of each unit, target = the answer row, weight w y_i / n spectra; / sum w."""
    ul = t["unit_list"]
    z = torch.where(t["urow_valid"][:, :, None], aux, float("-inf"))                  # [U, K, Pm]
    lse = torch.logsumexp(z, dim=1)                                                    # [U, Pm]
    ans = t["ans"][ul].clamp_min(0)
    za = aux.gather(1, ans[:, None, None].expand(-1, 1, aux.shape[2]))[:, 0]           # [U, Pm]
    wt = (t["w"][ul] / t["n_spec"][ul].float())[:, None] * t["y"] * t["peak_valid"]
    return (wt * (lse - za)).sum() / t["w"].sum()


# ---------------------------------------------------------------------------------------------------------------------------------
def eval_chunks(MD, lists, batch):
    """Deterministic evaluation chunks (sorted by the lists' largest peak count); returns (chunks, the order)."""
    lists = np.asarray(lists, np.int64)
    order = np.argsort(MD.pmax[lists], kind="stable")
    return [lists[order[s:s + batch]] for s in range(0, len(lists), batch)], order


def prefetched(fn, items, workers=2):
    """fn(item) for each item in order, up to `workers` items built ahead in threads (numpy releases the GIL in the heavy steps; same
    order, same content)."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    if not items:
        return
    with ThreadPoolExecutor(workers) as ex:
        q = deque()
        nxt = 0
        while nxt < len(items) and len(q) < workers + 1:
            q.append(ex.submit(fn, items[nxt]))
            nxt += 1
        while q:
            r = q.popleft().result()
            if nxt < len(items):
                q.append(ex.submit(fn, items[nxt]))
                nxt += 1
            yield r


@torch.no_grad()
def forward_lists(model, nt, MD, lists, device, sw, n_miss, labels=None, batch=None):
    """(e [n, Kmax], alpha [n], per-list CE [n] (lists with an answer; nan otherwise), row slots) in the order of `lists`, eval mode, fp32."""
    model.eval()
    batch = batch or HP["eval_batch"]
    chunks, order = eval_chunks(MD, lists, batch)
    n = len(lists)
    Kmax = int(max(2, MD.n_mov[lists].max() if n else 2))
    e_all = np.zeros((n, Kmax), np.float32)
    a_all = np.zeros(n, np.float32)
    ce_all = np.full(n, np.nan)
    pos = 0
    mk = lambda c: MDM.make_batch(MD, c, labels=labels, miss=sw["miss"], n_miss=n_miss, loss_flags=sw["loss_flags"])  # noqa: E731
    for b in prefetched(mk, chunks):
        t = to_device(b, nt, device)
        e, alpha, _ = model(t)
        idx = order[pos:pos + b["n_lists"]]
        e_all[idx, :e.shape[1]] = e.cpu().numpy()
        a_all[idx] = alpha.cpu().numpy()
        has = b["ans"] >= 0
        if has.any():
            _, ce = list_ce(e, alpha, t)
            ce_all[idx[has]] = ce.double().cpu().numpy()[has]
        pos += b["n_lists"]
    return e_all, a_all, ce_all


def predict_rows(model, norm, MD, lists, device, batch=None):
    """CONTRACT.md section 2: (logit, e) float64 per row of MD.rows_of(lists); logit = alpha_l a_lin + e; e = 0 on pinned rows and
    inactive lists; eval mode, float32 arithmetic."""
    lists = np.asarray(lists, np.int64)
    sw = model.sw
    n_miss = model.n_miss
    e_l, a_l, _ = forward_lists(model, norm, MD, lists, device, sw, n_miss, batch=batch)
    rows = MD.rows_of(lists)
    li = np.repeat(np.arange(len(lists)), MD.n_rows[lists])
    e = np.zeros(len(rows))
    mvr = ~MD.pinned[rows]
    # movable rank of each movable row within its list
    rank = np.cumsum(mvr) - 1 - np.repeat(np.r_[0, np.cumsum(MD.n_mov[lists])[:-1]], MD.n_rows[lists])
    act = MD.active[lists][li]
    sel = mvr & act
    e[sel] = e_l[li[sel], rank[sel]].astype(np.float64)
    logit = a_l[li].astype(np.float64) * MD.a_lin[rows] + e
    if not (np.isfinite(logit).all() and np.isfinite(e).all()):
        raise SystemExit("XENC-M: non-finite scores")
    return logit, e


# ---------------------------------------------------------------------------------------------------------------------------------
def build_model(config, rho0, hp=None, device="cpu"):
    hp = dict(HP, **(hp or {}))
    sw = switches(config)
    m = XencM(sw, rho0, d=hp["d"], heads=hp["heads"], layers=hp["layers"], p_attn=hp["attn_dropout"], p_ffn=hp["ffn_dropout"],
              ffn_mult=hp["ffn_mult"]).to(device)
    m.config, m.n_miss, m.hp = config, hp["n_miss"], hp
    return m


def load_model(path, device):
    """(model, norm tensors, checkpoint) of a model.pt (eval mode)."""
    device = torch.device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("arch") != "xenc_m":
        raise SystemExit(f"{path}: arch {ck.get('arch')}")
    m = build_model(ck["config"], 0.0, ck["hp"], device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, norm_tensors(ck["norm"], device), ck


def standin(kind, device, seed, config="M-full", hp=None):
    """A model of the registered shape with alpha = 1 (rho = softplus^-1(1), v = 0) and identity standardisation: 'zero' keeps the output
    layers zero (e = 0, logit = a_lin: X = W), 'random' draws them (fixed seed)."""
    device = torch.device(device)
    torch.manual_seed(seed)
    m = build_model(config, math.log(math.expm1(1.0)), hp, device)
    if kind == "random":
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for lin in (m.out_obs, m.out_cls):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.5)
                lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * 0.5)
            if m.rel_w is not None:
                m.rel_w.copy_(torch.randn(m.rel_w.shape, generator=g) * 0.5)
            if m.beta is not None:
                m.beta.copy_(torch.randn(1, generator=g))
    elif kind != "zero":
        raise ValueError(kind)
    m.eval()
    return m, norm_tensors(identity_norm(), device), {"kind": f"xenc_m_{kind}", "seed": seed, "config": config}


# ---------------------------------------------------------------------------------------------------------------------------------
def base_arrays(MD, lists, labels=None):
    """a_lin per row, local list index, local answer row, w, movable mask of these lists (P1's base_ce_np layout)."""
    rows = MD.rows_of(lists)
    nr = MD.n_rows[lists]
    rl = np.repeat(np.arange(len(lists)), nr)
    r0 = np.r_[0, np.cumsum(nr)[:-1]]
    lab = (labels if labels is not None else MD.ans_mov)[lists]
    mv = ~MD.pinned[rows]
    # answer row = the lab-th movable row of the list
    mv_rank = np.cumsum(mv) - 1 - np.repeat(np.r_[0, np.cumsum(MD.n_mov[lists])[:-1]], nr)
    ans_row = np.full(len(lists), -1, np.int64)
    hit = mv & (mv_rank == np.repeat(lab, nr))
    ans_row[rl[hit]] = np.flatnonzero(hit)
    if (ans_row < 0).any():
        raise SystemExit("base arrays: a list without its movable answer")
    return MD.a_lin[rows], rl, ans_row, np.nan_to_num(MD.w_train[lists]), mv, r0


def base_ce_np(a_rows, row_list, ans_row, w, alpha, movable):
    z = np.where(movable, alpha * np.asarray(a_rows, np.float64), -np.inf)
    n = len(w)
    m = np.full(n, -np.inf)
    np.maximum.at(m, row_list, z)
    s = np.bincount(row_list, weights=np.exp(z - m[row_list]), minlength=n)
    ce = m + np.log(s) - z[ans_row]
    return float((w * ce).sum() / w.sum()), ce


def alpha0_search(MD, lists, labels=None):
    """argmin_alpha > 0 of the base-only weighted list CE (movable rows; P1's golden section; shuffled labels: P1's 400-point grid)."""
    a, rl, ar, w, mv, _ = base_arrays(MD, lists, labels)
    f = lambda la: base_ce_np(a, rl, ar, w, math.exp(la), mv)[0]  # noqa: E731
    if labels is not None:
        best = min((f(la), la) for la in np.linspace(math.log(1e-4), math.log(1e2), 400))
        return math.exp(best[1]), best[0]
    lo, hi = math.log(1e-4), math.log(1e2)
    g = (math.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
        if hi - lo < 1e-10:
            break
    la = 0.5 * (lo + hi)
    return math.exp(la), f(la)


def shuffled_labels(MD, lists, seed):
    """P1's rule (xenc_train.shuffled_labels): per list a uniformly drawn movable row (rng 1000 + seed, in the given list order)."""
    rng = np.random.default_rng(1000 + seed)
    lab = MD.ans_mov.copy()
    u = rng.random(len(lists))
    for j, i in enumerate(lists):
        lab[i] = min(int(u[j] * MD.n_mov[i]), MD.n_mov[i] - 1)
    return lab


def paired_dev(ce0, ce_sel, w, groups):
    import xenc_train as XT
    return XT.paired_dev(ce0, ce_sel, w, groups)


def param_groups(model, wd):
    decay, keep = [], []
    for n, p in model.named_parameters():
        if p.ndim == 2 and n.endswith("weight") and not n.startswith("type_emb"):
            decay.append(p)
        else:
            keep.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": keep, "weight_decay": 0.0}]


def lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * min(step - warmup, max(total - warmup, 1)) / max(total - warmup, 1)))
    return f


def train_batches(MD, lists, rng, batch):
    """One epoch's batches: lists sorted by their largest peak count with random ties (bucketing), cut into batches of `batch`, the batch
    order permuted (numpy rng: the only randomness of the data order)."""
    lists = np.asarray(lists, np.int64)
    order = np.lexsort((rng.random(len(lists)), MD.pmax[lists]))
    chunks = [lists[order[s:s + batch]] for s in range(0, len(lists), batch)]
    perm = rng.permutation(len(chunks))
    return [chunks[i] for i in perm]


class GpuRounds:
    """The machine's GPU convention (P1's GpuGate: wait while /tmp/casmi_gpu_priority exists, hold /tmp/casmi_gpu.lock) in rounds of
    round_steps steps (800: about 16 s at 20 ms a step), the lock released for `gap` seconds between rounds; a no-op on the CPU."""

    def __init__(self, device, round_steps=800, gap=1.0, max_wait_min=600.0, log=mc.log):
        self.cuda = device.type == "cuda"
        self.round_steps, self.gap, self.n = round_steps, gap, 0
        self.gate = None
        self.log = log
        if self.cuda:
            from xenc_export import GpuGate
            self.gate = GpuGate(max_wait_min)
        self.held = False

    def enter(self):
        if self.cuda and not self.held:
            if not self.gate.acquire():
                raise SystemExit("GPU lock not obtained within the wait limit")
            self.held = True
            self.n = 0

    def exit(self):
        if self.cuda and self.held:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.gate.release()
            self.held = False
            if self.gap:
                time.sleep(self.gap)

    def tick(self):
        self.n += 1
        if self.cuda and self.n >= self.round_steps:
            self.exit()
            self.enter()


def save_atomic(obj, path):
    import os
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(MD, train_l, dev_l, norm, config, seed, device, epochs=None, hp=None, labels=None, ckpt_path=None, stop_after=0, rounds=None,
        log=mc.log, max_steps=0, spec=None):
    """Train one XENC-M run (see the module docstring). Returns (model with the selected EMA weights, record). ckpt_path: checkpoint
    every epoch and resume from it when it exists (spec must match). stop_after: raise SystemExit after that epoch (resume test).
    max_steps: timing smoke only (stop the epoch loop after that many steps, no selection)."""
    hp = dict(HP, **(hp or {}))
    epochs = epochs or hp["epochs"]
    sw = switches(config)
    device = torch.device(device)
    cuda = device.type == "cuda"
    rounds = rounds or GpuRounds(device, log=log)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a0, ce0_train = alpha0_search(MD, train_l, labels)
    rho0 = math.log(math.expm1(a0))
    tag = f"[xenc_m {config} s{seed}{' shuffled' if labels is not None else ''}]"
    want = dict(spec or {}, config=config, seed=seed, epochs=epochs, hp=hp, train_lists=int(len(train_l)), dev_lists=int(len(dev_l)),
                shuffled=labels is not None)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False) if (ckpt_path is not None and ckpt_path.is_file()) else None
    if ck is not None and (ck["spec"] != want or ck["a0"] != a0):
        raise SystemExit(f"{ckpt_path}: checkpoint of another run ({ck['spec']} / a0 {ck['a0']}) than {want} / a0 {a0}")
    model = build_model(config, rho0, hp, "cpu")                 # built on the CPU (same RNG draws), moved inside the GPU lock
    model_eval = build_model(config, rho0, hp, "cpu")
    rounds.enter()
    try:
        model, model_eval = model.to(device), model_eval.to(device)
        ema = {n: p.detach().clone().float() for n, p in model.named_parameters()}
        nt = norm_tensors(norm, device)
        opt = torch.optim.AdamW(param_groups(model, hp["wd"]), lr=hp["lr"])
        spe = math.ceil(len(train_l) / hp["batch"])
        total = spe * epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, hp["warmup"]))
        bf16 = cuda and not hp.get("no_bf16", False)

        def evaluate_ema():
            model_eval.load_state_dict({n: v.to(model_eval.state_dict()[n].dtype) for n, v in ema.items()}, strict=False)
            _, _, ce = forward_lists(model_eval, nt, MD, dev_l, device, sw, hp["n_miss"], labels=labels)
            w = np.nan_to_num(MD.w_train[dev_l])
            return float((w * ce).sum() / w.sum()), ce

        if ck is None:
            dev0, ce_dev0 = evaluate_ema()
            a_, rl, ar, w_, mv, _ = base_arrays(MD, dev_l, labels)
            ref = base_ce_np(a_, rl, ar, w_, a0, mv)[0]
            e0, _, _ = forward_lists(model_eval, nt, MD, dev_l, device, sw, hp["n_miss"], labels=labels)
            selfcheck = {"max_abs_e_at_start_dev": float(np.abs(e0).max()) if e0.size else 0.0, "dev_loss_model_at_start": dev0,
                         "dev_loss_base_only_numpy": ref, "abs_diff": abs(dev0 - ref)}
            selfcheck["pass"] = bool(selfcheck["abs_diff"] <= 1e-5 and selfcheck["max_abs_e_at_start_dev"] == 0.0)
            best, best_ep, best_state, best_ce = dev0, 0, {n: v.detach().cpu().clone() for n, v in ema.items()}, ce_dev0
            hist = [{"epoch": 0, "dev": dev0, "train": ce0_train, "alpha0": a0}]
            start_ep, resumed = 1, None
            log(f"{tag} alpha0 {a0:.6f}; self-check (a) pass {selfcheck['pass']} (|diff| {selfcheck['abs_diff']:.2e})")
        else:
            model.load_state_dict(ck["model"])
            for n in ema:
                ema[n].copy_(ck["ema"][n].to(device))
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            rng.bit_generator.state = ck["rng"]
            torch.set_rng_state(ck["torch_cpu_rng"])
            if cuda and ck["torch_cuda_rng"] is not None:
                torch.cuda.set_rng_state(ck["torch_cuda_rng"])
            best, best_ep, best_ce, hist, selfcheck = ck["best"], ck["best_ep"], ck["best_ce"], ck["hist"], ck["selfcheck"]
            best_state = ck["best_state"]
            dev0, ce_dev0 = ck["dev0"], ck["ce_dev0"]
            start_ep, resumed = ck["epoch"] + 1, ck["epoch"]
            log(f"{tag} resumed after epoch {ck['epoch']}")
            del ck
        lam = hp["aux_lambda"] if sw["aux"] else 0.0
        mk = lambda c: MDM.make_batch(MD, c, labels=labels, miss=sw["miss"], n_miss=hp["n_miss"], loss_flags=sw["loss_flags"])  # noqa: E731
        steps_done, step_times, wall_times = 0, [], []
        t_last = time.monotonic()
        for ep in range(start_ep, epochs + 1):
            model.train()
            chunks = train_batches(MD, train_l, rng, hp["batch"])
            tl = tw = ta = 0.0
            t1 = time.monotonic()
            for b in prefetched(mk, chunks):
                ts = time.monotonic()
                t = to_device(b, nt, device, pin=cuda)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    e, alpha, aux = model(t, want_aux=lam > 0)
                loss, _ = list_ce(e, alpha, t)
                tot = loss + (lam * aux_ce(aux, t) if lam > 0 else 0.0)
                opt.zero_grad(set_to_none=True)
                tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), hp["clip"])
                opt.step()
                sched.step()
                with torch.no_grad():
                    for n_, p in model.named_parameters():
                        ema[n_].mul_(hp["ema"]).add_(p.detach().float(), alpha=1.0 - hp["ema"])
                wsum = float(t["w"].sum())
                tl += float(loss.detach()) * wsum
                ta += float(tot.detach()) * wsum
                tw += wsum
                rounds.tick()
                steps_done += 1
                if max_steps:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    step_times.append(now - ts)
                    wall_times.append(now - t_last)
                    t_last = now
                    if steps_done >= max_steps:
                        break
            if max_steps:
                rounds.exit()
                return model, {"timing_steps": steps_done, "step_seconds": step_times, "wall_seconds_per_step": wall_times,
                               "epoch_seconds_partial": time.monotonic() - t1}
            dv, ce_dv = evaluate_ema()
            hist.append({"epoch": ep, "dev": dv, "train": tl / max(tw, 1e-12), "train_total": ta / max(tw, 1e-12),
                         "alpha_rho": float(model.rho.detach()), "seconds": round(time.monotonic() - t1, 1)})
            if dv < best:
                best, best_ep, best_ce = dv, ep, ce_dv
                best_state = {n: v.detach().cpu().clone() for n, v in ema.items()}
            log(f"{tag} epoch {ep}: {hist[-1]['seconds']} s")
            if ckpt_path is not None:
                save_atomic({"epoch": ep, "model": model.state_dict(), "ema": {n: v.detach().cpu() for n, v in ema.items()},
                             "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                             "torch_cpu_rng": torch.get_rng_state(), "torch_cuda_rng": torch.cuda.get_rng_state() if cuda else None,
                             "best": best, "best_ep": best_ep, "best_ce": best_ce, "best_state": best_state, "hist": hist, "selfcheck": selfcheck,
                             "a0": a0, "dev0": dev0, "ce_dev0": ce_dev0, "spec": want}, ckpt_path)
            if stop_after and ep == stop_after:
                raise SystemExit(f"{tag} test stop after epoch {ep} (resume test)")
        model_eval.load_state_dict({n: v.to(device) for n, v in best_state.items()}, strict=False)
        model_eval.eval()
    finally:
        rounds.exit()
    paired = paired_dev(ce_dev0, best_ce, np.nan_to_num(MD.w_train[dev_l]), MD.qidx_base[dev_l])
    rec = {"arch": "xenc_m", "config": config, "switches": sw, "seed": seed, "epochs": epochs, "hp": hp, "alpha0": a0, "rho0": rho0,
           "train_ce_base_only_at_alpha0": ce0_train, "selected_epoch": best_ep, "selected_dev": best, "history": hist,
           "selfcheck": selfcheck, "dev_paired_selected_vs_epoch0": paired, "bf16_training": bool(bf16), "resumed_after_epoch": resumed,
           "shuffle_labels": labels is not None, "dev_ce_selected_per_list": None}
    if labels is not None:
        improvement = dev0 - best
        bound = max(2.0 * paired["se_lists_independent"], SELFCHECK_B_FLOOR)
        rec["selfcheck_b_shuffled_labels"] = {"selected_epoch": best_ep, "improvement_on_epoch0": improvement, "bound_max_2se_1e-3": bound,
                                              "pass": bool(improvement < bound)}
    model_eval.best_ce = best_ce
    model_eval.ce_dev0 = ce_dev0
    return model_eval, rec


def save_model(model, norm, rec, path, extra=None):
    ck = {"arch": "xenc_m", "config": model.config, "switches": model.sw, "hp": model.hp, "state_dict": model.state_dict(), "norm": norm,
          "feature_version": F.FEATURE_VERSION, "seed": rec.get("seed"), "alpha0": rec.get("alpha0"), "selected_epoch": rec.get("selected_epoch"),
          "shuffle_labels": rec.get("shuffle_labels", False)}
    ck.update(extra or {})
    save_atomic(ck, path)
