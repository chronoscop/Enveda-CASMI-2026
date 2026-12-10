"""XENC-M in the submission: the full peak-aligned matcher (TUNE registration runs/probes/tune1206/registration.md appendix R22 with
supplements 1, 2, 5, 6, 9 and 10; design runs/probes/xenc/m/design_m.md 3.8), run by casmi.submission.xenc when the overlay's
xenc_spec.json says "arch": "xenc_m". The evidence (the five final forward models' per-peak values on each molecule's top K = 50 S-arm
rows), the pins (official key in K_train), the per-molecule fallback with its 10% budget and the manifest are xenc.py's, shared with P2.

The research code this module mirrors (logic unchanged; sha256 of the registered files, R22 supplements 5 / 6):
  m_feats.py  1e8a5988eaad1594e4b60a5645acdf2f6c79bbb02120b5fc00018a1df2f48432  copied byte for byte as casmi/submission/xenc_m_feats.py
  m_data.py   29d8b06542a3bb1dfef4c68d2c387213b0cdbd95e86d2fb49b4a789ae278991c  build_unit's per-list / per-row / per-LP quantities
              (block_inputs below) and make_batch (make_batch below, without the training labels and weights)
  xenc_m.py   9faf1ae0b1e918721cca73933d9e5a7184002abef67ca7a49eca9dd6600a8f51  the model (_mlp, AxialLayer, XencM, switches,
              build_model, load_model, norm_tensors, to_device) and its scoring (forward_lists, predict_rows; float32, eval mode)
(all under /root/wt-xenc/scripts/probes/xenc/m/, branch xenc).

Per molecule (one list): rows = the K list rows in S order (pos 1..n), pinned = official key in K_train, u = the S arm's unshifted
fused score, final = its final score (u + the source shift o). The network sees only the unshifted space (F2, R22-b item 1):
  a_u   = (u - mean_K(u)) / sd_K(u)          (m_feats.z_by_list, the pandas route of names.a: bit for bit the research's a^u)
  a_lin = (final - mean_K(u)) / sd_K(u)      (the same route; = a_u + o / sd_K: the logit's linear term, so e = 0 keeps the S list)
  phi   = [ln max(sd_K(u), 1e-6), (max - second max of u over the movable rows) / sd_K, s* (missing -> 0, counted), mean peaks / 64]
  logit = alpha_l(phi) a_lin + e,  e = 0 on pinned rows and on inactive lists (no used spectrum or < 2 movable rows).
Pinned rows never enter the network (no token, no key of the column attention, not in the movable-row statistics); only the movable
rows are re-ordered among themselves (xenc.reorder_positions). The 15 fold matchers' logits are averaged (R22-e, R20 supplement 5).

Scoring chunks: the research's (xenc_m.eval_chunks: the lists sorted by their largest peak count, stable, 32 per chunk), so a CPU run
over the same lists reproduces the research logits bit for bit (predict_rows is not invariant to the chunk's composition: padding to
the chunk's largest row and peak counts moves the float32 results by up to about 2e-5). On CUDA a chunk whose row-attention mask
(units x movable rows x padded tokens^2) exceeds CUDA_CELLS is split into consecutive sub-chunks (T4 memory; the research's GPU run
of the external batch othernp hit a 9.4 GB per-process cap with 32 lists); a CUDA out-of-memory error moves that sub-chunk to the CPU.
"""
from __future__ import annotations

import math

import numpy as np

from . import xenc_m_feats as F

ARCH = "xenc_m"
CHUNK_LISTS = 32                 # xenc_m.HP["eval_batch"]: lists per scoring chunk (the research's predict_rows default)
CUDA_CELLS = 25_000_000          # CUDA only: units x movable rows x Lp^2 per sub-chunk (the row mask: x 4 heads x 4 bytes = 400 MB)
FEATURE_NAMES = {"peak": list(F.PEAK_NAMES), "ev": list(F.EV_NAMES), "miss": list(F.MISS_NAMES), "cls": list(F.CLS_NAMES),
                 "cond": list(F.COND_NAMES), "phi": list(F.PHI_NAMES)}
RESEARCH_SHA256 = {"m_feats.py": "1e8a5988eaad1594e4b60a5645acdf2f6c79bbb02120b5fc00018a1df2f48432",
                   "m_data.py": "29d8b06542a3bb1dfef4c68d2c387213b0cdbd95e86d2fb49b4a789ae278991c",
                   "xenc_m.py": "9faf1ae0b1e918721cca73933d9e5a7184002abef67ca7a49eca9dd6600a8f51"}

# ---------------------------------------------------------------------------------------------------------------------------------
# the model (xenc_m.py: HP, switches, _mlp, AxialLayer, XencM, build_model; unchanged)
HP = {"d": 64, "heads": 4, "layers": 2, "ffn_mult": 4, "attn_dropout": 0.1, "ffn_dropout": 0.2, "lr": 4e-4, "wd": 0.05, "warmup": 300,
      "epochs": 16, "batch": 16, "clip": 1.0, "ema": 0.999, "n_miss": 8, "aux_lambda": 0.2, "eval_batch": 32}
BASE_SWITCHES = {"col_peaks": True, "aux": True, "rel_bias": True, "loss_flags": True, "miss": True, "pi": True}
_CFG = {"M-full": {}, "M-row": {"col_peaks": False}, "M-noaux": {"aux": False}, "M-norel": {"rel_bias": False, "loss_flags": False},
        "M-nomiss": {"miss": False}, "lite": {"rel_bias": False, "aux": False, "pi": False},
        "lite-row": {"rel_bias": False, "aux": False, "pi": False, "col_peaks": False},
        "lite-nomiss": {"rel_bias": False, "aux": False, "pi": False, "miss": False}}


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


def _modules():
    """The torch model classes (built on first use: torch is imported lazily, as everywhere in casmi.submission)."""
    global _MODEL_CLASSES
    if _MODEL_CLASSES is not None:
        return _MODEL_CLASSES
    import torch
    from torch import nn
    import torch.nn.functional as TF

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

    _MODEL_CLASSES = {"XencM": XencM, "AxialLayer": AxialLayer}
    return _MODEL_CLASSES


_MODEL_CLASSES = None


def build_model(config, rho0, hp=None, device="cpu"):
    hp = dict(HP, **(hp or {}))
    sw = switches(config)
    m = _modules()["XencM"](sw, rho0, d=hp["d"], heads=hp["heads"], layers=hp["layers"], p_attn=hp["attn_dropout"], p_ffn=hp["ffn_dropout"],
                            ffn_mult=hp["ffn_mult"]).to(device)
    m.config, m.n_miss, m.hp = config, hp["n_miss"], hp
    return m


GROUPS = (("peak", F.N_PEAK), ("ev", F.N_EV), ("miss", F.N_MISSF), ("cls", F.N_CLS), ("cond", F.N_COND), ("phi", F.N_PHI))


def norm_tensors(norm, device):
    import torch
    return {g: (torch.tensor(norm[g]["mean"], dtype=torch.float32, device=device), torch.tensor(norm[g]["sd"], dtype=torch.float32, device=device))
            for g, _ in GROUPS}


class MatcherM:
    """One XENC-M fold matcher of the overlay (a training run's model.pt, byte for byte: the selected EMA weights, the configuration, the
    hyperparameters and the input standardisation of its training cells; xenc_m.load_model), in eval mode, float32."""

    def __init__(self, path, device):
        import torch
        from pathlib import Path
        ck = torch.load(path, map_location=device, weights_only=False)
        name = Path(path).name
        if ck.get("arch") != ARCH:
            raise ValueError(f"{name}: arch {ck.get('arch')!r}, not {ARCH}")
        if ck.get("feature_version") != F.FEATURE_VERSION:
            raise ValueError(f"{name}: feature version {ck.get('feature_version')!r}, this module's {F.FEATURE_VERSION}")
        if ck.get("shuffle_labels"):
            raise ValueError(f"{name}: a shuffled-label self-check model")
        norm = ck["norm"]
        for g, n in GROUPS:
            if len(norm[g]["mean"]) != n or len(norm[g]["sd"]) != n:
                raise ValueError(f"{name}: standardisation of {g} has {len(norm[g]['mean'])} columns, the features {n}")
        self.model = build_model(ck["config"], 0.0, ck["hp"], device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.norm = norm
        self.nt = norm_tensors(norm, device)
        self.device = device
        self.config, self.sw, self.n_miss = ck["config"], self.model.sw, int(ck["hp"]["n_miss"])
        self.alpha = float(torch.nn.functional.softplus(self.model.rho.detach().float()))   # alpha at phi~ = 0 (the record only)
        self.meta = {"fold_k": ck.get("fold_k"), "seed": ck.get("seed"), "config": ck.get("config"), "selected_epoch": ck.get("selected_epoch"),
                     "alpha0": ck.get("alpha0")}
        self._cpu = None

    def on_cpu(self):
        """A CPU copy (lazily; the CUDA out-of-memory fallback of one sub-chunk)."""
        import copy
        import torch
        if self._cpu is None:
            cpu = torch.device("cpu")
            self._cpu = (copy.deepcopy(self.model).to(cpu).eval(), norm_tensors(self.norm, cpu))
        return self._cpu


# ---------------------------------------------------------------------------------------------------------------------------------
# inputs (m_data.build_unit's quantities on one block's evidence; m_data.make_batch)
class MInputs:
    """The network inputs of a set of lists, in m_data.MData's layout (attribute names and meanings unchanged), built from the
    submission's block layout and evidence (xenc.layout / fwd_detail / ff_detail) instead of a research data unit:
      lists  n_rows, row0, n_mov, n_spec, active, leader, phi_raw, s_star, lspec [I, max used spectra] (spectrum index, -1 padding)
      rows   row_list, pos (1..n), pinned, u, final, a_u, a_lin, row_lp0
      LP     (row, used spectrum j): lp_pair, lp_spec, lp_cls (CLS22, float32)
      spec   spec_npk, spec_peak0, spec_rel0, spec_cond (COND13), spec_prec; per peak: peak38, peak_y; rel (flattened REL bit sets)
      pair   pair_pk0, pair_npk, miss_p / miss_mz / miss_loss / miss_valid / miss_cons [P, 24]; per pair-peak: ev9 (EV9)
    plus mov_rows, mov0, pmax (MData's derived arrays)."""

    LIST = ("n_rows", "row0", "n_mov", "n_spec", "active", "leader", "phi_raw", "s_star", "lspec")
    ROW = ("row_list", "pos", "pinned", "u", "final", "a_u", "a_lin", "row_lp0")
    LP = ("lp_pair", "lp_spec", "lp_cls")
    SPEC = ("spec_npk", "spec_peak0", "spec_rel0", "spec_cond", "spec_prec")
    PEAK = ("peak38", "peak_y")
    PAIR = ("pair_pk0", "pair_npk", "miss_p", "miss_mz", "miss_loss", "miss_valid", "miss_cons")

    def __init__(self, **arrays):
        for k, v in arrays.items():
            setattr(self, k, v)
        self.n = len(self.n_rows)
        self._derive()

    def _derive(self):
        mvr = np.flatnonzero(~self.pinned)
        self.mov_rows = mvr
        self.mov0 = np.r_[0, np.cumsum(self.n_mov)[:-1]].astype(np.int64)
        if not np.array_equal(np.bincount(self.row_list[mvr], minlength=self.n), self.n_mov):
            raise ValueError("movable-row counts")
        npk_l = np.where(self.lspec >= 0, self.spec_npk[np.maximum(self.lspec, 0)], 0)
        self.pmax = npk_l.max(axis=1) if self.n else np.zeros(0, np.int64)

    def rows_of(self, lists):
        lists = np.asarray(lists, np.int64)
        if len(lists) == 0:
            return np.zeros(0, np.int64)
        r0, nr = self.row0[lists], self.n_rows[lists]
        return np.repeat(r0 - np.r_[0, np.cumsum(nr)[:-1]], nr) + np.arange(int(nr.sum()))

    @classmethod
    def concat(cls, parts):
        """Lists / rows / LP entries / spectra / peaks / pairs / pair-peaks of several MInputs concatenated in the given order (offsets as
        m_data.MData's concatenation of units)."""
        parts = list(parts)
        if len(parts) == 1:
            return parts[0]
        out = {}
        width = max(p.lspec.shape[1] for p in parts)
        off = {"list": 0, "row": 0, "lp": 0, "spec": 0, "peak": 0, "rel": 0, "pair": 0, "pp": 0}
        acc = {k: [] for k in cls.LIST + cls.ROW + cls.LP + cls.SPEC + cls.PEAK + cls.PAIR + ("rel", "ev9")}
        for p in parts:
            for k in cls.LIST:
                v = getattr(p, k)
                if k == "row0":
                    v = v + off["row"]
                elif k == "lspec":
                    w = np.full((len(v), width), -1, np.int64)
                    w[:, :v.shape[1]] = np.where(v >= 0, v + off["spec"], -1)
                    v = w
                acc[k].append(v)
            for k in cls.ROW:
                v = getattr(p, k)
                v = v + off["list"] if k == "row_list" else (v + off["lp"] if k == "row_lp0" else v)
                acc[k].append(v)
            acc["lp_pair"].append(p.lp_pair + off["pair"])
            acc["lp_spec"].append(p.lp_spec + off["spec"])
            acc["lp_cls"].append(p.lp_cls)
            acc["spec_npk"].append(p.spec_npk)
            acc["spec_peak0"].append(np.where(p.spec_peak0 >= 0, p.spec_peak0 + off["peak"], -1))
            acc["spec_rel0"].append(np.where(p.spec_rel0 >= 0, p.spec_rel0 + off["rel"], -1))
            acc["spec_cond"].append(p.spec_cond)
            acc["spec_prec"].append(p.spec_prec)
            acc["peak38"].append(p.peak38)
            acc["peak_y"].append(p.peak_y)
            acc["rel"].append(p.rel)
            acc["pair_pk0"].append(p.pair_pk0 + off["pp"])
            for k in ("pair_npk", "miss_p", "miss_mz", "miss_loss", "miss_valid", "miss_cons"):
                acc[k].append(getattr(p, k))
            acc["ev9"].append(p.ev9)
            off = {"list": off["list"] + p.n, "row": off["row"] + len(p.pos), "lp": off["lp"] + len(p.lp_pair), "spec": off["spec"] + len(p.spec_npk),
                   "peak": off["peak"] + len(p.peak_y), "rel": off["rel"] + len(p.rel), "pair": off["pair"] + len(p.pair_npk),
                   "pp": off["pp"] + len(p.ev9)}
        for k, v in acc.items():
            out[k] = np.concatenate(v)
        return cls(**out)


def block_inputs(lay, ev, metas):
    """MInputs of one block: lay / ev = xenc.layout / the evidence arrays of the block (molecules in order; candidates = their list rows
    in S order); metas = per molecule {"pinned", "u", "final" (per row), "s_star" (float, NaN = missing)}. The quantities and their
    arithmetic are m_data.build_unit's (+ build_xp's PEAK38 / REL / COND13 / missed-peak consensus and _Export's EV9 / missed-peak
    arrays); the one difference: the CLS z groups (list, used spectrum) are keyed collision-free, the research's key list x 32 + j
    is the same partition for lists with fewer than 32 used spectra (all research data: at most 16)."""
    import pandas as pd
    I = len(metas)
    n_rows = np.asarray(lay["n_cand"], np.int64)
    if len(n_rows) != I:
        raise ValueError(f"layout of {len(n_rows)} molecules, {I} metas")
    row0 = np.cumsum(n_rows) - n_rows
    R = int(n_rows.sum())
    row_list = np.repeat(np.arange(I), n_rows)
    pos = np.arange(R, dtype=np.int64) - row0[row_list] + 1
    pinned = np.concatenate([np.asarray(m["pinned"], bool) for m in metas]) if I else np.zeros(0, bool)
    u = np.concatenate([np.asarray(m["u"], np.float64) for m in metas]) if I else np.zeros(0)
    final = np.concatenate([np.asarray(m["final"], np.float64) for m in metas]) if I else np.zeros(0)
    if not (len(pinned) == len(u) == len(final) == R):
        raise ValueError("rows of the metas differ from the layout's")
    a_u, sd_k = F.z_by_list(u, u, row_list)
    a_lin = F.z_by_list(u, final, row_list)[0]
    mv = ~pinned
    n_mov = np.bincount(row_list, weights=mv, minlength=I).astype(np.int64)
    n_spec = np.asarray(lay["n_used"], np.int64)
    # LP entries (row, used spectrum j); the layout's pairs are (molecule, used spectrum j, list row r) = pair0 + j * n + r
    n_lp_row = n_spec[row_list]
    row_lp0 = np.cumsum(n_lp_row) - n_lp_row
    L = int(n_lp_row.sum())
    lp_row = np.repeat(np.arange(R), n_lp_row)
    lp_j = np.arange(L, dtype=np.int64) - row_lp0[lp_row]
    cand_local = np.arange(R, dtype=np.int64) - row0[row_list]
    lp_pair = (np.asarray(lay["pair0"], np.int64)[row_list][lp_row] + lp_j * n_rows[row_list][lp_row] + cand_local[lp_row])
    if L and not np.array_equal(np.asarray(lay["pair_cand"])[lp_pair], np.arange(R)[lp_row]):
        raise ValueError("pair layout: candidate mismatch")
    lp_spec = np.asarray(lay["pair_spec"], np.int64)[lp_pair]
    maxs = int(n_spec.max()) if I else 0
    lspec = np.full((I, max(maxs, 1)), -1, np.int64)
    first_lp = row_lp0[row0] if I else np.zeros(0, np.int64)
    for j in range(maxs):
        has = n_spec > j
        lspec[has, j] = lp_spec[first_lp[has] + j]
    if L and not np.array_equal(lp_spec, lspec[row_list[lp_row], lp_j]):
        raise ValueError("an LP entry's spectrum differs from its list's j-th used spectrum")
    spec_npk = np.asarray(lay["spec_n_peaks"], np.int64)
    if L and not (np.array_equal(np.asarray(lay["pair_npk"], np.int64)[lp_pair], spec_npk[lp_spec]) and np.asarray(lay["spec_used"])[lp_spec].all()):
        raise ValueError("LP peak counts / used flags differ from the spectra")
    active = (n_spec >= 1) & (n_mov >= 2)
    # W's movable leader (largest u, ties: smallest position) and the lead gap over the movable rows (unshifted space)
    leader = np.zeros(I, np.int64)
    lead_gap = np.zeros(I)
    ok_sd = sd_k[row0] > 0 if I else np.zeros(0, bool)
    for i in range(I):
        r0, nr = row0[i], n_rows[i]
        m = mv[r0:r0 + nr]
        if m.sum() >= 1:
            uu = u[r0:r0 + nr][m]
            order = np.lexsort((np.arange(len(uu)), -uu))
            leader[i] = order[0]
            if len(uu) >= 2 and ok_sd[i]:
                lead_gap[i] = (uu[order[0]] - uu[order[1]]) / sd_k[r0]
    s_star = np.asarray([float(m["s_star"]) if m.get("s_star") is not None else np.nan for m in metas], np.float64)
    npk_l = np.where(lspec >= 0, spec_npk[np.maximum(lspec, 0)], 0)
    mean_npk = np.where(n_spec > 0, npk_l.sum(axis=1) / np.maximum(n_spec, 1), 0.0) / 64.0
    phi = (np.stack([np.log(np.maximum(sd_k[row0], 1e-6)), lead_gap, np.where(np.isfinite(s_star), s_star, 0.0), mean_npk], axis=1)
           if I else np.zeros((0, F.N_PHI)))
    # per spectrum (build_xp): PEAK38, REL bit sets, COND13
    used = np.asarray(lay["spec_used"], bool)
    p0 = np.asarray(lay["spec_peak0"], np.int64)
    prec = np.asarray(lay["spec_precursor"], np.float64)
    adduct = lay["spec_adduct"]
    mz_all, y_all = np.asarray(lay["spec_mz"], np.float64), np.asarray(lay["spec_y"], np.float64)
    peak = np.zeros((len(mz_all), F.N_PEAK), np.float32)
    rel0 = np.full(len(used), -1, np.int64)
    has_pk = used & (spec_npk > 0)
    sizes = np.where(has_pk, spec_npk * spec_npk, 0)
    rel0[has_pk] = (np.cumsum(sizes) - sizes)[has_pk]
    rel = np.zeros(int(sizes.sum()), np.uint32)
    for s in np.flatnonzero(has_pk):
        a, m = p0[s], spec_npk[s]
        peak[a:a + m] = F.peak_block(mz_all[a:a + m], y_all[a:a + m], prec[s]).astype(np.float32)
        rel[rel0[s]:rel0[s] + m * m] = F.relation_bits(mz_all[a:a + m], prec[s], adduct[s]).reshape(-1)
    cond = np.asarray(lay["spec_cond"], np.float32)
    if cond.shape[1] != 23:
        raise ValueError(f"condition vector width {cond.shape[1]}")
    cond13 = np.ascontiguousarray(cond[:, list(F.COND_KEEP)], np.float32)
    # per pair / pair-peak (_Export): EV9, the missed-peak entries, their validity and consensus
    P = int(lay["n_pairs_total"])
    pair_pk0 = np.asarray(lay["pair_pk0"], np.int64)
    pair_npk = np.asarray(lay["pair_npk"], np.int64)
    if not np.array_equal(pair_pk0, np.cumsum(pair_npk) - pair_npk):
        raise ValueError("pairs do not partition the per-peak arrays in pair order")
    bad = (np.stack([np.asarray(ev[f]["bad"], bool) for f in F.FAMILIES], axis=1) if P else np.zeros((0, len(F.FAMILIES)), bool))
    pp_pair = np.repeat(np.arange(P), pair_npk)
    q3 = np.stack([ev[f]["q"] for f in F.VOCAB], axis=1)
    e2 = np.stack([ev[f]["expl"] for f in F.FFAM], axis=1)
    l2 = np.stack([ev[f]["logq"] for f in F.FFAM], axis=1)
    h2 = np.stack([ev[f]["hit"] for f in F.FFAM], axis=1)
    ev9 = F.ev9_block(q3, e2, l2, h2, bad[pp_pair])
    del q3, e2, l2, h2
    miss_p = np.stack([ev[f]["miss_p"] for f in F.VOCAB], axis=1).reshape(P, 3 * F.N_MISS)
    miss_mz = np.stack([ev[f]["miss_mz"] for f in F.VOCAB], axis=1).reshape(P, 3 * F.N_MISS)
    miss_loss = np.stack([ev[f]["miss_loss"] for f in F.VOCAB], axis=1).reshape(P, 3 * F.N_MISS)
    valid3 = (miss_p.reshape(P, 3, F.N_MISS) > 0) & ~bad[:, :3, None]
    miss_cons = F.miss_consensus(miss_mz.reshape(P, 3, F.N_MISS), valid3).reshape(P, 3 * F.N_MISS)
    miss_valid = valid3.reshape(P, 3 * F.N_MISS)
    # CLS22 per LP entry
    sc = {}
    for f in F.FAMILIES:
        sc[f"{f}_ll"] = np.asarray(ev[f]["ll"])[lp_pair].astype(np.float64)
        sc[f"{f}_bad"] = np.asarray(ev[f]["bad"])[lp_pair].astype(bool)
    cls = np.zeros((L, F.N_CLS), np.float32)
    lp_mv = mv[lp_row]
    grp = row_list[lp_row] * max(maxs, 1) + lp_j
    cls[:, 0] = a_u[lp_row]
    for j, f in enumerate(F.FAMILIES):
        good = lp_mv & ~sc[f"{f}_bad"]
        z = F.z_within(sc[f"{f}_ll"], pd.factorize(grp)[0], good) if L else np.zeros(0)
        cls[:, 1 + j] = np.where(lp_mv & sc[f"{f}_bad"], F.FLOOR, z)
    for j, f in enumerate(F.VOCAB):
        cls[:, 6 + j] = np.asarray(ev[f]["cos"])[lp_pair]
        cls[:, 9 + j] = np.asarray(ev[f]["unm"])[lp_pair]
    for j, f in enumerate(F.FFAM):
        cls[:, 12 + j] = np.asarray(ev[f]["pnull"])[lp_pair]
        cls[:, 14 + j] = np.asarray(ev[f]["matched"])[lp_pair]
    for j, f in enumerate(F.FAMILIES):
        cls[:, 16 + j] = sc[f"{f}_bad"]
    cls[:, 21] = pair_npk[lp_pair] / 64.0
    if not np.isfinite(cls).all():
        raise ValueError("non-finite CLS features")
    return MInputs(n_rows=n_rows, row0=row0.astype(np.int64), n_mov=n_mov, n_spec=n_spec, active=active, leader=leader, phi_raw=phi,
                   s_star=s_star, lspec=lspec, row_list=row_list.astype(np.int64), pos=pos, pinned=pinned, u=u, final=final, a_u=a_u,
                   a_lin=a_lin, row_lp0=row_lp0.astype(np.int64), lp_pair=lp_pair, lp_spec=lp_spec, lp_cls=cls, spec_npk=spec_npk,
                   spec_peak0=p0, spec_rel0=rel0, spec_cond=cond13, spec_prec=prec, peak38=peak, peak_y=y_all.astype(np.float32), rel=rel,
                   pair_pk0=pair_pk0, pair_npk=pair_npk, miss_p=miss_p, miss_mz=miss_mz, miss_loss=miss_loss, miss_valid=miss_valid,
                   miss_cons=miss_cons, ev9=ev9)


def make_batch(MD, lists, miss=True, n_miss=F.N_MISS, loss_flags=True):
    """Host arrays of a batch of lists (m_data.make_batch, unchanged but for the training labels / weights it does not need here).
    Lists without units (inactive) still get their rows (a_lin; e = 0 in the model). Grid: units u = (active list, used spectrum j) x
    Km movable-row slots x Pm peaks (+ M missed slots)."""
    lists = np.asarray(lists, np.int64)
    Lb = len(lists)
    act = MD.active[lists]
    nmov = MD.n_mov[lists]
    Km = int(max(2, nmov.max() if Lb else 2))
    rg = np.full((Lb, Km), -1, np.int64)
    tot = int(nmov.sum())
    if tot:
        within = np.arange(tot) - np.repeat(np.cumsum(nmov) - nmov, nmov)
        rg[np.repeat(np.arange(Lb), nmov), within] = MD.mov_rows[np.repeat(MD.mov0[lists], nmov) + within]
    rvalid = rg >= 0
    b = {"n_lists": Lb, "Km": Km, "row_idx": rg, "row_valid": rvalid,
         "a_lin": np.where(rvalid, MD.a_lin[np.maximum(rg, 0)], 0.0), "phi_raw": MD.phi_raw[lists].astype(np.float64),
         "active": act, "n_spec": np.where(act, MD.n_spec[lists], 0)}
    nsp = b["n_spec"]
    ul = np.repeat(np.arange(Lb), nsp)
    uj = np.arange(int(nsp.sum())) - np.repeat(np.cumsum(nsp) - nsp, nsp)
    U = len(ul)
    spec_u = MD.lspec[lists[ul], uj] if U else np.zeros(0, np.int64)
    npk = MD.spec_npk[spec_u] if U else np.zeros(0, np.int64)
    Pm = int(max(1, npk.max() if U else 1))
    ii = np.arange(Pm)
    pvalid = ii[None, :] < npk[:, None]                                         # [U, Pm]
    urow = rg[ul]                                                               # [U, Km]
    uvalid = urow >= 0
    lp = np.where(uvalid, MD.row_lp0[np.maximum(urow, 0)] + uj[:, None], 0)
    pair = MD.lp_pair[lp]                                                       # [U, Km]
    cvalid = uvalid[:, :, None] & pvalid[:, None, :]                            # [U, Km, Pm]
    evi = np.where(cvalid, MD.pair_pk0[pair][:, :, None] + ii[None, None, :], 0)
    ev9 = MD.ev9[evi]
    ev9[~cvalid] = 0.0
    pki = np.where(pvalid, MD.spec_peak0[spec_u][:, None] + ii[None, :], 0)
    peak = MD.peak38[pki]
    peak[~pvalid] = 0.0
    if not loss_flags:
        peak[..., list(F.PEAK_LOSS_COLS)] = 0.0
    y = np.where(pvalid, MD.peak_y[pki], 0.0).astype(np.float32)
    reli = np.where(pvalid[:, :, None] & pvalid[:, None, :],
                    MD.spec_rel0[spec_u][:, None, None] + ii[None, :, None] * npk[:, None, None] + ii[None, None, :], 0)
    rel = np.where(pvalid[:, :, None] & pvalid[:, None, :], MD.rel[reli], 0).astype(np.int32)
    cls = MD.lp_cls[lp]
    cls[~uvalid] = 0.0
    leader_u = MD.leader[lists[ul]] if U else np.zeros(0, np.int64)
    ev35 = F.ev35_block(ev9, uvalid, leader_u) if U else np.zeros((0, Km, Pm, F.N_EV), np.float32)
    b.update({"U": U, "Pm": Pm, "unit_list": ul, "unit_j": uj, "npk": npk, "peak_valid": pvalid, "cell_valid": cvalid, "ev35": ev35,
              "peak38": peak, "y": y, "rel": rel, "cls": cls, "cond": MD.spec_cond[spec_u] if U else np.zeros((0, F.N_COND), np.float32),
              "gs": (npk / 64.0).astype(np.float32), "unit_row_valid": uvalid})
    if miss:
        sel = np.concatenate([np.arange(f * F.N_MISS, f * F.N_MISS + n_miss) for f in range(3)])
        mp = MD.miss_p[pair][:, :, sel]
        mvalid = MD.miss_valid[pair][:, :, sel] & uvalid[:, :, None]
        mm = MD.miss_mz[pair][:, :, sel]
        ml = MD.miss_loss[pair][:, :, sel]
        mcn = MD.miss_cons[pair][:, :, sel]
        prec = MD.spec_prec[spec_u] if U else np.zeros(0)
        mf = F.miss_block(mp, mm, ml, mcn, prec[:, None, None]).astype(np.float32) if U else np.zeros((0, Km, 3 * n_miss, F.N_MISSF), np.float32)
        mf[~mvalid] = 0.0
        b.update({"miss": mf, "miss_valid": mvalid, "M": 3 * n_miss})
    else:
        b.update({"miss": np.zeros((U, Km, 0, F.N_MISSF), np.float32), "miss_valid": np.zeros((U, Km, 0), bool), "M": 0})
    return b


# ---------------------------------------------------------------------------------------------------------------------------------
# scoring (xenc_m.to_device / eval_chunks / forward_lists / predict_rows; the host batch built once per chunk for every matcher)
RAW_FLOAT = (("peak", "peak38", "peak_valid"), ("ev", "ev35", "cell_valid"), ("miss", "miss", "miss_valid"), ("cls", "cls", "unit_row_valid"),
             ("cond", "cond", None), ("phi", "phi_raw", None))


def raw_tensors(b, device):
    """The host batch on the device, unstandardised (xenc_m.to_device's transfers; each matcher standardises its own copy)."""
    import torch
    T = lambda x: torch.as_tensor(x).to(device)  # noqa: E731
    r = {"U": b["U"], "Pm": b["Pm"], "M": b["M"], "n_lists": b["n_lists"]}
    for _, src, _ in RAW_FLOAT:
        r[src] = T(b[src])
    for n in ("peak_valid", "cell_valid", "miss_valid", "row_valid", "active", "unit_row_valid"):
        r[n] = T(b[n])
    r["y"] = T(b["y"]).to(torch.float32)
    r["rel"] = T(b["rel"]).to(torch.int32)
    r["gs"] = T(b["gs"]).to(torch.float32)
    r["unit_list"] = T(b["unit_list"]).to(torch.int64)
    r["n_spec"] = T(b["n_spec"]).to(torch.int64)
    r["a_lin"] = T(b["a_lin"]).to(torch.float32)
    return r


def standardised(r, nt):
    """xenc_m.to_device on the transferred batch: (x float32 - mean) / sd per input group, zeroed where invalid."""
    import torch
    t = {"U": r["U"], "Pm": r["Pm"], "M": r["M"], "n_lists": r["n_lists"]}
    for name, src, valid in RAW_FLOAT:
        mu, sd = nt[name]
        z = (r[src].to(torch.float32) - mu) / sd
        t[name] = torch.where(r[valid][..., None], z, 0.0) if valid is not None else z
    for n in ("peak_valid", "cell_valid", "miss_valid", "row_valid", "active"):
        t[n] = r[n]
    t["urow_valid"] = r["unit_row_valid"]
    for n in ("y", "rel", "gs", "unit_list", "n_spec", "a_lin"):
        t[n] = r[n]
    return t


def eval_chunks(MD, lists, batch=CHUNK_LISTS):
    """xenc_m.eval_chunks: the lists sorted by their largest peak count (stable), cut into chunks of `batch`; (chunks, the order)."""
    lists = np.asarray(lists, np.int64)
    order = np.argsort(MD.pmax[lists], kind="stable")
    return [lists[order[s:s + batch]] for s in range(0, len(lists), batch)], order


def cells(MD, lists, miss=True, n_miss=F.N_MISS):
    """Units x movable-row slots x padded tokens^2 of one chunk (the row-attention mask's size / 4 heads / 4 bytes)."""
    lists = np.asarray(lists, np.int64)
    act = MD.active[lists]
    U = int(np.where(act, MD.n_spec[lists], 0).sum())
    Km = int(max(2, MD.n_mov[lists].max() if len(lists) else 2))
    Pm = int(max(1, MD.pmax[lists][act].max() if act.any() else 1))
    L = 1 + Pm + (3 * n_miss if miss else 0)
    Lp = -(-L // 8) * 8
    return U * Km * Lp * Lp


def split_chunk(MD, chunk, cap, miss=True, n_miss=F.N_MISS):
    """Consecutive sub-chunks of a chunk (its pmax order kept), each within `cap` cells or a single list."""
    out, cur = [], []
    for li in chunk:
        if cur and cells(MD, cur + [li], miss, n_miss) > cap:
            out.append(np.asarray(cur, np.int64))
            cur = []
        cur.append(int(li))
    if cur:
        out.append(np.asarray(cur, np.int64))
    return out


def predict(matchers, MD, lists, device, cuda_cells=CUDA_CELLS, record=None):
    """Per matcher (logit, e), float64 per row of MD.rows_of(lists) (xenc_m.predict_rows: logit = alpha_l a_lin + e; e = 0 on pinned rows
    and inactive lists; eval mode, float32 arithmetic). One host batch per (sub-)chunk, transferred once, standardised per matcher.
    record: a dict that receives the chunk counts and CPU fallbacks."""
    import torch
    lists = np.asarray(lists, np.int64)
    m0 = matchers[0]
    sw, n_miss = m0.sw, m0.n_miss
    if any(m.sw != sw or m.n_miss != n_miss for m in matchers):
        raise ValueError("the matchers differ in configuration")
    n = len(lists)
    Kmax = int(max(2, MD.n_mov[lists].max() if n else 2))
    e_all = [np.zeros((n, Kmax), np.float32) for _ in matchers]
    a_all = [np.zeros(n, np.float32) for _ in matchers]
    chunks, order = eval_chunks(MD, lists)
    at = {int(li): j for j, li in enumerate(lists)}
    cuda = getattr(device, "type", str(device)) == "cuda"
    rec = {"chunks": len(chunks), "sub_chunks": 0, "cpu_fallback_sub_chunks": 0, "max_cells": 0}
    for chunk in chunks:
        subs = split_chunk(MD, chunk, cuda_cells, sw["miss"], n_miss) if cuda else [chunk]
        for sub in subs:
            rec["sub_chunks"] += 1
            rec["max_cells"] = max(rec["max_cells"], cells(MD, sub, sw["miss"], n_miss))
            b = make_batch(MD, sub, miss=sw["miss"], n_miss=n_miss, loss_flags=sw["loss_flags"])
            idx = np.asarray([at[int(li)] for li in sub], np.int64)
            dev = device
            try:
                with torch.no_grad():
                    r = raw_tensors(b, dev)
                    for k, m in enumerate(matchers):
                        e, alpha, _ = m.model(standardised(r, m.nt))
                        e_all[k][idx, :e.shape[1]] = e.cpu().numpy()
                        a_all[k][idx] = alpha.cpu().numpy()
                    del r
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                torch.cuda.empty_cache()
                rec["cpu_fallback_sub_chunks"] += 1
                cpu = torch.device("cpu")
                with torch.no_grad():
                    r = raw_tensors(b, cpu)
                    for k, m in enumerate(matchers):
                        model, nt = m.on_cpu()
                        e, alpha, _ = model(standardised(r, nt))
                        e_all[k][idx, :e.shape[1]] = e.numpy()
                        a_all[k][idx] = alpha.numpy()
    rows = MD.rows_of(lists)
    li = np.repeat(np.arange(n), MD.n_rows[lists])
    mvr = ~MD.pinned[rows]
    rank = np.cumsum(mvr) - 1 - np.repeat(np.r_[0, np.cumsum(MD.n_mov[lists])[:-1]], MD.n_rows[lists])
    sel = mvr & MD.active[lists][li]
    out = []
    for k in range(len(matchers)):
        e = np.zeros(len(rows))
        e[sel] = e_all[k][li[sel], rank[sel]].astype(np.float64)
        logit = a_all[k][li].astype(np.float64) * MD.a_lin[rows] + e
        if not (np.isfinite(logit).all() and np.isfinite(e).all()):
            raise ValueError("XENC-M: non-finite scores")
        out.append((logit, e))
    if record is not None:
        record.update(rec)
    return out


def standin_file(path, kind="random", seed=0, config="M-noaux", norm=None):
    """A model.pt of the registered shape for tests and wiring smokes (xenc_m.standin): alpha = 1, identity standardisation unless given;
    'zero' keeps the output layers 0 (e = 0: X = W), 'random' draws them and the relation bias / beta (fixed seed)."""
    import torch
    torch.manual_seed(seed)
    m = build_model(config, math.log(math.expm1(1.0)), None, "cpu")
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
            m.v.copy_(torch.randn(m.v.shape, generator=g) * 0.3)
    elif kind != "zero":
        raise ValueError(kind)
    norm = norm or {g: {"mean": [0.0] * n, "sd": [1.0] * n, "binary": [False] * n} for g, n in GROUPS}
    torch.save({"arch": ARCH, "config": config, "switches": m.sw, "hp": m.hp, "state_dict": m.state_dict(), "norm": norm,
                "feature_version": F.FEATURE_VERSION, "seed": seed, "alpha0": 1.0, "selected_epoch": 1, "shuffle_labels": False,
                "fold_k": 0, "standin": kind}, path)
    return path
