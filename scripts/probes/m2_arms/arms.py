"""Query logits of the G1 arms under every reading: production-style (mean over the bundle's spectra), merged (one input per polarity, mean over polarities), and the spectrum-blind controls of scripts/probes/m2_rank_blind.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import common as C
from common import FP
import fpnet_rewrite as N
from casmi.assets import read_json

CLIP = FP.LOGIT_CLIP


def majority_adduct_row(rows, adduct):
    """A row holding the group's most frequent adduct (ties: alphabetical, then the first such row)."""
    values = [str(adduct[r]) for r in rows]
    best = sorted(set(values), key=lambda v: (-values.count(v), v))[0]
    return rows[values.index(best)]


class M2Like:
    """Production transformer (2215 bits), arm A (wide bits), arm B (merged inputs at inference)."""

    def __init__(self, run, data, peaks, device, batch=1024):
        self.run = Path(run)
        cfg = read_json(self.run / "config.json")
        self.cfg, self.arm = cfg, cfg.get("arm", "production")
        fields = set(FP.TrainParams().as_dict())
        self.params = FP.TrainParams(**{k: v for k, v in cfg["train_params"].items() if k in fields})   # the 11-05 runs carry the removed ranking option's two fields
        self.n_bits = int(cfg.get("n_bits", FP.N_ECFP + FP.N_MACCS))
        self.wide = self.arm == "A"
        self.inputs, self.cond, self.peaks, self.device, self.batch = data["inputs"], data["cond"], peaks, device, batch
        keep = FP.N_TARGETS
        FP.N_TARGETS = self.n_bits
        self.model = FP.load_model(self.run / "fold_0" / "best.pt", self.inputs.n_cols, self.cond.shape[1], self.params, device)
        FP.N_TARGETS = keep
        self.floor = read_json(Path(data["binned_dir"]) / "manifest.json")["spec"]["params"]["floor"]
        self.primary = "merged" if self.arm == "B" else "mean"
        self.clipped = True

    @torch.no_grad()
    def _forward(self, mz, y, n, precursor, cond):
        """Clipped logits of the items (numpy or tensors on the device), short inputs together."""
        self.model.eval()
        d = self.device
        mz, y, n, precursor, cond = (torch.as_tensor(np.asarray(a), device=d) if not torch.is_tensor(a) else a for a in (mz, y, n, precursor, cond))
        order = torch.argsort(n, stable=True)
        out = torch.empty((len(n), self.n_bits), device=d)
        for s in range(0, len(n), self.batch):
            pick = order[s:s + self.batch]
            k = max(int(n[pick].max()), 1)
            out[pick] = self.model(mz[pick, :k], y[pick, :k], n[pick], precursor[pick], cond[pick]).float().clamp_(-CLIP, CLIP)
        return out

    def row_logits(self, peak_rows, keep_rows=None, peaks=True):
        """One logit vector per row: the peaks of peak_rows, precursor and condition of keep_rows; no peaks when peaks is False."""
        keep_rows = peak_rows if keep_rows is None else keep_rows
        s = self.inputs
        pr = torch.as_tensor(np.asarray(peak_rows, np.int64), device=self.device)
        kr = torch.as_tensor(np.asarray(keep_rows, np.int64), device=self.device)
        count = s.count[pr] if peaks else torch.zeros(len(pr), dtype=torch.int64, device=self.device)
        return self._forward(s.mz[pr], s.intensity[pr], count, s.precursor[kr], s.cond[kr])

    def mean_logits(self, peak_lists, keep_lists=None, peaks=True):
        """Production reading: mean of the bundle's spectra's clipped logits."""
        keep_lists = peak_lists if keep_lists is None else keep_lists
        owner = np.repeat(np.arange(len(peak_lists)), [len(r) for r in peak_lists])
        logits = self.row_logits(np.concatenate(peak_lists), np.concatenate(keep_lists), peaks)
        return _mean_by(logits, owner, len(peak_lists))

    def merged_logits(self, peak_lists, keep_lists=None, peaks=True):
        """Bundle merged per polarity of the kept rows; precursor = median, adduct = most frequent, energy fields over the members; mean over polarities. A polarity with one row is that row's own input."""
        keep_lists = peak_lists if keep_lists is None else keep_lists
        p, k = self.peaks, self.params.max_peaks
        s = self.inputs
        items_rows, items_keep, owner = [], [], []
        for q, (pr, kr) in enumerate(zip(peak_lists, keep_lists)):
            for part in C.polarity_groups(range(len(kr)), np.array([p.polarity[r] for r in kr])):
                items_rows.append(np.asarray([pr[i] for i in part], np.int64))
                items_keep.append(np.asarray([kr[i] for i in part], np.int64))
                owner.append(q)
        n_items = len(items_rows)
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in items_rows])]).astype(np.int64)
        flat = np.concatenate(items_rows)
        out_mz, out_y, out_n = np.zeros((n_items, k), np.float32), np.zeros((n_items, k), np.float32), np.zeros(n_items, np.int64)
        C.merge_item_rows(ptr, flat, p.mz, p.intensity, p.offsets, self.floor, C.MERGE_TOL, k, out_mz, out_y, out_n)
        cond = self.cond.detach().cpu().numpy()
        out_cond = np.zeros((n_items, cond.shape[1]), np.float32)
        out_prec = np.zeros(n_items, np.float32)
        single_item, single_peak = [], []
        for t in range(n_items):
            kr = items_keep[t]
            if len(kr) == 1:
                out_cond[t] = cond[kr[0]]
                out_prec[t] = p.precursor[kr[0]]
                single_item.append(t)
                single_peak.append(items_rows[t][0])
                continue
            out_cond[t] = cond[majority_adduct_row(kr.tolist(), p.adduct)]
            out_prec[t] = float(np.median(p.precursor[kr]))
            low, high = p.ce_low[kr], p.ce_high[kr]
            known = np.isfinite(low) & np.isfinite(high)
            out_cond[t, C.C_CE_MULTI] = 1.0
            out_cond[t, C.C_CE_LOW] = low[known].min() / 100.0 if known.any() else 0.0
            out_cond[t, C.C_CE_HIGH] = high[known].max() / 100.0 if known.any() else 0.0
            out_cond[t, C.C_CE_PRESENT] = float(known.any())
            out_cond[t, C.C_PRECURSOR] = out_prec[t] / 1000.0
        mz_t, y_t, n_t = torch.as_tensor(out_mz, device=self.device), torch.as_tensor(out_y.astype(np.float16), device=self.device), torch.as_tensor(out_n, device=self.device)
        if single_item:
            si = torch.as_tensor(np.asarray(single_item), device=self.device)
            sp = torch.as_tensor(np.asarray(single_peak, np.int64), device=self.device)
            mz_t[si], y_t[si], n_t[si] = s.mz[sp], s.intensity[sp], s.count[sp]
        if not peaks:
            n_t = torch.zeros_like(n_t)
        logits = self._forward(mz_t, y_t, n_t, torch.as_tensor(out_prec, device=self.device), torch.as_tensor(out_cond, device=self.device).to(self.cond.dtype))
        return _mean_by(logits, np.asarray(owner), len(peak_lists))

    def logits(self, peak_lists, keep_lists=None, peaks=True, mode=None):
        mode = mode or self.primary
        return self.merged_logits(peak_lists, keep_lists, peaks) if mode == "merged" else self.mean_logits(peak_lists, keep_lists, peaks)


class ArmC:
    """The FPNet rewrite: inputs built here, no logit clipping (as written)."""

    def __init__(self, run, data, peaks, device, batch=128):
        import train_c as TC
        self.run = Path(run)
        self.cfg, self.arm = read_json(self.run / "config.json"), "C"
        self.n_bits, self.wide = int(self.cfg["n_bits"]), True
        self.peaks, self.device, self.batch, self.TC = peaks, device, batch, TC
        self.primary = "merged"
        self.clipped = False
        known = np.isfinite(peaks.ce_low) & np.isfinite(peaks.ce_high)
        self.energy = np.where(known, (peaks.ce_low + peaks.ce_high) / 2.0, np.nan)
        self.energy_n = np.nan_to_num(peaks.ce_count)
        adducts = list(self.cfg["adducts"])
        index = {a: i for i, a in enumerate(adducts)}
        self.adduct = np.array([index[a] for a in peaks.adduct], np.int64)
        self.model = N.FPNetRewrite(self.n_bits, len(adducts)).to(device)
        path = self.run / "final.pt"
        self.model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        self.model.eval()

    @torch.no_grad()
    def _forward(self, ptr, flat, precursor, adduct, energy, known, merged, mode, peaks=True):
        p = self.peaks
        n_items = len(ptr) - 1
        out_mz, out_y, out_n = np.zeros((n_items, N.MAX_PEAKS), np.float32), np.zeros((n_items, N.MAX_PEAKS), np.float32), np.zeros(n_items, np.int64)
        N.fixed_items(ptr.astype(np.int64), flat.astype(np.int64), np.asarray(precursor, np.float64), p.mz, p.intensity, p.offsets, C.MERGE_TOL, N.PEAK_FLOOR, N.MAX_PEAKS, out_mz, out_y, out_n)
        if not peaks:
            out_n[:] = 0
        order = np.argsort(out_n, kind="stable")
        logits = torch.empty((n_items, self.n_bits), device=self.device)
        for s in range(0, n_items, self.batch):
            pick = order[s:s + self.batch]
            args = self.TC.to_model_args(self.device, out_mz[pick], out_y[pick], out_n[pick], precursor[pick], adduct[pick], energy[pick], known[pick], merged[pick], mode[pick])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = self.model(*args)
            logits[torch.as_tensor(pick, device=self.device)] = z.float()
        return logits

    def row_logits(self, peak_rows, keep_rows=None, peaks=True):
        keep_rows = peak_rows if keep_rows is None else keep_rows
        pr, kr = np.asarray(peak_rows, np.int64), np.asarray(keep_rows, np.int64)
        e = self.energy[kr]
        return self._forward(np.arange(len(pr) + 1), pr, self.peaks.precursor[kr], self.adduct[kr], np.nan_to_num(e), np.isfinite(e).astype(np.float32), np.minimum(np.maximum(1.0, self.energy_n[kr]), 8.0), self.peaks.polarity[kr], peaks)

    def mean_logits(self, peak_lists, keep_lists=None, peaks=True):
        keep_lists = peak_lists if keep_lists is None else keep_lists
        owner = np.repeat(np.arange(len(peak_lists)), [len(r) for r in peak_lists])
        return _mean_by(self.row_logits(np.concatenate(peak_lists), np.concatenate(keep_lists), peaks), owner, len(peak_lists))

    def merged_logits(self, peak_lists, keep_lists=None, peaks=True):
        keep_lists = peak_lists if keep_lists is None else keep_lists
        p = self.peaks
        items_rows, precursor, adduct, energy, known, merged, mode, owner = [], [], [], [], [], [], [], []
        for q, (pr, kr) in enumerate(zip(peak_lists, keep_lists)):
            for part in C.polarity_groups(range(len(kr)), np.array([p.polarity[r] for r in kr])):
                rows = np.asarray([pr[i] for i in part], np.int64)
                keep = np.asarray([kr[i] for i in part], np.int64)
                items_rows.append(rows)
                precursor.append(float(np.median(p.precursor[keep])))
                adduct.append(self.adduct[majority_adduct_row(keep.tolist(), p.adduct)])
                e = self.energy[keep]
                has = np.isfinite(e)
                energy.append(float(e[has].mean()) if has.any() else 0.0)
                known.append(float(has.any()))
                merged.append(min(float(np.maximum(1.0, self.energy_n[keep]).sum()), 8.0))
                mode.append(float(p.polarity[keep[0]]))
                owner.append(q)
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in items_rows])])
        logits = self._forward(ptr, np.concatenate(items_rows), np.asarray(precursor), np.asarray(adduct), np.asarray(energy), np.asarray(known), np.asarray(merged), np.asarray(mode), peaks)
        return _mean_by(logits, np.asarray(owner), len(peak_lists))

    def logits(self, peak_lists, keep_lists=None, peaks=True, mode=None):
        mode = mode or self.primary
        return self.merged_logits(peak_lists, keep_lists, peaks) if mode == "merged" else self.mean_logits(peak_lists, keep_lists, peaks)


def _mean_by(logits, owner, n):
    owner = torch.as_tensor(owner, device=logits.device)
    total = torch.zeros((n, logits.shape[1]), device=logits.device, dtype=torch.float32).index_add_(0, owner, logits)
    return total / torch.bincount(owner, minlength=n).clamp_min(1).unsqueeze(1).float()


def load_arm(run, data, peaks, device):
    cfg = json.loads((Path(run) / "config.json").read_text())
    if cfg.get("arm") == "C":
        return ArmC(run, data, peaks, device)
    return M2Like(run, data, peaks, device)


def candidate_bits(arm, data, device, wide_pool=None):
    """bits[pool ids] of the arm's target."""
    return (wide_pool if wide_pool is not None else C.load_wide_pool(device)[0]) if arm.wide else data["pool_bits"]
