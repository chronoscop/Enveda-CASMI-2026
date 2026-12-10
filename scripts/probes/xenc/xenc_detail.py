"""XENC (R20-b): per-peak detail versions of the forward scorers' score_many, parallel to them and reusing their code unchanged.

models/forward.py and models/fragforward.py stay byte-identical (R20-b pins their sha256); the functions here take a scorer object and
call its own methods / the module's own functions:
  fwd_detail   ForwardScorer (MLP8, GNN-long L24, L768): the computation of ForwardScorer._score_rows line by line (head_logits,
               masked_log_softmax over valid_entries, top-256 entries, fragment m/z, tolerance max(ppm, abs), q_i = predicted mass within
               tolerance of observed peak i, ll = sum_i y_i log(q_i + eps), matched_cosine), returning besides ll and cos the per-peak
               q_i, the unmatched mass (matched_cosine's extra dimension, max(0, 1 - sum_i q_i)) and the n_miss most probable of the 256
               entries that lie within tolerance of no observed peak (p, fragment m/z, neutral-loss entry).
  ff_detail    FragForwardScorer (FragForward production, FF-L24): FragForwardScorer.detail_many's path (_rows, _evaluate(detail=True),
               in score_many's calls of at most max_call_pieces pieces) keeping all six outputs of FragForward.log_likelihood(detail=True):
               ll, p_null, matched per row and log_q, explained, entries within tolerance per peak.
Rows whose ion formula cannot be formed under the spectrum's adduct (the scorers' "bad" rows, scored on a zero ion) get flag bad and zeros.
Both write into the caller's pair-ordered arrays: pairs are (base, used spectrum, candidate) in that nesting order.
"""
import numpy as np
import torch

from casmi.chem.decompose import ELECTRON, MASSES
from casmi.models.forward import masked_log_softmax, matched_cosine, valid_entries


@torch.no_grad()
def fwd_detail(scorer, block, out, n_miss=8):
    """block: list of bases, each a dict with 'structs' (what scorer.model.embed takes), 'formulas' (list), 'spectra' (list of used spectra:
    (peaks mz float64 [P], peaks y float64 [P], adduct, cond float32)), 'pair0' (the base's first pair index in out), 'pk' (pk_start of each
    of the base's pairs, int64 [n_spectra * n_candidates] in pair order).
    out: dict of arrays to fill at pair indices: ll, cos, unm (float32), bad (bool), miss_p, miss_mz (float32 [*, n_miss]), miss_loss (bool),
    and q (float32, per peak at pk)."""
    dev = scorer.device
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=scorer.bf16):
        parts = [scorer.model.embed(b["structs"]).float() for b in block]
    all_emb = torch.cat(parts) if parts else None
    offsets = np.concatenate(([0], np.cumsum([len(b["formulas"]) for b in block])))
    emb_idx, ions, zs, conds, peaks, pair_idx, pk_start, ok = [], [], [], [], [], [], [], []
    zero_ion = np.zeros(len(MASSES), np.int64)
    for k, b in enumerate(block):
        n = len(b["formulas"])
        for j, (mz, y, adduct, cond) in enumerate(b["spectra"]):
            for i, f in enumerate(b["formulas"]):
                parsed = scorer._ion(f, adduct)
                emb_idx.append(offsets[k] + i)
                ions.append(parsed[0] if parsed is not None else zero_ion)
                zs.append(parsed[1] if parsed is not None else 1)
                ok.append(parsed is not None)
                conds.append(cond)
                peaks.append((mz, y))
                pair_idx.append(b["pair0"] + j * n + i)
                pk_start.append(b["pk"][j * n + i])
    ok = np.asarray(ok, bool)
    pair_idx = np.asarray(pair_idx, np.int64)
    pk_start = np.asarray(pk_start, np.int64)
    for s in range(0, len(pair_idx), scorer.batch_rows):
        e = min(s + scorer.batch_rows, len(pair_idx))
        emb = all_emb[torch.as_tensor(np.asarray(emb_idx[s:e], np.int64), device=dev)]
        ion = torch.as_tensor(np.stack(ions[s:e]), device=dev)
        z = torch.as_tensor(np.asarray(zs[s:e]), device=dev)
        cond = torch.as_tensor(np.stack([np.asarray(c, np.float32) for c in conds[s:e]]), device=dev)
        npk = np.asarray([len(p[0]) for p in peaks[s:e]], np.int64)
        width = int(npk.max())
        obs_mz, obs_y = np.zeros((e - s, width)), np.zeros((e - s, width))
        for j, (m, y) in enumerate(peaks[s:e]):
            obs_mz[j, :len(m)], obs_y[j, :len(y)] = m, y
        obs_mz, obs_y = torch.as_tensor(obs_mz, device=dev), torch.as_tensor(obs_y, device=dev)
        # ---- ForwardScorer._score_rows, verbatim
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=scorer.bf16):
            logits = scorer.model.head_logits(emb, ion, cond, z=z)
        logp = masked_log_softmax(logits, valid_entries(scorer.counts, scorer.is_loss, ion))
        p, idx = logp.exp().topk(scorer.top, dim=1)
        ion_mass = ion.to(torch.float64) @ scorer._electron_masses
        v_mass = scorer.masses[idx]
        frag = torch.where(scorer.is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z.to(torch.float64).sign()[:, None] * ELECTRON
        tol = torch.clamp(obs_mz * scorer.ppm * 1e-6, min=scorer.tol_abs)
        tol = torch.where(obs_y > 0, tol, torch.full_like(tol, -1.0))
        near = (frag[:, :, None] - obs_mz[:, None, :]).abs() <= tol[:, None, :]
        q = (p.double()[:, :, None] * near).sum(dim=1).float()
        y = obs_y.float()
        ll = (y * torch.log(q + scorer.eps)).sum(dim=1)
        cos = matched_cosine(q, y)
        # ---- the extra detail
        unm = (1.0 - q.sum(dim=1)).clamp_min(0.0)
        missed = ~near.any(dim=2)                                    # [B, top] entries within tolerance of no observed peak
        rank = torch.cumsum(missed.to(torch.int32), dim=1)
        sel = missed & (rank <= n_miss)
        r, c = torch.nonzero(sel, as_tuple=True)
        slot = rank[r, c].long() - 1
        mp = torch.zeros((e - s, n_miss), dtype=torch.float32, device=dev)
        mm = torch.zeros((e - s, n_miss), dtype=torch.float64, device=dev)
        ml = torch.zeros((e - s, n_miss), dtype=torch.bool, device=dev)
        mp[r, slot] = p[r, c].float()
        mm[r, slot] = frag[r, c]
        ml[r, slot] = scorer.is_loss[idx[r, c]]
        good = ok[s:e]
        dst = pair_idx[s:e]
        q_np = q.cpu().numpy()
        q_np[~good] = 0.0
        out["ll"][dst] = np.where(good, ll.cpu().numpy(), 0.0)
        out["cos"][dst] = np.where(good, cos.cpu().numpy(), 0.0)
        out["unm"][dst] = np.where(good, unm.cpu().numpy(), 0.0)
        out["bad"][dst] = ~good
        out["miss_p"][dst] = np.where(good[:, None], mp.cpu().numpy(), 0.0)
        out["miss_mz"][dst] = np.where(good[:, None], mm.cpu().numpy(), 0.0).astype(np.float32)
        out["miss_loss"][dst] = np.where(good[:, None], ml.cpu().numpy(), False)
        mask = np.arange(width)[None, :] < npk[:, None]
        dest = np.repeat(pk_start[s:e], npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
        out["q"][dest] = q_np[mask]


@torch.no_grad()
def ff_detail(scorer, block, out, check_peaks=True):
    """block: list of bases, each a dict with 'structs' (list of (graph, fragment set)), 'formulas', 'raw' (the base's spectra as
    forward_cv passes them: (mz, intensity, precursor, adduct, cond), every spectrum, usable or not), 'spectra' (the used spectra's
    curated peaks, as fwd_detail's), 'pair0', 'pk'. out: ll, pnull, matched (float32), bad (bool) per pair; logq, expl (float32), hit
    (bool) per peak. Returns the number of rows scored."""
    items = [(b["structs"], b["formulas"], b["raw"]) for b in block]
    n_rows = 0
    for call in scorer._calls(items):
        sub = [(items[k][0][a:e], items[k][1][a:e], items[k][2]) for k, a, e in call]
        prepared = scorer._rows(sub)
        peaks, used = prepared[2], prepared[4]
        first_peak = np.concatenate(([0], np.cumsum(used)))
        if check_peaks:
            for m, (k, a, e) in enumerate(call):
                mine = block[k]["spectra"]
                if used[m] != len(mine):
                    raise SystemExit(f"FragForward used {used[m]} spectra of a base, the curated table {len(mine)}")
                for j in range(used[m]):
                    pm, py = peaks[first_peak[m] + j]
                    if not (np.array_equal(pm, mine[j][0]) and np.array_equal(py, mine[j][1])):
                        raise SystemExit("FragForward's curated peaks differ from the curated table's")
        npk_of = np.asarray([len(p[0]) for p in peaks], np.int64)
        call_k = np.asarray([k for k, _, _ in call], np.int64)
        call_a = np.asarray([a for _, a, _ in call], np.int64)
        for chunk, ok, (ll, p_null, matched, log_q, explained, support) in scorer._evaluate(prepared, detail=True):
            m = np.asarray([r[0] for r in chunk], np.int64)
            i = np.asarray([r[1] for r in chunk], np.int64)
            pidx = np.asarray([r[2] for r in chunk], np.int64)
            k = call_k[m]
            ordinal = pidx - first_peak[m]
            ncand = np.asarray([len(block[kk]["formulas"]) for kk in k], np.int64)
            local = ordinal * ncand + call_a[m] + i
            pair = np.asarray([block[kk]["pair0"] for kk in k], np.int64) + local
            pks = np.asarray([block[kk]["pk"][ll_] for kk, ll_ in zip(k, local)], np.int64)
            npk = npk_of[pidx]
            if int(npk.sum()) != len(log_q):
                raise SystemExit("FragForward detail: peak count mismatch")
            good = np.asarray(ok, bool)
            out["ll"][pair] = np.where(good, ll, 0.0)
            out["pnull"][pair] = np.where(good, p_null, 0.0)
            out["matched"][pair] = np.where(good, matched, 0.0)
            out["bad"][pair] = ~good
            gp = np.repeat(good, npk)
            dest = np.repeat(pks, npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
            out["logq"][dest] = np.where(gp, log_q, 0.0)
            out["expl"][dest] = np.where(gp, explained, 0.0)
            out["hit"][dest] = gp & (support > 0)
            n_rows += len(chunk)
    return n_rows
