"""XENC in the submission: the S arm's lists re-ranked by the peak-aligned matcher, before the class-1 gate (TUNE registration
runs/probes/tune1206/registration.md appendix R20 with supplements 1, 3, 5 and 7; design runs/probes/xenc/design_p2.md section 5).
The research code this module mirrors line for line (logic unchanged, files pinned by R20 supplement 3, scripts/probes/xenc/pins.sha256
23f5e59f...): xenc_detail.fwd_detail / ff_detail (per-peak evidence), xenc_feats.FoldInputs (tokens and scalars), xenc_train.make_s0 /
load_model / to_dev / reorder_positions (the S0r matcher and the XENC-U re-ordering).

X = W (+) matcher. For every molecule of the batch (gate-in molecules too: the gate takes each molecule's list afterwards, R20 supplement 7
adopting the draft's item 12), the top K = 50 non-vetoed rows of its S list (the S arm's final order):
  pinned  a row whose official key is in K_train, the unique official keys of the training library this run built (the final forward
          models trained on them; they have reference spectra; the library view of a submission is the whole training library), keeps
          its position (XENC-U, R20 supplements 1 / 3 / 7);
  movable the other rows take the remaining positions of the K by descending s_c (ties: their S order);
  s_c   = (1/M) sum_m [alpha_m a_c + e_m(c)] over the overlay's M matchers (the 15 fold matchers M_{k,s} of the CV, logits averaged,
          R20 supplement 5), each with its own standardisation of the inputs;
  a_c   = (final_c - mean_K(unshifted)) / sd_K(unshifted) (sample SD over the K rows; 0 when it is 0 or undefined): the CV's within-list
          z of W's fused score, the source shift o_c = final_c - unshifted_c (generated rows) added on the same scale, so e = 0 keeps the
          S list exactly (design_p2.md 5.4);
  e_m(c) the matcher's evidence score from the per-peak evidence of the five final forward models on the molecule's spectra: MLP8 (the
          bundle's "forward"), FragForward production ("forward3"), GNN-long L24 (S slot gfwd), L768 (slot gfwd768), FF-L24 (slot ffwdl),
          scored here again with the same bundle files and scorer settings (ForwardScorer / FragForwardScorer, float32).
Rows after the K-th and vetoed rows keep their S positions. Nothing of the A path or of the S arm changes: XENC reads the S arm's lists,
its table rows and its scores (final, unshifted, veto) and returns new lists.

Known answers inside every run: the five families' ll recomputed from the per-peak values equal the run's own scores of the same rows
(the A path's forward / forward3, the S slots' gfwd / gfwd768 / ffwdl) per molecule (non-finite positions equal, median |d| <= 1e-4,
at most two rows with |d| > 1e-3 per family: the CV's KAT-3 tolerance, R20 supplement 2 ruling 1); K_train's count and SHA256 equal the
overlay's; every matcher and forward-model file's SHA256 equals the overlay's; the matchers' token / scalar names equal this module's.
XENC-M (TUNE registration appendix R22, supplements 1, 5, 9, 10; the overlay's xenc_spec.json "arch": "xenc_m"; xenc_m.py): the same
evidence, pins, guards and records; the S0r tokens and matchers are replaced by XENC-M's inputs (xenc_m.block_inputs: m_data's quantities
on the block's evidence, m_feats copied byte for byte as xenc_m_feats.py) and its 15 fold matchers (xenc_m.MatcherM, logits averaged).
The per-molecule a is then the unshifted route of the research (F2): a_lin = (final - mean_K(u)) / sd_K(u) and a_u = (u - mean_K(u)) /
sd_K(u) by m_feats.z_by_list (pandas; bit for bit names.a / the research's a^u), phi in the unshifted space with the molecule's s* (set
by the caller: XencRun.s_star; missing -> 0, counted). The evidence of every block is computed first (blocks of block_molecules, the
same per-molecule retry), then the matchers score all molecules together in the research's chunks (xenc_m.predict).
KAPPA-TIMS (TUNE registration appendix R44, supplements 1 / 2; XENC-M only): on a molecule whose query is timsTOF (the query table's
query_instrument = data.library.instrument_family of its first spectrum's instrument_type, an observation column) the movable rows take
their positions by s' = KAPPA_TIMS (s - e) + e (KAPPA_TIMS = .75; s - e = the matchers' mean base term abar a, e their mean evidence;
float64, the reading's kappa_common.kappa_score); every other molecule keeps s (KAPPA_TIMS = 1.0: version 59 bit for bit). Pins, gate,
evidence and the rows file's s / e are unchanged; the manifest's "xenc" block records "kappa" (the value, the timsTOF molecules, how
many it re-ordered and how many lists / first places differ from kappa = 1).
strict (smoke runs, research runs): any failure raises. Otherwise (the scoring run): a failing block of molecules is retried molecule by
molecule and only the failing molecules keep their S lists; more than fallback_budget of the batch's molecules failing, or a loading /
K_train / SHA256 mismatch, keeps every S list (the whole batch = W), recorded in the manifest's "xenc" block. No exception of XENC
reaches the S arm's own guard (apply_gl_arm): a failure never costs the S arm.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

SPEC_FILE = "xenc_spec.json"
SPEC_FORMAT = "casmi-xenc-overlay-1"
K = 50
FAMILIES = ("mlp8", "l24", "l768", "ffprod", "ffl24")          # evidence order everywhere (the research code's xc.FAMILIES)
FWD_FAMILIES = ("mlp8", "l24", "l768")                          # ForwardScorer (vocabulary models)
FF_FAMILIES = ("ffprod", "ffl24")                               # FragForwardScorer
FAMILY_SOURCE = {"mlp8": ("config", "forward"), "ffprod": ("config", "forward3"), "l24": ("slot", "gfwd"), "l768": ("slot", "gfwd768"),
                 "ffl24": ("slot", "ffwdl")}
N_MISS = 8
LN10 = float(np.log(10.0))
FLOOR = -4.0
N_TOK, N_SC = 59, 13
TOKEN_NAMES = (["y", "log10_y", "int_rank_frac", "mz_over_prec", "loss_over_prec", "log1p_loss", "prec_over_1000"]
               + [f"cond{j}" for j in range(23)]
               + ["ev_mlp8_logq", "ev_l24_logq", "ev_l768_logq", "ev_ffprod_logexpl", "ev_ffprod_logq", "ev_ffprod_hit",
                  "ev_ffl24_logexpl", "ev_ffl24_logq", "ev_ffl24_hit"]
               + [f"ctx_{f}_{s}" for f in FAMILIES for s in ("minus_mean", "minus_max", "rank_frac")]
               + ["x_mean", "x_min", "x_max", "x_std", "x_n_above_m3"])
SCALAR_NAMES = (["unm_mlp8", "unm_l24", "unm_l768", "pnull_ffprod", "pnull_ffl24", "matched_ffprod", "matched_ffl24", "npk_over_64"]
                + [f"bad_{f}" for f in FAMILIES])
assert len(TOKEN_NAMES) == N_TOK and len(SCALAR_NAMES) == N_SC
FWD_ARRAYS = {"ll": ("pair", np.float32), "cos": ("pair", np.float32), "unm": ("pair", np.float32), "bad": ("pair", np.bool_),
              "miss_p": ("pair8", np.float32), "miss_mz": ("pair8", np.float32), "miss_loss": ("pair8", np.bool_), "q": ("peak", np.float32)}
FF_ARRAYS = {"ll": ("pair", np.float32), "pnull": ("pair", np.float32), "matched": ("pair", np.float32), "bad": ("pair", np.bool_),
             "logq": ("peak", np.float32), "expl": ("peak", np.float32), "hit": ("peak", np.bool_)}
LL_CHECK = {"median_abs": 1e-4, "big": 1e-3, "max_big_rows": 2}
SMOKE_FILE = "xenc_rows.parquet"
FAIL_ENV = "CASMI_XENC_FAIL_MOLECULES"   # local non-strict check only: comma-separated molecule ids made to fail inside XENC's guard
ARCH_S0R, ARCH_M = "s0r", "xenc_m"        # the overlay's matcher architecture (xenc_spec.json "arch"; absent = S0r, P2)
M_MODULES = ("casmi/submission/xenc.py", "casmi/submission/xenc_m.py", "casmi/submission/xenc_m_feats.py")   # an XENC-M spec's src_sha256
KAPPA_TIMS = 0.75          # TUNE R44 (KAPPA-TIMS): XENC-M orders a timsTOF molecule's movable rows by KAPPA_TIMS (s - e) + e; 1.0 = v59 bit for bit
KAPPA_FAMILY = "timstof"   # the query instrument family it applies to (data.library.instrument_family)


class XencError(Exception):
    """A failed XENC check (an Exception, so the non-strict guards catch it)."""


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def key_table_sha256(keys):
    """(sha256, n) of the sorted unique official keys, one per line ('\\n' after each), UTF-8: K_train's record in the overlay; the same
    definition in the CV-side checks and the replay."""
    u = sorted({str(k) for k in keys if isinstance(k, str) and k})
    return hashlib.sha256(("\n".join(u) + "\n").encode("utf-8")).hexdigest(), len(u)


def find_overlay(xenc):
    """The overlay folder: xenc = a folder path, or {"dir": path} / {"spec_sha256": ...} (the notebook's record: the attached Kaggle
    dataset whose xenc_spec.json has that SHA256), searched under /kaggle/input when no dir is given."""
    want = None
    if isinstance(xenc, dict):
        want = xenc.get("spec_sha256")
        xenc = xenc.get("dir")
    if xenc:
        folders = [Path(xenc)]
    else:
        kaggle = Path("/kaggle/input")
        folders = sorted({p.parent for p in kaggle.rglob(SPEC_FILE)}) if kaggle.is_dir() else []
    hits = [f for f in folders if (f / SPEC_FILE).is_file() and (want is None or file_sha256(f / SPEC_FILE) == want)]
    if len(hits) != 1:
        raise XencError(f"expected one XENC overlay ({SPEC_FILE}{', sha256 ' + want[:12] if want else ''}), found {[str(h) for h in hits]}")
    return hits[0]


# ----------------------------------------------------------------------------------------------------------------------------------
# the S0r matcher (xenc_train.make_s0 / load_model / to_dev)
def make_s0(rho0=0.0, dropout=0.2):
    import torch
    from torch import nn

    class S0(nn.Module):
        def __init__(self):
            super().__init__()
            self.residual = True
            self.ln = nn.LayerNorm(N_TOK)
            self.tok = nn.Sequential(nn.Linear(N_TOK, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 64), nn.SiLU(),
                                     nn.Dropout(dropout), nn.Linear(64, 2))
            self.sc = nn.Sequential(nn.Linear(N_SC, 16), nn.SiLU(), nn.Linear(16, 1))
            for m in (self.tok[-1], self.sc[-1]):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            self.rho = nn.Parameter(torch.tensor(float(rho0)))

        def alpha(self):
            return torch.nn.functional.softplus(self.rho)

        def e(self, X, y, tok_lp, sc, lp_row, n_lp_row, n_rows):
            o = self.tok(self.ln(X))
            n_lp = sc.shape[0]
            s = torch.zeros(n_lp, device=X.device, dtype=o.dtype).index_add_(0, tok_lp, o[:, 0] + y * o[:, 1])
            s = s + self.sc(sc).squeeze(1)
            e = torch.zeros(n_rows, device=X.device, dtype=s.dtype).index_add_(0, lp_row, s)
            return e / n_lp_row.clamp_min(1).to(e.dtype)

        def forward(self, X, y, tok_lp, sc, lp_row, n_lp_row, a, n_rows):
            e = self.e(X, y, tok_lp, sc, lp_row, n_lp_row, n_rows)
            return self.alpha() * a + e, e
    return S0()


class Matcher:
    """One S0r matcher of the overlay (a training run's model.pt, byte for byte): the model in eval mode and its standardisation."""

    def __init__(self, path, device):
        import torch
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("arch") != "s0" or ck.get("mode") != "residual" or not ck.get("xenc_u"):
            raise XencError(f"{Path(path).name}: not an S0r XENC-U matcher ({ck.get('arch')}, {ck.get('mode')}, xenc_u {ck.get('xenc_u')})")
        if list(ck.get("token_names", [])) != TOKEN_NAMES or list(ck.get("scalar_names", [])) != SCALAR_NAMES:
            raise XencError(f"{Path(path).name}: its token / scalar names differ from this module's")
        if ck.get("shuffle_labels"):
            raise XencError(f"{Path(path).name}: a shuffled-label self-check model")
        self.model = make_s0(0.0, ck["hp"]["dropout"]).to(device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        n = ck["norm"]
        t = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)  # noqa: E731
        self.norm = (t(n["token_mean"]), t(n["token_sd"]), t(n["scalar_mean"]), t(n["scalar_sd"]))
        self.alpha = float(self.model.alpha().detach())
        self.device = device
        self.meta = {"fold_k": ck.get("fold_k"), "seed": ck.get("seed"), "alpha": self.alpha}

    def logits(self, tok):
        """(logit, e) per row of a token batch (xenc_train.predict_rows: float32, eval mode), float64 numpy."""
        import torch
        mu, sd, mus, sds = self.norm
        dev = self.device
        with torch.no_grad():
            X = (torch.as_tensor(tok["X"], device=dev).float() - mu) / sd
            sc = (torch.as_tensor(tok["sc"], device=dev) - mus) / sds
            logit, e = self.model(X, torch.as_tensor(tok["y"], device=dev), torch.as_tensor(tok["tok_lp"], device=dev), sc,
                                  torch.as_tensor(tok["lp_row"], device=dev), torch.as_tensor(tok["n_lp_row"], device=dev),
                                  torch.as_tensor(tok["a"], device=dev).float(), tok["n_rows"])
        return logit.double().cpu().numpy(), e.double().cpu().numpy()


def reorder_positions(score, row_list, pos, pinned=None):
    """XENC-U (xenc_train.reorder_positions): X's position of every row. Pinned rows keep their position; the movable rows of each list
    take the list's movable positions in the order of descending score (ties: W position). pinned None: every row is movable."""
    score = np.asarray(score, np.float64)
    pos = np.asarray(pos, np.int64)
    row_list = np.asarray(row_list)
    pinned = np.zeros(len(score), bool) if pinned is None else np.asarray(pinned, bool)
    new = pos.copy()
    mv = np.flatnonzero(~pinned)
    by_score = mv[np.lexsort((pos[mv], -score[mv], row_list[mv]))]
    by_pos = mv[np.lexsort((pos[mv], row_list[mv]))]
    new[by_score] = pos[by_pos]
    return new


def kappa_score(s, e, kappa):
    """TUNE R44 (KAPPA-TIMS): the movable rows' ordering key s' = kappa (s - e) + e in float64 (the reading's
    scripts/probes/kappa/kappa_common.kappa_score; s = the matchers' mean logit, e = their mean evidence, s - e = the mean base term
    abar a). kappa = 1 returns s itself (no arithmetic): the order of version 59 bit for bit."""
    if kappa == 1.0:
        return s
    s, e = np.asarray(s, np.float64), np.asarray(e, np.float64)
    return kappa * (s - e) + e


def timstof_query(queries, i):
    """TUNE R44: whether molecule position i's query is timsTOF: the query table's query_instrument (v3: data.library.instrument_family
    of the molecule's first spectrum's instrument_type, an observation column) is KAPPA_FAMILY; False when the table has no such column."""
    return bool("query_instrument" in queries and str(queries.query_instrument.iat[i]) == KAPPA_FAMILY)


# ----------------------------------------------------------------------------------------------------------------------------------
# per-peak evidence (xenc_detail.fwd_detail / ff_detail; SystemExit -> XencError so the guards see it)
def fwd_detail(scorer, block, out, n_miss=N_MISS):
    """ForwardScorer._score_rows line by line, keeping the per-peak q, the unmatched mass and the n_miss most probable unmatched entries.
    block: list of bases {'structs', 'formulas', 'spectra' (used: (mz, y, adduct, cond)), 'pair0', 'pk'}; out: arrays by pair / peak."""
    import torch
    from ..chem.decompose import ELECTRON, MASSES
    from ..models.forward import masked_log_softmax, matched_cosine, valid_entries
    with torch.no_grad():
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
            unm = (1.0 - q.sum(dim=1)).clamp_min(0.0)
            missed = ~near.any(dim=2)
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


def ff_detail(scorer, block, out, check_peaks=True):
    """FragForwardScorer.detail_many's path in score_many's calls, keeping ll, p_null, matched per pair and log_q, explained, hit per peak.
    block: bases {'structs' ((graph, fragment set) pairs), 'formulas', 'raw' (every spectrum: (mz, intensity, precursor, adduct, cond)),
    'spectra' (the used spectra's curated peaks), 'pair0', 'pk'}."""
    import torch
    with torch.no_grad():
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
                        raise XencError(f"FragForward used {used[m]} spectra of a molecule, the curated table {len(mine)}")
                    for j in range(used[m]):
                        pm, py = peaks[first_peak[m] + j]
                        if not (np.array_equal(pm, mine[j][0]) and np.array_equal(py, mine[j][1])):
                            raise XencError("FragForward's curated peaks differ from the curated table's")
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
                    raise XencError("FragForward detail: peak count mismatch")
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


# ----------------------------------------------------------------------------------------------------------------------------------
# layout, tokens (xenc_feats.FoldInputs on in-memory arrays)
def layout(mols, curate):
    """The pair layout of a block of molecules, as the research export's (bases / specs / pairs): mols = list of dicts with 'rows'
    (the K list rows' extended ids in S order), 'raw' (every spectrum of the molecule: (mz, intensity, precursor, adduct, cond));
    curate = a scorer (its _peaks: floor, max_peaks). Candidates of a molecule are its list rows in list order (cand = row)."""
    pk_mz, pk_y = [], []
    n_peak = 0
    specs = {"used": [], "n_peaks": [], "peak0": [], "precursor": [], "adduct": [], "cond": []}
    bases = {"cand0": [], "n_cand": [], "spec0": [], "n_spec": [], "n_used": [], "pair0": [], "n_pairs": []}
    pc, ps, pk0, pn = [], [], [], []
    n_pk, n_cand_total = 0, 0
    for m in mols:
        spec0, used = len(specs["used"]), 0
        for mz, intensity, precursor, adduct, cond in m["raw"]:
            pk = curate._peaks(mz, intensity, precursor)
            specs["precursor"].append(float(precursor))
            specs["adduct"].append(str(adduct))
            specs["cond"].append(np.asarray(cond, np.float32))
            if pk is None:
                specs["used"].append(False)
                specs["n_peaks"].append(0)
                specs["peak0"].append(-1)
                continue
            specs["used"].append(True)
            specs["n_peaks"].append(len(pk[0]))
            specs["peak0"].append(n_peak)
            used += 1
            n_peak += len(pk[0])
            pk_mz.append(pk[0])
            pk_y.append(pk[1])
        n = len(m["rows"])
        bases["cand0"].append(n_cand_total)
        bases["n_cand"].append(n)
        bases["spec0"].append(spec0)
        bases["n_spec"].append(len(m["raw"]))
        bases["n_used"].append(used)
        bases["pair0"].append(len(pc))
        for s in range(spec0, len(specs["used"])):
            if not specs["used"][s]:
                continue
            npk = specs["n_peaks"][s]
            for c in range(n_cand_total, n_cand_total + n):
                pc.append(c)
                ps.append(s)
                pk0.append(n_pk)
                pn.append(npk)
                n_pk += npk
        bases["n_pairs"].append(len(pc) - bases["pair0"][-1])
        n_cand_total += n
    lay = {k: np.asarray(v, np.int64) for k, v in bases.items()}
    lay.update({"spec_used": np.asarray(specs["used"], bool), "spec_n_peaks": np.asarray(specs["n_peaks"], np.int64),
                "spec_peak0": np.asarray(specs["peak0"], np.int64), "spec_precursor": np.asarray(specs["precursor"], np.float64),
                "spec_adduct": specs["adduct"], "spec_cond": (np.stack(specs["cond"]) if specs["cond"] else np.zeros((0, 23), np.float32)),
                "spec_mz": np.concatenate(pk_mz) if pk_mz else np.zeros(0), "spec_y": np.concatenate(pk_y) if pk_y else np.zeros(0),
                "pair_cand": np.asarray(pc, np.int64), "pair_spec": np.asarray(ps, np.int64), "pair_pk0": np.asarray(pk0, np.int64),
                "pair_npk": np.asarray(pn, np.int64), "n_pairs_total": len(pc), "n_pair_peaks": n_pk})
    return lay


def detail_blocks(lay, mols):
    """xenc_detail's base dicts of the block (spectra = the used spectra's curated peaks; raw = every spectrum)."""
    blocks = []
    for bi, m in enumerate(mols):
        s0, ns = int(lay["spec0"][bi]), int(lay["n_spec"][bi])
        spectra = [(lay["spec_mz"][lay["spec_peak0"][s]:lay["spec_peak0"][s] + lay["spec_n_peaks"][s]],
                    lay["spec_y"][lay["spec_peak0"][s]:lay["spec_peak0"][s] + lay["spec_n_peaks"][s]], lay["spec_adduct"][s], lay["spec_cond"][s])
                   for s in range(s0, s0 + ns) if lay["spec_used"][s]]
        p0, n_p = int(lay["pair0"][bi]), int(lay["n_pairs"][bi])
        blocks.append({"formulas": list(m["formulas"]), "spectra": spectra, "raw": m["raw"], "pair0": p0, "pk": lay["pair_pk0"][p0:p0 + n_p]})
    return blocks


def empty_outputs(lay):
    out = {}
    for fam in FAMILIES:
        spec = FWD_ARRAYS if fam in FWD_FAMILIES else FF_ARRAYS
        out[fam] = {}
        for name, (kind, dt) in spec.items():
            shape = {"pair": (lay["n_pairs_total"],), "pair8": (lay["n_pairs_total"], N_MISS), "peak": (lay["n_pair_peaks"],)}[kind]
            out[fam][name] = np.zeros(shape, dt)
    return out


def _ranges(starts, counts):
    counts = np.asarray(counts, np.int64)
    tot = int(counts.sum())
    within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(np.asarray(starts, np.int64), counts) + within, within


def list_context(v, g, G, Lrow):
    """xenc_feats.list_context: per token (v - group mean, v - group max, descending rank in the group / Lrow; ties: smallest rank)."""
    T = len(v)
    s = np.bincount(g, weights=v, minlength=G)
    cnt = np.bincount(g, minlength=G)
    mean = s / np.maximum(cnt, 1)
    order = np.lexsort((-v, g))
    gs, vs = g[order], v[order]
    gstart = np.r_[True, gs[1:] != gs[:-1]] if T else np.zeros(0, bool)
    mx = np.full(G, -np.inf)
    mx[gs[gstart]] = vs[gstart]
    run_start = np.r_[True, (gs[1:] != gs[:-1]) | (vs[1:] != vs[:-1])] if T else np.zeros(0, bool)
    idx = np.arange(T)
    run_first = np.maximum.accumulate(np.where(run_start, idx, 0)) if T else idx
    grp_first = np.maximum.accumulate(np.where(gstart, idx, 0)) if T else idx
    rank = np.empty(T, np.float64)
    rank[order] = run_first - grp_first + 1
    return v - mean[g], v - mx[g], rank / Lrow


def tokens(lay, ev, a_rows):
    """xenc_feats.FoldInputs on one block: rows = the molecules' list rows in order (cand = row), LP entries (row, used spectrum),
    tokens (LP, peak): X float16 [T, 59], y, tok_lp, LP scalars float32 [L, 13], lp_row, n_lp_row, a (per row)."""
    n_cand = lay["n_cand"]
    R = int(n_cand.sum())
    inst_of_row = np.repeat(np.arange(len(n_cand)), n_cand)
    start = np.cumsum(n_cand) - n_cand
    cand_local = np.arange(R) - start[inst_of_row]
    n_used = lay["n_used"][inst_of_row]
    row_lp0 = np.cumsum(n_used) - n_used
    L = int(n_used.sum())
    lp_row = np.repeat(np.arange(R), n_used)
    lp_j = np.arange(L) - np.repeat(row_lp0, n_used)
    pair = lay["pair0"][inst_of_row][lp_row] + lp_j * n_cand[inst_of_row][lp_row] + cand_local[lp_row]
    if L and not np.array_equal(lay["pair_cand"][pair], np.arange(R)[lp_row]):
        raise XencError("pair layout: candidate mismatch")
    lp_spec = lay["pair_spec"][pair]
    npk = lay["pair_npk"][pair]
    T = int(npk.sum())
    sc = np.zeros((L, N_SC), np.float32)
    for j, f in enumerate(("mlp8", "l24", "l768")):
        sc[:, j] = ev[f]["unm"][pair]
    sc[:, 3] = ev["ffprod"]["pnull"][pair]
    sc[:, 4] = ev["ffl24"]["pnull"][pair]
    sc[:, 5] = ev["ffprod"]["matched"][pair]
    sc[:, 6] = ev["ffl24"]["matched"][pair]
    sc[:, 7] = npk / 64.0
    bad = {}
    for j, f in enumerate(FAMILIES):
        bad[f] = ev[f]["bad"][pair]
        sc[:, 8 + j] = bad[f]
    pp, within = _ranges(lay["pair_pk0"][pair], npk)
    tok_lp = np.repeat(np.arange(L), npk).astype(np.int64)
    spec_of_tok = lp_spec[tok_lp]
    sp = lay["spec_peak0"][spec_of_tok] + within
    spec_y = lay["spec_y"]
    tok_y = spec_y[sp].astype(np.float32)
    X = np.empty((T, N_TOK), np.float16)
    spec_mz = lay["spec_mz"]
    prec = lay["spec_precursor"][spec_of_tok]
    mz = spec_mz[sp]
    y = spec_y[sp]
    nsp = lay["spec_n_peaks"]
    used = lay["spec_used"]
    sp_rank = np.zeros(len(spec_y), np.float64)
    spec_of_peak = np.repeat(np.arange(len(used))[used], nsp[used])
    order = np.lexsort((-spec_y, spec_of_peak))
    pos_in = np.empty(len(spec_y), np.int64)
    firsts = np.r_[0, np.cumsum(nsp[used])[:-1]]
    rank_sorted = np.arange(len(spec_y)) - np.repeat(firsts, nsp[used])
    pos_in[order] = rank_sorted
    sp_rank[:] = (pos_in + 1) / np.repeat(nsp[used], nsp[used])
    loss = prec - mz
    X[:, 0] = y
    X[:, 1] = np.log10(y + 1e-4)
    X[:, 2] = sp_rank[sp]
    X[:, 3] = mz / prec
    X[:, 4] = loss / prec
    X[:, 5] = np.log1p(np.maximum(loss, 0.0))
    X[:, 6] = prec / 1000.0
    X[:, 7:30] = lay["spec_cond"][spec_of_tok]
    del mz, prec, loss, y
    tok_bad = {f: bad[f][tok_lp] for f in FAMILIES}
    main = np.empty((T, 5), np.float32)
    for j, f in enumerate(("mlp8", "l24", "l768")):
        v = np.log10(ev[f]["q"][pp].astype(np.float64) + 1e-4)
        v = np.where(tok_bad[f], FLOOR, v)
        X[:, 30 + j] = v
        main[:, j] = v
    for j, f in enumerate(("ffprod", "ffl24")):
        e = np.log10(ev[f]["expl"][pp].astype(np.float64) + 1e-4)
        e = np.where(tok_bad[f], FLOOR, e)
        lq = ev[f]["logq"][pp].astype(np.float64) / LN10
        lq = np.where(tok_bad[f], FLOOR, lq)
        hit = ev[f]["hit"][pp] & ~tok_bad[f]
        X[:, 33 + 3 * j] = e
        X[:, 34 + 3 * j] = lq
        X[:, 35 + 3 * j] = hit
        main[:, 3 + j] = e
    del pp
    tok_row = lp_row[tok_lp]
    tok_inst = inst_of_row[tok_row]
    row_q = np.zeros(R, np.int64)
    np.add.at(row_q, lp_row, npk)
    inst_q = row_q[start] if len(start) else np.zeros(0, np.int64)
    if not np.array_equal(row_q, inst_q[inst_of_row]):
        raise XencError("rows of one molecule differ in their token counts")
    tok_off = np.arange(T, dtype=np.int64) - np.repeat(np.cumsum(row_q) - row_q, row_q)
    g0 = np.cumsum(inst_q) - inst_q
    g = g0[tok_inst] + tok_off
    G = int(inst_q.sum())
    Lrow = n_cand[tok_inst].astype(np.float64)
    for j in range(5):
        mm, mx, rk = list_context(main[:, j].astype(np.float64), g, G, Lrow)
        X[:, 39 + 3 * j] = mm
        X[:, 40 + 3 * j] = mx
        X[:, 41 + 3 * j] = rk
    m64 = main.astype(np.float64)
    X[:, 54] = m64.mean(axis=1)
    X[:, 55] = m64.min(axis=1)
    X[:, 56] = m64.max(axis=1)
    X[:, 57] = m64.std(axis=1)
    X[:, 58] = (m64 > -3.0).sum(axis=1) / 5.0
    if not np.isfinite(X).all():
        raise XencError("non-finite token features")
    return {"X": X, "y": tok_y, "tok_lp": tok_lp, "sc": sc, "lp_row": lp_row, "n_lp_row": n_used, "a": np.asarray(a_rows, np.float64),
            "n_rows": R, "row_inst": inst_of_row}


def recomputed_ll(lay, ev, fam, eps=1e-4):
    """Per candidate row of the block: ll from the per-peak values (mean over used spectra, -inf when bad under a spectrum, 0 without
    a used spectrum), as the research KAT-3 (xenc_export.recompute_ll)."""
    npk = lay["pair_npk"]
    owner = np.repeat(np.arange(lay["n_pairs_total"]), npk)
    sp = np.repeat(lay["spec_peak0"][lay["pair_spec"]], npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
    y = lay["spec_y"][sp].astype(np.float32).astype(np.float64)
    term = y * (np.log(ev[fam]["q"].astype(np.float64) + eps) if fam in FWD_FAMILIES else ev[fam]["logq"].astype(np.float64))
    ll_pair = np.bincount(owner, weights=term, minlength=lay["n_pairs_total"])
    n_c = int(lay["n_cand"].sum())
    c = lay["pair_cand"]
    tot = np.bincount(c, weights=ll_pair, minlength=n_c)
    used = np.bincount(c, minlength=n_c)
    anybad = np.bincount(c, weights=ev[fam]["bad"], minlength=n_c) > 0
    ll = np.where(used > 0, tot / np.maximum(used, 1), 0.0)
    return np.where(anybad, -np.inf, ll)


def ll_check(ll, ref):
    """(ok, record) of one molecule-family: the recomputed ll against the run's own score of the same rows."""
    ll, ref = np.asarray(ll, np.float64), np.asarray(ref, np.float64)
    fin_r, fin_a = np.isfinite(ll), np.isfinite(ref)
    both = fin_r & fin_a
    d = np.abs(ll[both] - ref[both])
    rec = {"rows": int(len(ll)), "nonfinite_equal": bool(np.array_equal(~fin_r, ~fin_a)), "max_abs": float(d.max()) if len(d) else 0.0,
           "median_abs": float(np.median(d)) if len(d) else 0.0, "rows_gt_1e-3": int((d > LL_CHECK["big"]).sum())}
    ok = rec["nonfinite_equal"] and rec["median_abs"] <= LL_CHECK["median_abs"] and rec["rows_gt_1e-3"] <= LL_CHECK["max_big_rows"]
    return ok, rec


# ----------------------------------------------------------------------------------------------------------------------------------
class XencOverlay:
    """The overlay (a Kaggle dataset next to the bundle; the bundle itself unchanged): xenc_spec.json, the matchers' model.pt files,
    K_train's key table. load(): every check of the spec against the bundle (the five families' files and configs, SHA256) and the
    matchers (SHA256, names); keys(): K_train of this run's library against the spec (count, SHA256)."""

    def __init__(self, folder, bundle, config, slots, device, src_file=None, allow_standin=False):
        folder, bundle = Path(folder), Path(bundle)
        self.folder = folder
        self.spec_sha256 = file_sha256(folder / SPEC_FILE)
        spec = json.loads((folder / SPEC_FILE).read_text(encoding="utf-8"))
        if spec.get("format") != SPEC_FORMAT:
            raise XencError(f"{SPEC_FILE}: format {spec.get('format')!r}")
        if spec.get("standin") and not allow_standin:
            raise XencError(f"{SPEC_FILE}: a stand-in overlay (wiring smoke only), not the registered matchers")
        self.arch = spec.get("arch", ARCH_S0R)
        if self.arch == ARCH_S0R:
            if int(spec["k"]) != K or list(spec["token_names"]) != TOKEN_NAMES or list(spec["scalar_names"]) != SCALAR_NAMES:
                raise XencError(f"{SPEC_FILE}: K / token names / scalar names differ from this module's")
        elif self.arch == ARCH_M:
            from . import xenc_m as XM
            if (int(spec["k"]) != K or spec.get("feature_version") != XM.F.FEATURE_VERSION or spec.get("feature_names") != XM.FEATURE_NAMES):
                raise XencError(f"{SPEC_FILE}: K / XENC-M feature version / feature names differ from this module's")
        else:
            raise XencError(f"{SPEC_FILE}: unknown arch {self.arch!r}")
        self.spec = spec
        src = Path(src_file or __file__)
        self.src_sha256 = file_sha256(src)
        want = dict(spec.get("src_sha256", {}))
        if self.arch == ARCH_M and set(want) != set(M_MODULES):
            raise XencError(f"{SPEC_FILE}: an XENC-M overlay records the sha256 of {sorted(M_MODULES)}, this one {sorted(want)}")
        here = {"casmi/submission/xenc.py": src, **{k: Path(__file__).with_name(Path(k).name) for k in M_MODULES if k != "casmi/submission/xenc.py"}}
        self.src_sha256_all = {}
        for name, sha in want.items():
            if name not in here:
                raise XencError(f"{SPEC_FILE}: sha256 of an unknown module {name}")
            got = self.src_sha256 if name == "casmi/submission/xenc.py" else file_sha256(here[name])
            self.src_sha256_all[name] = got
            if got != sha:
                raise XencError(f"{name} sha256 {got[:12]} differs from the overlay's {sha[:12]}")
        by_prefix = {s["prefix"]: s for s in slots}
        self.family_config = {}
        for fam in FAMILIES:
            kind, name = FAMILY_SOURCE[fam]
            cfg = config.get(name) if kind == "config" else by_prefix.get(name)
            if cfg is None:
                raise XencError(f"XENC family {fam}: the bundle has no {kind} {name}")
            if fam == "ffprod" and cfg.get("extra"):
                raise XencError("XENC family ffprod: the bundle's forward3 averages several seeds; XENC reads one model")
            if cfg.get("scorer"):
                raise XencError(f"XENC family {fam}: scorer settings {cfg['scorer']} (the research evidence used the defaults)")
            rec = spec["families"][fam]
            if rec["weights"] != cfg["weights"] or file_sha256(bundle / cfg["weights"]) != rec["sha256"]:
                raise XencError(f"XENC family {fam}: bundle file {cfg['weights']} differs from the overlay's {rec['weights']} / sha256")
            want_kind = "fragfwd" if fam in FF_FAMILIES else None
            if cfg.get("kind") != want_kind:
                raise XencError(f"XENC family {fam}: kind {cfg.get('kind')!r}")
            self.family_config[fam] = cfg
        self.matchers = []
        for rec in spec["matchers"]:
            p = folder / rec["file"]
            if file_sha256(p) != rec["sha256"]:
                raise XencError(f"matcher {rec['file']}: sha256 differs from the overlay's")
            if self.arch == ARCH_S0R:
                self.matchers.append(Matcher(p, device))
            else:
                try:
                    self.matchers.append(XM.MatcherM(p, device))
                except (ValueError, KeyError) as error:
                    raise XencError(f"matcher {rec['file']}: {error}") from error
        if not self.matchers:
            raise XencError("the overlay has no matcher")
        if self.arch == ARCH_M and any(m.config != spec.get("config") for m in self.matchers):
            raise XencError(f"the XENC-M matchers' configurations {sorted({m.config for m in self.matchers})} differ from the spec's {spec.get('config')}")
        kt = spec["k_train"]
        sha, n = key_table_sha256((folder / kt["file"]).read_text(encoding="utf-8").split("\n"))
        if sha != kt["sha256"] or n != int(kt["n"]):
            raise XencError(f"K_train file: {n} keys sha256 {sha[:12]}, the spec {kt['n']} / {kt['sha256'][:12]}")
        self.block = int(spec.get("block_molecules", 16))
        self.budget = float(spec.get("fallback_budget", 0.10))

    def check_keys(self, library_keys):
        """K_train = this run's training library's unique official keys; their count and SHA256 must equal the overlay's."""
        sha, n = key_table_sha256(library_keys)
        kt = self.spec["k_train"]
        if sha != kt["sha256"] or n != int(kt["n"]):
            raise XencError(f"K_train of this run: {n:,} keys sha256 {sha[:12]}; the overlay's {int(kt['n']):,} / {kt['sha256'][:12]}")
        return {str(k) for k in library_keys if isinstance(k, str) and k}

    def summary(self):
        out = {"dir": str(self.folder), "spec_sha256": self.spec_sha256, "standin": bool(self.spec.get("standin")), "matchers": len(self.matchers),
               "matcher_alphas": [round(m.alpha, 6) for m in self.matchers], "k_train": self.spec["k_train"]["n"],
               "families": {f: self.family_config[f]["weights"] for f in FAMILIES}, "block_molecules": self.block,
               "fallback_budget": self.budget, "src_sha256": self.src_sha256}
        if self.arch != ARCH_S0R:
            out.update(arch=self.arch, config=self.spec.get("config"), feature_version=self.spec.get("feature_version"),
                       src_sha256_modules=self.src_sha256_all)
        return out


class XencRun:
    """XENC on one batch's S lists (apply), its records (info) and, for strict runs, the per-row file. Construct with the loaded overlay,
    K_train (a set of keys), strict, a scorer factory (cfg -> ForwardScorer / FragForwardScorer: v3._forward_scorer), the structure
    accessors and the batch's spectra; see v3.run."""

    def __init__(self, overlay, k_train, strict, scorer_of, structures, spectra, molecule_ids, workers=1, log=print):
        self.overlay, self.k_train, self.strict = overlay, k_train, bool(strict)
        self.scorer_of, self.structures, self.spectra = scorer_of, structures, spectra
        self.molecule_ids = list(molecule_ids)
        self.workers = int(max(1, workers))
        self.log = log
        self.info = {"enabled": True, "active": False, "strict": self.strict, **overlay.summary()}
        self.rows = None
        self.ll_summary = {f: {"molecules": 0, "max_abs": 0.0, "rows_gt_1e-3": 0} for f in FAMILIES}
        self.references, self.slots = None, None     # set by the caller once the A path has scored (v3.run)
        self.arch = getattr(overlay, "arch", ARCH_S0R)
        self.s_star = None               # XENC-M: the batch's s* per molecule position (v3.run: the gate's; NaN / None = missing)
        self.input_hook = None           # research equivalence only (XENC-M): a callable(group, MInputs) after the block's inputs are built
        self.fail_inject = None          # tests / a local non-strict check: a callable(molecule positions) that may raise
        inject = os.environ.get(FAIL_ENV)    # the local non-strict check (critique N5): these molecule ids fail inside XENC's guard
        if inject:
            bad = {self.molecule_ids.index(m) for m in inject.split(",") if m in self.molecule_ids}

            def fail(positions, bad=bad):
                if bad & set(positions):
                    raise XencError(f"{FAIL_ENV}: injected failure in molecules {sorted(bad & set(positions))}")
            self.fail_inject = fail
            self.info["fail_injected"] = sorted(self.molecule_ids[i] for i in bad)
        self.evidence_hook = None        # research equivalence only: a callable(group, layout) -> evidence arrays instead of the models

    # ---- the S arm's rows -> per-molecule list rows
    @staticmethod
    def list_rows(s_lists, table, s_dump, queries):
        """Per molecule position i: (positions in its S list, table rows, extended ids) of its top K non-vetoed rows in S order; the S
        list's ids are mapped to the S table's rows by (qidx, pool_id)."""
        import pandas as pd
        q = table.qidx.to_numpy(np.int64)
        pid = table.pool_id.to_numpy(np.int64)
        index = pd.Index((q << 32) | pid)
        if not index.is_unique:
            raise XencError("the S table has repeated (query, candidate) rows")
        veto = np.asarray(s_dump["veto"], bool)
        out = []
        for i, lst in enumerate(s_lists):
            lst = np.asarray(lst, np.int64)
            rows = index.get_indexer((int(queries.qidx.iat[i]) << 32) | lst)
            if (rows < 0).any():
                raise XencError(f"molecule {i}: S list ids not in the S table")
            keep = np.flatnonzero(~veto[rows])[:K]
            out.append((keep, rows[keep], lst[keep]))
        return out

    def a_values(self, final, unshifted):
        u, f = np.asarray(unshifted, np.float64), np.asarray(final, np.float64)
        if len(u) < 2:
            return np.zeros(len(u))
        sd = float(np.std(u, ddof=1))
        if not (math.isfinite(sd) and sd > 0):
            return np.zeros(len(u))
        return (f - float(np.mean(u))) / sd

    def __call__(self, s_lists, table, s_dump, slot_scores, queries):
        """New S lists (a list of arrays, same order) from the S arm's lists, table, scores (s_dump: final, unshifted, veto per table row)
        and slot scores. Never raises unless strict: on a batch-level failure every S list is returned (X = W), recorded in info."""
        t0 = time.monotonic()
        try:
            out = self._apply(s_lists, table, s_dump, slot_scores, queries, self.references or {}, self.slots or [])
        except Exception as error:
            if self.strict:
                raise
            self.log(f"XENC: {error!r}; every S list is kept (X = W for this batch)", flush=True)
            self.info.update(active=False, disabled=repr(error), seconds=round(time.monotonic() - t0, 1))
            return list(s_lists)
        self.info["seconds"] = round(time.monotonic() - t0, 1)
        return out

    def _references(self, slot_scores, references, slots):
        by_prefix = {s["prefix"]: i for i, s in enumerate(slots)}
        ref = {}
        for fam in FAMILIES:
            kind, name = FAMILY_SOURCE[fam]
            pair = references.get(name) if kind == "config" else slot_scores[by_prefix[name]]
            if pair is None:
                raise XencError(f"XENC: no run scores of family {fam} ({kind} {name}) to check the evidence against")
            ref[fam] = np.asarray(pair[0], np.float64)
        return ref

    def _apply(self, s_lists, table, s_dump, slot_scores, queries, references, slots):
        import torch
        tl = {"rows": 0.0, "featurize": 0.0, "evidence": 0.0, "tokens": 0.0, "matchers": 0.0}
        t = time.monotonic()
        if len(s_lists) != len(self.molecule_ids):
            raise XencError(f"{len(s_lists)} S lists for {len(self.molecule_ids)} molecules")
        per_mol = self.list_rows(s_lists, table, s_dump, queries)
        ref = self._references(slot_scores, references, slots)
        final, unshifted = np.asarray(s_dump["final"], np.float64), np.asarray(s_dump["unshifted"], np.float64)
        keys_of = self.structures["keys"]
        mols = []
        for i, (keep, rows, ids) in enumerate(per_mol):
            keys = keys_of(ids)
            mols.append({"i": i, "keep": keep, "rows": ids, "table_rows": rows, "keys": keys,
                         "pinned": np.asarray([k in self.k_train for k in keys], bool),
                         "a": self.a_values(final[rows], unshifted[rows]) if self.arch == ARCH_S0R else None,
                         "formulas": self.structures["formulas"](ids), "raw": self.spectra(i),
                         "ref": {f: ref[f][rows] for f in FAMILIES}, "tims": timstof_query(queries, i)})
            if self.arch == ARCH_M:   # the unshifted space (F2): a_lin / a_u by m_feats.z_by_list on this molecule's K rows
                from . import xenc_m as XM
                u_, f_ = unshifted[rows], final[rows]
                zero = np.zeros(len(rows), np.int64)
                s = float(self.s_star[i]) if self.s_star is not None else math.nan
                mols[-1].update(u=u_, final=f_, a=XM.F.z_by_list(u_, f_, zero)[0], a_u=XM.F.z_by_list(u_, u_, zero)[0], s_star=s)
        tl["rows"] = time.monotonic() - t
        t = time.monotonic()
        scorers = {f: self.scorer_of(self.overlay.family_config[f]) for f in FAMILIES}
        tl["load_models"] = round(time.monotonic() - t, 1)
        t = time.monotonic()
        smiles = sorted({s for m in mols for s in self.structures["smiles"](m["rows"])})
        graphs = self.structures["graphs"](smiles, self.workers)
        tl["featurize"] = time.monotonic() - t
        n = len(mols)
        results, failed = {}, []
        work = [m for m in mols if len(m["rows"])]        # an empty S list has nothing to re-order
        for m in mols:
            if not len(m["rows"]):
                results[m["i"]] = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
        m_record = k_record = None
        if self.arch == ARCH_M:
            feats = self._guarded(work, lambda group: self._block_m(group, scorers, graphs, tl), failed)
            del scorers
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            m_record = {}
            k_record = {"kappa_tims": float(KAPPA_TIMS), "family": KAPPA_FAMILY, "timstof_molecules": int(sum(m["tims"] for m in mols)),
                        "molecules": 0, "lists_changed": 0, "first_place_changed": 0}
            results.update(self._match_m([m for m in work if m["i"] in feats], feats, tl, failed, m_record, k_record))
        else:
            results.update(self._guarded(work, lambda group: self._block(group, scorers, graphs, tl), failed))
            del scorers
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        budget = self.overlay.budget * n
        disabled = len(failed) > budget
        new_lists = [np.asarray(x, np.int64).copy() for x in s_lists]
        rows_rec = []
        changed = top1 = 0
        for m in mols:
            i = m["i"]
            if i not in results:
                continue
            new_pos, s_val, e_mean = results[i]
            keep = m["keep"]
            lst = np.asarray(s_lists[i], np.int64)
            out = lst.copy()
            out[keep[new_pos - 1]] = lst[keep]           # the row at W position r goes to the S-list index of its new position (keep ascends)
            if not disabled:
                new_lists[i] = out
            changed += int(not np.array_equal(out, lst))
            top1 += int(len(out) > 0 and out[0] != lst[0])
            rows_rec.append((i, keep, new_pos, s_val, e_mean, m))
        if disabled:
            self.log(f"XENC: {len(failed)} of {n} molecules failed (budget {budget:.1f}): every S list is kept (X = W)", flush=True)
        self.rows = rows_rec
        n_rows = int(sum(len(m["rows"]) for m in mols))
        self.info.update(active=not disabled, molecules=n, processed=int(len(results)), failed=len(failed),
                         failed_molecules=[self.molecule_ids[i] for i, _ in failed][:50], failed_errors=[e for _, e in failed][:5],
                         disabled=("fallback budget exceeded" if disabled else None), lists_changed=changed if not disabled else 0,
                         top1_changed=top1 if not disabled else 0, rows=n_rows, pinned_rows=int(sum(m["pinned"].sum() for m in mols)),
                         lists_shorter_than_k=int(sum(len(m["rows"]) < K for m in mols)),
                         timings={k: round(v, 1) for k, v in tl.items()}, ll_check=self.ll_summary)
        if self.arch == ARCH_M:
            if disabled:      # every S list kept: no list of the batch carries kappa's order (as lists_changed above)
                k_record.update(lists_changed=0, first_place_changed=0)
            self.info.update(arch=ARCH_M, s_star_missing=int(sum(not math.isfinite(m["s_star"]) for m in mols)),
                             inactive_lists=int((m_record or {}).get("inactive_lists", 0)), matcher_chunks=m_record, kappa=k_record)
        self.log(f"XENC: {'active' if not disabled else 'DISABLED'}; {n} molecules, {len(results)} re-ranked, {len(failed)} kept their S "
                 f"list on an error; lists changed {changed}, first place changed {top1}; {n_rows:,} rows, pinned "
                 f"{self.info['pinned_rows']:,}; {json.dumps(self.info['timings'])}", flush=True)
        if self.arch == ARCH_M:
            self.log(f"XENC-M kappa (TUNE R44): {json.dumps(k_record)}", flush=True)
        return new_lists

    def _guarded(self, work, fn, failed):
        """fn(group) -> {molecule position: result} over blocks of block_molecules; outside strict, a failing block is retried molecule by
        molecule and the molecules that still fail are appended to `failed` (position, error)."""
        out = {}
        for b0 in range(0, len(work), self.overlay.block):
            group = work[b0:b0 + self.overlay.block]
            try:
                out.update(fn(group))
            except Exception as error:
                if self.strict:
                    raise
                self.log(f"XENC: block of molecules {b0}..{b0 + len(group) - 1} failed ({error!r}); retrying one by one", flush=True)
                for m in group:
                    try:
                        out.update(fn([m]))
                    except Exception as error1:
                        failed.append((m["i"], repr(error1)))
        return out

    def _block_m(self, group, scorers, graphs, tl):
        """XENC-M, first stage: the block's evidence (with the in-run ll known answer) and its inputs: {molecule position: (MInputs of the
        block, the molecule's list index in it)}."""
        from . import xenc_m as XM
        lay, ev = self._evidence(group, scorers, graphs, tl)
        t = time.monotonic()
        inp = XM.block_inputs(lay, ev, [{"pinned": m["pinned"], "u": m["u"], "final": m["final"], "s_star": m["s_star"]} for m in group])
        for j, m in enumerate(group):   # the inputs' a = the molecule's (one route; checked)
            rows = inp.rows_of([j])
            if not (np.array_equal(inp.a_lin[rows], m["a"]) and np.array_equal(inp.a_u[rows], m["a_u"])):
                raise XencError(f"molecule {self.molecule_ids[m['i']]}: a_lin / a_u of the block differ from the molecule's")
        if self.input_hook is not None:
            self.input_hook(group, inp)
        tl["tokens"] += time.monotonic() - t
        return {m["i"]: (inp, j) for j, m in enumerate(group)}

    def _match_m(self, work, feats, tl, failed, record, kappa_record=None):
        """XENC-M, second stage: the matchers on every molecule whose inputs were built, in the research's chunks (xenc_m.predict; the 15
        logits averaged); outside strict, a failure is retried list by list (a list that still fails keeps its S list). The movable rows
        are ordered by s, or on a timsTOF molecule by kappa_score(s, e, KAPPA_TIMS) (TUNE R44; counted in kappa_record).
        {molecule position: (new positions 1..n, s, e mean)}."""
        from . import xenc_m as XM
        t = time.monotonic()
        parts, seen = [], set()
        for m in work:          # the blocks' MInputs in molecule order (each block complete: it was built whole or redone per molecule)
            inp, _ = feats[m["i"]]
            if id(inp) not in seen:
                seen.add(id(inp))
                parts.append(inp)
        if not parts:
            return {}
        MB = XM.MInputs.concat(parts)
        if MB.n != len(work):
            raise XencError(f"XENC-M inputs of {MB.n} lists for {len(work)} molecules")
        record["inactive_lists"] = int((~MB.active).sum())
        device = self.overlay.matchers[0].device
        per_list = {}
        try:
            preds = XM.predict(self.overlay.matchers, MB, np.arange(MB.n), device, record=record)
            S = np.mean([lo for lo, _ in preds], axis=0)
            E = np.mean([e for _, e in preds], axis=0)
            for li in range(MB.n):
                rows = MB.rows_of([li])
                per_list[li] = (S[rows], E[rows])
        except Exception as error:
            if self.strict:
                raise
            self.log(f"XENC-M: scoring failed ({error!r}); retrying list by list", flush=True)
            record["retried_list_by_list"] = repr(error)
            for li in range(MB.n):
                try:
                    p = XM.predict(self.overlay.matchers, MB, [li], device)
                    per_list[li] = (np.mean([lo for lo, _ in p], axis=0), np.mean([e for _, e in p], axis=0))
                except Exception as error1:
                    failed.append((work[li]["i"], repr(error1)))
        out = {}
        for li, m in enumerate(work):
            if li not in per_list:
                continue
            s_val, e_mean = per_list[li]
            rows = MB.rows_of([li])
            pos, pinned = MB.pos[rows], MB.pinned[rows]
            kappa = KAPPA_TIMS if m["tims"] else 1.0          # TUNE R44
            new = reorder_positions(kappa_score(s_val, e_mean, kappa), np.zeros(len(pos), np.int64), pos, pinned)
            if (new[pinned] != pos[pinned]).any():
                raise XencError("a pinned row moved")
            if kappa != 1.0 and kappa_record is not None:     # R44's record: against the order of kappa = 1 (s itself)
                new1 = reorder_positions(s_val, np.zeros(len(pos), np.int64), pos, pinned)
                kappa_record["molecules"] += 1
                kappa_record["lists_changed"] += int(not np.array_equal(new, new1))
                kappa_record["first_place_changed"] += int(len(new) > 0 and int(np.argmin(new)) != int(np.argmin(new1)))
            out[m["i"]] = (new, s_val, e_mean)
        tl["matchers"] += time.monotonic() - t
        return out

    def _evidence(self, group, scorers, graphs, tl):
        """The block's layout and per-peak evidence of the five families, with the in-run ll known answer per molecule."""
        import torch
        from ..models.fingerprint import unpack_fingerprints
        if self.fail_inject is not None:
            self.fail_inject([m["i"] for m in group])
        t = time.monotonic()
        lay = layout(group, scorers["mlp8"])
        blocks = detail_blocks(lay, group)
        ev = empty_outputs(lay)
        dev = scorers["mlp8"].device
        for fam in (FAMILIES if self.evidence_hook is None else ()):
            sc = scorers[fam]
            if fam == "mlp8":
                blk = [dict(b, structs=torch.as_tensor(unpack_fingerprints(*self.structures["bits"](m["rows"])), device=dev).float())
                       for b, m in zip(blocks, group)]
                fwd_detail(sc, blk, ev[fam])
            elif fam in FWD_FAMILIES:
                fwd_detail(sc, [dict(b, structs=[graphs[s][0] for s in self.structures["smiles"](m["rows"])]) for b, m in zip(blocks, group)],
                           ev[fam])
            else:
                ff_detail(sc, [dict(b, structs=[graphs[s] for s in self.structures["smiles"](m["rows"])]) for b, m in zip(blocks, group)],
                          ev[fam], check_peaks=True)
        if self.evidence_hook is not None:
            ev = self.evidence_hook(group, lay)
        tl["evidence"] += time.monotonic() - t
        # in-run known answer: the recomputed ll of every family = the run's own score of the same rows
        c0 = np.cumsum([0] + [len(m["rows"]) for m in group])
        summ = self.ll_summary
        for fam in FAMILIES:
            ll = recomputed_ll(lay, ev, fam, getattr(scorers[fam], "eps", 1e-4))
            for j, m in enumerate(group):
                ok, rec = ll_check(ll[c0[j]:c0[j + 1]], m["ref"][fam])
                s = summ[fam]
                s["molecules"] += 1
                s["max_abs"] = max(s["max_abs"], rec["max_abs"])
                s["rows_gt_1e-3"] += rec["rows_gt_1e-3"]
                if not ok:
                    raise XencError(f"molecule {self.molecule_ids[m['i']]}: {fam} ll recomputed from the per-peak evidence differs from the run's "
                                    f"score: {rec}")
        return lay, ev

    def _block(self, group, scorers, graphs, tl):
        """Evidence, tokens, matchers and re-ordering of a block of molecules: {molecule position: (new positions 1..n, s, e mean)}."""
        lay, ev = self._evidence(group, scorers, graphs, tl)
        c0 = np.cumsum([0] + [len(m["rows"]) for m in group])
        t = time.monotonic()
        tok = tokens(lay, ev, np.concatenate([m["a"] for m in group]) if group else np.zeros(0))
        tl["tokens"] += time.monotonic() - t
        t = time.monotonic()
        logits, es = [], []
        for mt in self.overlay.matchers:
            lo, e = mt.logits(tok)
            logits.append(lo)
            es.append(e)
        s_val = np.mean(logits, axis=0)
        e_mean = np.mean(es, axis=0)
        if not np.isfinite(s_val).all():
            raise XencError("non-finite matcher scores")
        pos = np.concatenate([np.arange(1, len(m["rows"]) + 1) for m in group]) if group else np.zeros(0, np.int64)
        pinned = np.concatenate([m["pinned"] for m in group]) if group else np.zeros(0, bool)
        new = reorder_positions(s_val, tok["row_inst"], pos, pinned)
        if (new[pinned] != pos[pinned]).any():
            raise XencError("a pinned row moved")
        tl["matchers"] += time.monotonic() - t
        return {m["i"]: (new[c0[j]:c0[j + 1]], s_val[c0[j]:c0[j + 1]], e_mean[c0[j]:c0[j + 1]]) for j, m in enumerate(group)}

    def rows_frame(self):
        """One row per list row: molecule_id, pos_w, pos_x (1..n within the K), s_index (its S-list index), pool_id, official_key, pinned,
        a, e (mean over the matchers), s (the averaged logit)."""
        import pandas as pd
        parts = []
        for i, keep, new_pos, s_val, e_mean, m in self.rows or []:
            n = len(keep)
            parts.append(pd.DataFrame({"molecule_id": self.molecule_ids[i], "pos_w": np.arange(1, n + 1, dtype=np.int16),
                                       "pos_x": np.asarray(new_pos, np.int16), "s_index": keep.astype(np.int32), "pool_id": m["rows"],
                                       "official_key": np.asarray(m["keys"], object).astype(str), "pinned": m["pinned"],
                                       "a": m["a"], "e": e_mean, "s": s_val, **({"a_u": m["a_u"]} if "a_u" in m else {})}))
        cols = ["molecule_id", "pos_w", "pos_x", "s_index", "pool_id", "official_key", "pinned", "a", "e", "s"] + (["a_u"] if self.arch == ARCH_M else [])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


# ----------------------------------------------------------------------------------------------------------------------------------
def structure_accessors(pool, extra, fingerprints):
    """keys / formulas / smiles / bits / graphs of extended ids (pool, then each table of extra in order), as
    ranker.inference.forward_candidate_scores reads them."""
    starts = np.cumsum([0, len(pool)] + [len(e) for e in extra])
    keys = [pool.official_key.to_numpy(object)] + [e.official_key.to_numpy(object) for e in extra]
    formulas = [pool.formula.to_numpy(object)] + [e.formula.to_numpy(object) for e in extra]
    smiles = [pool.output_smiles.to_numpy(object)] + [e.output_smiles.to_numpy(object) for e in extra]

    def split(ids):
        ids = np.asarray(ids, np.int64)
        return ids, np.searchsorted(starts, ids, side="right") - 1

    def take(arrs):
        def f(ids):
            ids, src = split(ids)
            return [arrs[s][j - starts[s]] for s, j in zip(src.tolist(), ids.tolist())]
        return f

    def bits(ids):
        ids, src = split(ids)
        ecfp = np.zeros((len(ids), 256), np.uint8)
        maccs = np.zeros((len(ids), 21), np.uint8)
        for s in np.unique(src):
            sel, local = src == s, ids[src == s] - starts[s]
            if s == 0:
                ecfp[sel] = np.asarray(fingerprints["ecfp"][local])
                maccs[sel] = np.asarray(fingerprints["maccs"][local])
            else:
                e = extra[s - 1].iloc[local]
                ecfp[sel] = np.frombuffer(b"".join(e.ecfp.tolist()), np.uint8).reshape(len(e), -1)
                maccs[sel] = np.frombuffer(b"".join(e.maccs.tolist()), np.uint8).reshape(len(e), -1)
        return ecfp, maccs

    def graphs(smiles_list, workers):
        """(featurized graph, v1 fragment set) of every SMILES (ranker.inference._structure_input), in worker processes."""
        from ..ranker.inference import _structure_input
        tasks = [(s, "v1") for s in smiles_list]
        if workers > 1 and len(tasks) > 64:
            import concurrent.futures
            import multiprocessing
            from ..chem.structures import limit_child_threads
            limit_child_threads()
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                out = list(ex.map(_structure_input, tasks, chunksize=64))
        else:
            out = [_structure_input(t) for t in tasks]
        return dict(zip(smiles_list, out))

    return {"keys": take(keys), "formulas": take(formulas), "smiles": take(smiles), "bits": bits, "graphs": graphs}


def spectra_accessor(molecule_rows, curated, adducts, cond):
    """Per molecule position: every spectrum as (mz, intensity, precursor, adduct, cond) (ranker.inference.bundle_spectra)."""
    mz, intensity, offsets, precursor = curated

    def f(i):
        return [(mz[offsets[r]:offsets[r + 1]], intensity[offsets[r]:offsets[r + 1]], float(precursor[r]), adducts[r],
                 np.asarray(cond[r], np.float32)) for r in molecule_rows[i]]
    return f
