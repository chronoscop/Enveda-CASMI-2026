#!/usr/bin/env python
"""PAIRLAB loader: the pair table, the query spectra and the fold forward models' predicted spectra (runs/probes/pairlab/, build.py).

    import sys; sys.path.insert(0, "scripts/probes/pairlab")
    from load import load
    lab = load()                        # pairs (93,348 rows, res order), spectra, structures; predictions load lazily per family
    lab = load("r2")                    # the CASMI 2022 exam (392 molecules; final forward models of the x17c bundle)
    P = lab.pairs                       # one row per CV view instance: a = answer, w = winner (error) / runner-up (correct)
    q = lab.query(qb)                   # list over spec_pos of dict(mz, intensity, precursor_mz, adduct, cond, instrument_type, ...)
    p = lab.predicted("ffwd", qb, sid)  # list over spec_pos of dict(mz, prob, code, shift, piece, ll, cos, null, topk_mass)
    s_a, s_w = lab.score_pairs(fn, families=("mlp", "gnn", "ffwd"))            # fn(query, pred_a, pred_w) -> (score_a, score_w)
    s_a0, s_w0 = lab.score_pairs(fn, families=(...), placebo=True)             # the same against each pair's placebo spectra

fn receives the query's spectra (list of dicts as lab.query) and, for each candidate, a dict family -> list over the same spectra of
predicted-spectrum dicts (as lab.predicted; None where the model could not form the ion). Placebo: the query is replaced by the pair's
placebo donor's spectra, aligned to the real ones (placebo_spec_pos); the predictions stay those under the real spectra's conditions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DIR = Path("/root/Enveda-CASMI-2026/runs/probes/pairlab")
FAMILIES = ("mlp", "gnn", "ffwd")


def _flat(col):
    """(values, offsets) numpy of a pyarrow list column."""
    c = col.combine_chunks()
    return c.values.to_numpy(zero_copy_only=False), c.offsets.to_numpy()


class PairLab:
    def __init__(self, root=DIR, prefix=""):
        self.root, self.prefix = Path(root), prefix
        self.pairs = pd.read_parquet(self.root / f"{prefix}pairs.parquet")
        self.structures = pd.read_parquet(self.root / f"{prefix}structures.parquet")
        t = pq.read_table(self.root / f"{prefix}spectra.parquet")
        self.spectra = t.drop(["mz", "intensity", "cond"]).to_pandas()
        self._smz, self._soff = _flat(t.column("mz"))
        self._sint, _ = _flat(t.column("intensity"))
        c = t.column("cond").combine_chunks()
        self._cond = c.values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
        order = np.lexsort((self.spectra.spec_pos.to_numpy(), self.spectra.qidx_base.to_numpy()))
        if not np.array_equal(order, np.arange(len(order))):
            raise SystemExit("spectra.parquet is not sorted by (qidx_base, spec_pos)")
        qb = self.spectra.qidx_base.to_numpy()
        starts = np.r_[0, np.flatnonzero(qb[1:] != qb[:-1]) + 1]
        self._qrange = dict(zip(qb[starts].tolist(), zip(starts.tolist(), np.r_[starts[1:], len(qb)].tolist())))
        self._pred = {}
        self._scol = {c: self.spectra[c].to_numpy() for c in ("precursor_mz", "adduct", "instrument_type", "ce_min", "ce_max", "spec_pos", "spec_row")}

    # ------------------------------------------------------------------------------------------------ spectra and predictions
    def query(self, qidx_base):
        a, b = self._qrange[int(qidx_base)]
        c = self._scol
        out = []
        for i in range(a, b):
            s, e = self._soff[i], self._soff[i + 1]
            out.append({"mz": self._smz[s:e], "intensity": self._sint[s:e], "precursor_mz": float(c["precursor_mz"][i]),
                        "adduct": c["adduct"][i], "instrument_type": c["instrument_type"][i], "ce_min": c["ce_min"][i],
                        "ce_max": c["ce_max"][i], "cond": self._cond[i], "spec_pos": int(c["spec_pos"][i]), "spec_row": int(c["spec_row"][i])})
        return out

    def placebo_query(self, pair):
        """The placebo donor's spectra aligned to the pair's real spectra (pair: a row of lab.pairs)."""
        if pair.placebo_base < 0:
            return None
        donor = self.query(pair.placebo_base)
        by_pos = {d["spec_pos"]: d for d in donor}
        return [by_pos[int(j)] for j in pair.placebo_spec_pos]

    def pred_table(self, family):
        if family not in self._pred:
            t = pq.read_table(self.root / f"{self.prefix}pred_{family}.parquet")
            meta = {c: t.column(c).to_numpy() for c in ("qidx_base", "struct", "spec_pos", "ll", "cos", "null", "topk_mass")}
            flat = {c: _flat(t.column(c)) for c in ("mz", "prob", "code", "shift", "piece")}
            key = meta["qidx_base"].astype(np.int64) * (1 << 24) + meta["struct"].astype(np.int64)
            starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
            rng = dict(zip(key[starts].tolist(), zip(starts.tolist(), np.r_[starts[1:], len(key)].tolist())))
            self._pred[family] = (meta, flat, rng)
        return self._pred[family]

    def predicted(self, family, qidx_base, struct, n_spectra=None):
        """List over the query's spectra (spec_pos order) of the candidate's predicted spectrum; None for a spectrum the scorer skipped
        (no peak left after curation)."""
        meta, flat, rng = self.pred_table(family)
        hit = rng.get(int(qidx_base) * (1 << 24) + int(struct))
        if n_spectra is None:
            a, b = self._qrange[int(qidx_base)]
            n_spectra = b - a
        out = [None] * n_spectra
        if hit is None:
            return out
        off = flat["mz"][1]
        for i in range(*hit):
            s, e = off[i], off[i + 1]
            out[int(meta["spec_pos"][i])] = {"mz": flat["mz"][0][s:e], "prob": flat["prob"][0][s:e], "code": flat["code"][0][s:e],
                                             "shift": flat["shift"][0][s:e], "piece": flat["piece"][0][s:e], "ll": float(meta["ll"][i]),
                                             "cos": float(meta["cos"][i]), "null": float(meta["null"][i]),
                                             "topk_mass": float(meta["topk_mass"][i])}
        return out

    # ------------------------------------------------------------------------------------------------------------------- scoring
    def score_pairs(self, fn, families=FAMILIES, mask=None, placebo=False, progress=0):
        """(s_a, s_w) float arrays over lab.pairs (NaN outside mask / where fn returns None)."""
        P = self.pairs
        idx = np.flatnonzero(np.ones(len(P), bool) if mask is None else np.asarray(mask, bool))
        s_a, s_w = np.full(len(P), np.nan), np.full(len(P), np.nan)
        for fam in families:
            self.pred_table(fam)
        qb, sa, sw = P.qidx_base.to_numpy(), P.a_struct.to_numpy(), P.w_struct.to_numpy()
        for n, i in enumerate(idx):
            real = self.query(qb[i])
            q = self.placebo_query(P.iloc[i]) if placebo else real
            if q is None:
                continue
            pa_ = {f: self.predicted(f, qb[i], sa[i], len(real)) for f in families}
            pw_ = {f: self.predicted(f, qb[i], sw[i], len(real)) for f in families}
            out = fn(q, pa_, pw_)
            if out is not None:
                s_a[i], s_w[i] = out
            if progress and n % progress == 0:
                print(f"{n:,}/{len(idx):,}", flush=True)
        return s_a, s_w

    # --------------------------------------------------------------------------------------------------------------- populations
    def masks(self):
        """The ERR-TAX / ERR-SWAP populations as boolean masks over lab.pairs."""
        P = self.pairs
        if "w_r2" in P:
            return {"R2": np.ones(len(P), bool), "R2_AC": P.w_r2_ac.to_numpy() > 0}
        npx2 = P["pop_B_tims_NP"] | P["pop_B_pc_tims_NP"] | P["pop_C_gen_tims_NP"]
        return {"NP13": P.w_np13.to_numpy() > 0, "NP12": P.w_np12.to_numpy() > 0, "npx2": npx2.to_numpy(), "wide": P.w_wide.to_numpy() > 0,
                **{c[4:]: P[c].to_numpy(bool) for c in P.columns if c.startswith("pop_")}}


def load(which="cv", root=DIR):
    """which: "cv" (the five CV folds' 93,348 instances) or "r2" (the CASMI 2022 exam, 392 molecules, final models)."""
    return PairLab(root, "" if which == "cv" else f"ext_{which}_")


if __name__ == "__main__":
    import sys
    lab = load(sys.argv[1] if len(sys.argv) > 1 else "cv")
    P = lab.pairs
    print(f"pairs {len(P):,} (errors {int(P.is_error.sum()):,}); spectra {len(lab.spectra):,}; structures {len(lab.structures):,}")
    for name, m in lab.masks().items():
        print(f"  {name:<16} {int(m.sum()):>6,} instances, {int((m & P.is_error.to_numpy()).sum()):>6,} errors")
    for fam in FAMILIES:
        if (lab.root / f"{lab.prefix}pred_{fam}.parquet").is_file():
            print(fam, f"{len(lab.pred_table(fam)[0]['ll']):,} predicted spectra")
