#!/usr/bin/env python
"""KAT-SRC for XENC-M (TUNE registration R22 supplement 10 condition 2; design_m.md 3.8 / 7): on CV fold 1's 500 gate-out lists
(s* < .8 or missing; a fixed-seed sample of the research data unit main_f1's lists), the submission's XENC-M code
(casmi.submission.xenc: layout; casmi.submission.xenc_m: block_inputs, make_batch, predict) against the research code
(/root/wt-xenc/scripts/probes/xenc/m: m_data's unit and make_batch, xenc_m's predict_rows), CPU, float32:
  inputs   the submission builds its layout from the P2 export's curated peaks (spectra in the base's order; unused spectra give no peaks)
           and its evidence arrays by (list, used spectrum, row) from the same export (the research unit's source), then its MInputs in
           blocks of 16 lists (the overlay's block size) concatenated; every per-row / per-list / per-LP quantity and every array of
           make_batch, per list and per research chunk (32 lists by their largest peak count), equal to the research unit's bit for bit;
  logits   the overlay's 15 matchers (casmi.submission.xenc_m.MatcherM) and the research's load_model of the same model.pt files, on the
           same 500 lists: per matcher and averaged, max |logit difference| <= 1e-6; the re-ordered lists (reorder_positions with the
           pins) identical.
No answer, no RR: the lists' answer flags are never read.

    .venv/bin/python -I -B /root/wt-xenc-deploy/scripts/probes/xenc_deploy/kat_src_m.py --overlay DIR --out DIR [--lists 500 --fold 1]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
WT = Path(__file__).resolve().parents[3]
RESEARCH = Path("/root/wt-xenc/scripts/probes/xenc/m")
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(RESEARCH))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mc  # noqa: E402  (research; checks P1's files)
import m_data as MDM  # noqa: E402
import xenc_m as RXM  # noqa: E402
from casmi.submission import xenc as X  # noqa: E402
from casmi.submission import xenc_m as XM  # noqa: E402

SEED = 20261210
BATCH_KEYS = ("n_lists", "Km", "row_valid", "a_lin", "phi_raw", "active", "n_spec", "U", "Pm", "unit_list", "unit_j", "npk", "peak_valid",
              "cell_valid", "ev35", "peak38", "y", "rel", "cls", "cond", "gs", "unit_row_valid", "miss", "miss_valid", "M")


class _Curated:
    """layout()'s curation stand-in: the export's spectra are already curated (ForwardScorer._peaks); unused spectra carry no peaks."""

    def _peaks(self, mz, intensity, precursor):
        return None if len(mz) == 0 else (np.asarray(mz, np.float64), np.asarray(intensity, np.float64))


def eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def submission_inputs(MD, lists, ed, block=16):
    """The submission's MInputs of these research lists, built from the export's peaks and evidence through xenc.layout / block_inputs."""
    specs = pd.read_parquet(ed / "specs.parquet")
    bases = pd.read_parquet(ed / "bases.parquet").set_index("qidx_base")
    cands = pd.read_parquet(ed / "cands.parquet", columns=["qidx_base", "source", "id"])
    pairs = pd.read_parquet(ed / "pairs.parquet")
    smz, sy, scond = np.load(ed / "spec_mz.npy"), np.load(ed / "spec_y.npy"), np.load(ed / "spec_cond.npy")
    arrays = {f: {n: np.load(ed / f"{f}_{n}.npy", mmap_mode="r") for n in (X.FWD_ARRAYS if f in X.FWD_FAMILIES else X.FF_ARRAYS)} for f in X.FAMILIES}
    ckey = pd.Index((cands.qidx_base.to_numpy(np.int64) << 26) | (cands.source.to_numpy(np.int64) << 24) | cands.id.to_numpy(np.int64))
    r_pk0, r_npk = pairs.pk0.to_numpy(np.int64), pairs.npk.to_numpy(np.int64)
    parts, rec = [], {"spectra_used_equal_research": True}
    for b0 in range(0, len(lists), block):
        group = lists[b0:b0 + block]
        mols, metas, maps = [], [], []
        for li in group:
            rows = MD.rows_of([li])
            qb = int(MD.qidx_base[li])
            rb = bases.loc[qb]
            raw = []
            for s in range(int(rb.spec0), int(rb.spec0 + rb.n_spec)):
                r = specs.iloc[s]
                pk = (smz[r.peak0:r.peak0 + r.n_peaks], sy[r.peak0:r.peak0 + r.n_peaks]) if r.used else (np.zeros(0), np.zeros(0))
                raw.append((pk[0], pk[1], float(r.precursor_mz), str(r.adduct), scond[s]))
            mols.append({"rows": MD.id[rows], "raw": raw, "formulas": ["C"] * len(rows)})
            metas.append({"pinned": MD.pinned[rows], "u": MD.u[rows], "final": MD.final[rows], "s_star": MD.s_star[li]})
            cpos = ckey.get_indexer((np.int64(qb) << 26) | (MD.source[rows].astype(np.int64) << 24) | MD.id[rows].astype(np.int64))
            if (cpos < 0).any():
                raise SystemExit(f"list {li}: rows missing from the export")
            maps.append((rb, cpos - int(rb.cand0)))
        lay = X.layout(mols, _Curated())
        ev = X.empty_outputs(lay)
        src_p, res_p = [], []
        for bi, (rb, loc) in enumerate(maps):
            n = len(loc)
            if int(lay["n_used"][bi]) != int(rb.n_used):
                raise SystemExit("used spectra differ")
            for j in range(int(rb.n_used)):
                src_p.append(int(lay["pair0"][bi]) + j * n + np.arange(n))
                res_p.append(int(rb.pair0) + j * int(rb.n_cand) + loc)
        src_p, res_p = np.concatenate(src_p), np.concatenate(res_p)
        if not np.array_equal(lay["pair_npk"][src_p], r_npk[res_p]):
            raise SystemExit("peaks per pair differ between the layouts")
        npk = lay["pair_npk"][src_p]
        within = np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk)
        s_pp = np.repeat(lay["pair_pk0"][src_p], npk) + within
        r_pp = np.repeat(r_pk0[res_p], npk) + within
        for f in X.FAMILIES:
            for n_, (kind, _) in (X.FWD_ARRAYS if f in X.FWD_FAMILIES else X.FF_ARRAYS).items():
                if kind == "peak":
                    ev[f][n_][s_pp] = arrays[f][n_][r_pp]
                else:
                    ev[f][n_][src_p] = arrays[f][n_][res_p]
        parts.append(XM.block_inputs(lay, ev, metas))
    return XM.MInputs.concat(parts), rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--lists", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    MD = MDM.load_unit(f"main_f{args.fold}")
    gate_out = ~(MD.s_star >= 0.8)
    pick = np.sort(np.random.default_rng(SEED).choice(np.flatnonzero(gate_out), args.lists, replace=False))
    ed = mc.P2_EXPORT / f"f{args.fold}"
    MB, rec = submission_inputs(MD, pick, ed)
    res = {"fold": args.fold, "lists": int(len(pick)), "gate_out_lists_in_fold": int(gate_out.sum()), "seed": SEED, "active_lists": int(MD.active[pick].sum()),
           "lists_with_missing_s_star": int((~np.isfinite(MD.s_star[pick])).sum()), "rows": int(MB.n_rows.sum()), "pinned_rows": int(MB.pinned.sum())}
    rows_md = MD.rows_of(pick)
    checks = {}
    for k in ("pos", "pinned", "u", "final", "a_u", "a_lin"):
        checks[f"row {k}"] = eq(getattr(MB, k), getattr(MD, k)[rows_md])
    for k in ("n_rows", "n_mov", "n_spec", "active", "leader", "phi_raw", "s_star", "pmax"):
        checks[f"list {k}"] = eq(getattr(MB, k), getattr(MD, k)[pick])
    lp_md = np.concatenate([MD.row_lp0[r] + np.arange(MD.n_spec[MD.row_list[r]]) for r in rows_md])
    checks["LP cls"] = eq(MB.lp_cls, MD.lp_cls[lp_md])
    checks["LP count"] = len(MB.lp_cls) == len(lp_md)
    # make_batch: per list and per research chunk (the research's eval_chunks over the same lists)
    sw = {"miss": True, "loss_flags": True}
    per_list_bad, keys_bad = 0, set()
    for j, li in enumerate(pick):
        a = MDM.make_batch(MD, [li], miss=sw["miss"], n_miss=8, loss_flags=sw["loss_flags"])
        b = XM.make_batch(MB, [j], miss=sw["miss"], n_miss=8, loss_flags=sw["loss_flags"])
        bad = [k for k in BATCH_KEYS if not eq(a[k], b[k])]
        if bad:
            per_list_bad += 1
            keys_bad.update(bad)
    checks["make_batch per list (every array)"] = per_list_bad == 0
    res["make_batch_per_list_differing"] = {"lists": per_list_bad, "keys": sorted(keys_bad)}
    r_chunks, _ = RXM.eval_chunks(MD, pick, 32)
    s_chunks, _ = XM.eval_chunks(MB, np.arange(len(pick)), 32)
    pos_of = {int(li): j for j, li in enumerate(pick)}
    same_chunks = len(r_chunks) == len(s_chunks) and all(np.array_equal([pos_of[int(x)] for x in a], b) for a, b in zip(r_chunks, s_chunks))
    checks["research chunks = submission chunks"] = bool(same_chunks)
    chunk_bad = 0
    for a_l, b_l in zip(r_chunks, s_chunks):
        a = MDM.make_batch(MD, a_l, miss=True, n_miss=8, loss_flags=True)
        b = XM.make_batch(MB, b_l, miss=True, n_miss=8, loss_flags=True)
        chunk_bad += int(any(not eq(a[k], b[k]) for k in BATCH_KEYS))
    checks["make_batch per research chunk (every array)"] = chunk_bad == 0
    res["t_inputs_s"] = round(time.monotonic() - t0, 1)
    # logits: the overlay's 15 matchers vs the research's load_model of the same files, CPU
    spec = json.loads((Path(args.overlay) / X.SPEC_FILE).read_text())
    cpu = torch.device("cpu")
    sub_m = [XM.MatcherM(Path(args.overlay) / m["file"], cpu) for m in spec["matchers"]]
    t1 = time.monotonic()
    preds = XM.predict(sub_m, MB, np.arange(len(pick)), cpu)
    t2 = time.monotonic()
    research_lo = []
    for m in spec["matchers"]:
        model, nt, ck = RXM.load_model(Path(m["source"]), cpu)
        if X.file_sha256(m["source"]) != m["sha256"]:
            raise SystemExit(f"{m['source']}: sha256 differs from the overlay's")
        research_lo.append(RXM.predict_rows(model, nt, MD, pick, cpu)[0])
    t3 = time.monotonic()
    d_per = [float(np.abs(p[0] - r).max()) for p, r in zip(preds, research_lo)]
    s_sub = np.mean([p[0] for p in preds], axis=0)
    s_res = np.mean(research_lo, axis=0)
    rl = np.repeat(np.arange(len(pick)), MB.n_rows)
    pos_sub = X.reorder_positions(s_sub, rl, MB.pos, MB.pinned)
    pos_res = X.reorder_positions(s_res, rl, MD.pos[rows_md], MD.pinned[rows_md])
    res["logit_max_abs_per_matcher"] = d_per
    res["logit_bit_equal_per_matcher"] = [bool(np.array_equal(p[0], r)) for p, r in zip(preds, research_lo)]
    res["mean_logit_max_abs"] = float(np.abs(s_sub - s_res).max())
    res["rows_moved"] = int((pos_sub != MB.pos).sum())
    res["lists_changed"] = int(pd.Series(pos_sub != MB.pos).groupby(rl).any().sum())
    res["seconds"] = {"inputs": res.pop("t_inputs_s"), "submission_predict": round(t2 - t1, 1), "research_predict": round(t3 - t2, 1)}
    checks["logits per matcher <= tol"] = max(d_per) <= args.tol
    checks["mean logit <= tol"] = res["mean_logit_max_abs"] <= args.tol
    checks["re-ordered lists identical"] = bool(np.array_equal(pos_sub, pos_res))
    checks["pinned rows unmoved"] = bool((pos_sub[MB.pinned] == MB.pos[MB.pinned]).all())
    res["checks"] = checks
    res["pass"] = bool(all(checks.values()))
    res["overlay_spec_sha256"] = X.file_sha256(Path(args.overlay) / X.SPEC_FILE)
    res["code_sha256"] = {"kat_src_m.py": X.file_sha256(__file__), "xenc.py": X.file_sha256(Path(X.__file__)), "xenc_m.py": X.file_sha256(Path(XM.__file__)),
                          "xenc_m_feats.py": X.file_sha256(Path(XM.F.__file__)), "research m_data.py": X.file_sha256(RESEARCH / "m_data.py"),
                          "research xenc_m.py": X.file_sha256(RESEARCH / "xenc_m.py"), "research m_feats.py": X.file_sha256(RESEARCH / "m_feats.py")}
    res["torch_threads"] = torch.get_num_threads()
    res["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "kat_src.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("code_sha256",)}, indent=1, default=str), flush=True)
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
