#!/usr/bin/env python
"""First gate of the M2 ranking-loss experiment (docs/experiments.md 2026-11-05 04:15 UTC; decisions fixed before results in runs/probes/m2_rank.md).

Reads fold 0 of two or more M2 runs on identical candidates:

  sanity    the stored baseline's best.pt re-evaluated on its dev set (done.json), its fold-0 M1 scores (m2_scores.parquet) and the mist_probe verdict
            set (runs/probes/mist_probe.parquet: rank_m2): all three must come back.
  gate      view B query bundles of fold 0 of the M1 run (fully held out; mean logits over the bundle, as the pipeline), the M1 candidates (pool within
            +-10 ppm of the query): MRR@25, top-1, same-formula MRR, per layer; differences new - base with a leakage-component bootstrap.
  single    the same structures' single curated spectra (at most two per structure), windows from each spectrum's neutral mass, as DevSet.build.
  mist      same-formula MRR on the mist_probe verdict set (true structure + up to 49 same-formula pool structures).
  pairs     the bias of the registered design: the held-out answer is never a negative, its competitors can be. Win rate of the answer per class of competitor
            (same status as the answer = no training spectra and never a negative; eligible without spectra; eligible with spectra), both arms; and how
            competitors of the answer's status fare against eligible ones, answer aside.
  dev       dev MRR per epoch of each run, dev and held-out BCE (raw and clipped logits), bit-level Tanimoto of p > 0.5.

    python scripts/probes/m2_rank_eval.py --new runs/m2_<rank> [--also retrain=runs/m2_<retrain> --also whole=runs/m2_<whole pool>] [--base runs/m2_20261011T051116Z] [--tag x]

Appends the tables to runs/probes/m2_rank.md and writes runs/probes/m2_rank_<tag>.parquet (one row per gate query).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_m2 as T2  # noqa: E402
from casmi.models import fingerprint as FP  # noqa: E402

BASE = "runs/m2_20261011T051116Z"
REPS = 2000


def answer_rank(qidx, is_answer, score):
    """1-based rank per qidx of the answer by score (ties against the answer); a Series over the queries with an answer row."""
    frame = pd.DataFrame({"q": qidx, "s": score, "a": is_answer})
    own = frame[frame.a].groupby("q").s.max()
    frame = frame.join(own.rename("own"), on="q")
    frame = frame[frame.own.notna()]
    return (frame.s >= frame.own).groupby(frame.q).sum().astype(np.int64)


def tie_policies(qidx, is_answer, score, index, tol=1e-3):
    """Ranks with competitors within tol of the answer's score counted half / not at all (float32 rounding decides exact ties of clipped logits, ledger of the sanity check)."""
    frame = pd.DataFrame({"q": qidx, "s": score, "a": is_answer})
    own = frame[frame.a].groupby("q").s.max()
    frame = frame.join(own.rename("own"), on="q")
    frame = frame[frame.own.notna()]
    above = (frame.s > frame.own + tol).groupby(frame.q).sum()
    tied = ((frame.s - frame.own).abs() <= tol).groupby(frame.q).sum() - 1
    half = (1 + above + tied / 2).reindex(index).fillna(0.0)
    favour = (1 + above).reindex(index).fillna(0).astype(np.int64)
    return half, favour


def rr_of(rank):
    rank = np.asarray(rank)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


class Boot:
    def __init__(self, component, reps=REPS, seed=0):
        self.comp = pd.factorize(component)[0]
        self.n = int(self.comp.max()) + 1
        self.draws = np.random.default_rng(seed).integers(0, self.n, (reps, self.n))

    def diff(self, values, mask):
        """Mean of values over mask and its 95% interval (ratio of sums over resampled components)."""
        mask = np.asarray(mask, bool)
        num = np.bincount(self.comp[mask], weights=values[mask], minlength=self.n)
        den = np.bincount(self.comp[mask], minlength=self.n).astype(float)
        boot = num[self.draws].sum(1) / np.maximum(den[self.draws].sum(1), 1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return float(values[mask].mean()), float(lo), float(hi)


def load_all(m1_run, device):
    dirs = {k: Path(v) for k, v in json.loads((Path(m1_run) / "stage1.json").read_text())["dirs"].items()}
    base_cfg = json.loads((Path(BASE) / "config.json").read_text())
    binned_dir = Path(base_cfg["binned_dir"])
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "adduct_n", "is_test_adduct", "precursor_neutral_mass", "precursor_error_ppm", "base_peak_intensity", "ingest_lib",
                                    "instrument_family", "precursor_mz", "n_peaks", "ionization_mode", "adduct_z", "peak_hash"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "exact_mass", "in_coconut", "formula"])
    pool_bits = torch.as_tensor(FP.unpack_fingerprints(np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy")), device=device)
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    params = FP.TrainParams(**base_cfg["train_params"])
    inputs, cond = FP.library_inputs(params, binned_dir, dirs["library"], device)
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(np.load(binned_dir / "indptr.npy")) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    dev_flag = T2.dev_components(meta, structures)
    allowed, train_rows = T2.fold_rows(dirs, structures, usable, dev_flag, 0)
    dev = T2.build_dev(meta, allowed & dev_flag, lib_pool, pool, base_cfg["dev_per_stratum"], seed=T2.DEV_SEED + 0)
    return dict(dirs=dirs, binned_dir=binned_dir, meta=meta, pool=pool, pool_bits=pool_bits, lib_pool=lib_pool, inputs=inputs, cond=cond, usable=usable,
                structures=structures, dev_flag=dev_flag, allowed=allowed, train_rows=train_rows, dev=dev, params=params, base_cfg=base_cfg)


def model_of(run, data, device):
    cfg = json.loads((Path(run) / "config.json").read_text())
    params = FP.TrainParams(**cfg["train_params"])
    return FP.load_model(Path(run) / "fold_0" / "best.pt", data["inputs"].n_cols, data["cond"].shape[1], params, device)


@torch.no_grad()
def raw_logits(model, data, rows, batch=2048):
    model.eval()
    rows = torch.as_tensor(np.asarray(rows, np.int64), device=data["inputs"].device)
    out = []
    for s in range(0, len(rows), batch):
        out.append(model(*FP.model_inputs(data["inputs"], data["cond"], rows[s:s + batch])).float())
    return torch.cat(out)


def fingerprint_quality(logits, truth):
    """BCE on raw and clipped logits, |logit| and the Tanimoto of the thresholded prediction, per spectrum mean."""
    clipped = logits.clamp(-FP.LOGIT_CLIP, FP.LOGIT_CLIP)
    pred = logits > 0
    truth_b = truth > 0.5
    inter = (pred & truth_b).sum(1).float()
    union = (pred | truth_b).sum(1).float().clamp_min(1)
    return {"bce_raw": F.binary_cross_entropy_with_logits(logits, truth).item(), "bce_clipped": F.binary_cross_entropy_with_logits(clipped, truth).item(),
            "abs_logit": logits.abs().mean().item(), "bits_on_pred": pred.float().sum(1).mean().item(), "tanimoto": (inter / union).mean().item()}


def single_spectrum_rows(data, gate_keys, seed=0):
    """Curated single spectra of the gate's structures: monomers with features whose precursor and base peak pass the official curation, at most two per structure."""
    meta, lib_pool, usable = data["meta"], data["lib_pool"], data["usable"]
    in_gate = meta.official_key.isin(gate_keys).to_numpy()
    base_ok = meta.base_peak_intensity.isna().to_numpy() | (meta.base_peak_intensity.to_numpy() >= 1000)
    sign = np.sign(meta.adduct_z.to_numpy())
    polarity_ok = ((meta.ionization_mode.to_numpy() == "positive") & (sign > 0)) | ((meta.ionization_mode.to_numpy() == "negative") & (sign < 0))
    curated = (usable & in_gate & ~data["allowed"] & meta.is_test_adduct.to_numpy() & base_ok & polarity_ok & (np.abs(meta.precursor_error_ppm.to_numpy()) <= 10)
               & np.isfinite(meta.precursor_neutral_mass.to_numpy()))
    frame = pd.DataFrame({"row": np.flatnonzero(curated), "pid": lib_pool[curated]}).sample(frac=1.0, random_state=seed)
    frame = frame.groupby("pid").head(2)
    return frame.row.to_numpy(), frame.pid.to_numpy()


def score_rows(model, data, rows, answers):
    """Single-spectrum windows as DevSet.build: rank per row of the answer among the pool in +-10 ppm of the row's neutral mass."""
    pool_mass = data["pool"].exact_mass.to_numpy()
    masses = data["meta"].precursor_neutral_mass.to_numpy()[rows]
    built = FP.DevSet.build(rows, answers, masses, pool_mass, np.full(len(rows), "x"))
    logits = FP.predict_logits(model, data["inputs"], data["cond"], rows, batch_size=2048)
    owner = np.repeat(np.arange(len(rows)), np.diff(built.cand_offsets))
    s = FP.score_candidates(logits, owner, built.cand_ids, data["pool_bits"]).cpu().numpy()
    ranks = np.zeros(len(rows), np.int64)
    for i in range(len(rows)):
        a, b = built.cand_offsets[i], built.cand_offsets[i + 1]
        hit = np.flatnonzero(built.cand_ids[a:b] == answers[i])
        if len(hit):
            ranks[i] = int((s[a:b] >= s[a:b][hit[0]]).sum())
    return ranks, np.diff(built.cand_offsets)


def mist_verdict(data, models, seed=0, eval_max=6000, decoys=49):
    """The verdict set of scripts/probes/mist_probe.py, drawn by the same code: same rows, same decoys, its rank (ties for the answer); checked against the stored rank_m2 by the caller."""
    annot = pd.read_parquet(Path("runs/annot_full_20261010T012540Z") / "spectra.parquet", columns=["row"])
    annotated = np.zeros(len(data["meta"]), bool)
    annotated[annot.row.to_numpy(np.int64)] = True
    pool, lib_pool, allowed, usable = data["pool"], data["lib_pool"], data["allowed"], data["usable"]
    used = data["inputs"].count.cpu().numpy() > 0
    allowed_struct = np.zeros(len(pool), bool)
    allowed_struct[lib_pool[allowed & (lib_pool >= 0)]] = True
    cand_rows = np.flatnonzero(usable & ~allowed & annotated & used & (lib_pool >= 0) & ~allowed_struct[np.maximum(lib_pool, 0)])
    rng = np.random.default_rng(seed)
    rows_df = pd.DataFrame({"row": cand_rows, "pid": lib_pool[cand_rows]}).sample(frac=1.0, random_state=seed)
    rows_df = rows_df.groupby("pid").head(2)
    formula = pool.formula.to_numpy()
    by_formula = pd.Series(np.arange(len(pool))).groupby(formula).apply(np.asarray).to_dict()
    eval_rows, owner, cands, answers = [], [], [], []
    for r, pid in zip(rows_df.row, rows_df.pid):
        same = by_formula.get(formula[pid], np.empty(0, np.int64))
        same = same[same != pid]
        if not len(same):
            continue
        same = rng.choice(same, min(decoys, len(same)), replace=False)
        k = len(eval_rows)
        eval_rows.append(r)
        ids = np.concatenate([[pid], same])
        cands.append(ids)
        owner.append(np.full(len(ids), k))
        answers.append(pid)
        if len(eval_rows) >= eval_max:
            break
    eval_rows = np.asarray(eval_rows, np.int64)
    owner, cands = np.concatenate(owner), np.concatenate(cands)
    answers = np.asarray(answers)
    ranks = {}
    for name, model in models.items():
        logits = FP.predict_logits(model, data["inputs"], data["cond"], eval_rows, batch_size=2048)
        s = FP.score_candidates(logits, owner, cands, data["pool_bits"]).cpu().numpy()
        frame = pd.DataFrame({"q": owner, "s": s, "a": cands == answers[owner]})
        mine = frame[frame.a].set_index("q").s
        ranks[name] = 1 + frame.assign(m=mine.reindex(frame.q).to_numpy()).query("s > m").groupby("q").size().reindex(range(len(eval_rows))).fillna(0).to_numpy()
    return eval_rows, answers, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", required=True)
    parser.add_argument("--also", action="append", default=[], help="name=run: another arm read like --new (the same-pod retrain, the whole-pool negatives control)")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--tag", default="gate1")
    parser.add_argument("--out", default="runs/probes/m2_rank.md")
    parser.add_argument("--memory-gb", type=float, default=0.0)
    parser.add_argument("--predict-batch", type=int, default=0, help="smaller forward batches when the GPU is shared (float noise only)")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    FP.score_candidates.__wrapped__.__defaults__ = (20_000,)   # chunk: the default 200,000 rows costs 5 GB of transient GPU memory (the GPU is shared); same numbers
    if args.predict_batch:
        FP.predict_logits.__wrapped__.__defaults__ = (args.predict_batch,)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    new_cfg = json.loads((Path(args.new) / "config.json").read_text())
    m1_run = new_cfg["m1_run"]
    data = load_all(m1_run, device)
    meta, pool, lib_pool, structures = data["meta"], data["pool"], data["lib_pool"], data["structures"]
    runs = {"base": args.base, "new": args.new, **dict(item.split("=", 1) for item in args.also)}
    arm_names = [n for n in runs if n != "base"]
    models = {name: model_of(run, data, device) for name, run in runs.items()}
    lines = ["", f"## Gate 1 ({args.tag}): " + ", ".join(f"{name} = `{run}`" for name, run in runs.items()), ""]
    print(f"loaded in {(time.monotonic() - started) / 60:.1f} min", flush=True)

    # ---- configuration of the arms
    base_tp = json.loads((Path(args.base) / "config.json").read_text())["train_params"]
    for name, run in runs.items():
        tp = json.loads((Path(run) / "config.json").read_text())["train_params"]
        delta = {k: v for k, v in tp.items() if k not in ("rank_weight", "rank_negatives") and base_tp.get(k) != v}
        if delta:
            lines.append(f"**Configuration differs from the base beyond the ranking option in {name}: {delta}**")

    # ---- sanity: stored baseline numbers
    done = json.loads((Path(args.base) / "fold_0" / "done.json").read_text())
    dev_now = FP.evaluate_dev(models["base"], data["inputs"], data["cond"], data["dev"], data["pool_bits"])
    lines += ["### Sanity: the stored baseline comes back", "",
              "| check | stored | recomputed on this pod |", "|---|---:|---:|",
              f"| dev MRR (best epoch {done['best_epoch']}, n {done['dev_rows']:,}) | {done['best']['mrr']:.4f} | {dev_now['mrr']:.4f} (n {dev_now['n']:,}) |",
              f"| dev COCONUT | {done['best']['mrr_coconut']:.4f} | {dev_now['mrr_coconut']:.4f} |",
              f"| dev other | {done['best']['mrr_other']:.4f} | {dev_now['mrr_other']:.4f} |",
              f"| training rows | {done['train_rows']:,} | {len(data['train_rows']):,} |"]
    cv_rows = pd.read_parquet(data["dirs"]["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    q = pd.read_parquet(Path(m1_run) / "queries.parquet").sort_values("qidx")
    q0 = q[q.fold.eq(0)]
    cand = pd.read_parquet(Path(m1_run) / "candidates.parquet", columns=["qidx", "pool_id", "is_answer"])
    in0 = cand.qidx.isin(q0.qidx).to_numpy()
    stored = {name: pd.read_parquet(Path(run) / "m2_scores.parquet") for name, run in runs.items()}
    for name, frame in stored.items():
        if len(frame) != len(cand) or not (frame.qidx.to_numpy() == cand.qidx.to_numpy()).all() or not (frame.pool_id.to_numpy() == cand.pool_id.to_numpy()).all():
            raise SystemExit(f"{name}: m2_scores.parquet is not on the M1 candidates: not identical candidates")
    rescored = np.full(len(cand), np.nan, np.float32)
    T2.score_fold(models["base"], data["inputs"], data["cond"], data["pool_bits"], q0, cv_rows, cand.qidx.to_numpy(), cand.pool_id.to_numpy(), rescored, 2048)
    diff = np.abs(rescored[in0] - stored["base"].m2.to_numpy()[in0])
    lines.append(f"| fold-0 M1 scores, |rescored - stored| ({int(in0.sum()):,} candidate rows) | 0 | max {diff.max():.4f}, mean {diff.mean():.6f}, share > 0.01: {(diff > 0.01).mean():.5f} |")
    stored_mist = pd.read_parquet("runs/probes/mist_probe.parquet")
    eval_rows, mist_answers, mist_ranks = mist_verdict(data, models)
    same_rows = len(eval_rows) == len(stored_mist) and (eval_rows == stored_mist.row.to_numpy()).all()
    agree = float((mist_ranks["base"] == stored_mist.rank_m2.to_numpy()).mean()) if same_rows else float("nan")
    lines.append(f"| mist_probe verdict set: same rows, MRR, top-1 | {len(stored_mist):,} rows, {rr_of(stored_mist.rank_m2).mean():.4f}, {(stored_mist.rank_m2 == 1).mean():.4f} | "
                 f"{same_rows}, {rr_of(mist_ranks['base']).mean():.4f}, {(mist_ranks['base'] == 1).mean():.4f}; rank_m2 equal on {agree:.4f} of rows |")
    print("\n".join(lines[-8:]), flush=True)

    # ---- gate: view B bundles of fold 0
    density = pd.read_parquet(Path(m1_run) / "answer_density.parquet", columns=["qidx", "maxT"]).set_index("qidx").maxT
    gate_q = q0[q0.view.eq("B")].set_index("qidx")
    sel = cand.qidx.isin(gate_q.index).to_numpy()
    c = cand[sel].reset_index(drop=True)
    arm_scores = {name: frame.m2.to_numpy()[sel] for name, frame in stored.items()}
    for name, s in arm_scores.items():
        if not np.isfinite(s).all():
            raise SystemExit(f"{name}: {int((~np.isfinite(s)).sum())} candidate rows of the gate queries have no score")
    formula = pool.formula.to_numpy()
    answer_formula = pd.Series(formula[gate_q.answer_pool_id.to_numpy()], index=gate_q.index)
    same_formula = formula[c.pool_id.to_numpy()] == answer_formula.reindex(c.qidx).to_numpy()
    table = gate_q[["component_id", "pc_only", "is_np", "query_instrument", "n_candidates", "n_spectra"]].copy()
    for name, s in arm_scores.items():
        table[f"rank_{name}"] = answer_rank(c.qidx.to_numpy(), c.is_answer.to_numpy(bool), s).reindex(table.index).fillna(0).astype(np.int64)
        table[f"rankhalf_{name}"], table[f"rankfor_{name}"] = tie_policies(c.qidx.to_numpy(), c.is_answer.to_numpy(bool), s, table.index)
        table[f"sfrank_{name}"] = answer_rank(c.qidx.to_numpy()[same_formula], c.is_answer.to_numpy(bool)[same_formula], s[same_formula]).reindex(table.index).fillna(0).astype(np.int64)
    table["maxT"] = density.reindex(table.index).to_numpy()
    table["coconut"] = ~table.pc_only.to_numpy(bool)
    n_missing = int((table.rank_base == 0).sum())
    boot = Boot(table.component_id.to_numpy())
    tims = table.query_instrument.eq("timstof").to_numpy()
    coco = table.coconut.to_numpy()
    maxT = table.maxT.to_numpy()
    listed = table.rank_base.to_numpy() > 0
    subsets = [("**B, all fully held out**", np.ones(len(table), bool)), ("**COCONUT layer**", coco), ("E twins (not in COCONUT)", ~coco),
               ("COCONUT, timsTOF queries", coco & tims), ("COCONUT, other instruments", coco & ~tims), ("COCONUT, timsTOF NP", coco & tims & table.is_np.to_numpy(bool)),
               ("COCONUT, maxT < 0.5", coco & (maxT < 0.5)), ("COCONUT, maxT 0.5-0.7", coco & (maxT >= 0.5) & (maxT < 0.7)), ("COCONUT, maxT >= 0.7", coco & (maxT >= 0.7))]

    def compare(arm):
        out = ["| subset | n | base MRR | " + arm + " MRR | difference (95% CI) | top-1 base | top-1 " + arm + " | top-1 difference (95% CI) | same-formula base | same-formula " + arm + " | same-formula difference (95% CI) | median rank base / " + arm + " |",
               "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|"]
        rb, rn = table.rank_base.to_numpy(), table[f"rank_{arm}"].to_numpy()
        sb, sn = table.sfrank_base.to_numpy(), table[f"sfrank_{arm}"].to_numpy()
        d, top, sf = rr_of(rn) - rr_of(rb), (rn == 1).astype(float) - (rb == 1).astype(float), rr_of(sn) - rr_of(sb)
        cells = {}
        for label, mask in subsets:
            if mask.sum() == 0:
                continue
            m_ = mask & listed
            a, b, e = boot.diff(d, mask), boot.diff(top, mask), boot.diff(sf, m_)
            out.append(f"| {label} | {int(mask.sum()):,} | {rr_of(rb)[mask].mean():.4f} | {rr_of(rn)[mask].mean():.4f} | {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}) | {(rb[mask] == 1).mean():.4f} | {(rn[mask] == 1).mean():.4f} | "
                       f"{b[0]:+.4f} ({b[1]:+.4f}..{b[2]:+.4f}) | {rr_of(sb)[m_].mean():.4f} | {rr_of(sn)[m_].mean():.4f} | {e[0]:+.4f} ({e[1]:+.4f}..{e[2]:+.4f}) | {np.median(rb[m_]):.0f} / {np.median(rn[m_]):.0f} |")
            cells[label] = a
        return out, cells

    lines += ["", f"### Gate reading: fold-0 view B bundles, M1 candidates ({len(table):,} queries over {boot.n:,} components; answer not listed in {n_missing} queries, counted as 0; median candidates {table.n_candidates.median():.0f}, median spectra {table.n_spectra.median():.0f})", ""]
    for arm in arm_names:
        text, cells = compare(arm)
        all_cell, coco_cell = cells["**B, all fully held out**"], cells["**COCONUT layer**"]
        passed = all_cell[0] >= 0.03 and all_cell[1] > 0 and coco_cell[0] >= 0.02
        lines += [f"**{arm} against the stored base**", ""] + text
        lines += ["", f"**Gate 1 line for {arm} (all >= +0.03 with lower bound > 0, COCONUT >= +0.02): {'PASS' if passed else 'FAIL'}** "
                      f"(all {all_cell[0]:+.4f}, lower bound {all_cell[1]:+.4f}; COCONUT {coco_cell[0]:+.4f}, lower bound {coco_cell[1]:+.4f}).", ""]
    if len(arm_names) > 1:
        lines += ["Arms against each other (first minus second), all trained on this pod:", "", "| pair | subset | n | first MRR | second MRR | difference (95% CI) |", "|---|---|---:|---:|---:|---|"]
        for first, second in [(a_, b_) for i, a_ in enumerate(arm_names) for b_ in arm_names[i + 1:]]:
            for label, mask in subsets[:3]:
                rf, rs = rr_of(table[f"rank_{first}"].to_numpy()), rr_of(table[f"rank_{second}"].to_numpy())
                d = boot.diff(rf - rs, mask)
                lines.append(f"| {first} - {second} | {label} | {int(mask.sum()):,} | {rf[mask].mean():.4f} | {rs[mask].mean():.4f} | {d[0]:+.4f} ({d[1]:+.4f}..{d[2]:+.4f}) |")
        lines.append("")
    lines += ["Tie sensitivity of the gate rows: competitors within 1e-3 of the answer count against it (the registered reading), half, or not at all. Clipped logits and identical fingerprints tie in exact arithmetic; float32 rounding decides some of them.", "",
              "| arm | subset | against | half | for | half: difference to base (95% CI) |", "|---|---|---:|---:|---:|---|"]
    for name in runs:
        for label, mask in subsets[:2]:
            half = rr_of(table[f"rankhalf_{name}"].to_numpy())
            d = "" if name == "base" else "{:+.4f} ({:+.4f}..{:+.4f})".format(*boot.diff(half - rr_of(table["rankhalf_base"].to_numpy()), mask))
            lines.append(f"| {name} | {label} | {rr_of(table[f'rank_{name}'].to_numpy())[mask].mean():.4f} | {half[mask].mean():.4f} | {rr_of(table[f'rankfor_{name}'].to_numpy())[mask].mean():.4f} | {d} |")
    table.reset_index().to_parquet(f"runs/probes/m2_rank_{args.tag}.parquet", index=False)
    print("\n".join(lines[-30:]), flush=True)

    # ---- single spectra of the same structures
    rows, answers = single_spectrum_rows(data, set(gate_q.official_key))
    pid_comp = pool.official_key.map(structures.set_index("official_key").component_id).to_numpy()
    comp_rows = pid_comp[answers]
    in_coco = pool.in_coconut.to_numpy()[answers]
    boot_s = Boot(comp_rows)
    ss = {name: score_rows(model, data, rows, answers) for name, model in models.items()}
    lines += ["", f"### Secondary: single curated spectra of the same structures ({len(rows):,} spectra of {len(set(answers.tolist())):,} structures, windows from each spectrum's neutral mass; median candidates {np.median(ss['base'][1]):.0f})", "",
              "| arm vs base | subset | n | base MRR | arm MRR | difference (95% CI) | top-1 base | top-1 arm |", "|---|---|---:|---:|---:|---|---:|---:|"]
    for name in arm_names:
        for label, mask in (("all", np.ones(len(rows), bool)), ("COCONUT", in_coco), ("not COCONUT", ~in_coco)):
            d = rr_of(ss[name][0]) - rr_of(ss["base"][0])
            a = boot_s.diff(d, mask)
            lines.append(f"| {name} | {label} | {int(mask.sum()):,} | {rr_of(ss['base'][0])[mask].mean():.4f} | {rr_of(ss[name][0])[mask].mean():.4f} | {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}) | {(ss['base'][0][mask] == 1).mean():.4f} | {(ss[name][0][mask] == 1).mean():.4f} |")

    # ---- mist_probe's same-formula verdict set
    comp_m = pid_comp[mist_answers]
    boot_m = Boot(comp_m)
    lines += ["", f"### Same-formula set of scripts/probes/mist_probe.py ({len(eval_rows):,} spectra of {len(set(mist_answers.tolist())):,} structures, true structure + up to 49 same-formula pool structures; component bootstrap)", "",
              "| model | MRR | top-1 | difference to base (95% CI) |", "|---|---:|---:|---|",
              f"| base | {rr_of(mist_ranks['base']).mean():.4f} | {(mist_ranks['base'] == 1).mean():.4f} | |",
              "| MIST-style (stored, 10-21) | " + f"{rr_of(stored_mist.rank_mist).mean():.4f} | {(stored_mist.rank_mist == 1).mean():.4f} | {(rr_of(stored_mist.rank_mist) - rr_of(stored_mist.rank_m2)).mean():+.4f} |"]
    for name in arm_names:
        a = boot_m.diff(rr_of(mist_ranks[name]) - rr_of(mist_ranks["base"]), np.ones(len(eval_rows), bool))
        lines.append(f"| {name} | {rr_of(mist_ranks[name]).mean():.4f} | {(mist_ranks[name] == 1).mean():.4f} | {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}) |")

    # ---- the bias of the registered design: competitors by training status
    dev_keys = meta.official_key[data["dev_flag"]].dropna().unique()
    can_draw, _ = T2.negative_mask(pool.official_key.to_numpy(), structures, dev_keys, 0)
    has_train = np.zeros(len(pool), bool)
    has_train[lib_pool[data["train_rows"]]] = True
    status = np.where(~can_draw & ~has_train, 0, np.where(can_draw & ~has_train, 1, np.where(can_draw & has_train, 2, 3)))
    names = {0: "same status as the answer (no training spectra, never a negative)", 1: "eligible negative, no training spectra", 2: "eligible negative, with training spectra", 3: "fold-0 structure with training spectra (A role)"}
    pool_status = status[c.pool_id.to_numpy()]
    answer_row = c.is_answer.to_numpy(bool)
    own = {name: pd.Series(s[answer_row], index=c.qidx.to_numpy()[answer_row]).groupby(level=0).max() for name, s in arm_scores.items()}
    q_code = pd.Series(np.arange(len(table)), index=table.index)
    q_of = q_code.reindex(c.qidx).to_numpy()
    wins = {}
    lines += ["", "### Pair control: does the answer beat competitors because they were negatives?", "",
              "Per query, the share of its competitors of a class the answer beats (ties count as losses); mean over the queries with at least one such competitor. A gain that comes from learning hold-out status shows against eligible competitors but not against competitors of the answer's own status.", "",
              "Candidate rows by class: " + ", ".join(f"{names[k]} {int(((pool_status == k) & ~answer_row).sum()):,}" for k in names) + ".", "",
              "| competitor class | queries | competitors | arm | base win rate | arm win rate | difference (95% CI) |", "|---|---:|---:|---|---:|---:|---|"]
    for k in (0, 1, 2):
        m = (pool_status == k) & ~answer_row
        qq = q_of[m]
        count = np.bincount(qq, minlength=len(table)).astype(float)
        has = count > 0
        rates = {}
        for name, s in arm_scores.items():
            own_s = own[name].reindex(table.index).to_numpy()
            win = (own_s[qq] > s[m]).astype(float)
            rates[name] = np.bincount(qq, weights=win, minlength=len(table)) / np.maximum(count, 1)
        wins[k] = rates, has
        for name in arm_names:
            a = boot.diff(rates[name] - rates["base"], has)
            lines.append(f"| {names[k]} | {int(has.sum()):,} | {int(m.sum()):,} | {name} | {rates['base'][has].mean():.4f} | {rates[name][has].mean():.4f} | {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}) |")
    both = wins[0][1] & wins[1][1]
    for name in arm_names:
        did = (wins[1][0][name] - wins[1][0]["base"]) - (wins[0][0][name] - wins[0][0]["base"])
        a = boot.diff(did, both)
        lines += ["", f"Difference in differences ({name}, {int(both.sum()):,} queries with both classes): gain against eligible no-spectra competitors minus gain against same-status competitors: {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}). Near 0 = no sign of learned hold-out status."]
    # competitors against competitors, the answer aside: same-status against eligible no-spectra, both in COCONUT
    in_coco_pool = pool.in_coconut.to_numpy()
    lines += ["", "Competitors against each other, answer aside, both groups in COCONUT and without training spectra (same-status vs eligible): per query the probability that a same-status competitor outscores an eligible one (0.5 = no preference; base shows what the two groups' natural difference is).", "",
              "| arm | queries | P(same status > eligible) | difference to base (95% CI) |", "|---|---:|---:|---|"]
    m0 = (pool_status == 0) & ~answer_row & in_coco_pool[c.pool_id.to_numpy()]
    m1 = (pool_status == 1) & ~answer_row & in_coco_pool[c.pool_id.to_numpy()]
    auc = {}
    q_ids = np.intersect1d(np.unique(q_of[m0]), np.unique(q_of[m1]))
    order0, order1 = np.argsort(q_of[np.flatnonzero(m0)], kind="stable"), np.argsort(q_of[np.flatnonzero(m1)], kind="stable")
    idx0, idx1 = np.flatnonzero(m0)[order0], np.flatnonzero(m1)[order1]
    start0 = np.searchsorted(q_of[idx0], q_ids, side="left")
    stop0 = np.searchsorted(q_of[idx0], q_ids, side="right")
    start1 = np.searchsorted(q_of[idx1], q_ids, side="left")
    stop1 = np.searchsorted(q_of[idx1], q_ids, side="right")
    for name, s in arm_scores.items():
        values = np.zeros(len(table))
        for q_id, a0, b0, a1, b1 in zip(q_ids, start0, stop0, start1, stop1):
            sa, sb = np.sort(s[idx1[a1:b1]]), s[idx0[a0:b0]]
            values[q_id] = (np.searchsorted(sa, sb, side="left") + np.searchsorted(sa, sb, side="right")).mean() / (2 * len(sa))
        auc[name] = values
    has_auc = np.zeros(len(table), bool)
    has_auc[q_ids] = True
    lines.append(f"| base | {int(has_auc.sum()):,} | {auc['base'][has_auc].mean():.4f} | |")
    for name in arm_names:
        a = boot.diff(auc[name] - auc["base"], has_auc)
        lines.append(f"| {name} | {int(has_auc.sum()):,} | {auc[name][has_auc].mean():.4f} | {a[0]:+.4f} ({a[1]:+.4f}..{a[2]:+.4f}) |")

    # ---- fingerprint quality and dev curves
    dev_rows = data["dev"].rows
    truth_dev = data["pool_bits"][torch.as_tensor(lib_pool[dev_rows], device=device)].float()
    truth_held = data["pool_bits"][torch.as_tensor(lib_pool[rows], device=device)].float()
    lines += ["", "### Fingerprint quality (best.pt): the paper predicts BCE may get worse", "",
              "| arm | set | BCE (raw logits) | BCE (clipped, as scored) | mean abs logit | bits on at p > 0.5 | Tanimoto of thresholded bits |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, model in models.items():
        for label, r, truth in (("dev", dev_rows, truth_dev), ("held-out single spectra", rows, truth_held)):
            fq = fingerprint_quality(raw_logits(model, data, r), truth)
            lines.append(f"| {name} | {label} | {fq['bce_raw']:.4f} | {fq['bce_clipped']:.4f} | {fq['abs_logit']:.2f} | {fq['bits_on_pred']:.1f} | {fq['tanimoto']:.4f} |")
    hist = {name: json.loads((Path(run) / "fold_0" / "history.json").read_text()) for name, run in runs.items()}
    header = "| epoch | " + " | ".join(f"{n}: dev MRR / COCONUT / other / selection; train loss (rank)" for n in runs) + " |"
    lines += ["", "### Dev MRR per epoch (with exclusion, dev structures are never negatives either, so that arm's dev carries the same bias)", "", header, "|---:|" + "---|" * len(runs)]
    for e in range(max(len(h) for h in hist.values())):
        cells = []
        for n in runs:
            h = hist[n][e] if e < len(hist[n]) else None
            cells.append(f"{h['mrr']:.4f} / {h['mrr_coconut']:.4f} / {h['mrr_other']:.4f} / {h['selection']:.4f}; {h['train_loss']:.4f}" + (f" ({h['train_rank']:.4f})" if "train_rank" in h else "") if h else "")
        lines.append(f"| {e} | " + " | ".join(cells) + " |")
    for name, run in runs.items():
        d = json.loads((Path(run) / "fold_0" / "done.json").read_text())
        lines.append(f"\n{name}: best epoch {d['best_epoch']} (selection {d['best']['selection']:.4f}), {d['train_rows']:,} training rows, {d['dev_rows']:,} dev rows, last session {d['minutes']} min; history seconds per epoch median {np.median([h['seconds'] for h in hist[name]]):.0f}.")
    text = "\n".join(lines) + "\n"
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(text)
    print(text, flush=True)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
