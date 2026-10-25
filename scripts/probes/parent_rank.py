#!/usr/bin/env python
"""Probe: rank the class-3 generator's mass-compatible parents with a shift-aware FragForward likelihood.

    python scripts/probes/parent_rank.py [--sample 0] [--workers 12] [--group 4] [--max-queries 0]

Question. The generator (retrieval/generation.py, run runs/gen_20261012T182146Z, edit set 1) edits the top-100
"mass parents" (retrieval/generation.mass_parents: pool structures whose mass is an observed neutral mass minus an
edit's mass change, +-10 ppm, ranked by the rank sum of the M2 score and the analog score G). On the 1,228 B queries
whose answer has no PubChem record ("novel"), the listing audit (scripts/probes/generation_reach.py --novel, outputs
runs/probes/generation_reach_novel.{md,parquet}) found a forward-verified one-edit parent in that window for 0.470 of
the answers (density-weighted), but in the top 100 for only 0.221. Gate (fixed by the reviewer before this probe):
a ranking with the verified parent in the top 100 for >= 0.35 of the answers, density-weighted.

Idea. A one-edit parent P of the answer A shares most fragments with A: A's pieces without the modified site sit at
the same m/z as P's pieces, the pieces with it are shifted by the edit's mass change delta (A = edit(P), so
mass(A) = mass(P) + delta). So every window parent is scored against the query's spectra with the query fold's
FragForward (models/fragforward.py; fold -> run from runs/fwdcv_20261014T033129Z/config.json, all trained without the
query fold's structures), where a (piece, H-shift) entry counts for a peak when its m/z OR its m/z + delta is within
max(10 ppm, 2 mDa) of the peak. Since |delta| >= 2.016 Da is far above twice the tolerance, the two positions never
hit the same peak, so a peak's explained probability is the model's plain sum plus the same sum over the shifted
entries; the null term is the model's (p_null x share_i, share_i = softmax(-y_i / tau)); ll = sum_i y_i log q_i.
An entry may thus count for two peaks (q is no longer a sub-distribution): a score, not a likelihood.
Inputs exactly as FragForwardScorer: every spectrum of the query (the CV's row_ids), curated by its _peaks (>= 1% of
the base peak, below precursor m/z - 0.5, the 64 most intense, normalized), the spectrum's condition vector
(binned cond.npy of the fold model's config) and adduct; the ion features are P's OWN formula under the query adduct
(chem.decompose.precursor_ion, as the scorer's _ion); the carrier is carrier_offsets(adduct, z). Structures are
featurized as scripts/forward_cv.structure_input does (graph.featurize + fragments.fragment_sets of the pool's
output_smiles). Per parent the scores are averaged over the query's usable spectra; a parent whose ion cannot be
formed under some spectrum's adduct gets -inf (the scorer's rule). delta: the theoretical mass change of the edit
that the parent's mass difference selects (edits_for with the bundle masses, +-10 ppm; when several edits fit, the
one closest to the observed difference).

Scores per window parent (all fold-model scores from one pass):
  ff_plain   FragForward bundle ll without the shift (= FragForward.log_likelihood; checked on the first group);
  ff_shift   the shift-aware ll above;
  fm_shift   the shift-aware matched probability (sum over peaks of the pieces' probability at m or m + delta);
  gain       ff_shift - ff_plain (what the shift adds);
  mf_plain   model-free: share of the query intensity on peaks with a support entry (every piece of P as an ion,
             piece + carrier + k H, k = -2..2) within tolerance; mf_shift: at m or m + delta;
  m2, g      the M2 score and the analog score G of mass_parents (inputs as the audit: PubChem run logits, the M1
             run's 300 analogs); mix = mass_parents' own order (rank sum of M2 and G = the generation run's order).
Rankings: each score alone and rank sums (ordinal ranks, ties by pool id as mass_parents) with M2, with G and with
M2 + G. For each, the best rank of a forward-verified parent (the audit's fwd_pairs: products of the generator's own
apply() equal to the answer or a tautomer) and the share of ALL answers (no verified parent = miss) within the top
20 / 50 / 100 / 300: per maxT band, unweighted, density-weighted (w_B_all; "dm") and test-proxy weighted (band shares
of w over all B queries of the generation run), as the audit reports them; 95% CIs of the dm-weighted top-100 share
and of its paired difference to mix by a bootstrap over CV components (1,000 resamples).
The window is the audit's: mass_parents with all ranks on the observed neutral masses, the generation run's hidden
component excluded (the answer's leakage component); its size and the best rank of a verified parent in the mix order
are checked against the audit parquet (fwd_window, fwd_rank).

Timing: per structure CPU time of featurize + fragment_sets in the workers, GPU time per query (embedding + scoring,
float32 on the training GPU, possibly shared with another job), and an extrapolation to the Kaggle notebook (~400 test queries,
4 CPU cores, T4) from the window sizes of a random 400-query draw (structures shared between queries featurized once).

Outputs: runs/probes/parent_rank.parquet (one row per query: best verified rank per ranking, window, timing),
runs/probes/parent_rank_scores.parquet (one row per (query, window parent): scores, for later combinations),
runs/probes/parent_rank.md. Read-only otherwise.
--posthoc (after a full run): appends to the md an in-sample section from the saved parquets: rank interleaving of
ff_shift with the current order / with G (alternate the two lists, skip duplicates) and the paired top-100 difference
ff_shift - ff_plain with its bootstrap CI. Chosen after seeing the main table: exploratory, not gate-eligible.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import generation_reach as R

FWDCV = Path("runs/fwdcv_20261014T033129Z")
GEN = "runs/gen_20261012T182146Z"
AUDIT = Path("runs/probes/generation_reach_novel.parquet")
KS = (20, 50, 100, 300)
SCORES = ("ff_shift", "ff_plain", "fm_shift", "gain", "mf_shift", "mf_plain")


def _featurize(chunk):
    """[(pool id, graph, fragment set, seconds)] of (pool id, SMILES) pairs: scripts/forward_cv.structure_input."""
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    out = []
    for pid, smiles in chunk:
        t = time.perf_counter()
        graph, frag = featurize(smiles), fragment_sets(smiles)
        out.append((pid, graph, frag, time.perf_counter() - t))
    return out


def ordinal(score):
    """0-based ordinal rank by descending score; ties by position (callers keep pool ids ascending); NaN last."""
    score = np.nan_to_num(np.asarray(score, np.float64), nan=-np.inf)
    rank = np.empty(len(score), np.int64)
    rank[np.argsort(-score, kind="stable")] = np.arange(len(score))
    return rank


def ragged_np(starts, counts):
    counts = np.asarray(counts, np.int64)
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.asarray(starts, np.int64)[owner] + np.arange(int(counts.sum())) - (np.cumsum(counts) - counts)[owner]


@torch.no_grad()
def shift_scores(model, emb, ion, cond, carrier, shift, peak_row, peak_mz, peak_weight):
    """Per row: ll without / with the shift, the pieces' matched probability without / with it, and the model-free
    explained intensity without / with it (support entries counted, not their probabilities). As
    FragForward.log_likelihood, plus entries at m/z + shift[row]."""
    from casmi.models.forward import N_SHIFT
    from casmi.models.fragforward import H_MASS, KEY_STEP
    rows = len(emb)
    row, piece, logp, log_null = model.log_probs(emb, ion, cond)
    mass = emb.counts[piece].double() @ model.masses.double()
    hs = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
    mz = mass[:, None] + carrier.double()[row][:, None] + hs[None, :] * H_MASS
    p = torch.exp(logp).double().reshape(-1)
    base_row = row.double()[:, None].expand_as(mz).reshape(-1) * KEY_STEP
    peak_mz = peak_mz.double()
    tolerance = (peak_mz * model.ppm * 1e-6).clamp_min(model.tol_abs)
    base = peak_row.double() * KEY_STEP + peak_mz

    def window(offset):
        key = base_row + (mz + offset[row][:, None]).clamp(0.0, KEY_STEP - 1.0).reshape(-1)
        order = torch.argsort(key)
        cumulative = torch.cat([torch.zeros(1, dtype=torch.float64, device=key.device), torch.cumsum(p[order], 0)])
        key = key[order]
        hi, lo = torch.searchsorted(key, base + tolerance, right=True), torch.searchsorted(key, base - tolerance)
        return (cumulative[hi] - cumulative[lo]).float(), hi - lo

    e0, n0 = window(torch.zeros(rows, dtype=torch.float64, device=mz.device))
    e1, n1 = window(shift.double())
    score = -peak_weight.float() / model.null_tau
    top = torch.full((rows,), float("-inf"), device=score.device).scatter_reduce(0, peak_row, score, reduce="amax")
    share = torch.exp(score - top[peak_row])
    share = share / torch.zeros(rows, device=score.device).index_add_(0, peak_row, share)[peak_row]
    null = torch.exp(log_null)[peak_row] * share
    e0, e1 = e0.clamp_min(0.0), e1.clamp_min(0.0)
    y = peak_weight.float()

    def total(values):
        return torch.zeros(rows, device=y.device).index_add_(0, peak_row, values)
    out = (total(y * torch.log((e0 + null).clamp_min(1e-12))), total(y * torch.log((e0 + e1 + null).clamp_min(1e-12))),
           total(e0), total(e0 + e1), total(y * (n0 > 0).float()), total(y * ((n0 + n1) > 0).float()))
    return [t.cpu().numpy() for t in out]


def cells(flag, res, proxy):
    """The audit's table cells: per band, all (n), density-weighted, test-proxy weighted."""
    flag = np.asarray(flag, bool)
    shares = [float(flag[(res.band == b).to_numpy()].mean()) if (res.band == b).any() else float("nan") for b in R.LABELS]
    weighted = float(np.average(flag, weights=res.w)) if res.w.sum() > 0 else float("nan")
    return " | ".join(f"{s:.3f}" for s in shares) + f" | {float(flag.mean()):.3f} ({int(flag.sum())}) | {weighted:.3f} | " \
        f"**{sum(proxy.get(b, 0.0) * s for b, s in zip(R.LABELS, shares)):.3f}** |"


def interleave(r1, r2):
    """0-based ranks of the list that alternates the orders r1 and r2 (0-based ranks), duplicates skipped."""
    o1, o2 = np.argsort(r1, kind="stable"), np.argsort(r2, kind="stable")
    seen, out, k = np.zeros(len(r1), bool), np.empty(len(r1), np.int64), 0
    for i in range(len(r1)):
        for o in (o1[i], o2[i]):
            if not seen[o]:
                seen[o], out[o], k = True, k, k + 1
    return out


def posthoc():
    probes = Path("runs/probes")
    scores, res = pd.read_parquet(probes / "parent_rank_scores.parquet"), pd.read_parquet(probes / "parent_rank.parquet")
    q = pd.read_parquet(Path(GEN) / "queries.parquet")
    density = pd.read_parquet(Path(R.M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q["w"] = density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    q["band"] = pd.cut(density.maxT.reindex(q.qidx).to_numpy(), R.BANDS, right=False, labels=R.LABELS).astype(str)
    proxy = q.groupby("band").w.sum() / q.w.sum()
    best = {}
    for qidx, g in scores.groupby("qidx", sort=False):
        hit = g.verified.to_numpy()
        if hit.any():
            ff, gg = ordinal(g.ff_shift.to_numpy()), ordinal(g.g.to_numpy())
            best[qidx] = {"interleave ff_shift / current": int(interleave(ff, g.mix_rank.to_numpy())[hit].min()) + 1,
                          "interleave ff_shift / G": int(interleave(ff, gg)[hit].min()) + 1}
    extra = pd.DataFrame.from_dict(best, orient="index").reindex(res.qidx).fillna(0).astype(int).reset_index(drop=True)
    head = " | ".join(R.LABELS) + " | all (n) | density-weighted | test-proxy weighted |"
    lines = ["", "## Post-hoc, in-sample (chosen after the table above; exploratory, not gate-eligible)", "",
             "| ranking | K | " + head, "|---|---:|" + "---:|" * (len(R.LABELS) + 3)]
    for name in extra.columns:
        for k in KS:
            lines.append(f"| {name} | {k} | " + cells((extra[name] > 0) & (extra[name] <= k), res, proxy))
    w = res.w.to_numpy()
    f1 = ((res.ff_shift > 0) & (res.ff_shift <= 100)).to_numpy().astype(float)
    f0 = ((res.ff_plain > 0) & (res.ff_plain <= 100)).to_numpy().astype(float)
    codes = np.unique(res.component_id.to_numpy(), return_inverse=True)[1]
    groups = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(1000):
        d = np.concatenate([groups[c] for c in rng.integers(0, len(groups), len(groups))])
        diffs.append(np.average(f1[d] - f0[d], weights=w[d]))
    reach = res.verified.to_numpy() > 0
    lines += ["", f"Shift effect, paired: top-100 dm ff_shift - ff_plain = {np.average(f1 - f0, weights=w):+.3f} (95% CI "
              f"{np.percentile(diffs, 2.5):+.3f} to {np.percentile(diffs, 97.5):+.3f}). Among answers with a verified parent in the "
              f"window (n = {int(reach.sum())}), ff_shift puts it in the top 100 for {np.average(f1[reach], weights=w[reach]):.3f} "
              f"(dm); median best rank ff_shift {np.median(res.ff_shift[reach]):.0f} vs current "
              f"{np.median(res['M2 + G (mass_parents order, current)'][reach]):.0f}."]
    with open(probes / "parent_rank.md", "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=0, help="draw this many novel queries proportionally per maxT band (0 = all)")
    parser.add_argument("--audit", default=str(AUDIT), help="the generation_reach parquet whose queries are scored (default: the novel "
                        "queries); another sample (e.g. generation_reach_<tag>.parquet) gives training labels for the parent ranker")
    parser.add_argument("--tag", default="", help="suffix for the outputs")
    parser.add_argument("--max-queries", type=int, default=0, help="smoke test: the first N queries per fold; outputs get _smoke")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--group", type=int, default=4, help="queries (adjacent in mass) embedded together")
    parser.add_argument("--max-pairs", type=int, default=1_000_000, help="(row, piece) pairs per scoring call")
    parser.add_argument("--posthoc", action="store_true", help="append the in-sample post-hoc section to the md (after a full run)")
    args = parser.parse_args()
    if args.posthoc:
        return posthoc()
    started = time.monotonic()
    device = torch.device("cuda")
    torch.set_grad_enabled(False)   # embed / log_likelihood are called outside no_grad below
    from casmi.assets import read_json
    from casmi.chem.decompose import adduct_composition
    from casmi.chem.edits import EDIT_SETS
    from casmi.chem.structures import limit_child_threads
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.models.forward import FragEmb
    from casmi.models.fragforward import FragForwardScorer, carrier_offsets, load_fragforward
    from casmi.models.graph import FragmentStore, GraphStore
    from casmi.retrieval.generation import mass_parents
    from casmi.retrieval.rank import neutral_mass

    models = {int(k): v for k, v in read_json(FWDCV / "config.json")["models"].items()}
    gen_config = read_json(Path(GEN) / "config.json")
    for key, expected in (("m1_run", R.M1_RUN), ("pubchem_run", R.PCX)):
        if Path(gen_config[key]).resolve() != Path(expected).resolve():
            raise SystemExit(f"{GEN} used {key} {gen_config[key]}; this probe reads {expected}")
    if int(gen_config["channel"].get("edit_set", 1)) != 1:
        raise SystemExit("the generation run must use edit set 1")
    edits = EDIT_SETS[1]
    deltas = np.array([e.delta for e in edits])
    dirs = {k: Path(v) for k, v in read_json(Path(R.M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula", "exact_mass"])
    mass, formula, smiles = pool.exact_mass.to_numpy(), pool.formula.to_numpy(), pool.output_smiles.to_numpy()
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    density = pd.read_parquet(Path(R.M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = pd.read_parquet(Path(GEN) / "queries.parquet")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q["maxT"], q["w"] = density.maxT.reindex(q.qidx).to_numpy(), density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    q["band"] = pd.cut(q.maxT, R.BANDS, right=False, labels=R.LABELS).astype(str)
    proxy = q.groupby("band").w.sum() / q.w.sum()
    n_sid = pd.read_parquet(Path(R.M1_RUN) / "answer_popularity.parquet").set_index("qidx").n_sid
    audit = pd.read_parquet(args.audit).set_index("qidx")
    sample = (q[n_sid.reindex(q.qidx).to_numpy() == 0].copy() if Path(args.audit) == AUDIT else q[q.qidx.isin(audit.index)].copy())
    if set(sample.qidx) != set(audit.index):
        raise SystemExit(f"novel queries ({len(sample)}) differ from the audit's ({len(audit)})")
    if args.sample:
        frac = args.sample / len(sample)
        sample = pd.concat([g.sample(max(1, round(frac * len(g))), random_state=0) for _, g in sample.groupby("band")])
    if args.max_queries:
        sample = sample.groupby("fold", group_keys=False)[sample.columns].apply(lambda g: g.head(args.max_queries))
    suffix = ("_smoke" if args.max_queries else "") + (f"_{args.tag}" if args.tag else "")
    verified_of = {}
    for qidx, pairs in audit.fwd_pairs.items():
        verified_of[int(qidx)] = np.unique(np.array([int(p.split(":")[0]) for p in pairs.split(";")], np.int64)) if pairs else \
            np.empty(0, np.int64)
    print(f"{len(sample):,} novel B queries {sample.band.value_counts().sort_index().to_dict()}; with a verified parent "
          f"{np.mean([len(verified_of[int(x)]) > 0 for x in sample.qidx]):.3f}", flush=True)

    members = structures.groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    analogs = pd.read_parquet(Path(R.M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    logits = np.load(Path(R.PCX) / "logits.npy", mmap_mode="r")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(Path(models[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))

    # 1. windows (the audit's: mass_parents on the observed neutral masses, all ranks, hidden component excluded)
    win, mismatches, multi = {}, [], 0
    for r in sample.itertuples(index=False):
        qidx = int(r.qidx)
        rows = np.asarray(cv_rows[r.query_id], np.int64)
        masses = np.asarray([neutral_mass(precursor[i], adduct[i])[0] for i in rows], np.float64)
        bundle = masses[np.isfinite(masses) & (masses > 0)]
        hidden = pool_id_of.reindex(list(members.get(r.component_id, {r.official_key}))).dropna().astype(np.int64).to_numpy()
        a_ids, a_sim = analog_of.get(qidx, empty)
        row_logits = np.asarray(logits[qidx], np.float32)
        order, g = mass_parents(bundle, row_logits, a_ids, a_sim, mass, ecfp, maccs, len(mass), 10.0, hidden, 1)
        pos = np.argsort(order, kind="stable")
        ids = order[pos]                                           # ascending pool ids
        if len(ids):
            s_m2 = unpack_fingerprints(np.asarray(ecfp[ids]), np.asarray(maccs[ids])).astype(np.float32) @ row_logits
            err = np.abs(bundle[:, None, None] - mass[ids][None, :, None] - deltas[None, None, :]).min(axis=0)   # [n, edits]
            multi += int(((err <= bundle.max() * 1e-5).sum(axis=1) > 1).sum())
        else:
            s_m2, err = np.zeros(0, np.float32), np.zeros((0, len(deltas)))
        hit = np.isin(ids, verified_of[qidx])
        mix_best = int(pos[hit].min()) + 1 if hit.any() else 0
        if len(ids) != int(audit.fwd_window[qidx]) or mix_best != int(audit.fwd_rank[qidx]):
            mismatches.append(qidx)
        win[qidx] = dict(ids=ids, m2=s_m2, g=g[pos].astype(np.float32), mix=pos, delta=deltas[err.argmin(axis=1)], hit=hit,
                         rows=rows, mass=float(np.median(bundle)) if len(bundle) else 0.0)
    sizes = np.array([len(w["ids"]) for w in win.values()])
    print(f"windows: median {np.median(sizes):.0f}, mean {sizes.mean():.0f}, total {sizes.sum():,}; audit mismatches {len(mismatches)}; "
          f"parents fitting several edits {multi}; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    # 2. structures of the union of the windows (featurize + fragment_sets in worker processes)
    union = np.unique(np.concatenate([w["ids"] for w in win.values()]))
    rng = np.random.default_rng(0)
    draw = rng.choice(list(win), size=min(400, len(win)), replace=False)
    union400 = len(np.unique(np.concatenate([win[k]["ids"] for k in draw])))
    limit_child_threads()
    feats, cpu = {}, []
    tasks = [[(int(p), smiles[p]) for p in union[i:i + 200]] for i in range(0, len(union), 200)]
    t_feat = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, part in enumerate(ex.map(_featurize, tasks), 1):
            for pid, graph, frag, seconds in part:
                feats[pid] = (graph, frag)
                cpu.append(seconds)
            if k % 500 == 0:
                print(f"featurized {k * 200:,}/{len(union):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    t_feat = time.monotonic() - t_feat
    ms_struct = 1000 * float(np.mean(cpu))
    n_pieces = np.array([len(feats[p][1][1]) - 1 for p in union])
    print(f"{len(union):,} structures featurized in {t_feat / 60:.1f} min wall ({ms_struct:.1f} ms CPU each; pieces median "
          f"{np.median(n_pieces):.0f}, none {int((n_pieces == 0).sum())}); 400-query draw: {union400:,} distinct structures", flush=True)

    # 3. scores with the query fold's FragForward
    out_rows, score_frames, check = [], [], None
    for fold, block in sample.groupby("fold"):
        model = load_fragforward(models[int(fold)], device)
        scorer = FragForwardScorer(model, device)
        qs = sorted(block.qidx.astype(int), key=lambda k: win[k]["mass"])
        for start in range(0, len(qs), args.group):
            group = qs[start:start + args.group]
            torch.cuda.synchronize()
            t0 = time.monotonic()
            uniq = np.unique(np.concatenate([win[k]["ids"] for k in group]))
            gstore = GraphStore([feats[p][0] for p in uniq], device)
            fstore = FragmentStore([feats[p][1] for p in uniq], device)
            n_frag = fstore.n_frag.cpu().numpy()
            parts, a = [], 0
            while a < len(uniq):                                      # embedding slices of about 400k pieces
                b = a + max(1, int(np.searchsorted(np.cumsum(n_frag[a:]), 400_000)))
                parts.append(model.embed(gstore, fstore, torch.arange(a, min(b, len(uniq)), device=device)))
                a = min(b, len(uniq))
            emb_all = FragEmb.cat(parts) if parts else None
            torch.cuda.synchronize()
            t_embed = time.monotonic() - t0
            for qidx in group:
                tq = time.monotonic()
                w = win[qidx]
                ids, n_p = w["ids"], len(w["ids"])
                spectra = []
                for row in (w["rows"] if n_p else []):
                    a0, b0 = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                    pk = scorer._peaks(lib["mz"][a0:b0], lib["intensity"][a0:b0], float(precursor[row]))
                    parsed = adduct_composition(adduct[row])
                    if pk is None or parsed is None:
                        continue
                    z = parsed[1]
                    ions = [scorer._ion(f, adduct[row]) for f in formula[ids]]
                    spectra.append((pk, np.asarray(cond_all[row], np.float32), float(carrier_offsets([adduct[row]], [z])[0]),
                                    np.array([x is not None for x in ions]),
                                    np.stack([x[0] if x is not None else np.zeros(15, np.int64) for x in ions])))
                res = {name: np.zeros(n_p) for name in ("ll0", "ll1", "m0", "m1", "f0", "f1")}
                bad = np.zeros(n_p, bool)
                if spectra:
                    n_s = len(spectra)
                    spos = np.searchsorted(uniq, ids)
                    struct = np.tile(spos, n_s)
                    spec = np.repeat(np.arange(n_s), n_p)
                    parent = np.tile(np.arange(n_p), n_s)
                    ion_all = np.concatenate([s[4] for s in spectra])
                    cond_s = np.stack([s[1] for s in spectra])
                    carrier_s = np.array([s[2] for s in spectra])
                    pk_mz = np.concatenate([s[0][0] for s in spectra])
                    pk_y = np.concatenate([s[0][1] for s in spectra])
                    pk_n = np.array([len(s[0][0]) for s in spectra])
                    pk_start = np.concatenate(([0], np.cumsum(pk_n)[:-1]))
                    bad = ~np.concatenate([s[3] for s in spectra]).reshape(n_s, n_p).all(axis=0)
                    pieces = n_frag[struct].astype(np.int64)
                    cum = np.cumsum(pieces)
                    cuts, a = [], 0
                    while a < len(struct):
                        b = max(a + 1, int(np.searchsorted(cum, (cum[a - 1] if a else 0) + args.max_pairs, side="right")))
                        cuts.append((a, min(b, len(struct))))
                        a = min(b, len(struct))
                    acc = {name: np.zeros(len(struct)) for name in res}
                    for a, b in cuts:
                        sp = spec[a:b]
                        emb = emb_all[torch.as_tensor(struct[a:b], device=device)]
                        ion = torch.as_tensor(ion_all[a:b], device=device)
                        cond = torch.as_tensor(cond_s[sp], device=device)
                        carrier = torch.as_tensor(carrier_s[sp], device=device)
                        shift = torch.as_tensor(w["delta"][parent[a:b]], device=device)
                        idx = ragged_np(pk_start[sp], pk_n[sp])
                        peak_row = torch.as_tensor(np.repeat(np.arange(b - a), pk_n[sp]), device=device)
                        peak_mz = torch.as_tensor(pk_mz[idx], device=device)
                        peak_y = torch.as_tensor(pk_y[idx], device=device).float()
                        vals = shift_scores(model, emb, ion, cond, carrier, shift, peak_row, peak_mz, peak_y)
                        if check is None:                             # the unshifted path reproduces the model's ll
                            ll_ref, _, matched_ref = model.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_y)
                            check = (float(np.abs(ll_ref.cpu().numpy() - vals[0]).max()),
                                     float(np.abs(matched_ref.cpu().numpy() - vals[2]).max()), b - a)
                        for name, v in zip(acc, vals):
                            acc[name][a:b] = v
                    for name in res:
                        res[name] = acc[name].reshape(n_s, n_p).mean(axis=0)
                torch.cuda.synchronize()
                seconds = time.monotonic() - tq + t_embed * n_p / max(1, sum(len(win[k]["ids"]) for k in group))
                ff0 = np.where(bad, -np.inf, res["ll0"]) if spectra else np.zeros(n_p)
                ff1 = np.where(bad, -np.inf, res["ll1"]) if spectra else np.zeros(n_p)
                scores = {"ff_plain": ff0, "ff_shift": ff1, "fm_shift": np.where(bad, 0.0, res["m1"]),
                          "gain": np.where(bad, -np.inf, res["ll1"] - res["ll0"]), "mf_shift": res["f1"], "mf_plain": res["f0"]}
                rank = {"mix": w["mix"], "m2": ordinal(w["m2"]), "g": ordinal(w["g"])}
                rank.update({name: ordinal(v) for name, v in scores.items()})
                rankings = {"M2 + G (mass_parents order, current)": rank["mix"], "M2": rank["m2"], "G": rank["g"]}
                for name in SCORES:
                    rankings[name] = rank[name]
                for name in ("ff_shift", "ff_plain", "fm_shift", "mf_shift"):
                    rankings[f"M2 + {name}"] = ordinal(-(rank["m2"] + rank[name]).astype(np.float64))
                    rankings[f"G + {name}"] = ordinal(-(rank["g"] + rank[name]).astype(np.float64))
                    rankings[f"M2 + G + {name}"] = ordinal(-(rank["m2"] + rank["g"] + rank[name]).astype(np.float64))
                hit = w["hit"]
                row_out = {"qidx": qidx, "fold": int(fold), "window": n_p, "spectra": len(spectra), "verified": int(hit.sum()),
                           "bad_ion": int(bad.sum()), "gpu_s": seconds, "pieces": int(n_frag[np.searchsorted(uniq, ids)].sum())}
                for name, rk in rankings.items():
                    row_out[name] = int(rk[hit].min()) + 1 if hit.any() else 0
                out_rows.append(row_out)
                score_frames.append(pd.DataFrame({"qidx": qidx, "pool_id": ids, "verified": hit, "delta": w["delta"].astype(np.float32),
                                                  "m2": w["m2"], "g": w["g"], "mix_rank": w["mix"].astype(np.int32),
                                                  **{k: v.astype(np.float32) for k, v in scores.items()}}))
            done = start + len(group)
            if done % 40 < args.group or done == len(qs):
                print(f"fold {fold}: {done}/{len(qs)} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        del model, scorer
        torch.cuda.empty_cache()

    res = sample[["qidx", "band", "maxT", "w", "component_id", "n_spectra", "query_instrument"]].merge(pd.DataFrame(out_rows), on="qidx")
    probes = Path("runs/probes")
    res.to_parquet(probes / f"parent_rank{suffix}.parquet", index=False)
    pd.concat(score_frames, ignore_index=True).to_parquet(probes / f"parent_rank_scores{suffix}.parquet", index=False)
    names = [c for c in res.columns if c.startswith(("M2", "G", "ff_", "fm_", "gain", "mf_"))]

    # bootstrap over components: dm-weighted top-100 share and the paired difference to the current order
    comp_codes, comp_index = np.unique(res.component_id.to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(comp_index == c) for c in range(len(comp_codes))]
    boot = np.random.default_rng(1)
    draws = [np.concatenate([groups[c] for c in boot.integers(0, len(groups), len(groups))]) for _ in range(1000)]
    wv = res.w.to_numpy()

    def top(col, k=100):
        x = res[col].to_numpy()
        return (x > 0) & (x <= k)

    def ci(col):
        f, f0 = top(col).astype(float), top("M2 + G (mass_parents order, current)").astype(float)
        vals = np.array([np.average(f[d], weights=wv[d]) for d in draws])
        diff = np.array([np.average(f[d] - f0[d], weights=wv[d]) for d in draws])
        return np.percentile(vals, [2.5, 97.5]), np.percentile(diff, [2.5, 97.5]), float(np.average(f - f0, weights=wv))

    gpu_q = res.gpu_s.to_numpy()
    total_min = (time.monotonic() - started) / 60
    head = " | ".join(R.LABELS) + " | all (n) | density-weighted | test-proxy weighted |"
    ceiling = res.verified > 0
    lines = ["# Parent ranking with a shift-aware FragForward likelihood", "",
             f"{len(res):,} B queries of {GEN} whose answer has no PubChem record ({'all novel queries' if len(res) == len(audit) else 'subset'}; "
             f"bands {res.band.value_counts().sort_index().to_dict()}; instruments {res.query_instrument.value_counts().to_dict()}). "
             f"Window: every mass-compatible pool structure (the audit's mass_parents window, observed neutral masses, edit set 1, "
             f"hidden component excluded): median {np.median(res.window):.0f}, mean {res.window.mean():.0f} structures; checks against "
             f"the audit (window size, best rank in the current order): {len(mismatches)} mismatches. Parents fitting several edits "
             f"(closest edit's delta used): {multi:,} of {int(res.window.sum()):,}. A hit = a forward-verified one-edit parent "
             f"(audit fwd_pairs); denominators are all answers. Ceiling (a verified parent in the window): "
             f"{float(ceiling.mean()):.3f} unweighted, {float(np.average(ceiling, weights=res.w)):.3f} density-weighted.", "",
             f"Self-check: on the first scoring call ({check[2] if check else 0} rows) the unshifted path reproduces "
             f"FragForward.log_likelihood: max |Δll| {check[0] if check else float('nan'):.2e}, max |Δmatched| "
             f"{check[1] if check else float('nan'):.2e}. Parent ions that cannot be formed under a query adduct: "
             f"{int(res.bad_ion.sum()):,} (ranked last by the model scores).", "",
             "## Gate: verified parent in the top 100, density-weighted (>= 0.35)", "",
             "| ranking | top-100 dm | 95% CI | Δ vs current (dm) | 95% CI of Δ | passes |", "|---|---:|---:|---:|---:|---|"]
    for name in names:
        (lo, hi), (dlo, dhi), d = ci(name)
        share = float(np.average(top(name), weights=wv))
        lines.append(f"| {name} | {share:.3f} | {lo:.3f}-{hi:.3f} | {d:+.3f} | {dlo:+.3f} to {dhi:+.3f} | {'yes' if share >= 0.35 else 'no'} |")
    lines += ["", "## Share of answers with a verified parent within the top K", "",
              "| ranking | K | " + head, "|---|---:|" + "---:|" * (len(R.LABELS) + 3)]
    for name in names:
        for k in KS:
            lines.append(f"| {name} | {k} | " + cells(top(name, k), res, proxy))
    gpu_per_1000 = 1000 * gpu_q.sum() / res.window.sum()
    struct_per_query = union400 / len(draw)
    cpu_400 = union400 * ms_struct / 1000
    lines += ["", "## Timing", "",
              f"- Featurization (graph.featurize + fragments.fragment_sets): {ms_struct:.1f} ms CPU per structure (mean over {len(cpu):,} "
              f"window structures; pieces median {np.median(n_pieces):.0f}); {len(union):,} distinct structures for the {len(win):,} windows "
              f"({t_feat / 60:.1f} min wall on {args.workers} workers).",
              f"- GPU (training GPU, float32, embedding + scoring, shared GPU possible): {gpu_q.mean():.2f} s per query on average (median "
              f"{np.median(gpu_q):.2f}, max {gpu_q.max():.1f}); {gpu_per_1000:.2f} s per 1,000 window parents; mean {res.spectra.mean():.2f} "
              "spectra per query.",
              f"- Kaggle extrapolation (~400 test queries): a random draw of 400 of these queries needs {union400:,} distinct structures "
              f"({struct_per_query:.0f} per query): {cpu_400 / 60:.0f} CPU-min of featurization, {cpu_400 / 4 / 60:.0f} min on 4 cores "
              f"(assuming the same per-core speed and no other load); GPU {400 * gpu_q.mean() / 60:.1f} min on the training GPU, x5-x10 on a T4 (estimate) "
              f"= {400 * gpu_q.mean() * 5 / 60:.0f}-{400 * gpu_q.mean() * 10 / 60:.0f} min. The test windows differ (timsTOF, median mass "
              "348 Da vs these queries' masses), so the window sizes are an estimate.",
              f"- Total probe run time {total_min:.1f} min."]
    (probes / f"parent_rank{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
