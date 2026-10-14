#!/usr/bin/env python
"""PubChem channel over the CV queries: candidate lists for the ranker (M3) and the B_pc view.

    python scripts/pubchem_cv.py --m1-run runs/m1_<UTC> --m2-run runs/m2_<UTC>     # all queries (hours)
    python scripts/pubchem_cv.py --m1-run ... --m2-run ... --max-queries 300        # smoke test
    python scripts/pubchem_cv.py --resume runs/pcx_<UTC>                            # continue a stopped run

Every query of the M1 run (views A and B) gets the PubChem list the submission would build
(retrieval/pubchem_channel.py): the bundle's observed neutral masses, its mean M2 logits from the fold model
trained without its fold, its analog structures from the M1 run (analogs.parquet), and the pool as the
exclusion set. For a B query the answer's leakage component is not excluded and its rows are marked
(in_answer_component), so one run serves three views:
  A     pool window + PubChem list (all decoys);
  B     pool window + PubChem list without the marked rows (all decoys; the answer is in the pool);
  B_pc  pool window without the answer component + the full PubChem list (the answer can only come from here).
Queries are processed in mass order within chunks (isomers share windows and caches); the heaviest 5% of
chunks start first (their pass 2 is slowest), the rest run in a shuffled order, and each chunk is written
when done, so a stopped run resumes.
Outputs runs/pcx_<UTC>/: chunks/, logits.npy, then candidates.parquet (query x PubChem structure, no
fingerprints), structures.parquet (one row per official key: record fields, fingerprints, pc_id),
queries.parquet (window, pass-1 ranks of the answer, timing), report.md, config.json.
With --k-f K --forward-models 0=runs/fwd_<UTC>,...,4=... (MLP forward models of the CV folds), pass 1 also ranks the
top --forward-max structures by s_m2 with the forward model of the query's fold (retrieval/pubchem_channel.py; every
worker holds the fold models on the GPU) and the top K by s_f join the list, as the submission does with the final model.
"""
import argparse
import shutil
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import asset_dir, available_cpus, is_complete, read_json, write_json_atomic
from casmi.chem.structures import limit_child_threads
from casmi.data.library import Library
from casmi.evaluation.views import bootstrap_ci, reciprocal_rank
from casmi.models.fingerprint import TrainParams, library_inputs, load_model, predict_batch, predict_logits
from casmi.retrieval.rank import neutral_mass

_W = {}
CANDIDATE_COLUMNS = ["qidx", "official_key", "m2", "mass_ppm", "cid", "rank_m2", "rank_g", "s_g", "rank_f", "s_f", "rank_p",
                     "in_answer_component", "is_answer", "list_rank"]
STRUCTURE_COLUMNS = ["official_key", "output_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs"]


class _Exclude:
    """Pool keys minus the allowed ones (the answer's component, which stays findable through PubChem)."""

    def __init__(self, pool, allowed):
        self.pool, self.allowed = pool, allowed

    def __contains__(self, key):
        return key in self.pool and key not in self.allowed


def _init(index_dir, pool_dir, channel_config, forward_models=None, index_popularity=""):
    from casmi.chem.pubchem_reader import PubChemBlocks
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    _W["channel"] = PubChemChannel(PubChemBlocks(index_dir), **channel_config)
    _W["pool"] = frozenset(pd.read_parquet(Path(pool_dir) / "pool.parquet", columns=["official_key"]).official_key)
    _W["ecfp"] = np.load(Path(pool_dir) / "ecfp4_2048.npy", mmap_mode="r")
    if index_popularity and _W["channel"].k_p > 0:
        _W["channel"].set_popularity(np.load(index_popularity, mmap_mode="r"))
    _W["scorers"] = {}
    if forward_models and _W["channel"].k_f > 0:   # the forward model of each CV fold, on the GPU
        from casmi.models.forward import ForwardScorer, load_forward
        torch.set_num_threads(1)
        device = torch.device("cuda")
        for fold, run in forward_models.items():
            _W["scorers"][int(fold)] = ForwardScorer(*load_forward(Path(run), device), device)


def _chunk(task):
    """One chunk of queries (in mass order) -> (candidate rows, query rows)."""
    from casmi.retrieval.pubchem_channel import forward_ranker
    chunk_id, items = task
    channel = _W["channel"]
    cand, qrows = [], []
    for qidx, masses, logits, analog_ids, analog_sims, allowed, answer_key, answer_smiles, fold, spectra in items:
        started = time.monotonic()
        analog_ecfp = np.asarray(_W["ecfp"][np.asarray(analog_ids, np.int64)]) if len(analog_ids) else None
        scorer = _W["scorers"].get(int(fold))
        forward = forward_ranker(scorer, spectra) if scorer is not None and spectra else None
        out, diag = channel.query(masses, logits, analog_ecfp, analog_sims, _Exclude(_W["pool"], frozenset(allowed)),
                                  target_smiles=answer_smiles, forward=forward)
        listed = 0
        for position, rec in enumerate(out, 1):
            is_answer = rec["official_key"] == answer_key
            listed = position if is_answer else listed
            cand.append({"qidx": qidx, **{k: rec[k] for k in STRUCTURE_COLUMNS}, "m2": rec["m2"], "mass_ppm": rec["mass_ppm"],
                         "cid": rec["cid"], "rank_m2": rec["rank_m2"], "rank_g": rec["rank_g"], "s_g": rec["s_g"],
                         "rank_f": rec["rank_f"], "s_f": rec["s_f"], "rank_p": rec["rank_p"],
                         "in_answer_component": rec["official_key"] in allowed, "is_answer": is_answer, "list_rank": position})
        qrows.append({"qidx": qidx, "pc_window": diag["window"], "pc_truncated": diag["truncated"], "pc_distinct": diag["distinct"],
                      "pc_selected": diag["selected"], "pc_listed": diag["listed"], "answer_rank_m2": diag.get("target_rank_m2", 0),
                      "answer_rank_g": diag.get("target_rank_g", 0), "answer_rank_f": diag.get("target_rank_f", 0),
                      "answer_rank_p": diag.get("target_rank_p", 0),
                      "answer_list_rank": listed,
                      "seconds": round(time.monotonic() - started, 3)})
    return chunk_id, cand, qrows


def bundle_logits(m2_run, row_lists, fold_of, device):
    """Mean M2 logits per query from the model of the query's fold (trained without that fold)."""
    config = read_json(m2_run / "config.json")
    params = TrainParams(**config["train_params"])
    csr, cond = library_inputs(params, config["binned_dir"], config["dirs"]["library"], device)   # MLP bins or peaks
    out = np.zeros((len(row_lists), 2215), np.float32)
    for fold in sorted(set(fold_of.tolist())):
        mine = np.flatnonzero(fold_of == fold)
        model = load_model(m2_run / f"fold_{fold}" / "best.pt", csr.n_cols, cond.shape[1], params, device)
        rows = [row_lists[i] for i in mine]
        owner = torch.as_tensor(np.repeat(np.arange(len(rows)), [len(r) for r in rows]), device=device)
        logits = predict_logits(model, csr, cond, np.concatenate(rows), batch_size=predict_batch(params))
        mean = torch.zeros((len(rows), logits.shape[1]), device=device).index_add_(0, owner, logits)
        mean /= torch.bincount(owner, minlength=len(rows)).clamp_min(1).unsqueeze(1).float()
        out[mine] = mean.cpu().numpy()
    return out


def _write_parquet(frame, path):
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def merge(out, queries, pool_dir, m2_run, old_run=None):
    """Chunks -> candidates / structures / queries tables and report.md."""
    chunks = sorted((out / "chunks").glob("cand_*.parquet"))
    cand = pd.concat([pd.read_parquet(p) for p in chunks], ignore_index=True)
    qres = pd.concat([pd.read_parquet(p) for p in sorted((out / "chunks").glob("q_*.parquet"))], ignore_index=True)
    first = cand.drop_duplicates("official_key").reset_index(drop=True)
    structures = first[STRUCTURE_COLUMNS].assign(pc_id=np.arange(len(first), dtype=np.int64), cid=first.cid.to_numpy())
    pc_id = pd.Series(structures.pc_id.to_numpy(), index=structures.official_key.to_numpy())
    differs = cand.ecfp.to_numpy() != structures.ecfp.to_numpy()[pc_id.reindex(cand.official_key).to_numpy()]
    candidates = cand[CANDIDATE_COLUMNS].assign(pc_id=pc_id.reindex(cand.official_key).to_numpy())
    candidates = candidates.sort_values(["qidx", "list_rank"], kind="stable").reset_index(drop=True)
    _write_parquet(structures, out / "structures.parquet")
    _write_parquet(candidates.drop(columns=["official_key"]), out / "candidates.parquet")
    meta_cols = ["qidx", "query_id", "fold", "view", "official_key", "component_id", "is_np", "pc_only", "query_instrument", "n_spectra",
                 "answer_pool_id", "mass"]
    qres = queries[meta_cols].merge(qres, on="qidx", how="inner").sort_values("qidx").reset_index(drop=True)
    _write_parquet(qres, out / "queries.parquet")
    report(out, qres, candidates, structures, pool_dir, m2_run, int(differs.sum()), old_run)


def merge_append(out, base, queries):
    """Append mode: the base run's tables plus the popularity picks it lacks, as one run with k_p. A pick whose official key is
    already on the query's base list is that list's row (pass 2 keeps one row per key, and both carry the same M2 score); the
    rest are appended, new structures get the next pc_ids, and the list order is pass 2's: M2 score, then the pass-1 position
    (the base picks come before the popularity picks)."""
    chunks = sorted((out / "chunks").glob("cand_*.parquet"))
    picks = pd.concat([pd.read_parquet(p) for p in chunks], ignore_index=True)
    qres = pd.concat([pd.read_parquet(p) for p in sorted((out / "chunks").glob("q_*.parquet"))], ignore_index=True)
    b_struct = pd.read_parquet(base / "structures.parquet")
    b_cand = pd.read_parquet(base / "candidates.parquet")
    b_cand = b_cand[b_cand.qidx.isin(queries.qidx)]   # all of them, unless a smoke test samples queries
    key_of = pd.Series(b_struct.official_key.to_numpy(), index=b_struct.pc_id.to_numpy())
    b_cand["official_key"] = key_of.reindex(b_cand.pc_id).to_numpy()
    on_list = set(zip(b_cand.qidx.to_numpy(), b_cand.official_key.to_numpy()))
    new = picks[[(q, k) not in on_list for q, k in zip(picks.qidx.to_numpy(), picks.official_key.to_numpy())]].copy()
    fresh = new.drop_duplicates("official_key")
    fresh = fresh[~fresh.official_key.isin(b_struct.official_key)]
    new_struct = fresh[STRUCTURE_COLUMNS].assign(pc_id=np.arange(len(b_struct), len(b_struct) + len(fresh), dtype=np.int64),
                                                 cid=fresh.cid.to_numpy())
    structures = pd.concat([b_struct, new_struct[b_struct.columns]], ignore_index=True)
    pc_id = pd.Series(structures.pc_id.to_numpy(), index=structures.official_key.to_numpy())
    new["pc_id"] = pc_id.reindex(new.official_key).to_numpy()
    new["_after"] = 1
    candidates = pd.concat([b_cand.assign(_after=0), new[CANDIDATE_COLUMNS + ["pc_id", "_after"]]], ignore_index=True)
    candidates = candidates.sort_values(["qidx", "m2", "_after", "list_rank"], ascending=[True, False, True, True], kind="stable")
    candidates["list_rank"] = candidates.groupby("qidx").cumcount().to_numpy() + 1
    candidates = candidates.drop(columns="_after").reset_index(drop=True)
    # the base rows must come through unchanged (ids and keys), one per (query, key)
    check = candidates.merge(b_cand[["qidx", "pc_id", "official_key"]], on=["qidx", "pc_id"], how="inner")
    if len(check) != len(b_cand) or not (check.official_key_x.to_numpy() == check.official_key_y.to_numpy()).all() \
            or candidates.duplicated(["qidx", "official_key"]).any():
        raise SystemExit("append: the base rows did not carry over one to one")
    _write_parquet(structures, out / "structures.parquet")
    _write_parquet(candidates.drop(columns=["official_key"])[[c for c in b_cand.columns if c != "official_key"]], out / "candidates.parquet")
    b_q = pd.read_parquet(base / "queries.parquet")
    b_q = b_q[b_q.qidx.isin(queries.qidx)].reset_index(drop=True)
    listed = candidates[candidates.is_answer.astype(bool)].groupby("qidx").list_rank.min()
    b_q["answer_list_rank"] = listed.reindex(b_q.qidx).fillna(0).astype(np.int64).to_numpy()
    b_q["answer_rank_p"] = qres.set_index("qidx").answer_rank_p.reindex(b_q.qidx).fillna(0).astype(np.int64).to_numpy()
    b_q["pc_listed"] = candidates.groupby("qidx").size().reindex(b_q.qidx).fillna(0).astype(np.int64).to_numpy()
    _write_parquet(b_q, out / "queries.parquet")
    b = b_q[b_q.view.eq("B")]
    before = pd.read_parquet(base / "queries.parquet")
    before = before[before.view.eq("B") & before.qidx.isin(queries.qidx)]
    lines = [f"# PubChem channel, append mode — {out.name} = {base.name} + the top {read_json(out / 'config.json')['channel']['k_p']} "
             f"by popularity", "", f"{len(new):,} rows appended ({len(new_struct):,} new structures); {len(candidates):,} candidate rows.", "",
             f"B queries with the answer listed: {(before.answer_list_rank > 0).mean():.4f} -> {(b.answer_list_rank > 0).mean():.4f} "
             f"(n {len(b):,}); newly listed answers: {int(((b.answer_list_rank > 0).to_numpy() & ~(before.set_index('qidx').answer_list_rank.reindex(b.qidx).to_numpy() > 0)).sum()):,}."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def report(out, qres, candidates, structures, pool_dir, m2_run, ecfp_differs, old_run):
    config = read_json(out / "config.json")
    k_m2, k_g, k_f = config["channel"]["k_m2"], config["channel"]["k_g"], config["channel"].get("k_f", 0)
    lines = [f"# PubChem channel over the CV queries — {out.name}", "",
             f"M1 run {Path(config['m1_run']).name}, M2 run {Path(config['m2_run']).name}, index {Path(config['index_dir']).name}; "
             f"pass 1 keeps the top {k_m2} by s_m2, the top {k_g} by s_g and the top {k_f} by the forward score s_f. {len(qres):,} queries, "
             f"{len(candidates):,} candidate rows, {len(structures):,} structures.", "",
             "Pass-1 recall: share of queries whose answer (by stereo-free SMILES, a lower bound) is among the window's "
             "structures / in the top k by each score / in the union. Listed: the answer is in the PubChem list after pass 2 "
             "(by official key), i.e. reachable in view B_pc. List MRR: the PubChem list alone in M2 order.", "",
             "| subset | n | window p50 / p90 | distinct p50 | listed p50 | in window | top-100 s_m2 | top-100 s_g | top-k_f s_f | union | listed | list MRR@25 (95% CI) |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    b = qres[qres.view.eq("B")]
    subsets = {"A": qres[qres.view.eq("A")], "B_tims_np": b[b.is_np & b.query_instrument.eq("timstof")],
               "B_tims": b[b.query_instrument.eq("timstof")], "B_other": b[b.query_instrument.ne("timstof")], "B_all": b}
    for name, f in subsets.items():
        if f.empty:
            continue
        cells = [name, f"{len(f):,}", f"{f.pc_window.median():.0f} / {f.pc_window.quantile(0.9):.0f}", f"{f.pc_distinct.median():.0f}",
                 f"{f.pc_listed.median():.0f}"]
        if name == "A":
            cells += ["—"] * 6 + ["—"]
        else:
            r_m2, r_g = f.answer_rank_m2.to_numpy(), f.answer_rank_g.to_numpy()
            r_f = f.answer_rank_f.to_numpy() if "answer_rank_f" in f else np.zeros(len(f), np.int64)
            in_window = (r_m2 > 0).mean()
            top_m2, top_g = ((r_m2 > 0) & (r_m2 <= 100)).mean(), ((r_g > 0) & (r_g <= 100)).mean()
            top_f = ((r_f > 0) & (r_f <= k_f)).mean()
            union = (((r_m2 > 0) & (r_m2 <= k_m2)) | ((r_g > 0) & (r_g <= k_g)) | ((r_f > 0) & (r_f <= k_f))).mean()
            rr = reciprocal_rank(f.answer_list_rank.to_numpy())
            ci = bootstrap_ci(rr, f.component_id.to_numpy())
            cells += [f"{in_window:.3f}", f"{top_m2:.3f}", f"{top_g:.3f}", f"{top_f:.3f}", f"{union:.3f}",
                      f"{(f.answer_list_rank > 0).mean():.3f}", f"{rr.mean():.4f} ({ci[0]:.4f}–{ci[1]:.4f})"]
        lines.append("| " + " | ".join(cells) + " |")
    # Same answer through both paths: the PubChem record against the pool's own record and M2 score.
    pool = pd.read_parquet(Path(pool_dir) / "pool.parquet", columns=["official_key", "exact_mass"])
    pool_ecfp = np.load(Path(pool_dir) / "ecfp4_2048.npy", mmap_mode="r")
    pool_maccs = np.load(Path(pool_dir) / "maccs167.npy", mmap_mode="r")
    hits = candidates[candidates.is_answer].merge(qres[["qidx", "answer_pool_id"]], on="qidx")
    hits = hits[hits.answer_pool_id >= 0]
    lines += ["", f"Answer found through PubChem and in the pool: {len(hits):,} query rows."]
    if len(hits):
        s = structures.set_index("pc_id").loc[hits.pc_id.to_numpy()]
        pid = hits.answer_pool_id.to_numpy()
        same_ecfp = np.mean([bytes(e) == pool_ecfp[i].tobytes() for e, i in zip(s.ecfp, pid)])
        same_maccs = np.mean([bytes(m) == pool_maccs[i].tobytes() for m, i in zip(s.maccs, pid)])
        mass_diff = np.abs(s.exact_mass.to_numpy() - pool.exact_mass.to_numpy()[pid])
        line = (f"ECFP4 identical {same_ecfp:.4f}, MACCS identical {same_maccs:.4f}, |exact mass difference| max "
                f"{mass_diff.max():.2e} Da")
        m2_path = Path(m2_run) / "m2_scores.parquet"
        m1_candidates = Path(config["m1_run"]) / "candidates.parquet"
        if m2_path.is_file() and m1_candidates.is_file():
            pool_rows = pd.read_parquet(m1_candidates, columns=["qidx", "pool_id"]).assign(
                m2=pd.read_parquet(m2_path, columns=["m2"]).m2.to_numpy())
            both = hits.merge(pool_rows, left_on=["qidx", "answer_pool_id"], right_on=["qidx", "pool_id"], suffixes=("", "_pool"))
            if len(both):
                delta = np.abs(both.m2.to_numpy() - both.m2_pool.to_numpy())
                line += f"; M2 score vs the pool path ({len(both):,}): |Δ| p50 {np.median(delta):.2e}, max {delta.max():.2e}"
        lines.append(line + ".")
    lines.append(f"Structures whose ECFP4 differs between occurrences of the same official key: {ecfp_differs:,} candidate rows.")
    if old_run is not None and (Path(old_run) / "results.parquet").is_file():
        old = pd.read_parquet(Path(old_run) / "results.parquet", columns=["qidx", "pc_rank", "pc_target_pass1_rank"])
        joined = old.merge(qres[["qidx", "answer_rank_m2"]], on="qidx")
        m2_only = candidates[(candidates.rank_m2 > 0) & (candidates.rank_m2 <= 100)].copy()
        m2_only["m2_list_rank"] = m2_only.groupby("qidx").cumcount() + 1
        answer = m2_only[m2_only.is_answer].set_index("qidx").m2_list_rank
        joined["new_pc_rank"] = answer.reindex(joined.qidx).fillna(0).astype(int).to_numpy()
        lines += ["", f"Regression against {Path(old_run).name} (first channel version, M2 top 100 only; {len(joined):,} shared "
                  f"queries): answer pass-1 rank identical {(joined.pc_target_pass1_rank == joined.answer_rank_m2).mean():.4f}, "
                  f"PubChem list rank identical {(joined.pc_rank == joined.new_pc_rank).mean():.4f}."]
    lines += ["", f"Seconds per query: p50 {qres.seconds.median():.2f}, p90 {qres.seconds.quantile(0.9):.2f}, sum over workers "
              f"{qres.seconds.sum() / 3600:.2f} h; window truncated for {int(qres.pc_truncated.sum())} queries."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run")
    parser.add_argument("--m2-run")
    parser.add_argument("--resume", help="run directory to continue (its config.json fixes every setting)")
    parser.add_argument("--k-m2", type=int, default=100)
    parser.add_argument("--k-g", type=int, default=100)
    parser.add_argument("--k-f", type=int, default=0, help="pass 1 also keeps the top k by the forward model (needs --forward-models)")
    parser.add_argument("--forward-max", type=int, default=5000, help="the forward model scores the top N structures by s_m2")
    parser.add_argument("--forward-models", default="", help="MLP forward model per CV fold: 0=runs/fwd_<UTC>,1=...")
    parser.add_argument("--k-p", type=int, default=0, help="pass 1 also keeps the top k by PubChem popularity (needs --index-popularity)")
    parser.add_argument("--index-popularity", default="", help="per-row popularity counts (scripts/build_index_popularity.py)")
    parser.add_argument("--append-to", help="an existing PubChem CV run: only the --k-p popularity picks are computed and appended "
                        "(pass 2 keeps every pass-1 pick, so this equals a run with the base settings plus k_p); the base's candidate "
                        "and structure ids stay, the new structures get the next pc_ids, so scores keyed by them carry over")
    parser.add_argument("--chunk-size", type=int, default=150)
    parser.add_argument("--max-queries", type=int, default=0, help="random subset of queries (smoke tests)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--old-run", default="runs/pc_20261008T215030Z", help="first channel version, for the regression line")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    args = parser.parse_args()
    started = time.monotonic()
    if args.resume:
        out = Path(args.resume)
        config = read_json(out / "config.json")
    else:
        if not (args.m1_run and args.m2_run) and not args.append_to:
            raise SystemExit("--m1-run and --m2-run are required (or --resume / --append-to)")
        import build_assets as B
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        index_dir = asset_dir("pubchem_blocks", B.pubchem_blocks_spec(cfg))
        if not is_complete(index_dir):
            raise SystemExit("Build the PubChem block index first: python scripts/build_assets.py pubchem-blocks")
        forward_models = dict(item.split("=", 1) for item in args.forward_models.split(",") if item)
        if args.k_f and not forward_models:
            raise SystemExit("--k-f needs --forward-models")
        if args.k_p and not args.index_popularity:
            raise SystemExit("--k-p needs --index-popularity")
        out = paths.new_run_dir("pcx")
        if args.append_to:   # base settings + k_p; the pass that runs here keeps the popularity picks only
            if not args.k_p:
                raise SystemExit("--append-to needs --k-p")
            base_config = read_json(Path(args.append_to) / "config.json")
            config = {**{k: v for k, v in base_config.items() if k not in ("git_commit", "git_dirty")},
                      "channel": {**base_config["channel"], "k_p": args.k_p}, "index_popularity": args.index_popularity,
                      "append_to": args.append_to, "max_queries": args.max_queries, **run_cv.git_state()}
            write_json_atomic(out / "config.json", config)
            shutil.copyfile(Path(args.append_to) / "logits.npy", out / "logits.npy")
        else:
            config = None
    if not args.resume and config is None:
        config = {"m1_run": args.m1_run, "m2_run": args.m2_run, "index_dir": str(index_dir),
                  "channel": {"k_m2": args.k_m2, "k_g": args.k_g, "ppm": 10.0, "max_window": 50000,
                              **({"k_f": args.k_f, "forward_max": args.forward_max} if args.k_f else {}),
                              **({"k_p": args.k_p} if args.k_p else {})},
                  "index_popularity": args.index_popularity,
                  "forward_models": forward_models,
                  "chunk_size": args.chunk_size, "max_queries": args.max_queries, **run_cv.git_state()}
        write_json_atomic(out / "config.json", config)
    print("Run directory:", out, flush=True)
    (out / "chunks").mkdir(exist_ok=True)
    m1_run, m2_run = Path(config["m1_run"]), Path(config["m2_run"])
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    if config["max_queries"]:
        queries = queries.sample(min(config["max_queries"], len(queries)), random_state=0).sort_values("qidx").reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = [np.asarray(cv_rows[q], np.int64) for q in queries.query_id]
    meta = Library(dirs["library"]).meta
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    masses = [[neutral_mass(precursor[r], adduct[r])[0] for r in rs] for rs in rows]
    queries["mass"] = [float(np.nanmean(m)) for m in masses]      # observed bundle mass: the processing order
    if (out / "logits.npy").is_file():
        logits = np.load(out / "logits.npy")
    else:
        print(f"{len(queries):,} queries; M2 logits on the GPU", flush=True)
        logits = bundle_logits(m2_run, rows, queries.fold.to_numpy(), torch.device("cuda"))
        np.save(out / "logits.npy", logits)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    members = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]) \
        .groupby("component_id").official_key.apply(list)
    analogs = pd.read_parquet(m1_run / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(queries.qidx)]
    by_query = {q: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for q, g in analogs.groupby("qidx", sort=False)}
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    forward_models = config.get("forward_models") or {}
    spectra = [None] * len(queries)
    if config["channel"].get("k_f", 0) > 0 and not config.get("append_to"):   # the bundle spectra as the forward model scores them
        lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
        cond_all = np.load(Path(read_json(Path(next(iter(forward_models.values()))) / "config.json")["binned_dir"]) / "cond.npy",
                           mmap_mode="r")
        spectra = [[(np.array(lib["mz"][lib["offsets"][r]:lib["offsets"][r + 1]]), np.array(lib["intensity"][lib["offsets"][r]:lib["offsets"][r + 1]]),
                     float(precursor[r]), adduct[r], np.array(cond_all[r])) for r in rs] for rs in rows]
    items = []
    for i, q in enumerate(queries.itertuples(index=False)):
        allowed = members.get(q.component_id, [q.official_key]) if q.view == "B" else []
        answer_smiles = pool.output_smiles.iat[int(q.answer_pool_id)] if q.answer_pool_id >= 0 else None
        a_ids, a_sims = by_query.get(q.qidx, empty)
        items.append((int(q.qidx), masses[i], logits[i], a_ids, a_sims, list(allowed), q.official_key, answer_smiles,
                      int(q.fold), spectra[i]))
    order = np.argsort(queries.mass.to_numpy(), kind="stable")
    chunks = [order[s:s + config["chunk_size"]] for s in range(0, len(order), config["chunk_size"])]
    # The heaviest chunks first (pass 2 on 900-1,500 Da structures is 10-20x slower: the full run of
    # 2026-10-09 waited ~1 h on one worker for the last of them), then the rest in a shuffled order.
    heavy = max(1, len(chunks) // 20)
    sequence = list(range(len(chunks) - heavy, len(chunks)))[::-1] + list(np.random.default_rng(0).permutation(len(chunks) - heavy))
    todo = [int(k) for k in sequence if not (out / "chunks" / f"q_{k:05d}.parquet").is_file()]
    print(f"{len(chunks)} chunks of up to {config['chunk_size']} queries; {len(todo)} to do", flush=True)
    workers = args.workers or available_cpus()
    limit_child_threads()
    done = len(chunks) - len(todo)
    pass_channel = config["channel"]
    if config.get("append_to"):   # only the popularity picks: the base run holds the others
        pass_channel = {**config["channel"], "k_m2": 0, "k_g": 0, "k_f": 0}
        forward_models = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init, initargs=(config["index_dir"], str(dirs["pool"]), pass_channel,
                                                                             forward_models, config.get("index_popularity", ""))) as ex:
        futures = [ex.submit(_chunk, (int(k), [items[i] for i in chunks[k]])) for k in todo]
        for future in concurrent.futures.as_completed(futures):
            k, cand, qrows = future.result()
            cand_frame = pd.DataFrame(cand) if cand else pd.DataFrame(columns=[*CANDIDATE_COLUMNS, *STRUCTURE_COLUMNS])
            _write_parquet(cand_frame, out / "chunks" / f"cand_{k:05d}.parquet")
            _write_parquet(pd.DataFrame(qrows), out / "chunks" / f"q_{k:05d}.parquet")
            done += 1
            elapsed = (time.monotonic() - started) / 60
            print(f"chunk {done}/{len(chunks)} done; {elapsed:.1f} min", flush=True)
    if config.get("append_to"):
        merge_append(out, Path(config["append_to"]), queries)
    else:
        merge(out, queries, dirs["pool"], m2_run, args.old_run)
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
