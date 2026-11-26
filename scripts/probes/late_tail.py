#!/usr/bin/env python
"""The late-interaction score on ranks 2-25 only (registered in docs/experiments.md, 2026-11-05 03:47 UTC).

A form seen in public notebooks: rank 1 stays the main ranker's leader and a neural spectrum-structure score only reorders the rest,
because a wrong flip at rank 1 costs the most under MRR. The earlier tests of our late-interaction model (post-hoc fusion +0.001,
second-stage stack B dm -0.0053; ledger 10-22 22:56) could all move rank 1.

Fold k's view instances; base = the mean of the given runs' M3 OOF scores (as scripts/probes/group_blend.py); z = within the query
(blend_rankers.query_z). Arms, lam in {0.25, 0.5, 1.0}:
  tail(lam)      rank 1 = base leader; ranks 2.. by z(base) + lam * z(late)
  whole(lam)     the same score over the whole list
  shuffled(lam)  tail(lam) with the late score permuted within each query (fixed seed): the control
Ties fall back on the base order, so a constant late score gives back the base list exactly (checked on every row). Candidates without a
late score take the fold's minimum late score, as scripts/probes/late_stack.py does (counted and reported). B_pc / C_gen / A_x twins reuse
their base query's scores through qidx_base.

Views, weightings and the main cell are scripts/scenario_table.py's (S1, the mean of the dm and dpm composites); its bootstrap too, so
scenario_table.py on two --pseudo-dir runs gives the same main cell. Gate: main cell >= +0.005 with the CI's lower bound > 0, shuffled(lam)'s
main cell <= +0.001, A_np not down by more than 0.005.

    python scripts/probes/late_tail.py --scores runs/fwdcv_<UTC> [--runs R1,R2,R3] [--fold 0] [--out runs/probes/late_tail.md] [--pseudo-dir DIR]
    python scripts/probes/late_tail.py --base-only     # what needs no late score: sanity checks, base ranks, the ceiling of any tail order

Without the scores file it stops and writes no table.
"""
import argparse
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_rankers import query_z  # noqa: E402
from casmi.assets import read_json  # noqa: E402
from contrastive_fusion import reciprocal_ranks, weighted_mean, zscore  # noqa: E402
from scenario_table import SHARES, reciprocal  # noqa: E402
from seed_average import answer_ranks  # noqa: E402

RUNS = "runs/m3_20261022T122216Z,runs/m3_20261022T122216Z_2,runs/m3_20261022T122216Z_3"
PSEUDO_CHECK = "runs/probes/blend/ens3_hot"          # group_blend.py on the same three runs (10-24)
REGISTERED_MODEL = "cl_20261022T192736Z"
STORED_GRID = "runs/probes/late_fusion_xendcg.md"    # 10-22: the same model's in-sample fusion grid on the first run
LOG_ANCHORS = {"all": 3_748_070, 0: 561_458, 1: 1_238_430, 2: 1_948_182}   # rows of the deleted file (runs/logs/late_gate2_fwdcv.log)
LAMBDAS = (0.25, 0.5, 1.0)
SHUFFLE_SEED = 0
GATE_MAIN, GATE_CONTROL, GATE_A_NP = 0.005, 0.001, -0.005
KEYS = ["qidx_base", "source", "id"]
VIEWS = ("A_np", "B", "B_pc", "C_gen", "E_pc", "E_gen")
WEIGHTINGS = ("raw", "dm", "dpm")


def load_base(runs, fold, lines):
    """The fold's candidate rows (the same in every run, checked), the runs' mean score and the first run's own score."""
    frame, total, first = None, None, None
    for r in runs:
        o = pq.read_table(r / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"], filters=[("fold", "=", fold)]).to_pandas()
        score = o.m3.to_numpy(np.float64)
        if frame is None:
            frame, total, first = o.drop(columns="m3"), np.zeros(len(o)), score
        elif not (len(o) == len(frame) and all(np.array_equal(o[c].to_numpy(), frame[c].to_numpy()) for c in ("qidx", "qidx_base", "source", "id", "is_answer"))):
            raise SystemExit(f"{r}: candidate rows differ from {runs[0]}")
        total += score
        res = pd.read_parquet(r / "results.parquet", columns=["qidx", "fold", "rank_m3"])
        res = res[res.fold == fold]
        own = answer_ranks(o, score).reindex(res.qidx).fillna(0).to_numpy()
        agree = int((own == res.rank_m3.to_numpy()).sum())
        lines.append(f"- {r.name}: its own score reproduces results.rank_m3 for {agree:,} of {len(res):,} queries.")
        if agree != len(res):
            raise SystemExit(f"{r}: recomputed ranks differ from results.parquet")
    answers = frame[frame.is_answer].groupby("qidx").size()
    if len(answers) and answers.max() > 1:
        raise SystemExit("a query has several answer rows: the ranks below assume one")
    if frame.duplicated(["qidx", "source", "id"]).any():
        raise SystemExit("duplicate candidate rows")
    return frame, total / len(runs), first


def positions(frame, score, tie):
    """1-based position of every row within its query: score descending, then `tie` descending, then source and id ascending
    (seed_average.answer_ranks' order when score is the base score)."""
    q = frame.qidx.to_numpy()
    order = np.lexsort((frame.id.to_numpy(), frame.source.to_numpy(), -tie, -score, q))
    sorted_q = q[order]
    index = np.arange(len(q))
    start = np.maximum.accumulate(np.where(np.r_[True, sorted_q[1:] != sorted_q[:-1]], index, 0))
    out = np.empty(len(q), np.int64)
    out[order] = index - start + 1
    return out


def permuted_within(q, values, seed):
    """values with each query's entries permuted at random (rows of one query stay rows of that query)."""
    random = np.random.default_rng(seed).random(len(q))
    out = np.empty_like(values)
    out[np.lexsort((np.arange(len(q)), q))] = values[np.lexsort((random, q))]
    return out


def arm_score(kind, lam, z_base, z_late, leader):
    score = z_base + lam * z_late
    if kind == "tail":
        score[leader] = np.inf
    return score


class Yardstick:
    """scripts/scenario_table.py's views, weightings, main cell and bootstrap on the rows of `res` (kept in the file's order)."""

    def __init__(self, res, m1_run, reps):
        view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
        density = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx")
        popularity = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx").w_pop
        dm = density.w_B_all.reindex(res.qidx_base).fillna(0.0).to_numpy()
        self.weights = {"raw": np.ones(len(res)), "dm": dm, "dpm": dm * popularity.reindex(res.qidx_base).fillna(1.0).to_numpy()}
        self.masks = {"A_np": (view == "A") & res.is_np.to_numpy(bool), "B": (view == "B") & ~twin, "B_pc": (view == "B_pc") & ~twin,
                      "C_gen": (view == "C_gen") & ~twin, "E_pc": (view == "B_pc") & twin, "E_gen": (view == "C_gen") & twin}
        self.component = pd.factorize(res.component_id)[0]
        self.n_component = self.component.max() + 1
        self.draws = np.random.default_rng(0).integers(0, self.n_component, (reps, self.n_component))

    def has_weight(self, view, weighting):
        return float(self.weights[weighting][self.masks[view]].sum()) > 0

    def mean(self, values, view, weighting):
        """(point, bootstrap draws) of the weighted mean over the view."""
        mask, w = self.masks[view], self.weights[weighting]
        num = np.bincount(self.component[mask], weights=(values * w)[mask], minlength=self.n_component)
        den = np.bincount(self.component[mask], weights=w[mask], minlength=self.n_component)
        return num.sum() / max(den.sum(), 1e-12), num[self.draws].sum(axis=1) / np.maximum(den[self.draws].sum(axis=1), 1e-12)

    def difference(self, new, base, view, weighting):
        (p_new, b_new), (p_base, b_base) = self.mean(new, view, weighting), self.mean(base, view, weighting)
        lo, hi = np.quantile(b_new - b_base, [0.025, 0.975])
        return p_new - p_base, float(lo), float(hi)

    def main_cell(self, new, base):
        """S1 x the mean of the dm and dpm composites (A_np raw in both)."""
        f1, f2_pool, f2_pc, f3 = SHARES["S1"]
        terms = [(f1, "A_np", "raw")] + [(0.5 * c, v, w) for w in ("dm", "dpm") for c, v in ((f2_pool, "B"), (f2_pc, "B_pc"), (f3, "C_gen"))]
        point, boot = 0.0, 0.0
        for coefficient, view, weighting in terms:
            (p_new, b_new), (p_base, b_base) = self.mean(new, view, weighting), self.mean(base, view, weighting)
            point, boot = point + coefficient * (p_new - p_base), boot + coefficient * (b_new - b_base)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return point, float(lo), float(hi)


def cell(triple):
    return f"{triple[0]:+.4f} ({triple[1]:+.4f}..{triple[2]:+.4f})"


def base_tables(stick, rank, rr):
    """Base rank distribution per view and weighting, and what an oracle tail order (every answer in the list at rank 2) could add."""
    lines = ["| view | weighting | base MRR | rank 1 | rank 2 | rank 3-5 | rank 6-25 | below 25 | not in list | oracle tail − base (95% CI) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    bins = (rank == 1, rank == 2, (rank >= 3) & (rank <= 5), (rank >= 6) & (rank <= 25), rank > 25, rank == 0)
    oracle = np.where(rank >= 2, 0.5, rr)
    for view in VIEWS:
        for weighting in WEIGHTINGS:
            if not stick.has_weight(view, weighting):
                continue
            shares = [stick.mean(b.astype(np.float64), view, weighting)[0] for b in bins]
            lines.append(f"| {view} | {weighting} | {stick.mean(rr, view, weighting)[0]:.4f} | " + " | ".join(f"{s:.3f}" for s in shares)
                         + f" | {cell(stick.difference(oracle, rr, view, weighting))} |")
    return lines, cell(stick.main_cell(oracle, rr))


def denominators(stick, rank, rr):
    lines = ["| view | queries | components | answer in list | ESS dm | ESS dpm | base MRR raw | dm | dpm |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view in VIEWS:
        mask = stick.masks[view]
        ess = {w: float(stick.weights[w][mask].sum() ** 2 / max((stick.weights[w][mask] ** 2).sum(), 1e-12)) for w in ("dm", "dpm")}
        mrr = {w: (f"{stick.mean(rr, view, w)[0]:.4f}" if stick.has_weight(view, w) else "—") for w in WEIGHTINGS}
        lines.append(f"| {view} | {int(mask.sum()):,} | {len(np.unique(stick.component[mask])):,} | {float((rank[mask] > 0).mean()):.3f} | "
                     f"{ess['dm']:,.0f} | {ess['dpm']:,.0f} | {mrr['raw']} | {mrr['dm']} | {mrr['dpm']} |")
    return lines


def query_labels(res):
    view, twin, np_query = res.view.to_numpy(), res.pc_only.to_numpy(bool), res.is_np.to_numpy(bool)
    label = np.where(twin, np.char.add(view.astype(str), " (pc_only)"), view.astype(str)).astype(object)
    label[(view == "A") & np_query] = "A_np"
    label[(view == "A") & ~np_query] = "A, not NP"
    label[(view == "B_pc") & twin] = "E_pc"
    label[(view == "C_gen") & twin] = "E_gen"
    return pd.Series(label, index=res.qidx.to_numpy())


def coverage_tables(frame, raw_late, res):
    """Rows and answers with a late score, per view label and per source; returns the markdown lines."""
    label = frame.qidx.map(query_labels(res)).to_numpy()
    has = ~np.isnan(raw_late)
    answers = frame.is_answer.to_numpy(bool)
    table = pd.DataFrame({"label": label, "source": frame.source.to_numpy(), "has": has, "answer": answers, "answer_has": answers & has})
    lines = ["| view | candidate rows | with a late score | rows filled | share with a score | answer rows | answers filled |", "|---|---:|---:|---:|---:|---:|---:|"]

    def add(name, g):
        rows, covered = len(g), int(g.has.sum())
        lines.append(f"| {name} | {rows:,} | {covered:,} | {rows - covered:,} | {covered / max(rows, 1):.6f} | {int(g.answer.sum()):,} | {int(g.answer.sum() - g.answer_has.sum()):,} |")
    for name, g in table.groupby("label", sort=True):
        add(name, g)
    for source, g in table.groupby("source", sort=True):
        add(f"source {source} ({ {0: 'pool', 1: 'PubChem', 2: 'generated'}.get(source, '?') })", g)
    add("all", table)
    return lines


def stored_grid(path):
    """{w: {view: value}} of the in-sample grid of a contrastive_fusion.py report."""
    text = Path(path).read_text(encoding="utf-8").splitlines()
    head = next(i for i, line in enumerate(text) if line.startswith("| w |"))
    views = [c.strip() for c in text[head].strip("|").split("|")][1:]
    grid = {}
    for line in text[head + 2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(views) + 1:
            break
        grid[float(cells[0])] = {v: float(c) for v, c in zip(views, cells[1:])}
    return grid


def replicate_1022(frame, first, raw_late, res):
    """The 10-22 in-sample grid (first run's score alone, contrastive_fusion.py's code and views) against its stored table: tells whether
    these scores behave like the deleted file. Only meaningful for the registered model."""
    q, answers, queries = frame.qidx.to_numpy(), frame.is_answer.to_numpy(bool), res.qidx.to_numpy()
    z_m3, z_late = zscore(first, q), np.nan_to_num(zscore(raw_late, q), nan=0.0)
    base = reciprocal_ranks(z_m3, q, answers, queries)
    dm, view = res.w_B_all.fillna(1.0).to_numpy(), res.view.to_numpy()
    grid = stored_grid(STORED_GRID)
    alone = ", ".join(f"{v} {weighted_mean(base[view == v], dm[view == v]):.4f}" for v in ("A_x", "B", "B_pc", "C_gen"))
    lines = [f"First run alone, dm, views as then (B etc. with the pc_only rows): {alone}.", "",
             "| w | view | stored 10-22 | these scores | difference |", "|---|---|---:|---:|---:|"]
    worst = 0.0
    for w in (0.1, 0.3, 0.5, 1.0):
        fused = reciprocal_ranks(z_m3 + w * z_late, q, answers, queries)
        for v in ("A_x", "B", "B_pc", "C_gen"):
            m = view == v
            now = weighted_mean(fused[m] - base[m], dm[m])
            worst = max(worst, abs(now - grid[w][v]))
            lines.append(f"| {w} | {v} | {grid[w][v]:+.4f} | {now:+.4f} | {now - grid[w][v]:+.4f} |")
    return lines, worst


def moved_table(ranks, base_rank, stick):
    """Queries with an answer in the list whose answer moved, per arm: A_np, and B + B_pc + C_gen pooled (raw counts)."""
    pool = stick.masks["B"] | stick.masks["B_pc"] | stick.masks["C_gen"]
    lines = ["| arm | A_np up / down / same | B + B_pc + C_gen up / down / same |", "|---|---|---|"]
    for name, rank in ranks.items():
        row = []
        for mask in (stick.masks["A_np"], pool):
            m = mask & (base_rank > 0)
            row.append(f"{int((rank[m] < base_rank[m]).sum()):,} / {int((rank[m] > base_rank[m]).sum()):,} / {int((rank[m] == base_rank[m]).sum()):,}")
        lines.append(f"| {name} | {row[0]} | {row[1]} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", help="a scripts/forward_cv.py run of the fold's late-interaction model")
    parser.add_argument("--runs", default=RUNS, help="comma separated runs with oof.parquet and results.parquet (the base's seeds)")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--out", default="runs/probes/late_tail.md")
    parser.add_argument("--pseudo-dir", help="also write base and arms as pseudo runs (this fold's rows only) for scripts/scenario_table.py")
    parser.add_argument("--base-only", action="store_true", help="no late score: sanity checks and base tables on stdout, no table written")
    args = parser.parse_args()
    if not args.base_only:
        if not args.scores:
            parser.error("--scores (or --base-only)")
        scores_file = Path(args.scores) / "scores.parquet"
        if not scores_file.is_file():
            print(f"STOP: {scores_file} does not exist; nothing measured, no table written.", flush=True)
            raise SystemExit(2)
    started = time.monotonic()
    pa.set_cpu_count(args.threads)
    pa.set_io_thread_count(args.threads)
    runs = [Path(r) for r in args.runs.split(",")]
    checks = []
    frame, base, first = load_base(runs, args.fold, checks)
    res = pd.read_parquet(runs[0] / "results.parquet")
    res = res[res.fold == args.fold].reset_index(drop=True)
    q, answers, queries = frame.qidx.to_numpy(), frame.is_answer.to_numpy(bool), res.qidx.to_numpy()
    if set(np.unique(q)) != set(queries):
        raise SystemExit("the OOF rows and results.parquet hold different queries")
    print(f"{len(frame):,} candidate rows, {len(queries):,} queries of fold {args.fold}; {time.monotonic() - started:.0f} s", flush=True)

    def answer_rank(pos):
        return pd.Series(pos[answers], index=q[answers]).reindex(queries).fillna(0).to_numpy(np.int64)

    z_base = query_z(q, base)
    pos_base = positions(frame, base, base)
    leader = pos_base == 1
    base_rank = answer_rank(pos_base)
    base_rr = reciprocal(base_rank)
    if int(leader.sum()) != len(queries):
        raise SystemExit("not one leader per query")
    # Check 1: the base ranks against a group_blend.py pseudo run of the same runs.
    pseudo_note = f"- {PSEUDO_CHECK} not on disk: pseudo-run check skipped."
    if Path(PSEUDO_CHECK).is_dir() and args.runs == RUNS:
        p = pd.read_parquet(Path(PSEUDO_CHECK) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(queries).to_numpy()
        pseudo_note = f"- Base ranks recomputed from the mean score against the pseudo run {PSEUDO_CHECK} (group_blend.py on these runs): {int((p == base_rank).sum()):,} of {len(queries):,} queries agree."
        if not np.array_equal(p, base_rank):
            raise SystemExit(pseudo_note)
    checks.append(pseudo_note)
    # Check 2: with a constant late score every list is the base list, row by row.
    z_constant = query_z(q, np.full(len(q), 0.25))
    for kind in ("tail", "whole"):
        for lam in LAMBDAS:
            if not np.array_equal(positions(frame, arm_score(kind, lam, z_base, z_constant, leader), base), pos_base):
                raise SystemExit(f"{kind}({lam}) with a constant late score is not the base list")
    checks.append(f"- tail(lam) and whole(lam) with a constant late score reproduce the base order on all {len(frame):,} candidate rows, lam in {LAMBDAS}.")
    stick = Yardstick(res, Path(read_json(runs[0] / "config.json")["m1_run"]), args.reps)
    rank_table, ceiling = base_tables(stick, base_rank, base_rr)
    denominators_table = denominators(stick, base_rank, base_rr)
    base_section = ["## Base: ranks per view, and the ceiling of any tail order", "",
                    "Oracle tail: every answer in the list goes to rank 2, the most any reorder of ranks 2.. can do with rank 1 fixed. No late score involved.",
                    f"Main cell of the oracle tail: **{ceiling}**.", "", *rank_table]
    if args.base_only:
        print("\n".join(["## Sanity checks that need no late score", "", *checks, "", "## Denominators", "", *denominators_table, "", *base_section]), flush=True)
        print(f"\nBase-only run: no late score read, no table written. {time.monotonic() - started:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
        return

    # The late score.
    config_file = Path(args.scores) / "config.json"
    models = read_json(config_file).get("models", {}) if config_file.is_file() else {}
    model = str(models.get(str(args.fold), "unknown"))
    registered = Path(model).name == REGISTERED_MODEL
    table = pq.read_table(scores_file, columns=["qidx", "source", "id", "fwd_cos"]).to_pandas().rename(columns={"qidx": "qidx_base", "fwd_cos": "late"})
    by_source = table.source.value_counts().to_dict()
    anchors = f"{len(table):,} score rows (pool {by_source.get(0, 0):,}, PubChem {by_source.get(1, 0):,}, generated {by_source.get(2, 0):,}); the deleted file had {LOG_ANCHORS['all']:,} ({LOG_ANCHORS[0]:,}, {LOG_ANCHORS[1]:,}, {LOG_ANCHORS[2]:,})"
    n_score_rows = len(table)
    table = table.drop_duplicates(KEYS)
    duplicates = n_score_rows - len(table)
    merged = frame[KEYS].merge(table, on=KEYS, how="left")
    if not all(np.array_equal(merged[c].to_numpy(), frame[c].to_numpy()) for c in KEYS):
        raise SystemExit("the merge changed the row order")
    raw_late = merged.late.to_numpy(np.float64)
    del merged, table
    if np.isinf(raw_late).any():
        raise SystemExit("infinite late scores")
    filled = int(np.isnan(raw_late).sum())
    late = np.where(np.isnan(raw_late), np.nanmin(raw_late), raw_late)
    z_late = query_z(q, late)
    z_shuffled = permuted_within(q, z_late, SHUFFLE_SEED)
    if not np.allclose(np.bincount(pd.factorize(q)[0], weights=z_late), np.bincount(pd.factorize(q)[0], weights=z_shuffled)):
        raise SystemExit("the permutation left its query")

    ranks = {}
    for kind, z, label in (("tail", z_late, "tail"), ("whole", z_late, "whole"), ("tail", z_shuffled, "shuffled")):
        for lam in LAMBDAS:
            pos = positions(frame, arm_score(kind, lam, z_base, z, leader), base)
            rank = answer_rank(pos)
            if kind == "tail" and not (np.array_equal(pos[leader], np.ones(len(queries), np.int64)) and np.array_equal(rank == 1, base_rank == 1)):
                raise SystemExit(f"{label}({lam}) moved rank 1")
            if not np.array_equal(rank == 0, base_rank == 0):
                raise SystemExit(f"{label}({lam}): the queries with an answer changed")
            ranks[f"{label}({lam})"] = rank
            print(f"{label}({lam}) ranked; {time.monotonic() - started:.0f} s", flush=True)
    checks.append("- On every tail and shuffled arm: each query's leader stays at rank 1, answers at base rank 1 stay, no other answer reaches rank 1.")
    rrs = {name: reciprocal(rank) for name, rank in ranks.items()}
    mains = {name: stick.main_cell(rr, base_rr) for name, rr in rrs.items()}
    a_np = {name: stick.difference(rr, base_rr, "A_np", "raw") for name, rr in rrs.items()}

    verdict_rows, verdicts = [], {}
    for name in ranks:
        lam = name[name.index("(") + 1:-1]
        control = mains[f"shuffled({lam})"][0]
        point, lo, _ = mains[name]
        if name.startswith("shuffled"):
            verdict = f"control: {'ok' if control <= GATE_CONTROL else 'FAILS'} (needs <= {GATE_CONTROL:+.3f})"
        else:
            missing = [text for ok, text in ((point >= GATE_MAIN, f"main < {GATE_MAIN:+.3f}"), (lo > 0, "CI lower bound <= 0"), (control <= GATE_CONTROL, "control too high"),
                                             (a_np[name][0] >= GATE_A_NP, f"A_np down more than {-GATE_A_NP:.3f}")) if not ok]
            verdict = "PASS" if not missing else "FAIL: " + "; ".join(missing)
        verdicts[name] = verdict
        verdict_rows.append(f"| {name} | {cell(mains[name])} | {cell(a_np[name])} | {control:+.4f} | {verdict} |")
    view_tables = []
    for weighting in WEIGHTINGS:
        shown = [v for v in VIEWS if stick.has_weight(v, weighting)]
        view_tables += [f"### {weighting}", "", "| arm | " + " | ".join(shown) + " |", "|---|" + "---|" * len(shown)]
        for name, rr in rrs.items():
            view_tables.append(f"| {name} | " + " | ".join(cell(stick.difference(rr, base_rr, v, weighting)) for v in shown) + " |")
        view_tables.append("")
    replication, worst = replicate_1022(frame, first, raw_late, res)
    lines = [f"# The late-interaction score on ranks 2-25 only, fold {args.fold}", "",
             f"Scores `{args.scores}` (model `{model}`). Base = mean of {' + '.join(r.name for r in runs)}. Differences are arm − base, paired, 95% CI over {stick.n_component:,} components ({args.reps} draws).", ""]
    if not registered:
        lines += [f"**NOT THE REGISTERED MODEL ({REGISTERED_MODEL}): these numbers answer nothing about the registered question.**", ""]
    lines += ["## Gate", "", f"PASS: main cell >= {GATE_MAIN:+.3f} with the lower bound > 0, shuffled(lam)'s main cell <= {GATE_CONTROL:+.3f}, A_np point estimate >= {GATE_A_NP:+.3f}. Main cell: S1 ({' / '.join(str(x) for x in SHARES['S1'])}), mean of dm and dpm.", "",
              "| arm | main cell (95% CI) | A_np raw (95% CI) | shuffled(same lam) main cell | gate |", "|---|---|---|---:|---|", *verdict_rows, "",
              "## Views: arm − base (95% CI)", "", "A_np and the E views carry zero dm and dpm weight by construction (scenario_table.py's weights), so they appear under raw only.", "", *view_tables,
              "## Denominators", "", *denominators_table, "",
              "## Coverage of the late score", "",
              f"{filled:,} of {len(frame):,} candidate rows have no late score and take the fold's minimum ({np.nanmin(raw_late):.4f}), as late_stack.py does. {anchors}; {duplicates:,} duplicate keys dropped.", "",
              *coverage_tables(frame, raw_late, res), "",
              "## Where the answers moved", "", *moved_table(ranks, base_rank, stick), "",
              "## Sanity checks", "", *checks, "",
              f"## The 10-22 grid with these scores (worst difference {worst:.4f})", "", *replication, "", *base_section]
    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)
    if args.pseudo_dir:
        for name, rank in (("base", base_rank), *ranks.items()):
            target = Path(args.pseudo_dir) / name.replace("(", "_").replace(")", "")
            target.mkdir(parents=True, exist_ok=True)
            res.assign(rank_m3=rank).to_parquet(target / "results.parquet", index=False)
            shutil.copy(runs[0] / "config.json", target / "config.json")
    print(f"wrote {out}; {time.monotonic() - started:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
