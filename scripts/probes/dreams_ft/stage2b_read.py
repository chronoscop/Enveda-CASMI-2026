#!/usr/bin/env python
"""F-DreaMS stage 2b, CV reading (registered: docs/experiments.md 2026-11-21 08:28; decisions runs/probes/dreams_ft/stage2b/decisions_pre_results.md).

Constructions over every out-of-fold candidate row of the five folds (Z1's semantics, scripts/probes/z1/build.py: each group's seed
mean -> blend_rankers.query_z -> weighted sum -> veto runs/probes/ref_mismatch_t06 at -1e6; ranks by seed_average.answer_ranks, only for
the view instances whose answer is listed, the others keep the stored rank):
  A_cur = 0.25 tree-M2 hot + 0.25 tree-C hot + 0.25 net-M2 + 0.25 net-C (ungated; must equal runs/probes/nn_retest/blend/four)
  A_new = the same with tree-M2 hot + DreaMS (scripts/train_c_rankers.py --config hot --arm dreams, three seeds) in place of tree-M2 hot
  B_cur = gated: s* >= 0.8 -> runs/probes/blend/v_hi16s, else 0.5 tree-M2 hot + 0.5 tree-C cold (must equal c_cold_prod/blend/x17_C_g16)
  B_new = the same with tree-M2 hot + DreaMS in the low branch
  per seed s: every group with its seed s only (both sides), for the seed noise.
Readings (late_tail.Yardstick over the five folds' 93,348 view instances, component bootstrap, 2,000 draws): main cell S1 x mean(dm, dpm)
with the seed-noise interval (F2's formula, sigma = max(SD of the per-seed differences / sqrt(3), 0.0011 sqrt(2/3))); classes 2-3 pooled
(B ∪ B_pc ∪ C_gen) at dm and at dpm; timsTOF panel; E_pc; A_np; first-generation NP examples; every view; S1 / S2 / S3 cells.
Decisions section 8 (the lead's amendment before any 2b reading): the deciding main cell takes A enveda-180 (raw; view A of the
role_class A structures) as its class-1 term instead of A_np; the registered A_np cell is computed and reported, not deciding.

    python scripts/probes/dreams_ft/stage2b_read.py --check-only              # reproduce A_cur and B_cur, nothing else
    python scripts/probes/dreams_ft/stage2b_read.py --new-runs <dir_s0>,<dir_s1>,<dir_s2>
Writes runs/probes/dreams_ft/stage2b/read.md, read.json (and check.json).
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts"))
from blend_rankers import query_z  # noqa: E402
from late_tail import Yardstick, cell  # noqa: E402
from scenario_table import SHARES, reciprocal  # noqa: E402
from seed_average import answer_ranks  # noqa: E402
import stage2a_read as S2A  # noqa: E402   (masks_extra, boot_cell, tri: the stage-2a definitions)

OUT = Path(os.environ.get("STAGE2B_OUT", ROOT / "runs" / "probes" / "dreams_ft" / "stage2b"))   # (override: a dry run of this script)
HOT = [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
HOT_C = [ROOT / "runs" / "probes" / "hot_c" / "runs" / f"C_s{s}" for s in range(3)]
NET_M2 = [ROOT / "runs" / "probes" / "nn_retest" / "runs" / f"net_M2_s{s}" for s in range(3)]
NET_C = [ROOT / "runs" / "probes" / "nn_retest" / "runs" / f"net_C_s{s}" for s in range(3)]
COLD_C = [ROOT / "runs" / "probes" / "c_cold_prod" / "runs" / f"C_s{s}" for s in range(3)]
VETO = ROOT / "runs" / "probes" / "ref_mismatch_t06"
HIGH_B = ROOT / "runs" / "probes" / "blend" / "v_hi16s"
STORED_A = ROOT / "runs" / "probes" / "nn_retest" / "blend" / "four"
STORED_B = ROOT / "runs" / "probes" / "c_cold_prod" / "blend" / "x17_C_g16"
KEY = ["qidx", "source", "id", "is_answer"]
SIGMA_CONST = 0.0011 * math.sqrt(2 / 3)
STRUCTURES = ROOT / "artifacts" / "cv" / "b61da58a34ee356e" / "structures.parquet"
E180 = "A enveda-180"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def a_e180_mask(res):
    """Decisions section 8 (the lead's amendment, 2026-11-21 10:37 UTC, before any 2b reading): the class-1 view that mirrors the
    submission = view A instances of the role_class "A" structures (A in both role seeds; only the query's timsTOF group is masked, the
    structure's other-lab spectra stay in the evidence models' training rows) = view A without the np examples (role_class np_swap).
    Checked both ways against structures.parquet; every instance an enveda-180 timsTOF query."""
    view, is_np = res.view.to_numpy(), res.is_np.to_numpy(bool)
    mask = (view == "A") & ~is_np
    role = pd.read_parquet(STRUCTURES, columns=["official_key", "role_class"]).set_index("official_key").role_class
    rc = role.reindex(res.official_key).to_numpy(object)
    if not np.array_equal(mask, (view == "A") & (rc == "A")):
        raise SystemExit("view A without the np examples is not the role_class A structures' view A instances")
    if not (res.query_lib.to_numpy(object)[mask] == "enveda-180").all() or not (res.query_instrument.to_numpy(object)[mask] == "timstof").all():
        raise SystemExit("an A enveda-180 instance is not an enveda-180 timsTOF query")
    counts = {int(k): int(v) for k, v in pd.Series(res.fold.to_numpy()[mask]).value_counts().sort_index().items()}
    return mask, {"instances": int(mask.sum()), "per_fold": counts, "structures": int(res.official_key[mask].nunique()),
                  "role_class_A_structures": int((role == "A").sum())}


def boot_main(stick, new, base, shares, weightings, class1):
    """S2A.boot_cell with the class-1 term on the view class1 (raw): "A_np" = the registered cell (checked equal to S2A.boot_cell),
    E180 = section 8's deciding cell; the B-type terms unchanged (B, B_pc, C_gen at each weighting, averaged)."""
    f1, f2_pool, f2_pc, f3 = shares
    terms = [(f1, class1, "raw")] + [(c / len(weightings), v, w) for w in weightings for c, v in ((f2_pool, "B"), (f2_pc, "B_pc"), (f3, "C_gen"))]
    point, boot = 0.0, 0.0
    for coefficient, view, weighting in terms:
        (p_new, b_new), (p_base, b_base) = stick.mean(new, view, weighting), stick.mean(base, view, weighting)
        point, boot = point + coefficient * (p_new - p_base), boot + coefficient * (b_new - b_base)
    return point, boot


def seed_interval(stick, rn, rc, per_seed, name, class1):
    """(point, boot, record) of a main cell (S1 x mean(dm, dpm)) with the seed-noise interval (F2's formula)."""
    point, boot = boot_main(stick, rn, rc, SHARES["S1"], ("dm", "dpm"), class1)
    se_boot = float(np.std(boot, ddof=1))
    d_seed = [boot_main(stick, reciprocal(per_seed[s][1][name]), reciprocal(per_seed[s][0][name]), SHARES["S1"], ("dm", "dpm"), class1)[0]
              for s in range(3)]
    sigma_emp = float(np.std(d_seed, ddof=1) / math.sqrt(3))
    sigma = max(sigma_emp, SIGMA_CONST)
    half = 1.96 * math.sqrt(se_boot ** 2 + sigma ** 2)
    return {"main": S2A.tri(point, boot), "se_boot": se_boot, "per_seed_main": d_seed, "sigma_emp": sigma_emp, "sigma": sigma,
            "seed_interval": (point - half, point + half)}


class Template:
    def __init__(self):
        self.frame = pq.read_table(HOT[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
        self.q = self.frame.qidx.to_numpy()
        self.fold_pos = {k: np.flatnonzero(self.frame.fold.to_numpy() == k) for k in range(5)}
        pen = pd.read_parquet(VETO / "scores.parquet")
        pen = pen[pen.neg_penalty < 0]
        key = lambda qb, s, i: (np.asarray(qb, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
        vetoed = pd.Index(key(pen.qidx, pen.source, pen.id))
        f = self.frame
        self.veto = vetoed.get_indexer(key(f.qidx_base, f.source, f.id)) >= 0

    def run_scores(self, run):
        """One ranker's out-of-fold scores in the template's row order: a pseudo-run's oof.parquet (m3; key columns checked), or a
        train_c_rankers.py run's oof_f<k>.npy placed at fold k's rows."""
        run = Path(run)
        if (run / "oof.parquet").is_file():
            t = pq.read_table(run / "oof.parquet", columns=KEY + ["m3"])
            for c in KEY:
                if not np.array_equal(t[c].to_numpy(zero_copy_only=False), self.frame[c].to_numpy()):
                    raise SystemExit(f"{run}: {c} differs from the template rows")
            return t["m3"].to_numpy().astype(np.float64)
        out = np.full(len(self.frame), np.nan)
        for k, pos in self.fold_pos.items():
            s = np.load(run / f"oof_f{k}.npy").astype(np.float64)
            if len(s) != len(pos):
                raise SystemExit(f"{run}: oof_f{k}.npy has {len(s):,} rows, fold {k} {len(pos):,}")
            out[pos] = s
        if not np.isfinite(out).all():
            raise SystemExit(f"{run}: rows without a score")
        return out

    def group_z(self, runs):
        return query_z(self.q, np.mean([self.run_scores(r) for r in runs], axis=0))


def ranks_of(t, res, score):
    new = answer_ranks(t.frame[KEY], np.where(t.veto, score - 1e6, score)).reindex(res.qidx).to_numpy()
    rank = res.rank_m3.to_numpy().copy()
    ranked = rank > 0
    rank[ranked] = np.nan_to_num(new[ranked], nan=0).astype(rank.dtype)
    return rank


def gated(res, low_rank, high):
    hi = pd.read_parquet(high / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(res.qidx).to_numpy()
    if np.isnan(hi.astype(float)).any():
        raise SystemExit(f"{high} does not rank every view instance")
    return np.where(res.s_star.to_numpy(np.float64) >= 0.8, hi, low_rank)


def build(t, res, groups, seeds=None):
    """Ranks of A and B constructions from the group run lists (seeds None = all three seeds, else one seed index)."""
    pick = (lambda runs: runs) if seeds is None else (lambda runs: [runs[seeds]])  # noqa: E731
    z = {g: t.group_z(pick(runs)) for g, runs in groups.items()}
    a = ranks_of(t, res, 0.25 * z["tree_M2"] + 0.25 * z["tree_C_hot"] + 0.25 * z["net_M2"] + 0.25 * z["net_C"])
    b = gated(res, ranks_of(t, res, 0.5 * z["tree_M2"] + 0.5 * z["tree_C_cold"]), HIGH_B)
    return {"A": a, "B": b}


def build_fuse(t, res, groups, seeds=None):
    """Decisions section 9 (the lead, F-fuse): the DreaMS group as an extra member, in the bundles' group order (main, blend, the extra
    DreaMS group, the networks): final A = 0.2 z(tree-M2 hot) + 0.2 z(tree-C hot) + 0.2 z(tree-DreaMS) + 0.2 z(net-M2) + 0.2 z(net-C);
    final B = gated, low branch 1/3 z(tree-M2 hot) + 1/3 z(tree-C cold) + 1/3 z(tree-DreaMS); veto as build()."""
    pick = (lambda runs: runs) if seeds is None else (lambda runs: [runs[seeds]])  # noqa: E731
    z = {g: t.group_z(pick(runs)) for g, runs in groups.items()}
    a = ranks_of(t, res, 0.2 * z["tree_M2"] + 0.2 * z["tree_C_hot"] + 0.2 * z["tree_DreaMS"] + 0.2 * z["net_M2"] + 0.2 * z["net_C"])
    third = 1.0 / 3.0
    b = gated(res, ranks_of(t, res, third * z["tree_M2"] + third * z["tree_C_cold"] + third * z["tree_DreaMS"]), HIGH_B)
    return {"A": a, "B": b}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--new-runs", help="the three tree-M2 hot + DreaMS runs (seeds 0, 1, 2)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = Template()
    res = pd.read_parquet(HOT[0] / "results.parquet")
    log(f"template {len(t.frame):,} rows, {len(res):,} view instances; veto {t.veto.mean():.4f}")
    cur_groups = {"tree_M2": HOT, "tree_C_hot": HOT_C, "net_M2": NET_M2, "net_C": NET_C, "tree_C_cold": COLD_C}
    cur = build(t, res, cur_groups)
    check = {}
    for name, stored in (("A", STORED_A), ("B", STORED_B)):
        st = pd.read_parquet(stored / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(res.qidx).to_numpy()
        check[name] = {"equal": int((st == cur[name]).sum()), "of": int(len(res)), "stored": str(stored)}
        log(f"{name}_cur ranks equal to {stored.name}: {check[name]['equal']:,} / {len(res):,}")
    (OUT / "check.json").write_text(json.dumps(check, indent=1))
    if any(v["equal"] != v["of"] for v in check.values()):
        raise SystemExit("the current constructions are not reproduced")
    # the tree-M2 group from train_c_rankers --arm base would equal HOT bit for bit (reproduce.md section 9); check the loader on hot-C
    hc = Template.run_scores(t, ROOT / "runs" / "probes" / "hot_c" / "hot_C_s0")
    hp = t.run_scores(HOT_C[0])
    log(f"oof_f<k>.npy placement check (hot_C_s0 against its pseudo-run): max |diff| {np.abs(hc - hp).max():.3g}")
    if not np.allclose(hc, hp, rtol=0, atol=1e-6):
        raise SystemExit("the oof_f<k>.npy placement does not reproduce the pseudo-run")
    if args.check_only:
        log("check only: done")
        return
    new_runs = [Path(r) for r in args.new_runs.split(",")]
    new_groups = dict(cur_groups, tree_M2=new_runs)
    fuse_groups = dict(cur_groups, tree_DreaMS=new_runs)   # decisions section 9 (the lead): F-fuse, the DreaMS group as an extra member
    arms = {"replacement": build(t, res, new_groups), "fusion": build_fuse(t, res, fuse_groups)}
    cur_seed = {s: build(t, res, cur_groups, s) for s in range(3)}
    arm_seed = {"replacement": {s: build(t, res, new_groups, s) for s in range(3)}, "fusion": {s: build_fuse(t, res, fuse_groups, s) for s in range(3)}}
    m1_run = ROOT / json.loads((HOT[0] / "config.json").read_text())["m1_run"]
    stick = Yardstick(res, m1_run, 2000)
    extra, n_first = S2A.masks_extra(res)
    stick.masks.update(extra)
    view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
    stick.masks["classes 2-3 (B, B_pc, C_gen)"] = np.isin(view, ["B", "B_pc", "C_gen"]) & ~twin
    stick.masks[E180], e180_counts = a_e180_mask(res)
    stick.masks["panel without view A"] = extra["timsTOF panel"] & (view != "A")
    log(f"{E180}: {e180_counts}")
    if e180_counts["per_fold"] != {0: 452, 1: 452, 2: 452, 3: 452, 4: 451} or e180_counts["role_class_A_structures"] != 2259:
        raise SystemExit(f"{E180} counts differ from the ones checked before the reading: {e180_counts}")
    out = {"check": check, "n_first_gen_molecules": n_first, "a_e180": e180_counts, "finals": {}, "fusion": {}, "decision": {},
           "main_cell": "section 8: 0.16 A enveda-180 raw + mean over dm, dpm of (0.26 B + 0.26 B_pc + 0.32 C_gen) decides; the registered "
                        "cell (A_np raw as the class-1 term) is reported, not deciding",
           "arms": "replacement (sections 3-5): tree-M2 hot -> tree-M2 hot + DreaMS; fusion (section 9, the lead): the DreaMS group as an extra "
                   "member, final A five groups at 0.2, final B low branch three members at 1/3; both pass -> replacement, one -> that one, "
                   "none -> F-DreaMS closes"}
    lines = ["# F-DreaMS stage 2b: five-fold CV reading (registered; main cell per decisions section 8; arms per section 9)", "",
             "MRR@25 over the five folds' 93,348 view instances; 95% component bootstrap (2,000 draws), paired; new − current per final and arm. "
             f"Checks: A_cur = nn_retest/blend/four {check['A']['equal']:,} / {check['A']['of']:,}; B_cur = c_cold_prod/blend/x17_C_g16 "
             f"{check['B']['equal']:,} / {check['B']['of']:,}. Deciding main cell (section 8) = 0.16 × {E180} (raw; "
             f"{e180_counts['instances']:,} instances = the role_class A structures' view A queries, per fold {e180_counts['per_fold']}) "
             "+ mean over dm, dpm of (0.26 B + 0.26 B_pc + 0.32 C_gen); the registered cell with A_np (unseen by the evidence models, "
             "does not mirror the submission) is reported only. Lines: as section 8, plus A enveda-180 lower bound ≥ −0.002 (section 9 lists "
             "it among the section-8 lines; applied to both arms).", ""]
    for name in ("A", "B"):
        for arm in ("replacement", "fusion"):
            rec, arm_lines = arm_record(stick, arms[arm], cur, arm_seed[arm], cur_seed, name, arm)
            out["finals" if arm == "replacement" else "fusion"][name] = rec
            lines += arm_lines
        rep, fus = out["finals"][name]["pass_cv"], out["fusion"][name]["pass_cv"]
        out["decision"][name] = "replacement" if rep else ("fusion" if fus else "none")
        lines += [f"**Final {name}, CV part: replacement {'passes' if rep else 'fails'}, fusion {'passes' if fus else 'fails'} → "
                  f"{ {'replacement': 'the replacement arm goes on (external set, T4)', 'fusion': 'the fusion arm goes on (external set, T4)', 'none': 'no arm passes'}[out['decision'][name]] }.**", ""]
    pd.DataFrame({"qidx": res.qidx.to_numpy(), "rank_A_cur": cur["A"], "rank_A_new": arms["replacement"]["A"], "rank_B_cur": cur["B"],
                  "rank_B_new": arms["replacement"]["B"], "rank_A_fuse": arms["fusion"]["A"], "rank_B_fuse": arms["fusion"]["B"]}).to_parquet(
        OUT / "ranks.parquet", index=False)   # (fit_target_temperature.py --check)
    (OUT / "read.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / "read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


VIEWS = [("classes 2-3 (B, B_pc, C_gen)", "dm"), ("classes 2-3 (B, B_pc, C_gen)", "dpm"), ("timsTOF panel", "raw"), ("E_pc", "raw"),
         (E180, "raw"), ("A_np", "raw"), ("panel without view A", "raw"), ("first-gen NP examples (A/B/B_pc/C_gen)", "raw"), ("first-gen A", "raw"),
         ("first-gen B", "raw"), ("A_x", "raw"), ("A_all", "raw"), ("B", "raw"), ("B", "dm"), ("B", "dpm"), ("B_pc", "raw"), ("B_pc", "dm"),
         ("B_pc", "dpm"), ("C_gen", "raw"), ("C_gen", "dm"), ("C_gen", "dpm"), ("E_gen", "raw"), ("B timsTOF NP", "raw"), ("B_pc timsTOF NP", "raw"),
         ("C_gen timsTOF NP", "raw"), ("panel without first-gen", "raw"), ("classes 2-3 (B, B_pc, C_gen)", "raw")]


def arm_record(stick, new, cur, new_seed, cur_seed, name, arm):
    """(record, markdown lines) of one final under one arm: the section-8 main cell with the seed-noise interval, the registered A_np cell,
    every view, the S1 / S2 / S3 cells and the CV lines."""
    rn, rc = reciprocal(new[name]), reciprocal(cur[name])
    per_seed = {s: (cur_seed[s], new_seed[s]) for s in range(3)}
    reg_point, reg_boot = S2A.boot_cell(stick, rn, rc, SHARES["S1"], ("dm", "dpm"))
    same = boot_main(stick, rn, rc, SHARES["S1"], ("dm", "dpm"), "A_np")
    if same[0] != reg_point or not np.array_equal(same[1], reg_boot):
        raise SystemExit("boot_main(A_np) does not reproduce S2A.boot_cell")
    registered = seed_interval(stick, rn, rc, per_seed, name, "A_np")
    main = seed_interval(stick, rn, rc, per_seed, name, E180)
    point, (lo_s, hi_s) = main["main"][0], main["seed_interval"]
    sigma, sigma_emp, d_seed = main["sigma"], main["sigma_emp"], main["per_seed_main"]
    rec = {**main, "arm": arm, "registered_main_A_np": registered, "views": {}, "levels": {}, "cells": {}, "cells_A_np": {}, "denominators": {}}
    for v, w in VIEWS:
        if w != "raw" and not stick.has_weight(v, w):
            continue
        rec["views"][f"{v} {w}"] = stick.difference(rn, rc, v, w)
        rec["levels"][f"{v} {w}"] = (stick.mean(rc, v, w)[0], stick.mean(rn, v, w)[0])
        mask = stick.masks[v]
        rec["denominators"][v] = {"instances": int(mask.sum()), "components": int(len(np.unique(stick.component[mask])))}
    for s_name in ("S1", "S2", "S3"):
        for w in ("raw", "dm", "dpm"):
            rec["cells"][f"{s_name} x {w}"] = S2A.tri(*boot_main(stick, rn, rc, SHARES[s_name], (w,), E180))
            rec["cells_A_np"][f"{s_name} x {w}"] = S2A.tri(*S2A.boot_cell(stick, rn, rc, SHARES[s_name], (w,)))
    c23 = "classes 2-3 (B, B_pc, C_gen)"
    crit = {"main >= +0.003": point >= 0.003, "seed-noise lower bound > 0": lo_s > 0,
            "classes 2-3 dm lower bound >= -0.002": rec["views"][f"{c23} dm"][1] >= -0.002,
            "classes 2-3 dpm lower bound >= -0.002": rec["views"][f"{c23} dpm"][1] >= -0.002,
            "timsTOF panel lower bound >= -0.005": rec["views"]["timsTOF panel raw"][1] >= -0.005,
            "E_pc lower bound >= -0.005": rec["views"]["E_pc raw"][1] >= -0.005,
            f"{E180} lower bound >= -0.002": rec["views"][f"{E180} raw"][1] >= -0.002}
    rec["criteria_cv"] = crit
    rec["pass_cv"] = all(crit.values())
    rec["answer_rank_changed"] = int((new[name] != cur[name]).sum())
    reg = registered
    yes = lambda k: "yes" if crit[k] else "**no**"  # noqa: E731
    lines = [f"## Final {name} — {arm} arm", "", "| criterion (CV) | reading | holds |", "|---|---|---|",
             f"| main cell (section 8: {E180}) ≥ +0.003 | {cell(rec['main'])} | {yes('main >= +0.003')} |",
             f"| seed-noise lower bound > 0 | ({lo_s:+.4f}..{hi_s:+.4f}); sigma {sigma:.4f} (emp {sigma_emp:.4f}) | {yes('seed-noise lower bound > 0')} |",
             f"| classes 2–3 dm lower bound ≥ −0.002 | {cell(rec['views'][f'{c23} dm'])} | {yes('classes 2-3 dm lower bound >= -0.002')} |",
             f"| classes 2–3 dpm lower bound ≥ −0.002 | {cell(rec['views'][f'{c23} dpm'])} | {yes('classes 2-3 dpm lower bound >= -0.002')} |",
             f"| timsTOF panel lower bound ≥ −0.005 | {cell(rec['views']['timsTOF panel raw'])} | {yes('timsTOF panel lower bound >= -0.005')} |",
             f"| E_pc lower bound ≥ −0.005 | {cell(rec['views']['E_pc raw'])} | {yes('E_pc lower bound >= -0.005')} |",
             f"| {E180} lower bound ≥ −0.002 | {cell(rec['views'][f'{E180} raw'])} | {yes(f'{E180} lower bound >= -0.002')} |",
             f"| CV part | | **{'pass' if rec['pass_cv'] else 'fail'}** |",
             f"| (reported, not deciding) registered main cell with A_np | {cell(reg['main'])}; seed interval ({reg['seed_interval'][0]:+.4f}.."
             f"{reg['seed_interval'][1]:+.4f}) | — |", "",
             "Per-seed main-cell differences (section 8): " + ", ".join(f"{x:+.4f}" for x in d_seed) + "; registered cell: "
             + ", ".join(f"{x:+.4f}" for x in reg["per_seed_main"]) + f". View instances whose answer rank changed: {rec['answer_rank_changed']:,}. "
             "A_np = the np examples as class 1, never seen by any fold's evidence models (does not mirror the submission).", "",
             "| view | n (components) | current | new | new − current |", "|---|---|---:|---:|---|"]
    for key, d in rec["views"].items():
        v = key.rsplit(" ", 1)[0]
        den = rec["denominators"][v]
        lines.append(f"| {key} | {den['instances']:,} ({den['components']:,}) | {rec['levels'][key][0]:.4f} | {rec['levels'][key][1]:.4f} | {cell(d)} |")
    lines += ["", f"| cell | new − current (class 1 = {E180}) | new − current (class 1 = A_np, registered) |", "|---|---|---|"] + [
        f"| {k} | {cell(v)} | {cell(rec['cells_A_np'][k])} |" for k, v in rec["cells"].items()] + [""]
    return rec, lines


if __name__ == "__main__":
    main()
