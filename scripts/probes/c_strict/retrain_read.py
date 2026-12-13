#!/usr/bin/env python
"""C-STRICT-R readout (decisions section 9): the low-branch groups retrained on the strict dumps against the current ones, on the
stored views, C_strict_batch and C_strict_time; both finals' constructions (stage2b_read.build), B's high branch unchanged.

    python retrain_read.py --mode premise --new-root <dir>            # fold 0, seed 0: tree-M2 hot + the two nets retrained
    python retrain_read.py --mode full --new-root <dir>               # five folds, three seeds, every low-branch group retrained

Scores (per fold k, group, seed): stored rows of instances not replaced in the strict dumps: the current model's stored out-of-fold
score and the new model's out-of-fold score (oof_f<k>.npy over the strict dump, mapped back by row order); the replaced instances'
stored rows, their C_strict_batch rows and every C_strict_time row: both models' predictions (trees: LightGBM fold model, the same
values as their out-of-fold scores; networks: NetRanker.predict_table). Constructions per seed (and on the seed means): A = 0.25
z(tree-M2 hot) + 0.25 z(tree-C hot) + 0.25 z(net-M2) + 0.25 z(net-C); B = s* >= 0.8 -> high branch (stored, or the masked run's), else
0.5 z(tree-M2 hot) + 0.5 z(tree-C cold); veto at -1e6; ranks by descending score, ties by (source, id).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "dreams_ft"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_rankers import query_z  # noqa: E402
from late_tail import Yardstick  # noqa: E402
from scenario_table import SHARES  # noqa: E402
import stage2b_read as S2B  # noqa: E402
from score import Ranks, veto_of, M2_FAMILY  # noqa: E402

M1 = ROOT / "runs/m1_20261011T042236Z"
HOT = [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
CUR = {"tree_M2": HOT, "tree_C_hot": [ROOT / f"runs/probes/hot_c/hot_C_s{s}" for s in range(3)],
       "tree_C_cold": [ROOT / f"runs/probes/c_cold_prod/C_s{s}" for s in range(3)],
       "net_M2": [Path(f"/root/repro-a/runs/nn_rankers_repro_a/M2_s{s}") for s in range(3)],
       "net_C": [Path(f"/root/repro-a/runs/nn_rankers_repro_a/C_s{s}") for s in range(3)]}
NEW_DIRS = {"tree_M2": "trees/hot_base_s{s}", "tree_C_hot": "trees/hot_C_s{s}", "tree_C_cold": "trees/C_s{s}", "net_M2": "nets/M2_s{s}",
            "net_C": "nets/C_s{s}"}
C_TABLE = {"tree_C_hot", "tree_C_cold", "net_C"}
SRC = ROOT / "runs/repro_x17c"
WORK = ROOT / "runs/probes/c_strict/work"
DUMPS = ROOT / "runs/probes/c_strict/retrain/dumps"
MASKS = ROOT / "runs/probes/c_strict/masks"
STORED_A = ROOT / "runs/probes/nn_retest/blend/four/results.parquet"
STORED_B = ROOT / "runs/probes/c_cold_prod/blend/x17_C_g16/results.parquet"
C_OFFSET = 20_000_000
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def rr(r):
    r = np.asarray(r)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def predict(group, run, fold, table, threads):
    if group.startswith("tree"):
        import lightgbm as lgb
        b = lgb.Booster(model_file=str(Path(run) / f"fold_{fold}.txt"))
        x = np.column_stack([table[n].to_numpy(np.float32) for n in b.feature_name()])
        return b.predict(x, num_threads=threads).astype(np.float64)
    from casmi.ranker.nn import NetRanker
    net = NetRanker(Path(run) / f"fold_{fold}.pt")
    return net.predict_table(table, net.features).astype(np.float64)


def stored_oof(group, run, fold, fold_pos, hot_frame):
    if group == "tree_M2" and (Path(run) / "oof.parquet").is_file():
        t = pq.read_table(Path(run) / "oof.parquet", columns=["qidx", "m3"]).to_pandas()
        if not np.array_equal(t.qidx.to_numpy()[fold_pos], hot_frame.qidx.to_numpy()[fold_pos]):
            raise SystemExit(f"{run}: rows differ")
        return t.m3.to_numpy()[fold_pos].astype(np.float64)
    return np.load(Path(run) / f"oof_f{fold}.npy").astype(np.float64)


def c_table(base, c):
    t = base.copy()
    for n in M2_FAMILY:
        t[n] = c[n].to_numpy()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["premise", "full"], required=True)
    ap.add_argument("--new-root", required=True)
    ap.add_argument("--threads", type=int, default=27)
    ap.add_argument("--out", default=str(ROOT / "runs/probes/c_strict/retrain"))
    args = ap.parse_args()
    out = Path(args.out)
    new_root = Path(args.new_root)
    if args.mode == "premise":
        folds, seeds, retrained = [0], [0], {"tree_M2", "net_M2", "net_C"}
    else:
        folds, seeds, retrained = [0, 1, 2, 3, 4], [0, 1, 2], set(CUR)
    res = pd.read_parquet(HOT[0] / "results.parquet")
    pos = pd.Series(np.arange(len(res)), index=res.qidx.to_numpy())
    hot_frame = pq.read_table(HOT[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
    stored_hi = pd.read_parquet(S2B.HIGH_B / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3
    versions = ["avg"] + seeds if len(seeds) > 1 else seeds
    # ranks[(set, final, version, cur/new)] = Series by qidx
    ranks = {}

    def add(setname, frame, scores, extra_high=None, s_star=None):
        """scores[(cur/new, group)] = list over seeds; constructions, veto, ranks for every version."""
        rk = Ranks(frame)
        veto = veto_of(frame)
        q = frame.qidx.to_numpy()
        for which in ("cur", "new"):
            for v in versions:
                pick = (lambda xs: np.mean(xs, axis=0)) if v == "avg" else (lambda xs, v=v: xs[seeds.index(v)])
                z = {g: query_z(q, pick(scores[(which, g)])) for g in CUR}
                sa = 0.25 * z["tree_M2"] + 0.25 * z["tree_C_hot"] + 0.25 * z["net_M2"] + 0.25 * z["net_C"]
                sb = 0.5 * z["tree_M2"] + 0.5 * z["tree_C_cold"]
                ra = pd.Series(rk(np.where(veto, sa - 1e6, sa)), index=rk.inst)
                rb = pd.Series(rk(np.where(veto, sb - 1e6, sb)), index=rk.inst)
                high = (s_star.reindex(rk.inst).to_numpy() >= 0.8)
                rb = pd.Series(np.where(high, extra_high.reindex(rk.inst).to_numpy(), rb.to_numpy()), index=rk.inst)
                for f, r in (("A", ra), ("B", rb)):
                    key = (setname, f, v, which)
                    ranks[key] = pd.concat([ranks[key], r]) if key in ranks else r

    for k in folds:
        fold_pos = np.flatnonzero(hot_frame.fold.to_numpy() == k)
        fr = hot_frame.iloc[fold_pos].reset_index(drop=True)
        base = pq.read_table(SRC / f"base_f{k}" / "inputs.parquet").to_pandas()
        cdump = pq.read_table(SRC / f"C_f{k}" / "inputs.parquet", columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
        if not (np.array_equal(base.qidx.to_numpy(), fr.qidx.to_numpy()) and np.array_equal(base.is_answer.to_numpy(), fr.is_answer.to_numpy())):
            raise SystemExit(f"fold {k}: stored dump rows differ from the oof frame")
        for c in ("qidx_base", "source", "id"):
            base[c] = fr[c].to_numpy()
        ctab = c_table(base, cdump)
        del cdump
        sb_base = pd.read_parquet(WORK / "batch" / f"cgen_base_f{k}.parquet")
        sb_c = c_table(sb_base, pd.read_parquet(WORK / "batch" / f"cgen_C_f{k}.parquet", columns=M2_FAMILY))
        st_base = pd.read_parquet(WORK / "time" / f"cgen_base_f{k}.parquet")
        st_c = c_table(st_base, pd.read_parquet(WORK / "time" / f"cgen_C_f{k}.parquet", columns=M2_FAMILY))
        replaced = np.unique(sb_base.qidx.to_numpy())
        rep_rows = np.isin(base.qidx.to_numpy(), replaced)
        mod_q = pq.read_table(DUMPS / f"base_f{k}.parquet", columns=["qidx"]).to_pandas().qidx.to_numpy()
        mod_keep = ~np.isin(mod_q, replaced)
        if mod_keep.sum() != (~rep_rows).sum() or not np.array_equal(mod_q[mod_keep], base.qidx.to_numpy()[~rep_rows]):
            raise SystemExit(f"fold {k}: the strict dump's kept rows are not the stored ones")
        scores = {s: {} for s in ("stored", "batch", "time")}
        for g in CUR:
            for which in ("cur", "new"):
                runs = [CUR[g][s] if (which == "cur" or g not in retrained) else new_root / NEW_DIRS[g].format(s=s) for s in seeds]
                st_list, b_list, t_list = [], [], []
                for run in runs:
                    full = np.empty(len(base))
                    if which == "cur" or g not in retrained:
                        full[~rep_rows] = stored_oof(g, run, k, fold_pos, hot_frame)[~rep_rows]
                    else:
                        full[~rep_rows] = np.load(run / f"oof_f{k}.npy").astype(np.float64)[mod_keep]
                    tab = ctab if g in C_TABLE else base
                    full[rep_rows] = predict(g, run, k, tab[rep_rows].reset_index(drop=True), args.threads)
                    st_list.append(full)
                    b_list.append(predict(g, run, k, sb_c if g in C_TABLE else sb_base, args.threads))
                    t_list.append(predict(g, run, k, st_c if g in C_TABLE else st_base, args.threads))
                scores["stored"][(which, g)], scores["batch"][(which, g)], scores["time"][(which, g)] = st_list, b_list, t_list
            log(f"fold {k}: group {g} scored")
        s_store = res.set_index("qidx").s_star
        add("stored", base, scores["stored"], stored_hi, s_store)
        for name, frame in (("batch", sb_base), ("time", st_base)):
            r = pd.read_parquet(WORK / name / "ranks.parquet").set_index("qidx")
            add(name, frame, scores[name], r.rank_B_high, r.s_star_new)
        del base, ctab, sb_base, sb_c, st_base, st_c, scores
    # assemble per instance (all of res; instances outside the read folds stay NaN)
    fold_mask = np.isin(res.fold.to_numpy(), folds)
    view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
    stick = Yardstick(res, M1, 2000)
    for m in list(stick.masks):
        stick.masks[m] = stick.masks[m] & fold_mask
    stick.masks["A_e180"] = S2B.a_e180_mask(res)[0] & fold_mask
    arrays = {}
    checks = {}
    for f in ("A", "B"):
        for v in versions:
            for which in ("cur", "new"):
                base_r = ranks[("stored", f, v, which)].reindex(res.qidx).to_numpy()
                arrays[("stored", f, v, which)] = base_r
                for name in ("batch", "time"):
                    qual = pd.read_parquet(MASKS / f"affected_{name}.parquet")
                    inst = qual.qidx.to_numpy() + C_OFFSET
                    at = pos.reindex(inst).to_numpy()
                    keep = (view[at] == "C_gen") & ~twin[at] & fold_mask[at]
                    P = np.zeros(len(res), bool)
                    P[at[keep]] = True
                    stick.masks[f"C_strict_{name}"] = P
                    arr = base_r.copy()
                    sr = ranks[(name, f, v, which)]
                    hit = np.isin(res.qidx.to_numpy(), sr.index.to_numpy()) & P
                    arr[hit] = sr.reindex(res.qidx.to_numpy()[hit]).to_numpy()
                    aff = qual[["analog", "parent", "candidate", "extra"]].any(axis=1).to_numpy()[keep]
                    missing = P.copy()
                    missing[at[keep][~aff]] = False
                    missing &= ~hit
                    arr[missing] = 0   # affected instances without any candidate row
                    arrays[(name, f, v, which)] = arr
        if args.mode == "full":   # the current constructions must be the stored ones; the current strict ranks score.py's
            st = pd.read_parquet(STORED_A if f == "A" else STORED_B, columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(res.qidx).to_numpy()
            checks[f"{f} stored"] = int((arrays[("stored", f, "avg", "cur")][fold_mask] == st[fold_mask]).sum())
            for name in ("batch", "time"):
                sr = pd.read_parquet(WORK / name / "ranks.parquet").set_index("qidx")["rank_A" if f == "A" else "rank_B"]
                mine = ranks[(name, f, "avg", "cur")].reindex(sr.index).to_numpy()
                checks[f"{f} {name}"] = (int((mine == sr.to_numpy()).sum()), int(len(sr)))
    checks["instances_in_folds"] = int(fold_mask.sum())
    log(f"checks {checks}")
    W3 = ("raw", "dm", "dpm")
    views = [("C_strict_batch", w) for w in W3] + [("C_strict_time", w) for w in W3] + [("C_gen", w) for w in W3] + \
            [("B", w) for w in W3] + [("B_pc", w) for w in W3] + [("A_e180", "raw"), ("E_pc", "raw"), ("E_gen", "raw")]
    f1, f2p, f2c, f3 = SHARES["S1"]
    result = {"mode": args.mode, "folds": folds, "seeds": seeds, "retrained": sorted(retrained), "checks": checks, "finals": {}}
    lines = [f"# C-STRICT-R {args.mode}（折 {folds}，种子 {seeds}，重训 {sorted(retrained)}）", "", f"核对：{checks}", ""]
    for f in ("A", "B"):
        rec = {}
        lines += [f"## 最终 {f}", "", "| 视图 | 加权 | 现行 | 新 | Δ（95% CI） |", "|---|---|---:|---:|---|"]
        for vname, w in views:
            setname = "batch" if vname == "C_strict_batch" else ("time" if vname == "C_strict_time" else "stored")
            c = rr(arrays[(setname, f, versions[0], "cur")])
            n = rr(arrays[(setname, f, versions[0], "new")])
            (pc, bc), (pn, bn) = stick.mean(c, vname, w), stick.mean(n, vname, w)
            lo, hi = np.quantile(bn - bc, [0.025, 0.975])
            rec[f"{vname} {w}"] = {"cur": float(pc), "new": float(pn), "diff": float(pn - pc), "ci": [float(lo), float(hi)]}
            lines.append(f"| {vname} | {w} | {pc:.4f} | {pn:.4f} | {pn - pc:+.4f}（{lo:+.4f}..{hi:+.4f}） |")
        # E23
        ec, en = (stick.mean(rr(arrays[("stored", f, versions[0], x)]), "E_pc", "raw") for x in ("cur", "new"))
        gc, gn = (stick.mean(rr(arrays[("stored", f, versions[0], x)]), "E_gen", "raw") for x in ("cur", "new"))
        d23 = (.52 * (en[0] - ec[0]) + .32 * (gn[0] - gc[0])) / .84
        b23 = (.52 * (en[1] - ec[1]) + .32 * (gn[1] - gc[1])) / .84
        lo, hi = np.quantile(b23, [0.025, 0.975])
        rec["E23 raw"] = {"diff": float(d23), "ci": [float(lo), float(hi)]}
        lines.append(f"| E23 | raw | | | {d23:+.4f}（{lo:+.4f}..{hi:+.4f}） |")
        # main cell (S1 x mean(dm, dpm), A_e180 raw, C term = C_strict_batch)

        def main_cell(v):
            pt, bt = 0.0, 0.0
            for coef, vname, w, setname in [(f1, "A_e180", "raw", "stored")] + [
                    (0.5 * c, vname, w, setname) for w in ("dm", "dpm")
                    for c, vname, setname in ((f2p, "B", "stored"), (f2c, "B_pc", "stored"), (f3, "C_strict_batch", "batch"))]:
                (p0, b0), (p1, b1) = (stick.mean(rr(arrays[(setname, f, v, x)]), vname, w) for x in ("cur", "new"))
                pt, bt = pt + coef * (p1 - p0), bt + coef * (b1 - b0)
            return pt, bt
        pt, bt = main_cell(versions[0])
        lo, hi = np.quantile(bt, [0.025, 0.975])
        rec["main"] = {"point": float(pt), "ci": [float(lo), float(hi)]}
        if len(seeds) > 1:
            per = [main_cell(s)[0] for s in seeds]
            sigma = max(float(np.std(per, ddof=1) / math.sqrt(3)), 0.0011 * math.sqrt(2 / 3))
            half = 1.96 * math.sqrt(float(np.std(bt, ddof=1)) ** 2 + sigma ** 2)
            rec["main"].update(per_seed=per, sigma=sigma, seed_interval=[pt - half, pt + half])
        lines += ["", f"主格（S1 × mean(dm, dpm)，A_e180 raw，第③类 = C_strict_batch）：{pt:+.4f}（{lo:+.4f}..{hi:+.4f}）"
                  + (f"；含种子噪声 {rec['main']['seed_interval'][0]:+.4f}..{rec['main']['seed_interval'][1]:+.4f}" if "seed_interval" in rec["main"] else ""), ""]
        result["finals"][f] = rec
    a = result["finals"]["A"]
    if args.mode == "premise":
        gain = a["C_strict_batch dm"]
        guards = {f"{f} {k}": result["finals"][f][k]["ci"][0] for f in ("A", "B") for k in ("B dm", "B dpm", "A_e180 raw", "E23 raw")}
        passed = gain["diff"] >= 0.010 and gain["ci"][0] > 0 and all(v >= -0.002 for v in guards.values())
        result["premise"] = {"gain": gain, "guard_lower_bounds": guards, "passed": bool(passed)}
        lines.append(f"前提：A 的 C_strict_batch dm Δ {gain['diff']:+.4f}（下界 {gain['ci'][0]:+.4f}）；护栏下界 {guards}；**{'过线' if passed else '不过'}**")
    else:
        verdict = {}
        for f in ("A", "B"):
            r = result["finals"][f]
            verdict[f] = {"main_lower_with_seed_noise": r["main"]["seed_interval"][0],
                          "guards": {k: r[k]["ci"][0] for k in ("A_e180 raw", "B dm", "B dpm", "B_pc dm", "B_pc dpm", "E23 raw")},
                          "time_dm_point": r["C_strict_time dm"]["diff"]}
            verdict[f]["cv_pass"] = bool(verdict[f]["main_lower_with_seed_noise"] > 0 and all(v >= -0.001 for v in verdict[f]["guards"].values())
                                         and verdict[f]["time_dm_point"] >= 0)
        result["verdict"] = verdict
        lines.append(f"CV 判定：{json.dumps(verdict, ensure_ascii=False)}")
    (out / f"{args.mode}_read.json").write_text(json.dumps(result, indent=1))
    (out / f"{args.mode}_read.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
