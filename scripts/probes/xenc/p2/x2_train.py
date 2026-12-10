#!/usr/bin/env python
"""XENC P2 five-fold OOF matchers (R20 supplement 5 item 2; R20-c S0r hyperparameters, unchanged; XENC-U per supplements 1 / 3;
design_p2.md 2.4): M_{k,s}, k = 0..4, s = 0, 1, 2 (15 models) + per k one shuffled-label self-check (seed 0).

M_{k,s} sees only the folds != k: training population = the lists of folds != k (p2/base: W's lists, P1's file layout) whose answer is in
the list, movable (XENC-U: A and A_x answers are pinned, so those lists leave training) and w_hot > 0; train = not dev, early stopping on
dev, dev = the 'dev' column of S_g6''s input tables (runs/probes/sg6/shm_snapshot/inputs; constant within an instance; checked bit for
bit against S_g5's input tables, the column P1 used). w_hot = the rankers' weights.parquet (S_g6''s six tree copies = the registered
runs/probes/hot_c/hot_C_s0/weights.parquet, bit for bit). Fold k's lists are never built into a training object of M_{k,s}.
The model, its standardisation (the training tokens of folds != k), alpha0, the loss (weighted listwise softmax over the movable rows),
the optimiser, 30 cosine epochs and the epoch-0-included selection are P1's xenc_train.fit_one / norm_stats / make_s0 (imported
unchanged; HP = R20-c's S0r). Self-checks per k: (a) e = 0 at the start and the model's start loss = the base-only loss (fit_one's own
check, every run); (b) seed 0 on shuffled labels (P1's shuffled_labels): the selected epoch improves the nested dev on epoch 0 by less
than max(2 SE, 1e-3) (R20 supplement 2 ruling 2). TRAIN_DONE is written only when all 15 models exist and every (a) and (b) passed.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_train.py [--folds 0,1,2,3,4] [--device cuda] [--epochs 30]
Outputs p2/models/f<k>_s<s>/{model.pt, DONE.json}, p2/models/f<k>_s0_shufflelabels/, p2/models/tables.json, TRAIN_DONE.
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "24")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SG6_RANKERS = x2c.ROOT / "runs/probes/sg6/shm_snapshot/models/rankers"


def w_hot_p2():
    """w_hot (qidx -> float64): S_g6''s six tree runs' weights.parquet = the registered check file, bit for bit."""
    ref = pd.read_parquet(xc.W_HOT_REF)
    rec = {"reference": str(xc.W_HOT_REF), "reference_sha256": x2c.sha256(xc.W_HOT_REF), "copies": {}}
    for g in ("hot_base", "hot_C"):
        for s in range(3):
            p = SG6_RANKERS / f"{g}_s{s}" / "weights.parquet"
            t = pd.read_parquet(p)
            rec["copies"][str(p)] = bool(np.array_equal(t.qidx.to_numpy(), ref.qidx.to_numpy()) and np.array_equal(t.w_hot.to_numpy(), ref.w_hot.to_numpy()))
    if not all(rec["copies"].values()) or len(rec["copies"]) != 6 or len(ref) != 93348:
        raise SystemExit(f"w_hot copies differ from {xc.W_HOT_REF}: {rec['copies']}")
    return ref.set_index("qidx").w_hot.astype(np.float64), rec


_DEV = {}


def dev_flags_p2(k, qidx):
    """The 'dev' flag per instance of fold k from S_g6''s input table (constant within an instance), = S_g5's input table's (P1's source)."""
    if k not in _DEV:
        out = {}
        for name, path in (("sg6", str(x2c.SNAP_INPUT).format(k=k)), ("sg5", str(xc.INPUT_DEV).format(k=k))):
            t = pq.read_table(path, columns=["qidx", "dev"]).to_pandas()
            g = t.groupby("qidx", sort=False).dev
            if not (g.min() == g.max()).all():
                raise SystemExit(f"fold {k}: dev not constant within an instance ({name})")
            out[name] = (t.dev.to_numpy(), g.first())
        if not np.array_equal(out["sg6"][0], out["sg5"][0]):
            raise SystemExit(f"fold {k}: S_g6''s dev column differs from S_g5's")
        _DEV[k] = out["sg6"][1]
    f = _DEV[k].reindex(qidx)
    if f.isna().any():
        raise SystemExit(f"fold {k}: instances without a dev flag")
    return f.to_numpy(bool)


XT.dev_flags = dev_flags_p2          # Data() reads the dev flags through this name


def build_parts(folds, base_dir, build_tokens=True, threads=4):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(len(folds), threads))) as ex:
        parts = list(ex.map(lambda k: XF.FoldInputs(k, x2c.EXPORT, base_dir=base_dir, build_tokens=build_tokens, log=x2c.log), folds))
    return dict(zip(folds, parts))


def data_from_parts(parts, folds, w_hot=None, with_dev=True):
    """xenc_train.Data's concatenation of these folds' FoldInputs (same arrays, same order), without consuming the parts (they serve
    several k)."""
    D = XT.Data.__new__(XT.Data)
    D.parts = [parts[k] for k in folds]
    ri, li, ti = 0, 0, 0
    cols = {n: [] for n in ("fold", "qidx", "qidx_base", "view", "row0", "n_rows", "ans", "ans_pinned", "lp0", "n_lp", "tok0", "n_tok",
                            "part", "tok0_local")}
    rows = {n: [] for n in ("a", "pos", "w1", "inst", "lp0", "n_lp", "pinned")}
    lps = {n: [] for n in ("row", "tok0", "n_tok", "sc")}
    toks = {n: [] for n in ("lp", "y", "X")}
    for k in folds:
        p = parts[k]
        I = p.n_inst
        cols["fold"].append(np.full(I, k))
        cols["qidx"].append(p.inst_qidx)
        cols["qidx_base"].append(p.inst_qidx_base)
        cols["view"].append(p.inst_view)
        cols["row0"].append(p.inst_row0 + ri)
        cols["n_rows"].append(p.inst_n_rows)
        cols["ans"].append(p.inst_ans)
        cols["ans_pinned"].append(p.inst_ans_pinned)
        first_lp = p.row_lp0[p.inst_row0]
        last_row = p.inst_row0 + p.inst_n_rows - 1
        n_lp_inst = p.row_lp0[last_row] + p.row_n_lp[last_row] - first_lp
        cols["lp0"].append(first_lp + li)
        cols["n_lp"].append(n_lp_inst)
        tok_first = np.where(n_lp_inst > 0, p.lp_tok0[np.minimum(first_lp, max(p.n_lp - 1, 0))] if p.n_lp else 0, 0)
        lp_last = first_lp + n_lp_inst - 1
        tok_end = np.where(n_lp_inst > 0, p.lp_tok0[np.maximum(lp_last, 0)] + p.lp_npk[np.maximum(lp_last, 0)], tok_first)
        cols["tok0"].append(tok_first + ti)
        cols["n_tok"].append(tok_end - tok_first)
        cols["part"].append(np.full(I, len(cols["part"])))
        cols["tok0_local"].append(tok_first)
        rows["a"].append(p.row_a)
        rows["pos"].append(p.row_pos)
        rows["w1"].append(p.row_w1)
        rows["inst"].append(p.inst_of_row + sum(len(c) for c in cols["qidx"][:-1]))
        rows["lp0"].append(p.row_lp0 + li)
        rows["n_lp"].append(p.row_n_lp)
        rows["pinned"].append(p.row_pinned)
        lps["row"].append(p.lp_row + ri)
        lps["tok0"].append(p.lp_tok0 + ti)
        lps["n_tok"].append(p.lp_npk)
        lps["sc"].append(p.lp_scalars)
        toks["lp"].append((p.tok_lp + li).astype(np.int64))
        toks["y"].append(p.tok_y)
        toks["X"].append(p.X)
        ri, li, ti = ri + p.n_rows, li + p.n_lp, ti + p.n_tok
    D.inst = {n: np.concatenate(v) for n, v in cols.items()}
    D.rows = {n: np.concatenate(v) for n, v in rows.items()}
    D.lps = {n: np.concatenate(v) for n, v in lps.items()}
    D.tok_lp = np.concatenate(toks["lp"])
    D.tok_y = np.concatenate(toks["y"])
    D.Xs = toks["X"] if all(x is not None for x in toks["X"]) else None
    D.n = len(D.inst["qidx"])
    if w_hot is not None:
        w = w_hot.reindex(D.inst["qidx"]).to_numpy(np.float64)
        if np.isnan(w).any():
            raise SystemExit("lists without w_hot")
        D.w = w
    if with_dev:
        D.dev = np.concatenate([dev_flags_p2(k, parts[k].inst_qidx) for k in folds])
    return D


def pop_counts(D, mask):
    views = D.inst["view"]
    return {"total": int(mask.sum()), **{v: int((mask & (views == v)).sum()) for v in x2c.VIEWS}}


def inputs_record():
    rec = {"base_json_sha256": x2c.sha256(x2c.BASE / "base.json"), "pins": XT.pins_record()}
    if not x2c.read_json(x2c.BASE / "base.json").get("pass"):
        raise SystemExit("p2/base/base.json does not pass")
    for k in x2c.FOLDS:
        d = x2c.EXPORT / f"f{k}"
        if not (x2c.read_json(d / "kat3.json").get("pass") if (d / "kat3.json").is_file() else False):
            raise SystemExit(f"{d}: KAT-3' missing or failed")
        rec[f"f{k}_SCORED_sha256"] = x2c.sha256(d / "SCORED.json")
        rec[f"f{k}_kat3_sha256"] = x2c.sha256(d / "kat3.json")
    return rec


def code_sha():
    return {**{f: x2c.sha256(x2c.XENC / f) for f in ("xenc_train.py", "xenc_feats.py", "xc.py", "xenc_pins.py")},
            "x2_train.py": x2c.sha256(__file__), "x2c.py": x2c.sha256(x2c.HERE / "x2c.py")}


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4", help="the k of M_k to train")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=XT.HP["s0"]["epochs"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--no-shuffle-check", action="store_true", help="smoke only: skip the shuffled-label self-check")
    ap.add_argument("--out", default=str(x2c.MODELS))
    ap.add_argument("--smoke-lists", type=int, default=0, help="smoke only: at most this many lists per fold (no TRAIN_DONE)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = x2c.log
    ks = [int(f) for f in args.folds.split(",") if f != ""]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    inputs = inputs_record()
    w_hot, wrec = w_hot_p2()
    code_start = code_sha()
    t0 = time.monotonic()
    subset = None
    if args.smoke_lists:
        subset = {}
        for k in x2c.FOLDS:
            q = pd.read_parquet(x2c.BASE / f"names_f{k}.parquet", columns=["qidx"]).qidx.unique()
            subset[k] = q[:args.smoke_lists]
    parts = {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("XENC_BUILD_THREADS", "5"))) as ex:
        built = list(ex.map(lambda k: XF.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=log,
                                                    inst_subset=None if subset is None else subset[k]), x2c.FOLDS))
    parts = dict(zip(x2c.FOLDS, built))
    log(f"FoldInputs of five folds built: {(time.monotonic() - t0) / 60:.1f} min; cgroup {x2c.cgroup_gb()}")
    tables = {"inputs": inputs, "w_hot": wrec, "smoke_lists": args.smoke_lists, "per_k": {}}
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "24")))
    for k in ks:
        train_folds = [j for j in x2c.FOLDS if j != k]
        todo = [(s, False) for s in seeds] + ([] if args.no_shuffle_check else [(0, True)])
        todo = [(s, sh) for s, sh in todo if not (out / run_name(k, s, sh, args) / "DONE.json").is_file()]
        if not todo:
            log(f"M_{k}: all runs done")
            continue
        D = data_from_parts(parts, train_folds, w_hot=w_hot)
        if k in D.inst["fold"]:
            raise SystemExit(f"M_{k}: fold {k} in its own training object")
        tr, dv = D.population(xenc_u=True)
        tr0, dv0 = D.population(xenc_u=False)
        train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
        pop = {"train_folds": train_folds, "lists": int(D.n), "population_xenc_u": pop_counts(D, tr | dv), "population_no_mask": pop_counts(D, tr0 | dv0),
               "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
               "base_misranked_in_population": pop_counts(D, (tr | dv) & (D.inst["ans"] > 0)), "tokens": int(len(D.tok_y)),
               "dev_lists_with_pinned_answer": int((dv & D.inst["ans_pinned"]).sum())}
        tables["per_k"][k] = pop
        x2c.write_json(out / "tables.json", tables)
        log(f"M_{k}: folds {train_folds}; population {pop['population_xenc_u']}; train {len(train_l):,}, dev {len(dev_l):,}")
        norm_cpu, norm_rec = XT.norm_stats(D, train_l, torch.device("cpu"))      # the training tokens of folds != k (once per k)
        for s, sh in todo:
            gate = None
            if args.device == "cuda":
                from xenc_export import GpuGate
                gate = GpuGate(60.0)
                device = torch.device("cuda") if gate.acquire() else torch.device("cpu")
                if device.type == "cuda":
                    torch.cuda.set_per_process_memory_fraction(0.6)
                else:
                    gate = None
                    log("GPU blocked for more than 60 min: this run on the CPU")
            else:
                device = torch.device("cpu")
            try:
                norm = tuple(t.to(device) for t in norm_cpu)
                labels = XT.shuffled_labels(D, np.r_[train_l, dev_l], s) if sh else None
                t1 = time.monotonic()
                model, rec = XT.fit_one(D, train_l, dev_l, norm, "residual", s, device, args.epochs, log, labels)
            finally:
                if gate is not None:
                    gate.release()
            rd = out / run_name(k, s, sh, args)
            rd.mkdir(parents=True, exist_ok=True)
            res = {"arch": "s0", "mode": "residual", "fold_k": k, "seed": s, "epochs": args.epochs, "hp": XT.HP["s0"], "shuffle_labels": bool(sh),
                   "xenc_u": True, "device": str(device), "train_folds": train_folds, "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
                   "population": pop["population_xenc_u"], "inputs": inputs, "w_hot": wrec, "norm": norm_rec, **rec,
                   "minutes": round((time.monotonic() - t1) / 60, 2), "torch_threads": torch.get_num_threads(), "smoke_lists": args.smoke_lists}
            torch.save({"state_dict": model.state_dict(), "mode": "residual", "arch": "s0", "seed": s, "fold_k": k, "train_folds": train_folds,
                        "norm": norm_rec, "xenc_u": True, "alpha": res.get("alpha_selected"), "token_names": XF.TOKEN_NAMES,
                        "scalar_names": XF.SCALAR_NAMES, "hp": XT.HP["s0"], "pins": inputs["pins"], "shuffle_labels": bool(sh)}, rd / "model.pt")
            res["model_sha256"] = x2c.sha256(rd / "model.pt")
            res["code_sha256_at_start"] = code_start
            res["code_unchanged_since_start"] = code_sha() == code_start
            res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            x2c.write_json(rd / "DONE.json", res)
            extra = f"; self-check (b) {res['selfcheck_b_shuffled_labels']}" if sh else ""
            log(f"M_{k} seed {s}{' shuffled' if sh else ''}: selected epoch {rec['selected_epoch']} (dev {rec['selected_dev']:.6f}, epoch 0 "
                f"{rec['history'][0]['dev']:.6f}); alpha {res.get('alpha_selected')}; self-check (a) {rec['selfcheck']['pass']}; {res['minutes']} min{extra}")
            del model
        del D, norm_cpu
    if args.smoke_lists or args.no_shuffle_check or args.out != str(x2c.MODELS):
        return
    done = {}
    for k in x2c.FOLDS:
        for s in (0, 1, 2):
            p = out / f"f{k}_s{s}" / "DONE.json"
            done[f"f{k}_s{s}"] = x2c.read_json(p) if p.is_file() else None
        p = out / f"f{k}_s0_shufflelabels" / "DONE.json"
        done[f"f{k}_s0_shufflelabels"] = x2c.read_json(p) if p.is_file() else None
    if any(v is None for v in done.values()):
        log("not all 20 runs done yet: no TRAIN_DONE")
        return
    a_ok = {n: bool(v["selfcheck"]["pass"]) for n, v in done.items()}
    b_ok = {n: bool(v["selfcheck_b_shuffled_labels"]["pass"]) for n, v in done.items() if v["shuffle_labels"]}
    rec = {"models": {n: {"model_sha256": v["model_sha256"], "selected_epoch": v["selected_epoch"], "alpha": v.get("alpha_selected"),
                          "train_folds": v["train_folds"], "device": v["device"], "code_unchanged_since_start": v["code_unchanged_since_start"]}
                      for n, v in done.items()},
           "selfcheck_a": a_ok, "selfcheck_b": b_ok, "pass": bool(all(a_ok.values()) and all(b_ok.values()) and len(b_ok) == 5
                                                                  and all(v["code_unchanged_since_start"] for v in done.values())),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(out / "train_record.json", rec)
    if rec["pass"]:
        (out / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
        log("TRAIN_DONE")
    else:
        log(f"self-checks failed: no TRAIN_DONE ({a_ok}, {b_ok})")
        raise SystemExit(1)


def run_name(k, s, shuffle, args):
    return f"f{k}_s{s}" + ("_shufflelabels" if shuffle else "") + (f"_ep{args.epochs}" if args.epochs != XT.HP["s0"]["epochs"] else "")


if __name__ == "__main__":
    main()
