#!/usr/bin/env python
"""XENC P2 X rank tables (R20 supplement 5; design_p2.md 1.3 / 3.1): given the 15 fold matchers M_{k,s}, the five-fold rank tables of
X = W (+) matcher for the main lists, the C_strict regenerated lists and A_np^seen.

Per fold k (only fold k's own matchers M_{k,0..2} touch fold k's lists; M_{k,s} never saw fold k):
  every listed instance (p2/base / p2/base_cs lists: W's top K non-vetoed rows): pinned rows keep their W position; the movable rows take
  the list's movable positions by s_c = (1/3) sum_s [alpha_{k,s} a_c + e_{k,s}(c)] (P1's xenc_train.predict_rows: the model's logit;
  xenc_train.reorder_positions, ties by W's position); rows after K keep W's order, so an answer outside the list keeps its W rank;
  rank_A_X = the answer row's new position when the answer is in the list, else rank_A_W (gate-in, unlisted, high-branch and
  answer-less instances: X = W). rank_A_X_s<s> = the same with M_{k,s} alone. rank_A_Xsh (--placebo <export root>): the same matchers
  on the placebo evidence (PAIRLAB donors' peaks, real conditions), when that export exists.
  seen (A_np^seen): rank_A_X := rank_A_W (their answers are A-view structures, pinned under the CV rule: KAT-seen 235 / 235).
Pins: R20 supplement 7 (N2) — p2/base/pins.json and p2/base_cs/pins.json (x2_pins.py) must pass and carry the supplement-7 rule
(pinned = library view | restored A_x answer | train structure of any fold other than the instance's answer); the pin files are the ones
those records name (sha256 checked per fold).
rank_A_W = build_x.py's rank_A_W (= the archived rank_A_S6, KAT-W), carried with the archive's S_g / S_g6 columns.
Known answers written with every build (X-free in the dry modes; in the real mode they are bug checks, not statistics):
  KAT-W (rank_A_W = archive), KAT-U (no pinned row moves; every instance whose answer is pinned keeps rank_A_W; the A, A_x and
  A_np^seen answers are all pinned), KAT-seen, and in --standin zero KAT-e0 (rank_A_X = rank_A_W for every main / cs instance).
Modes (the real matchers only with --real; this is a table builder, no statistic of X is computed here):
  --standin zero     output layers zero (e = 0, alpha 1): KAT-e0                       -> p2/dry/standin_zero/
  --standin random   output layers random (fixed seed): KAT-U under arbitrary e      -> p2/dry/standin_random/
  --real             M_{k,s} of p2/models (TRAIN_DONE; registration.md must carry this file's sha256) -> p2/build/; needs --placebo
                     p2/export_sh (PLACEBO_DONE) so that rank_A_Xsh exists for the placebo line
  --placebo <root>   also with the stand-ins (rank_A_Xsh; zero: = rank_A_W, a known answer; random: KAT-U on the placebo evidence)

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_ranks.py --standin zero [--folds 0,1,2,3,4] [--device cpu]
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402
import x2_train as X2T  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REG = x2c.ROOT / "runs/probes/tune1206/registration.md"
ARCH_COLS = {"main": ["rank_A_S", "rank_A_S_s0", "rank_A_S_s1", "rank_A_S_s2", "rank_Aoff_S", "rank_A_S6", "rank_A_S6_s0", "rank_A_S6_s1",
                      "rank_A_S6_s2", "rank_Aoff_S6"],
             "seen": ["rank_A_S", "rank_A_Su", "rank_A_S6", "rank_A_S6u"]}
ARCH_COLS["cs"] = ARCH_COLS["main"]


def standin(kind, device, seed=20261209):
    """A matcher with P1's S0r architecture: output layers zero (e = 0) or random (fixed seed); alpha = 1; identity standardisation."""
    import torch
    m = XT.make_s0(True, math.log(math.expm1(1.0)), XT.HP["s0"]["dropout"]).to(device)
    if kind == "random":
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for lin in (m.tok[-1], m.sc[-1]):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.5)
                lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * 0.5)
    m.eval()
    z = lambda n: torch.zeros(n, device=device)  # noqa: E731
    o = lambda n: torch.ones(n, device=device)   # noqa: E731
    return m, (z(XF.N_TOK), o(XF.N_TOK), z(XF.N_SC), o(XF.N_SC))


def matchers(mode, k, device):
    if mode in ("zero", "random"):
        return [standin(mode, device, seed=20261209 + s) + ({"kind": mode, "seed": s},) for s in range(3)]
    out = []
    for s in range(3):
        p = x2c.MODELS / f"f{k}_s{s}" / "model.pt"
        done = x2c.read_json(x2c.MODELS / f"f{k}_s{s}" / "DONE.json")
        if x2c.sha256(p) != done["model_sha256"] or done["fold_k"] != k or k in done["train_folds"] or done["shuffle_labels"]:
            raise SystemExit(f"{p}: not M_{k},{s} of the training record")
        m, norm, ck = XT.load_model(p, device)
        out.append((m, norm, {"kind": "real", "path": str(p), "sha256": done["model_sha256"], "alpha": ck.get("alpha"), "seed": s}))
    return out


def x_ranks(D, rank_w_of_inst, models, device):
    """(rank_A_X, [rank_A_X_s0..2], checks) per instance of D (in D's instance order)."""
    lists = np.arange(D.n)
    logits = []
    for m, norm, _ in models:
        lo, _ = XT.predict_rows(m, norm, D, lists, device)
        logits.append(lo)
    row_list, pos, pinned = D.rows["inst"], D.rows["pos"], D.rows["pinned"]
    I = D.inst
    has = I["ans"] >= 0
    ans_row = I["row0"] + np.maximum(I["ans"], 0)
    out = []
    chk = {"pinned_rows": int(pinned.sum()), "pinned_rows_moved": 0, "answers_pinned": int((has & I["ans_pinned"]).sum()),
           "pinned_answer_rank_changed": 0, "nonfinite_scores": 0}
    for sc in [np.mean(logits, axis=0)] + logits:
        chk["nonfinite_scores"] += int((~np.isfinite(sc)).sum())
        new = XT.reorder_positions(sc, row_list, pos, pinned)
        chk["pinned_rows_moved"] += int((new[pinned] != pos[pinned]).sum())
        r = rank_w_of_inst.copy()
        r[has] = new[ans_row[has]]
        chk["pinned_answer_rank_changed"] += int((r[has & I["ans_pinned"]] != rank_w_of_inst[has & I["ans_pinned"]]).sum())
        if not np.array_equal(pos[ans_row[has]], rank_w_of_inst[has]):
            raise SystemExit("a listed answer's W position differs from rank_A_W")
        out.append(r)
    return out[0], out[1:], chk


def pins_records():
    """The supplement-7 pin records (main, cs): pass, rule, and the per-fold pin files' sha256 as recorded."""
    out = {}
    for part, d in (("main", x2c.BASE), ("cs", x2c.BASE_CS)):
        r = x2c.read_json(d / "pins.json")
        if not r.get("pass") or not str(r.get("rule", "")).startswith("supplement 7"):
            raise SystemExit(f"{d / 'pins.json'}: not a passing supplement-7 pin record")
        for f, h in r["pins_sha256"].items():
            if x2c.sha256(d / f) != h:
                raise SystemExit(f"{d / f} differs from its pin record")
        out[part] = {"pins_json_sha256": x2c.sha256(d / "pins.json"), "rule": r["rule"]}
    return out


def seen_pins(k):
    """KAT-seen: the A_np^seen answers of fold k are pinned under the CV rule of supplement 7 (library view of the instance's role seed,
    S_allowed(k), or a train structure other than the instance's answer: for an answer row only the first two can hold)."""
    sys.path.insert(0, str(xc.WT / "src"))
    import xenc_pins as XP
    st = x2c.read_json(xc.M1 / "stage1.json")["dirs"]
    structures = pd.read_parquet(Path(st["cv"]) / "structures.parquet")
    meta = pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    s_allowed, s_view, _, _, _ = XP.key_sets(k, meta, structures)
    rows = pd.read_parquet(x2c.W / f"seen_f{k}.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"])
    ans = rows[rows.is_answer].reset_index(drop=True)
    pool = pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["official_key"]).official_key.to_numpy(object)
    if not (ans.source == 0).all():
        raise SystemExit(f"fold {k}: a seen answer outside the pool")
    key = pool[ans.id.to_numpy(np.int64)]
    seed = pd.read_parquet(xc.RESULTS, columns=["qidx", "role_seed"]).set_index("qidx").role_seed.reindex(ans.qidx).to_numpy().astype(np.int64)
    view = np.where(seed == 0, [x in s_view[0] for x in key], [x in s_view[1] for x in key])
    trained = np.array([x in s_allowed for x in key], bool)
    akey = pd.read_parquet(xc.RESULTS, columns=["qidx", "official_key"]).set_index("qidx").official_key.reindex(ans.qidx).to_numpy(object)
    ktrain = set(pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key"]).official_key.dropna().astype(str))
    train_other = np.array([(x in ktrain) and (x != a) for x, a in zip(key, akey)], bool)
    pinned = view | trained | train_other
    inst = rows.qidx.nunique()
    return {"instances": int(inst), "answers": int(len(ans)), "answers_pinned": int(pinned.sum()), "by_view_rule": int(view.sum()),
            "by_trained": int(trained.sum()), "answer_key_is_instance_answer_key": int((key == akey).sum()),
            "pass": bool(len(ans) == inst and pinned.all())}


def build_fold(k, mode, out, device, placebo=None):
    t0 = time.monotonic()
    models = matchers(mode, k, device)
    rec = {"fold": k, "mode": mode, "matchers": [m[2] for m in models], "device": str(device), "pins": pins_records(),
           "placebo": None if placebo is None else str(placebo)}
    for part, base_dir in (("main", x2c.BASE), ("cs", x2c.BASE_CS)):
        p = XF.FoldInputs(k, x2c.EXPORT, base_dir=base_dir, build_tokens=True, log=x2c.log)
        D = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
        w = pd.read_parquet(x2c.W / f"ranks_{part}_f{k}.parquet").set_index("qidx")
        arch = pd.read_parquet(x2c.ARCH_W / f"ranks_{part}_f{k}.parquet").set_index("qidx")
        if not np.array_equal(w.rank_A_W.reindex(arch.index).to_numpy(), arch.rank_A_S6.to_numpy()):
            raise SystemExit(f"fold {k} {part}: rank_A_W differs from the archive (KAT-W)")
        rw_inst = w.rank_A_W.reindex(D.inst["qidx"]).to_numpy(np.int64)
        rx, rxs, chk = x_ranks(D, rw_inst, models, device)
        frame = arch[[c for c in (["high_branch"] if part == "cs" else []) + ARCH_COLS[part]]].copy()
        frame.insert(0, "fold", k)
        frame["rank_A_W"] = w.rank_A_W.reindex(frame.index).to_numpy(np.int64)
        for col, vals in [("rank_A_X", rx)] + [(f"rank_A_X_s{s}", v) for s, v in enumerate(rxs)]:
            full = frame.rank_A_W.to_numpy().copy()
            full[frame.index.get_indexer(D.inst["qidx"])] = vals
            frame[col] = full
        if placebo is not None:
            pp = XF.FoldInputs(k, Path(placebo), base_dir=base_dir, build_tokens=True, log=x2c.log)
            Dp = X2T.data_from_parts({k: pp}, [k], w_hot=None, with_dev=False)
            if not (np.array_equal(Dp.inst["qidx"], D.inst["qidx"]) and np.array_equal(Dp.rows["pinned"], D.rows["pinned"])):
                raise SystemExit(f"fold {k} {part}: placebo lists differ")
            rsh, _, chk_sh = x_ranks(Dp, rw_inst, models, device)
            full = frame.rank_A_W.to_numpy().copy()
            full[frame.index.get_indexer(D.inst["qidx"])] = rsh
            frame["rank_A_Xsh"] = full
            chk["placebo"] = chk_sh
        frame = frame.reset_index()
        frame.to_parquet(out / f"ranks_{part}_f{k}.parquet", index=False)
        kat = {"KAT_W": [int((frame.rank_A_W == frame.rank_A_S6).sum()), int(len(frame))], "listed_instances": int(D.n), **chk}
        kat["KAT_U_pass"] = bool(chk["pinned_rows_moved"] == 0 and chk["pinned_answer_rank_changed"] == 0 and chk["nonfinite_scores"] == 0
                                 and (placebo is None or (chk["placebo"]["pinned_rows_moved"] == 0 and chk["placebo"]["pinned_answer_rank_changed"] == 0
                                                          and chk["placebo"]["nonfinite_scores"] == 0)))
        if mode == "zero":
            eq = [int((frame[c] == frame.rank_A_W).sum()) for c in ("rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2")
                  + (("rank_A_Xsh",) if placebo is not None else ())]
            kat["KAT_e0_equal_rank_A_W"] = [eq, int(len(frame))]
            kat["KAT_e0_pass"] = bool(all(e == len(frame) for e in eq))
        if part == "main":
            views = pd.read_parquet(xc.RESULTS, columns=["qidx", "view"]).set_index("qidx").view.reindex(frame.qidx).to_numpy()
            a_like = np.isin(views, ["A", "A_x"])
            kat["A_A_x_rank_A_X_equal_rank_A_W"] = [int((frame.rank_A_X.to_numpy()[a_like] == frame.rank_A_W.to_numpy()[a_like]).sum()), int(a_like.sum())]
            if placebo is not None:
                kat["A_A_x_rank_A_Xsh_equal_rank_A_W"] = [int((frame.rank_A_Xsh.to_numpy()[a_like] == frame.rank_A_W.to_numpy()[a_like]).sum()), int(a_like.sum())]
        rec[part] = kat
        del D, p
    sw = pd.read_parquet(x2c.W / f"ranks_seen_f{k}.parquet").set_index("qidx")
    sa = pd.read_parquet(x2c.ARCH_W / f"ranks_seen_f{k}.parquet").set_index("qidx")
    sf = sa[ARCH_COLS["seen"]].copy()
    sf.insert(0, "fold", k)
    sf["rank_A_W"] = sw.rank_A_W.reindex(sf.index).to_numpy(np.int64)
    sf["rank_A_Wu"] = sf.rank_A_S6u.to_numpy()
    for c in ("rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2") + (("rank_A_Xsh",) if placebo is not None else ()):
        sf[c] = sf.rank_A_W.to_numpy()
    sf.reset_index().to_parquet(out / f"ranks_seen_f{k}.parquet", index=False)
    rec["seen"] = {"KAT_W": [int((sf.rank_A_W == sf.rank_A_S6).sum()), int(len(sf))], "KAT_seen": seen_pins(k)}
    rec["files_sha256"] = {f"ranks_{p}_f{k}.parquet": x2c.sha256(out / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
    rec["seconds"] = round(time.monotonic() - t0, 1)
    ok = (rec["main"]["KAT_W"][0] == rec["main"]["KAT_W"][1] and rec["cs"]["KAT_W"][0] == rec["cs"]["KAT_W"][1]
          and rec["seen"]["KAT_W"][0] == rec["seen"]["KAT_W"][1] and rec["main"]["KAT_U_pass"] and rec["cs"]["KAT_U_pass"]
          and rec["seen"]["KAT_seen"]["pass"] and rec["main"]["A_A_x_rank_A_X_equal_rank_A_W"][0] == rec["main"]["A_A_x_rank_A_X_equal_rank_A_W"][1]
          and (placebo is None or rec["main"]["A_A_x_rank_A_Xsh_equal_rank_A_W"][0] == rec["main"]["A_A_x_rank_A_Xsh_equal_rank_A_W"][1]))
    if mode == "zero":
        ok = ok and rec["main"]["KAT_e0_pass"] and rec["cs"]["KAT_e0_pass"]
    rec["pass"] = bool(ok)
    x2c.write_json(out / f"ranks_f{k}.json", rec)
    x2c.log(f"fold {k} ({mode}): KAT-W main {rec['main']['KAT_W']} cs {rec['cs']['KAT_W']} seen {rec['seen']['KAT_W']}; KAT-U main "
            f"{rec['main']['KAT_U_pass']} cs {rec['cs']['KAT_U_pass']}; KAT-seen {rec['seen']['KAT_seen']}"
            + (f"; KAT-e0 main {rec['main']['KAT_e0_equal_rank_A_W']} cs {rec['cs']['KAT_e0_equal_rank_A_W']}" if mode == "zero" else "")
            + f" -> {'PASS' if ok else 'FAIL'} ({rec['seconds']} s)")
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--standin", choices=("zero", "random"))
    g.add_argument("--real", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--placebo", help="the placebo export root (p2/export_sh) for rank_A_Xsh")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    mode = "real" if args.real else args.standin
    if args.placebo is not None and not (Path(args.placebo) / "PLACEBO_DONE").is_file():
        raise SystemExit(f"{args.placebo}: no PLACEBO_DONE (x2_placebo.py summary)")
    if mode == "real":
        if args.placebo is None:
            raise SystemExit("--real needs --placebo runs/probes/xenc/p2/export_sh (the placebo line's rank_A_Xsh)")
        if not (x2c.MODELS / "TRAIN_DONE").is_file():
            raise SystemExit("p2/models/TRAIN_DONE missing")
        me = x2c.sha256(__file__)
        if me not in REG.read_text():
            raise SystemExit(f"registration.md does not carry x2_ranks.py's sha256 {me}: the real X tables are built after the P2 reading's registration")
        out = x2c.BUILD
    else:
        out = x2c.P2 / "dry" / (f"standin_{mode}" + ("_sh" if args.placebo is not None else ""))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    gate = None
    if device.type == "cuda":
        from xenc_export import GpuGate
        gate = GpuGate(60.0)
        if not gate.acquire():
            gate, device = None, torch.device("cpu")
    try:
        recs = {k: build_fold(k, mode, out, device, args.placebo) for k in [int(f) for f in args.folds.split(",") if f != ""]}
    finally:
        if gate is not None:
            gate.release()
    if all((out / f"ranks_f{k}.json").is_file() for k in x2c.FOLDS):
        recs = {k: x2c.read_json(out / f"ranks_f{k}.json") for k in x2c.FOLDS}
        tot = lambda part, key: [sum(recs[k][part][key][i] for k in x2c.FOLDS) for i in (0, 1)]  # noqa: E731
        summ = {"mode": mode, "KAT_W": {p: tot(p, "KAT_W") for p in ("main", "cs", "seen")},
                "KAT_U": {p: all(recs[k][p]["KAT_U_pass"] for k in x2c.FOLDS) for p in ("main", "cs")},
                "KAT_seen": [sum(recs[k]["seen"]["KAT_seen"]["answers_pinned"] for k in x2c.FOLDS), sum(recs[k]["seen"]["KAT_seen"]["instances"] for k in x2c.FOLDS)],
                "folds_pass": {k: recs[k]["pass"] for k in x2c.FOLDS},
                "per_fold_json_sha256": {f"ranks_f{k}.json": x2c.sha256(out / f"ranks_f{k}.json") for k in x2c.FOLDS},
                "script_sha256": {"x2_ranks.py": x2c.sha256(__file__), "x2_train.py": x2c.sha256(x2c.HERE / "x2_train.py"),
                                  "xenc_train.py (P1)": x2c.sha256(x2c.XENC / "xenc_train.py"), "xenc_feats.py (P1)": x2c.sha256(x2c.XENC / "xenc_feats.py")},
                "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if mode == "zero":
            summ["KAT_e0"] = {p: [sum(recs[k][p]["KAT_e0_equal_rank_A_W"][0][0] for k in x2c.FOLDS), sum(recs[k][p]["KAT_e0_equal_rank_A_W"][1] for k in x2c.FOLDS)]
                              for p in ("main", "cs")}
        summ["pins"] = recs[0]["pins"]
        summ["placebo"] = args.placebo
        if args.placebo is not None:
            summ["KAT_U_placebo"] = {p: all(recs[k][p]["placebo"]["pinned_rows_moved"] == 0 and recs[k][p]["placebo"]["pinned_answer_rank_changed"] == 0
                                            and recs[k][p]["placebo"]["nonfinite_scores"] == 0 for k in x2c.FOLDS) for p in ("main", "cs")}
        summ["pass"] = bool(all(summ["folds_pass"].values()) and summ["KAT_W"]["main"] == [93348, 93348] and summ["KAT_W"]["cs"] == [9128, 9128]
                            and summ["KAT_W"]["seen"] == [235, 235] and summ["KAT_seen"] == [235, 235])
        x2c.write_json(out / "ranks.json", summ)
        x2c.log(f"{mode}: {summ}")
        if not summ["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
