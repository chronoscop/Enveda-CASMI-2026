#!/usr/bin/env python
"""XENC-M rank tables (TUNE registration appendix R22-a / R22-f; X_M = W (+) M, the same K = 50 lists, the supplement-7 pins with the
supplement-8 answer exemption, logit alpha_l (a^u_c + o_c / sigma_K) + e_c; CV: o = 0): P2's builder scripts/probes/xenc/p2/x2_ranks.py,
imported and run UNCHANGED (build_fold, x_ranks, pins_records, seen_pins, KAT-W / KAT-U / KAT-seen / KAT-e0, the table layout), with
exactly three rebindings in its namespace (p3a_ranks.py's recipe, scripts/probes/xenc/p3/p3a_ranks.py:62-71):
  x2_ranks.matchers := matchers_m   M_{k,0..2} of A's training record (real), or the stand-ins (zero / random output, see below)
  x2_ranks.XT       := MShim(XT)    predict_rows of an XENC-M matcher = A's predict_rows (xenc_m.py, CONTRACT.md) on A's data unit of the
                                    same lists (aligned row by row with x2_ranks' FoldInputs, checked); of a wrapper stand-in = its own;
                                    every other xenc_train attribute unchanged (reorder_positions: pinned rows fixed, ties by W position)
  x2_ranks.XF       := MXF(XF)      FoldInputs unchanged except build_tokens=False (XENC-M reads A's data units, not S0r's token matrix;
                                    rows, LP entries and pins are built before the tokens, so the layout is the same) and it records the
                                    export / base directory it read (A's data unit is looked up by them)
So per fold k: only M_{k,0..2} touch fold k's lists; every listed instance's movable rows re-ordered by the mean logit of the three,
pinned rows at W's position; rows after K and unlisted / gate-in / high-branch / answer-less instances at W's rank; rank_A_X_s<s> = one
seed; rank_A_Xsh = the same matchers on P2's placebo evidence (p2/export_sh) with --placebo; seen rows: rank_A_X := rank_A_W.
Modes (as x2_ranks.py's; --real only after registration.md carries this file's sha256 and A's TRAIN_DONE exists):
  --standin zero|random [--path wrapper|a]   KAT-M0 (zero: X_M = W on every main / cs instance, placebo column included) and KAT-MU
        (random: no pinned row or pinned answer moves; A, A_x, A_np^seen X - W exactly 0; rows do move). --path wrapper = m_wrapc.StandinM
        (no A code); --path a = A's architecture with zero / random output layers through A's predict_rows (the real code path).
        Output m/dry/standin_<kind>[_a][_sh].
  --real   M_{k,s} of A's TRAIN_DONE -> m/build (needs --placebo runs/probes/xenc/p2/export_sh, PLACEBO_DONE)
GPU (the machine's convention): the GPU lock is held only around each XENC-M scoring call (m_wrapc.GpuBlock); --device cpu possible.
No statistic of X_M is computed here; the stand-ins' summary counts (rows moved) are stand-in properties.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_ranks.py --standin zero --placebo runs/probes/xenc/p2/export_sh --device cpu
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_wrapc as MC  # noqa: E402

import x2c  # noqa: E402
import x2_ranks as X2R  # noqa: E402      (x2_ranks points P1's xc.OUT at p2 and checks the P1 modules itself)

import pandas as pd  # noqa: E402

X2R_SHA_TESTED = "b337d8d78a5aa60414590bced75e906c0ceaeb0feeb5729d43c276460da82a99"   # x2_ranks.py (R20 supplement 8) as wired here
STANDIN_PATH = {"path": "wrapper"}            # which stand-in the 'zero' / 'random' modes use (x2_ranks' KAT-e0 is keyed on mode 'zero')


def matchers_m(mode, k, device):
    """x2_ranks.matchers' contract ([(model, norm, info)] for s = 0, 1, 2) with XENC-M matchers."""
    if mode in ("zero", "random"):
        if STANDIN_PATH["path"] == "wrapper":
            return MC.standins(mode)
        return MC.ai().standins(mode, device)
    if mode != "real":
        raise SystemExit(f"mode {mode}")
    return MC.ai().fold_matchers(k, device)


class MShim:
    """xenc_train with predict_rows dispatching XENC-M matchers (everything else: xenc_train's own)."""

    def __init__(self, XT, block=None):
        self._XT = XT
        self._block = block

    def __getattr__(self, name):
        return getattr(self._XT, name)

    def predict_rows(self, m, norm, D, lists, device, batch=256):
        if isinstance(m, MC.StandinM):
            return m.predict_rows(D, lists)
        if MC.have_a() and MC.ai().is_matcher(m):
            return MC.ai().predict_on(m, norm, D, lists, device, self._block)
        raise SystemExit(f"m_ranks: not an XENC-M matcher: {type(m)}")


class MXF:
    """xenc_feats with FoldInputs(build_tokens=False) that records the export and base directories it read."""

    def __init__(self, XF):
        self._XF = XF

    def __getattr__(self, name):
        return getattr(self._XF, name)

    def FoldInputs(self, k, export_dir, *a, **kw):
        kw["build_tokens"] = False
        p = self._XF.FoldInputs(k, export_dir, *a, **kw)
        p._m_export_dir = Path(export_dir).resolve()
        p._m_base_dir = Path(kw.get("base_dir") or (x2c.xc.OUT / "base")).resolve()
        p._m_fold = int(k)
        return p


def install(device):
    """The three rebindings in x2_ranks' namespace; checks that x2_ranks.py is the tested file."""
    h = x2c.sha256(Path(X2R.__file__))
    if h != X2R_SHA_TESTED and os.environ.get("XENC_M_ALLOW_X2R_SHA") != h:
        raise SystemExit(f"x2_ranks.py is {h}, not the tested {X2R_SHA_TESTED}: re-check the wiring (or set XENC_M_ALLOW_X2R_SHA={h})")
    X2R.matchers = matchers_m
    X2R.XT = MShim(X2R.XT, MC.GpuBlock(device))
    X2R.XF = MXF(X2R.XF)
    return h


def moved_counts(out):
    """Stand-in property (not a statistic of X_M): instances whose rank_A_X differs from rank_A_W, per part."""
    res = {}
    for part in ("main", "cs"):
        n, tot = 0, 0
        for k in x2c.FOLDS:
            t = pd.read_parquet(out / f"ranks_{part}_f{k}.parquet", columns=["rank_A_W", "rank_A_X"])
            n += int((t.rank_A_X.to_numpy() != t.rank_A_W.to_numpy()).sum())
            tot += len(t)
        res[part] = [n, tot]
    return res


def summarize(out, mode, path, placebo, x2r_sha):
    recs = {k: x2c.read_json(out / f"ranks_f{k}.json") for k in x2c.FOLDS}
    tot = lambda part, key: [sum(recs[k][part][key][i] for k in x2c.FOLDS) for i in (0, 1)]  # noqa: E731
    summ = {"mode": mode, "matcher": "XENC-M" if mode == "real" else f"stand-in ({path})", "standin_path": None if mode == "real" else path,
            "KAT_W": {p: tot(p, "KAT_W") for p in ("main", "cs", "seen")},
            "KAT_U": {p: all(recs[k][p]["KAT_U_pass"] for k in x2c.FOLDS) for p in ("main", "cs")},
            "KAT_seen": [sum(recs[k]["seen"]["KAT_seen"]["answers_pinned"] for k in x2c.FOLDS), sum(recs[k]["seen"]["KAT_seen"]["instances"] for k in x2c.FOLDS)],
            "A_A_x_rank_A_X_equal_rank_A_W": [sum(recs[k]["main"]["A_A_x_rank_A_X_equal_rank_A_W"][i] for k in x2c.FOLDS) for i in (0, 1)],
            "folds_pass": {k: recs[k]["pass"] for k in x2c.FOLDS},
            "per_fold_json_sha256": {f"ranks_f{k}.json": x2c.sha256(out / f"ranks_f{k}.json") for k in x2c.FOLDS},
            "script_sha256": {**MC.code_sha("ranks"), "x2_ranks.py (P2, imported; tested)": x2r_sha},
            "matchers": {k: recs[k]["matchers"] for k in x2c.FOLDS}, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if placebo is not None:
        summ["A_A_x_rank_A_Xsh_equal_rank_A_W"] = [sum(recs[k]["main"]["A_A_x_rank_A_Xsh_equal_rank_A_W"][i] for k in x2c.FOLDS) for i in (0, 1)]
        summ["KAT_U_placebo"] = {p: all(recs[k][p]["placebo"]["pinned_rows_moved"] == 0 and recs[k][p]["placebo"]["pinned_answer_rank_changed"] == 0
                                        and recs[k][p]["placebo"]["nonfinite_scores"] == 0 for k in x2c.FOLDS) for p in ("main", "cs")}
    if mode == "zero":
        summ["KAT_e0"] = {p: [sum(recs[k][p]["KAT_e0_equal_rank_A_W"][0][0] for k in x2c.FOLDS), sum(recs[k][p]["KAT_e0_equal_rank_A_W"][1] for k in x2c.FOLDS)]
                          for p in ("main", "cs")}
        summ["KAT_M0 (every column incl. seeds and placebo = rank_A_W)"] = {p: all(recs[k][p]["KAT_e0_pass"] for k in x2c.FOLDS) for p in ("main", "cs")}
    summ["pins"] = recs[0]["pins"]
    summ["placebo"] = placebo
    ok = bool(all(summ["folds_pass"].values()) and summ["KAT_W"]["main"] == [93348, 93348] and summ["KAT_W"]["cs"] == [9128, 9128]
              and summ["KAT_W"]["seen"] == [235, 235] and summ["KAT_seen"] == [235, 235] and all(summ["KAT_U"].values())
              and summ["A_A_x_rank_A_X_equal_rank_A_W"][0] == summ["A_A_x_rank_A_X_equal_rank_A_W"][1])
    if placebo is not None:
        ok = ok and all(summ["KAT_U_placebo"].values())
    if mode == "zero":
        ok = ok and summ["KAT_e0"]["main"] == [93348, 93348] and summ["KAT_e0"]["cs"] == [9128, 9128]
    if mode == "random":
        summ["KAT_MU rows moved (stand-in property; must be > 0)"] = moved_counts(out)
        ok = ok and summ["KAT_MU rows moved (stand-in property; must be > 0)"]["main"][0] > 0
    summ["pass"] = bool(ok)
    return summ


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--standin", choices=("zero", "random"))
    g.add_argument("--real", action="store_true")
    ap.add_argument("--path", choices=("wrapper", "a"), default="wrapper", help="stand-in implementation (wrapper: no A code; a: A's model)")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--placebo", help="the placebo export root (runs/probes/xenc/p2/export_sh) for rank_A_Xsh")
    ap.add_argument("--out", help="output directory (default m/dry/standin_<kind>[_a][_sh] or m/build)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    device = torch.device(args.device)
    x2r_sha = install(device)
    mode = "real" if args.real else args.standin
    STANDIN_PATH["path"] = args.path
    if args.placebo is not None and not (Path(args.placebo) / "PLACEBO_DONE").is_file():
        raise SystemExit(f"{args.placebo}: no PLACEBO_DONE (x2_placebo.py summary)")
    if mode == "real":
        if args.placebo is None:
            raise SystemExit("--real needs --placebo runs/probes/xenc/p2/export_sh (the placebo line's rank_A_Xsh)")
        if not MC.registered(__file__):
            raise SystemExit(f"registration.md does not carry m_ranks.py's sha256 {x2c.sha256(__file__)}: the real X_M tables are built after "
                             "the XENC-M reading's registration")
        MC.ai().check_train_done()
        out = Path(args.out) if args.out else MC.BUILD
    else:
        name = f"standin_{mode}" + ("_a" if args.path == "a" else "") + ("_sh" if args.placebo is not None else "")
        out = Path(args.out) if args.out else MC.DRY / name
    out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    MC.need_disk(10.0)
    for k in [int(f) for f in args.folds.split(",") if f != ""]:
        X2R.build_fold(k, mode, out, device, args.placebo)
    if all((out / f"ranks_f{k}.json").is_file() for k in x2c.FOLDS):
        summ = summarize(out, mode, args.path, args.placebo, x2r_sha)
        x2c.write_json(out / "ranks.json", summ)
        x2c.log(f"{mode} ({args.path}): pass {summ['pass']}; KAT-W {summ['KAT_W']}; KAT-U {summ['KAT_U']}; KAT-seen {summ['KAT_seen']}"
                + (f"; KAT-e0 {summ['KAT_e0']}" if mode == "zero" else "")
                + (f"; moved {summ['KAT_MU rows moved (stand-in property; must be > 0)']}" if mode == "random" else ""))
        if not summ["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
