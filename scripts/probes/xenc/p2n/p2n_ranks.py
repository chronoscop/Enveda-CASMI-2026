#!/usr/bin/env python
"""XENC P2' X' rank tables (TUNE registration appendix R23: X' = W (+) the masked S0r, everything else P2's): P2's builder
scripts/probes/xenc/p2/x2_ranks.py (sha256 b337d8d7..., R20 supplement 8) imported and run UNCHANGED (build_fold, x_ranks,
pins_records, seen_pins, KAT-W / KAT-U / KAT-seen / KAT-e0, the table layout), with exactly two rebindings in this process:
  xenc_feats.FoldInputs := p2n_c.MaskedFoldInputs   (build_fold's lists tokens and the placebo evidence's tokens: columns 19-28 := 0)
  x2_ranks.matchers     := matchers_p2n           (real: the 15 P2' fold matchers runs/probes/xenc/p2n/models/f<k>_s<s>, their training
                                                   records checked (sha256, fold, seed, not shuffled, self-check (a), the mask record);
                                                   stand-ins: P2's own S0r stand-ins, x2_ranks.matchers unchanged)
So per fold k: M'_{k,0..2} only (they never saw fold k); the movable rows of every listed instance re-ordered by the mean logit of the
three, pinned rows at W's position, rows after K and unlisted / gate-in / high-branch / answer-less instances at W's rank; rank_A_X_s<s> =
one seed; rank_A_Xsh = the same matchers on P2's placebo evidence (p2/export_sh, masked the same way) with --placebo; seen rows: rank_A_X
:= rank_A_W.
Modes (x2_ranks' known answers in every mode; this file adds KAT-mask on every FoldInputs it builds: p2n_c's audit, columns 19-28 = 0 and
the other 49 = P2's FoldInputs bit for bit -> <out>/mask_audit_ranks_*.json, summarised in ranks.json):
  --standin zero     output layers zero (e = 0, alpha 1): KAT-e0 (X' = W on every main / cs instance, placebo column too)
                     -> runs/probes/xenc/p2n/dry/standin_zero[_sh]
  --standin random   output layers random (fixed seeds): KAT-U (no pinned row / pinned answer moves) and A / A_x / A_np^seen X' - W = 0
                     -> runs/probes/xenc/p2n/dry/standin_random[_sh]
  --real             M'_{k,s} -> runs/probes/xenc/p2n/build; REFUSED unless registration.md carries appendix R23, this file's, p2n_c.py's
                     and p2n_train.py's sha256 and the 15 model.pt sha256; p2n/models/TRAIN_DONE, train_record.json pass and every
                     training mask audit passed; needs --placebo runs/probes/xenc/p2/export_sh (PLACEBO_DONE)
No statistic of X' is computed here (a table builder). CPU by default (P2's build ran on the CPU); memory admission cgroup total_rss +
total_shmem + 30 GB <= 110 GB before the build.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ranks.py --standin zero \
        --placebo runs/probes/xenc/p2/export_sh
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2n_c  # noqa: E402

p2n_c.check_p2_file("x2_ranks.py")
p2n_c.check_p2_file("x2_train.py")
import x2c  # noqa: E402
import x2_ranks as X2R  # noqa: E402      (points P1's xc.OUT at p2 and checks the P1 modules itself)

if Path(X2R.__file__).resolve() != (p2n_c.P2_CODE / "x2_ranks.py").resolve():
    raise SystemExit(f"imported another x2_ranks: {X2R.__file__}")
ORIG_MATCHERS = X2R.matchers


def matchers_p2n(mode, k, device):
    """x2_ranks.matchers' contract ([(model, norm, info)] for s = 0, 1, 2): P2's stand-ins, or the 15 P2' fold matchers."""
    if mode in ("zero", "random"):
        return [(m, n, {**info, "p2n": "P2's S0r stand-in (x2_ranks.matchers unchanged)"}) for m, n, info in ORIG_MATCHERS(mode, k, device)]
    out = []
    for s in range(3):
        rd = p2n_c.MODELS / f"f{k}_s{s}"
        done = p2n_c.read_json(rd / "DONE.json")
        h = p2n_c.sha256(rd / "model.pt")
        if (h != done["model_sha256"] or done["fold_k"] != k or k in done["train_folds"] or done["shuffle_labels"] or done["seed"] != s
                or not done["selfcheck"]["pass"] or done.get("inputs", {}).get("p2n_mask") != p2n_c.mask_record()
                or not done.get("code_unchanged_since_start")):
            raise SystemExit(f"{rd}: not M'_{k},{s} of the P2' training record")
        m, norm, ck = X2R.XT.load_model(rd / "model.pt", device)
        if ck.get("fold_k") != k or ck.get("seed") != s or ck.get("shuffle_labels"):
            raise SystemExit(f"{rd}/model.pt: checkpoint of another run")
        out.append((m, norm, {"kind": "p2n_real", "path": str(rd / "model.pt"), "sha256": h, "alpha": ck.get("alpha"), "seed": s,
                              "selected_epoch": done["selected_epoch"]}))
    return out


def install():
    masked, orig = p2n_c.install_mask()
    X2R.matchers = matchers_p2n
    import xenc_feats as XF
    if X2R.XF is not XF or not p2n_c.mask_installed():
        raise SystemExit("x2_ranks does not read the masked xenc_feats.FoldInputs")
    return {"FoldInputs": f"{masked.__qualname__} (P2's {orig.__module__}.{orig.__qualname__} + mask)", "x2_ranks.matchers": "matchers_p2n",
            "x2_ranks.py sha256": p2n_c.sha256(X2R.__file__)}


def registration_ok():
    files = {n: p2n_c.HERE / n for n in ("p2n_ranks.py", "p2n_c.py", "p2n_train.py")}
    shas = {n: p2n_c.sha256(p) for n, p in files.items()}
    ms = p2n_c.model_shas()
    have, mark = p2n_c.registration_has(*shas.values(), *ms.values())
    rec = {"appendix_R23": mark, "files": {n: [h, have[h]] for n, h in shas.items()}, "models": {n: [h, bool(h) and have.get(h, False)] for n, h in ms.items()}}
    rec["pass"] = bool(mark and all(v[1] for v in rec["files"].values()) and all(v[1] for v in rec["models"].values()))
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--standin", choices=("zero", "random"))
    g.add_argument("--real", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--placebo", help="the placebo export root (runs/probes/xenc/p2/export_sh) for rank_A_Xsh")
    ap.add_argument("--out", help="output directory (default p2n/dry/standin_<mode>[_sh] or p2n/build)")
    ap.add_argument("--admit-gb", type=float, default=30.0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    inst = install()
    mode = "real" if args.real else args.standin
    if args.placebo is not None and not (Path(args.placebo) / "PLACEBO_DONE").is_file():
        raise SystemExit(f"{args.placebo}: no PLACEBO_DONE (x2_placebo.py summary)")
    reg = None
    if mode == "real":
        if args.placebo is None:
            raise SystemExit("--real needs --placebo runs/probes/xenc/p2/export_sh (the placebo line's rank_A_Xsh)")
        if not (p2n_c.MODELS / "TRAIN_DONE").is_file():
            raise SystemExit("p2n/models/TRAIN_DONE missing")
        tr = p2n_c.read_json(p2n_c.MODELS / "train_record.json")
        ok_a, arec = p2n_c.audits_ok(p2n_c.MODELS, "train")
        if not (tr.get("pass") and ok_a):
            raise SystemExit(f"p2n/models: train_record pass {tr.get('pass')}, training mask audits pass {ok_a}")
        reg = registration_ok()
        if not reg["pass"]:
            raise SystemExit(f"registration.md does not carry appendix R23 / the P2' files' and models' sha256: the real X' tables are built "
                             f"after the P2' registration ({reg})")
        out = Path(args.out) if args.out else p2n_c.BUILD
    else:
        out = Path(args.out) if args.out else p2n_c.DRY / (f"standin_{mode}" + ("_sh" if args.placebo is not None else ""))
    if out.resolve() == x2c.BUILD.resolve() or str(out.resolve()).startswith(str(x2c.P2.resolve()) + "/"):
        raise SystemExit(f"{out}: P2' never writes under P2's directory")
    out.mkdir(parents=True, exist_ok=True)
    p2n_c.admit(args.admit_gb, what=f"p2n_ranks {mode}")
    device = torch.device(args.device)
    gate = None
    if device.type == "cuda":
        import xenc_export
        p2n_c.install_gpu_gate()
        gate = xenc_export.GpuGate()
        gate.acquire()
        torch.cuda.set_per_process_memory_fraction(0.3)
    recs = {}
    try:
        for k in [int(f) for f in args.folds.split(",") if f != ""]:
            recs[k] = X2R.build_fold(k, mode, out, device, args.placebo)
    finally:
        if gate is not None:
            gate.release()
        ap_ = p2n_c.write_audit(out, "ranks")
        p2n_c.log(f"mask audit -> {ap_}: {p2n_c.audit_summary()}")
    if all((out / f"ranks_f{k}.json").is_file() for k in x2c.FOLDS):
        recs = {k: x2c.read_json(out / f"ranks_f{k}.json") for k in x2c.FOLDS}
        tot = lambda part, key: [sum(recs[k][part][key][i] for k in x2c.FOLDS) for i in (0, 1)]  # noqa: E731
        ok_m, mrec = p2n_c.audits_ok(out, "ranks")
        n_expect = 5 * (4 if args.placebo is not None else 2)
        n_built = sum(v["summary"]["with_tokens"] for v in mrec.values())
        summ = {"mode": mode, "matcher": "S0r with token columns 19-28 := 0 (P2', TUNE R23)", "install": inst,
                "KAT_W": {p: tot(p, "KAT_W") for p in ("main", "cs", "seen")},
                "KAT_U": {p: all(recs[k][p]["KAT_U_pass"] for k in x2c.FOLDS) for p in ("main", "cs")},
                "KAT_seen": [sum(recs[k]["seen"]["KAT_seen"]["answers_pinned"] for k in x2c.FOLDS), sum(recs[k]["seen"]["KAT_seen"]["instances"] for k in x2c.FOLDS)],
                "A_A_x_rank_A_X_equal_rank_A_W": [sum(recs[k]["main"]["A_A_x_rank_A_X_equal_rank_A_W"][i] for k in x2c.FOLDS) for i in (0, 1)],
                "folds_pass": {k: recs[k]["pass"] for k in x2c.FOLDS},
                "per_fold_json_sha256": {f"ranks_f{k}.json": x2c.sha256(out / f"ranks_f{k}.json") for k in x2c.FOLDS},
                "mask_audit": {"pass": ok_m, "foldinputs_with_tokens": n_built, "expected_at_least": n_expect, "files": mrec},
                "script_sha256": p2n_c.code_sha("ranks"), "registration": reg, "made_utc": p2n_c.utc()}
        if mode == "zero":
            summ["KAT_e0"] = {p: [sum(recs[k][p]["KAT_e0_equal_rank_A_W"][0][0] for k in x2c.FOLDS), sum(recs[k][p]["KAT_e0_equal_rank_A_W"][1] for k in x2c.FOLDS)]
                              for p in ("main", "cs")}
        summ["pins"] = recs[0]["pins"]
        summ["placebo"] = args.placebo
        if args.placebo is not None:
            summ["KAT_U_placebo"] = {p: all(recs[k][p]["placebo"]["pinned_rows_moved"] == 0 and recs[k][p]["placebo"]["pinned_answer_rank_changed"] == 0
                                            and recs[k][p]["placebo"]["nonfinite_scores"] == 0 for k in x2c.FOLDS) for p in ("main", "cs")}
            summ["A_A_x_rank_A_Xsh_equal_rank_A_W"] = [sum(recs[k]["main"]["A_A_x_rank_A_Xsh_equal_rank_A_W"][i] for k in x2c.FOLDS) for i in (0, 1)]
        summ["pass"] = bool(all(summ["folds_pass"].values()) and summ["KAT_W"]["main"] == [93348, 93348] and summ["KAT_W"]["cs"] == [9128, 9128]
                            and summ["KAT_W"]["seen"] == [235, 235] and summ["KAT_seen"] == [235, 235] and ok_m and n_built >= n_expect)
        x2c.write_json(out / "ranks.json", summ)
        x2c.log(f"{mode}: pass {summ['pass']}; KAT-W {summ['KAT_W']}; KAT-U {summ['KAT_U']}; KAT-seen {summ['KAT_seen']}; A/A_x X'=W "
                f"{summ['A_A_x_rank_A_X_equal_rank_A_W']}; mask audit {ok_m} ({n_built} FoldInputs)"
                + (f"; KAT-e0 {summ['KAT_e0']}" if mode == "zero" else ""))
        if not summ["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
