#!/usr/bin/env python
"""S_g6 (registration runs/probes/tune1206/registration.md section 3; appendix D): the five-fold CV score run of a replacing family,
assembled as GNN768-ADD's s2_assemble.py (L768) and FFADD's s2_ffl_cv.py --stage assemble (FF-L24) assembled theirs (forward_cv.py's
format: qidx = base qidx, source, id, fwd_ll, fwd_cos; fold order 0-4; config.json "models" = the fold models, so forward_cv.py --base
accepts it).

Per fold k the source (g6c.fold_sources): MLP-star / GNN-star = the arm's fold-0 scores (runs/probes/tune1206/scores/<arm>) and its
fresh-fold scores (runs/probes/tune1206/folds/<arm>/f<k>); PROD / L24 (equivalence gate) = the production MLP archive's fold-k rows /
the L24 per-fold fwd_score_fold.py files. Checks per fold (all must hold):
  provenance   real arms: provenance.json (arm, scores sha256 = the file now, weights sha256 = the fold model's best.pt now, the family's
               pinned scorer, cuda), probe.json accept, the scorer's config (MLP forward_cv_dev.py: models = {k: the fold model},
               folds = k, no sampling / --max-queries / --base / --generated-queries, the production PubChem and generation runs;
               GNN fwd_score_fold.py: fold k, a full fold, run = the fold model, weights = provenance's, its pinned sha256), folds 1-4:
               folds/<arm>/END = DONE; L24: the pinned per-fold score files and weights; PROD: the pinned archive
  coverage     against the family's production five-fold archive (MLP runs/fwdcv_20261020T132042Z, GNN runs/fwdcv_20261020T132042Z_2;
               the rows the fwd_* / gfwd_* inputs read): missing 0, extra 0, duplicates 0, +inf 0, NaN / -inf positions of fwd_ll and
               NaN positions of fwd_cos equal; dtypes int64 / int8 / int64 / float32 / float32
Equivalence (report; gated by the equiv tag): L24 assembled = the L24 archive byte for byte (sha256 4448135...); PROD assembled = the
production archive row for row (same key set, every value bit-identical).
Writes <run>/cv/<family>_<arm>/{scores.parquet, config.json, coverage.json}; exit 1 when a check fails; refuses to overwrite a passed run.

    .venv/bin/python -I /root/wt-sg6/scripts/probes/sg6/s6_assemble.py --tag s2 --mlp MS1 --gnn GC3 [--family mlp]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T0 = time.monotonic()
COLS = ["qidx", "source", "id", "fwd_ll", "fwd_cos"]
DTYPES = {"qidx": "int64", "source": "int8", "id": "int64", "fwd_ll": "float32", "fwd_cos": "float32"}


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def provenance_checks(fam, arm, k, src):
    """The fold's lineage checks (dict of booleans) and its config (recorded in the assembled run's config)."""
    d, scores = Path(src["dir"]), Path(src["scores"])
    ssha = Q.sha256(scores)
    c = {}
    if src["kind"] in ("archive", "standin_archive"):
        cfg = Q.read_json(d / "config.json")
        c["archive_sha256_pinned"] = ssha == Q.FAMILIES[fam if src["kind"] == "archive" else "gnn"]["prod_sha"]
        c["model_dir_exists"] = (Q.absolute(src["model"]) / "best.pt").is_file()
        return c, {"archive": str(d), "archive_sha256": ssha, "model": src["model"],
                   "weights_sha256": Q.sha256(Q.absolute(src["model"]) / "best.pt") if c["model_dir_exists"] else None,
                   "archive_config": cfg}
    cfg = Q.read_json(d / "config.json")
    model = Q.absolute(src["model"])
    wsha = Q.sha256(model / "best.pt") if (model / "best.pt").is_file() else None
    if src["kind"] == "standin_l768":
        c["scores_sha256_pinned"] = ssha == Q.Q4.L768_FOLD_SCORES_SHA[k]
        c["config_scores_sha256"] = cfg.get("scores_sha256") == ssha
        c["config_run_is_model"] = Q.same_path(cfg["run"], model)
        c["config_fold"] = cfg.get("fold") == k and cfg.get("sample_bases") == 0
        c["config_weights"] = cfg.get("weights_sha256") == wsha
        c["scorer_pinned"] = cfg.get("script_sha256") == Q.SCORER_GNN_FOLD_SHA
        return c, cfg
    if src["kind"] == "l24_fold":
        c["scores_sha256_pinned"] = ssha == Q.L24_FOLD_SCORES_SHA[k]
        c["config_scores_sha256"] = cfg.get("scores_sha256") == ssha
        c["config_run_is_model"] = Q.same_path(cfg["run"], model)
        c["full_fold"] = cfg.get("sample_bases") == 0
        c["weights_pinned"] = cfg.get("weights_sha256") == Q.L24_WEIGHTS_SHA[k] == wsha
        if k > 0:
            c["fold"] = cfg.get("fold") == k
            c["scorer_pinned"] = cfg.get("script_sha256") == Q.SCORER_GNN_FOLD_SHA
        return c, cfg
    prov = Q.read_json(d / "provenance.json")
    probe = Q.read_json(d / "probe.json") if (d / "probe.json").is_file() else {}
    c["provenance_arm"] = prov.get("arm") == arm
    c["provenance_scores_sha256"] = prov.get("scores_sha256") == ssha
    c["provenance_run_is_model"] = Q.same_path(prov.get("run", ""), model)
    c["weights_are_best_pt_now"] = wsha is not None and prov.get("weights_sha256") == wsha
    c["scorer_pinned"] = prov.get("scorer_sha256") == (Q.SCORER_MLP_SHA if fam == "mlp" else Q.SCORER_GNN_FOLD_SHA)
    c["device_cuda"] = prov.get("device") == "cuda"
    c["probe_accept"] = (probe.get("accept") is True and probe.get("arm") == arm and not probe.get("smoke")
                         and (k == 0 or probe.get("fold") == k))
    if fam == "mlp":
        ms = cfg.get("models", {})
        c["config_models_is_fold_model"] = list(ms) == [str(k)] and Q.same_path(ms[str(k)], model)
        c["config_full_fold"] = (cfg.get("folds") == str(k) and cfg.get("sample_queries") == 0 and cfg.get("max_queries") == 0
                                 and not cfg.get("base") and cfg.get("generated_queries") is False and cfg.get("shuffle_spectra") is False)
        c["config_runs"] = Q.same_path(cfg.get("pubchem_run", ""), Q.PCX) and Q.same_path(cfg.get("generated_run", ""), Q.GEN)
    else:
        c["config_fold"] = cfg.get("fold") == k and cfg.get("sample_bases") == 0
        c["config_run_is_model"] = Q.same_path(cfg.get("run", ""), model)
        c["config_weights"] = cfg.get("weights_sha256") == wsha
        c["config_scorer_pinned"] = cfg.get("script_sha256") == Q.SCORER_GNN_FOLD_SHA
        c["config_scores_sha256"] = cfg.get("scores_sha256") == ssha
    if k > 0:
        end = Q.T / "folds" / arm / "END"
        c["fresh_folds_END_DONE"] = end.is_file() and end.read_text().startswith("DONE")
    return c, {"config": cfg, "provenance": prov, "probe_accept": probe.get("accept")}


def assemble(ctx, fam):
    arm = ctx.arms[fam]
    out = ctx.cv_dir(fam)
    if Q.ok_json(out / "coverage.json"):
        cov = Q.read_json(out / "coverage.json")
        if Q.sha256(out / "scores.parquet") == cov.get("scores_sha256"):
            print(f"{fam} {arm}: assembled run present and passed ({cov['scores_sha256'][:16]})", flush=True)
            return True
        raise SystemExit(f"{out}: passed coverage record but scores.parquet changed")
    fdef = Q.FAMILIES[fam]
    if Q.sha256(fdef["prod"] / "scores.parquet") != fdef["prod_sha"]:
        raise SystemExit(f"the production {fam} archive changed")
    out.mkdir(parents=True, exist_ok=True)
    src = Q.fold_sources(fam, arm)
    m1q = pd.read_parquet(Q.ROOT / Q.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_of = pd.Series(m1q.fold.to_numpy(), index=m1q.qidx.to_numpy())
    arch = pd.read_parquet(fdef["prod"] / "scores.parquet")
    arch_fold = fold_of.reindex(arch.qidx.to_numpy()).to_numpy()
    if np.isnan(arch_fold.astype(float)).any():
        raise SystemExit("archive rows without a fold")
    parts, cov, configs, models = [], {}, {}, {}
    archive_frame = None
    for f in range(5):
        s = src[f]
        rec = {"scores": str(s["scores"]), "kind": s["kind"], "model": s["model"]}
        if s["model"] is None:
            rec["pass"] = False
            rec["problem"] = "no provenance.json (fold not scored yet?)"
            cov[str(f)] = rec
            print(f"fold {f}: {rec['problem']} -> FAIL", flush=True)
            continue
        checks, cfg = provenance_checks(fam, arm, f, s)
        rec["checks"] = checks
        configs[str(f)] = cfg
        models[str(f)] = s["model"]
        if s["kind"] == "archive":
            new = arch[arch_fold == f]
        elif s["kind"] == "standin_archive":
            if archive_frame is None:
                archive_frame = pd.read_parquet(s["scores"])
                archive_fold = fold_of.reindex(archive_frame.qidx.to_numpy()).to_numpy()
            new = archive_frame[archive_fold == f]
        else:
            new = pd.read_parquet(s["scores"])
        rec["scores_sha256"] = Q.sha256(s["scores"])
        st = arch[arch_fold == f]
        kn, ks = key(new.qidx, new.source, new.id), key(st.qidx, st.source, st.id)
        pos = pd.Index(kn).get_indexer(ks)
        rec.update({"rows_new": int(len(new)), "rows_archived": int(len(st)), "missing_in_new": int((pos < 0).sum()),
                    "extra_in_new": int((~pd.Index(kn).isin(ks)).sum()), "duplicated_new": int(pd.Index(kn).duplicated().sum()),
                    "new_rows_outside_fold": int((fold_of.reindex(new.qidx.to_numpy()).to_numpy() != f).sum())})
        ok = pos >= 0
        x, y = new.fwd_ll.to_numpy()[pos[ok]], st.fwd_ll.to_numpy()[ok]
        cx, cy = new.fwd_cos.to_numpy()[pos[ok]], st.fwd_cos.to_numpy()[ok]
        rec.update({"nan_ll": int(np.isnan(x).sum()), "neginf_ll": int(np.isneginf(x).sum()), "posinf_ll": int(np.isposinf(new.fwd_ll.to_numpy()).sum()),
                    "nan_cos": int(np.isnan(cx).sum()), "nan_ll_archived": int(np.isnan(y).sum()),
                    "neginf_ll_archived": int(np.isneginf(y).sum()), "nan_cos_archived": int(np.isnan(cy).sum()),
                    "nan_ll_positions_equal": bool(np.array_equal(np.isnan(x), np.isnan(y))),
                    "neginf_ll_positions_equal": bool(np.array_equal(np.isneginf(x), np.isneginf(y))),
                    "nan_cos_positions_equal": bool(np.array_equal(np.isnan(cx), np.isnan(cy))),
                    "rows_by_source": {str(v): int((new.source == v).sum()) for v in (0, 1, 2)}, "bases": int(new.qidx.nunique()),
                    "dtypes": {c: str(new[c].dtype) for c in COLS}})
        rec["pass"] = bool(all(checks.values()) and rec["missing_in_new"] == 0 and rec["extra_in_new"] == 0 and rec["duplicated_new"] == 0
                           and rec["new_rows_outside_fold"] == 0 and rec["posinf_ll"] == 0 and rec["nan_ll_positions_equal"]
                           and rec["neginf_ll_positions_equal"] and rec["nan_cos_positions_equal"] and rec["dtypes"] == DTYPES)
        cov[str(f)] = rec
        bad = [n for n, v in checks.items() if not v]
        print(f"fold {f}: {rec['rows_new']:,} rows (archive {rec['rows_archived']:,}), missing {rec['missing_in_new']}, extra "
              f"{rec['extra_in_new']}, dup {rec['duplicated_new']}, -inf ll {rec['neginf_ll']} (archive {rec['neginf_ll_archived']}), "
              f"positions equal {rec['nan_ll_positions_equal'] and rec['neginf_ll_positions_equal'] and rec['nan_cos_positions_equal']}, "
              f"lineage {'ok' if not bad else 'FAIL ' + ','.join(bad)} -> {'PASS' if rec['pass'] else 'FAIL'}", flush=True)
        parts.append(new[COLS])
    ok_all = len(parts) == 5 and all(r["pass"] for r in cov.values())
    rec_all = {"family": fam, "arm": arm, "tag": ctx.tag, "registration_prefix_sha256": Q.REG_PREFIX_SHA,
               "code_sha256": {"s6_assemble.py": Q.sha256(__file__), "g6c.py": Q.sha256(Q.HERE / "g6c.py")},
               "archive": str(fdef["prod"] / "scores.parquet"), "archive_sha256": fdef["prod_sha"], "folds": cov, "pass": bool(ok_all)}
    if ok_all:
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(out / "scores.parquet.tmp", index=False)
        os.replace(out / "scores.parquet.tmp", out / "scores.parquet")
        rec_all["scores_sha256"] = Q.sha256(out / "scores.parquet")
        rec_all["rows"] = int(len(scores))
        # equivalence (report; the equiv tag gates it in s6_inputs / the appendix)
        if arm == "L24":
            rec_all["equivalence"] = {"l24_archive_sha256": Q.L24_ARCH_SHA, "byte_identical": rec_all["scores_sha256"] == Q.L24_ARCH_SHA}
        elif arm == "PROD":
            a = scores.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
            b = arch.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
            same_keys = len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in ("qidx", "source", "id"))
            bits = same_keys and all(np.array_equal(a[c].to_numpy().view(np.uint32), b[c].to_numpy().view(np.uint32)) for c in ("fwd_ll", "fwd_cos"))
            rec_all["equivalence"] = {"rows": [int(len(a)), int(len(b))], "keys_equal": bool(same_keys), "values_bit_identical": bool(bits)}
            del a, b
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=Q.HERE).stdout.strip()  # noqa: E731
        config = {"models": models, "pubchem_run": Q.PCX, "generated_run": str(Q.ROOT / Q.GEN), "folds": "", "sample_queries": 0,
                  "shuffle_spectra": False, "generated_queries": False, "m1_run": Q.M1, "max_queries": 0, "base": "",
                  "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                  "made_by": "scripts/probes/sg6/s6_assemble.py (branch sg6; the per-fold scores of the family's arm, assembled as "
                             "GNN768-ADD's s2_assemble.py / FFADD's s2_ffl_cv.py did)",
                  "what": f"{fam} family, arm {arm}: CV scores of every CV candidate row of {Q.rel(fdef['prod'])} (same rows)",
                  "family": fam, "arm": arm,
                  "weights_sha256": {f: (Q.sha256(Q.absolute(m) / "best.pt") if (Q.absolute(m) / "best.pt").is_file() else None) for f, m in models.items()},
                  "per_fold_score_config": configs, "scores_sha256": rec_all["scores_sha256"], "rows": rec_all["rows"],
                  "assembled_minutes": round((time.monotonic() - T0) / 60, 2)}
        Q.write_json(out / "config.json", config)
    Q.write_json(out / "coverage.json", rec_all)
    print(f"{fam} {arm}: COVERAGE {'PASS' if ok_all else 'FAIL'}" + (f"; equivalence {rec_all.get('equivalence')}" if "equivalence" in rec_all else ""),
          flush=True)
    return ok_all


def assembled_ok(ctx, fam):
    out = ctx.cv_dir(fam)
    return bool(Q.ok_json(out / "coverage.json") and Q.sha256(out / "scores.parquet") == Q.read_json(out / "coverage.json")["scores_sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mlp")
    ap.add_argument("--gnn")
    ap.add_argument("--family", choices=["mlp", "gnn"])
    args = ap.parse_args()
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    ctx = Q.Ctx(args.tag, args.mlp, args.gnn)
    ctx.arms_record()
    fams = [args.family] if args.family else ctx.replaced()
    ok = True
    for fam in fams:
        if ctx.arms[fam] is None:
            raise SystemExit(f"{fam}: no arm given")
        ok = assemble(ctx, fam) and ok
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
