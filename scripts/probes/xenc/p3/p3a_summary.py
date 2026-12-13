#!/usr/bin/env python
"""XENC P3a: one X-free summary of the P3a records (training, self-checks, KAT / dry runs, equivalence gates) and the sha256 manifests of
the code and outputs (for the handback and the registration supplement). Reads records only; computes no statistic of X.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_summary.py
Writes runs/probes/xenc/p3/t1r/{p3a_summary.json, code_p3a.sha256, outputs_p3a.sha256}.
"""
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3ac  # noqa: E402
import x2c  # noqa: E402


def rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    out = p3ac.OUT
    M = p3ac.MODELS
    runs = {}
    for k in p3ac.FOLDS:
        names = [f"f{k}_s{s}" for s in (0, 1, 2)]
        if k in (0, 1) or (M / f"f{k}_s0_shufflelabels").is_dir():      # shuffled-label checks: folds 0, 1 (main-session ruling)
            names.append(f"f{k}_s0_shufflelabels")
        for name in names:
            d = rj(M / name / "DONE.json")
            if d is None:
                runs[name] = None
                continue
            h = d["history"]
            runs[name] = {"model_sha256": d["model_sha256"], "model_sha256_now": x2c.sha256(M / name / "model.pt"), "selected_epoch": d["selected_epoch"],
                          "selected_dev": d["selected_dev"], "epoch0_dev": h[0]["dev"], "last_dev": h[-1]["dev"], "alpha0": d["alpha0"],
                          "alpha_selected": d["alpha_selected"], "selfcheck_a": d["selfcheck"]["pass"], "selfcheck_a_abs_diff": d["selfcheck"]["abs_diff"],
                          "selfcheck_b": d.get("selfcheck_b_shuffled_labels"), "roundtrip": d["roundtrip"], "train_lists": d["train_lists"],
                          "dev_lists": d["dev_lists"], "population": d["population"], "resumed_after_epoch": d.get("resumed_after_epoch"),
                          "minutes_this_process": d["minutes_this_process"], "gpu_max_memory_allocated_gb": d.get("gpu_max_memory_allocated_gb"),
                          "code_unchanged_since_start": d["code_unchanged_since_start"], "finished_utc": d["finished_utc"],
                          "dev_paired_selected_vs_epoch0": d["dev_paired_selected_vs_epoch0"]}
    rec = {"runs": runs, "tables": rj(M / "tables.json"), "train_record": rj(M / "train_record.json"), "TRAIN_DONE": (M / "TRAIN_DONE").is_file(),
           "TRAIN_EXIT": (M / "TRAIN_EXIT").read_text().strip() if (M / "TRAIN_EXIT").is_file() else None}
    rec["dry"] = {}
    for d in sorted(p3ac.DRY.glob("standin_*")):
        r = rj(d / "ranks.json")
        rec["dry"][d.name] = r if r is not None else {f"ranks_f{k}.json": (rj(d / f"ranks_f{k}.json") or {}).get("pass") for k in p3ac.FOLDS}
    rec["ext_gate"] = rj(out / "ext_gate" / "gate.json")
    rec["ext_lists_gate"] = {k: v for k, v in (rj(out / "ext_lists_gate" / "gate.json") or {}).items() if k in ("pass", "W_pass", "script_sha256", "made_utc")}
    rec["ext"] = {"research": rj(out / "ext" / "research.json"), "lists": rj(out / "ext" / "lists.json")}
    rec["test_train_done"] = (rj(out / "test_train_done.json") or {}).get("pass")
    rec["read_x_dry"] = {}
    for kind in ("s5", "sg"):
        r = rj(out / "read_x" / "dry" / kind / "out" / "read.json")
        rec["read_x_dry"][kind] = None if r is None else {"dry_pass": r.get("dry_pass"), "x_blocks_dry_pass": (r.get("read_x") or {}).get("dry_x_pass"),
                                                          "kat_worlds": ((r.get("read_x") or {}).get("kat_worlds_N8") or {}).get("pass"),
                                                          "p3a_roles": (r.get("p3a") or {}).get("roles")}
    rec["views"] = rj(out / "read_x" / "views.json")
    rec["smoke_resume_check"] = rj(out / "smoke_resume_check.json")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(out / "p3a_summary.json", rec)
    code = {**{f"scripts/probes/xenc/p3/{p.name}": p for p in sorted(HERE.glob("p3a*")) + [HERE / "p3ac.py"]},
            **{f"scripts/probes/xenc/{n}": x2c.XENC / n for n in ("xenc_t1r.py", "xenc_train.py", "xenc_feats.py", "xc.py", "xenc_pins.py", "xenc_export.py")},
            **{f"scripts/probes/xenc/p2/{n}": p3ac.P2_CODE / n for n in ("x2c.py", "x2_train.py", "x2_ranks.py", "x2_ext_rerank.py", "read_x.py")}}
    (out / "code_p3a.sha256").write_text("".join(f"{x2c.sha256(p)}  {n}\n" for n, p in code.items() if p.is_file()))
    files = [p for p in sorted(M.glob("f*/model.pt")) + sorted(M.glob("f*/DONE.json")) + [M / "tables.json", M / "train_record.json", M / "TRAIN_DONE"]
             + sorted(p3ac.DRY.glob("standin_*/ranks*.json")) + sorted(p3ac.DRY.glob("standin_*/ranks_*.parquet"))
             + sorted((out / "ext_gate").glob("**/*.json")) + sorted((out / "ext_gate").glob("**/*.parquet"))
             + sorted((out / "read_x").glob("**/*.json")) + sorted((out / "ext_lists_gate").glob("*.json"))
             + sorted((out / "ext").glob("*.json")) + sorted((out / "ext").glob("*.parquet"))
             + [out / "smoke_resume_check.json", out / "test_train_done.json", out / "p3a_summary.json"] if p.is_file()]
    (out / "outputs_p3a.sha256").write_text("".join(f"{x2c.sha256(p)}  {p.relative_to(x2c.ROOT)}\n" for p in files))
    print(json.dumps({"runs_done": sum(v is not None for v in runs.values()), "TRAIN_DONE": rec["TRAIN_DONE"],
                      "dry": {n: (v.get("pass") if isinstance(v, dict) and "pass" in v else v) for n, v in rec["dry"].items()},
                      "ext_gate": (rec["ext_gate"] or {}).get("pass"), "read_x_dry": rec["read_x_dry"]}, default=str)[:3000])


if __name__ == "__main__":
    main()
