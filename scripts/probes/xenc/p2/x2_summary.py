#!/usr/bin/env python
"""XENC P2 CV side: one record of every known answer / gate before the reading (X-free: it only reads the records the other scripts
wrote) and the sha256 manifests of the code and the outputs the registration needs.

  runs/probes/xenc/p2/cv_side_summary.json     every record's pass flag and key numbers
  runs/probes/xenc/p2/code_p2_cv.sha256        the CV-side P2 code (p2/*.py, the chain) and the P1 modules it imports
  runs/probes/xenc/p2/outputs_p2_cv.sha256     W's rebuild, lists, pins, exports' records, the 15 matchers (+ 5 self-check runs), the placebo
                                               export's records, the stand-in tables, the dry-run and oracle records

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_summary.py
"""
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

P2 = x2c.P2


def rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def flag(p, *keys):
    r = rj(p)
    if r is None:
        return None
    for k in keys:
        r = r.get(k) if isinstance(r, dict) else None
    return r


def main():
    s = {}
    s["KAT-W (w/kat_w.json)"] = {"pass": flag(P2 / "w/kat_w.json", "pass"),
                                 "KAT_W": {p: v["KAT_W"] for p, v in (flag(P2 / "w/kat_w.json", "KAT_W") or {}).items()}}
    s["KAT-2' (base/base.json)"] = {"pass": flag(P2 / "base/base.json", "pass"), "main_totals": flag(P2 / "base/base.json", "main_totals"),
                                    "cs_totals": flag(P2 / "base/base.json", "cs_totals"), "vs_P1": flag(P2 / "base/base.json", "vs_P1_main_totals"),
                                    "increments": flag(P2 / "base/base.json", "increment_totals")}
    pm, pc = rj(P2 / "base/pins.json") or {}, rj(P2 / "base_cs/pins.json") or {}
    s["pins, supplement 7 (base/pins.json, base_cs/pins.json)"] = {
        "main_pass": pm.get("pass"), "cs_pass": pc.get("pass"), "main_rule": pm.get("rule"), "main_KAT": pm.get("KAT_U7_pass"),
        "cs_KAT": pc.get("KAT_U_cs"), "K_train": pm.get("k_train"),
        "rows (main): total, pinned, pinned under the supplement-1/3 rule, newly pinned": [pm.get("rows_total"), pm.get("rows_pinned_total"),
                                                                                           pm.get("rows_pinned_p1rule_total"), pm.get("rows_newly_pinned_total")],
        "rows (cs): total, pinned, pinned under the supplement-1/3 rule": [pc.get("rows_total"), pc.get("rows_pinned_total"), pc.get("rows_pinned_p1rule_total")]}
    s["KAT-3' (export/f<k>/kat3.json)"] = {k: flag(P2 / f"export/f{k}/kat3.json", "pass") for k in x2c.FOLDS}
    tr = rj(P2 / "models/train_record.json") or {}
    s["matchers (models/train_record.json, TRAIN_DONE)"] = {"pass": tr.get("pass"), "TRAIN_DONE": (P2 / "models/TRAIN_DONE").is_file(),
                                                            "selfcheck_a": tr.get("selfcheck_a"), "selfcheck_b": tr.get("selfcheck_b"),
                                                            "models": {n: {k: v.get(k) for k in ("model_sha256", "selected_epoch", "alpha", "train_folds", "device")}
                                                                       for n, v in (tr.get("models") or {}).items()}}
    s["placebo export (export_sh/placebo.json, PLACEBO_DONE)"] = {"pass": flag(P2 / "export_sh/placebo.json", "pass"),
                                                                  "PLACEBO_DONE": (P2 / "export_sh/PLACEBO_DONE").is_file(),
                                                                  "folds": {k: {x: flag(P2 / f"export_sh/f{k}/placebo_s5.json", x)
                                                                                for x in ("pass", "spectra", "spectra_peak_row_equal_lib_row",
                                                                                          "bases_donor_equal_own", "list_triples_missing_from_placebo_export")}
                                                                            for k in x2c.FOLDS}}
    for name in ("standin_zero_sh", "standin_random_sh"):
        r = rj(P2 / f"dry/{name}/ranks.json") or {}
        s[f"stand-in tables dry/{name}"] = {k: r.get(k) for k in ("mode", "pass", "KAT_W", "KAT_U", "KAT_U_placebo", "KAT_seen", "KAT_e0", "placebo")}
    for kind in ("s5", "sg"):
        r = rj(P2 / f"read_x/dry/{kind}/out/read.json") or {}
        rx = r.get("read_x") or {}
        s[f"formal dry run {kind} (read_x/dry/{kind}/out/read.json)"] = {
            "read_s7 dry_pass": r.get("dry_pass"), "read_s7 known answer": (r.get("known_answer_test") or {}).get("pass"),
            "read_s7 reference check (D4, D5)": (r.get("reference_check") or {}).get("pass"), "read_x dry_x_pass": rx.get("dry_x_pass"),
            "read_x sha256": rx.get("sha256"), "world known answers (N8)": (rx.get("kat_worlds_N8") or {}).get("pass"),
            "sg reference": (rx.get("sg_reference (X - W = -D of W's reading)") or {}).get("max_abs_diff"),
            "nonzero (s5)": rx.get("dry_x_nonzero")}
    oc = rj(P2 / "read_x/oracle/oracle_check.json") or {}
    s["N1-U oracle (read_x/oracle/oracle_check.json)"] = {"pass": oc.get("pass"), "max_abs_diff": oc.get("max_abs_diff"),
                                                         "d_cv": (oc.get("independent") or {}).get("d_cv L1")}
    s["read markers (must not exist before the reading)"] = {"p2/read/read.started": (P2 / "read/read.started").is_file()}
    s["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(P2 / "cv_side_summary.json", s)
    here = Path(__file__).resolve().parent
    code = sorted(here.glob("x2_*.py")) + [here / "x2c.py", here / "read_x.py", here / "build_x.py", here / "p2_chain7.sh", here / "p2_chain7b.sh", here / "readx_dry7.sh", here / "w_build.sh"]
    code = [p for p in code if p.name not in ("x2_ext_export.py", "x2_ext_rerank.py")]                 # the deploy side's
    code += [x2c.XENC / f for f in ("xc.py", "xenc_base.py", "xenc_detail.py", "xenc_export.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py",
                                    "pins.sha256")]
    (P2 / "code_p2_cv.sha256").write_text("".join(f"{x2c.sha256(p)}  {p}\n" for p in code))
    outs = []
    for pat in ("w/*.json", "w/*_f[0-4].parquet", "base/*.json", "base/*.parquet", "base/p1rule/*", "base_cs/*.json", "base_cs/*.parquet",
                "base_cs/p1rule/*", "export/f[0-4]/*.json", "export/f[0-4]/*.parquet", "models/*/DONE.json", "models/*/model.pt",
                "models/train_record.json", "models/tables.json", "export_sh/*.json", "export_sh/f[0-4]/*.json", "export_sh/f[0-4]/*.parquet",
                "sh_plan.json", "dry/standin_zero_sh/*", "dry/standin_random_sh/*", "dry/oracle_u/*", "read_x/dry/*/out/read.json",
                "read_x/oracle/*.json", "read_x/views.json", "read_x/wread.json"):
        outs += sorted(p for p in P2.glob(pat) if p.is_file())
    (P2 / "outputs_p2_cv.sha256").write_text("".join(f"{x2c.sha256(p)}  {p.relative_to(x2c.ROOT)}\n" for p in outs))
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) and "pass" in v else "see record") for k, v in s.items() if k != "made_utc"}, indent=1))


if __name__ == "__main__":
    main()
