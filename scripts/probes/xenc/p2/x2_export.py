#!/usr/bin/env python
"""XENC P2 increments (R20 supplement 5 item 2; design_p2.md 2.3): P1's exporter scripts/probes/xenc/xenc_export.py (sha256 8d93a348...,
imported unchanged; R20-b's scoring: fold k's base queries by fold k's five forward models only, ForwardScorer / FragForwardScorer
defaults, float32, the GPU convention per block) run on the P2 triples missing from P1's export:
  --part inc      p2/inc/base/triples_f<k>.parquet (pool / PubChem / production-generation keys)  -> p2/inc/export/f<k>
  --part inc_res  p2/inc_res/base/triples_f<k>.parquet (C_strict residual generated rows, res_low gen_id written as source 2)
                  with xc.GEN := runs/probes/c_strict/work/batch/res_low (the structures the C_strict residual score runs scored)
                  -> p2/inc_res/export/f<k>
  --part sh_inc   placebo (five-fold shuffled-spectra control, R20 supplement 7 / design_p2 3.2-6): every P2 triple of the main and cs
                  lists with a pool / PubChem / production-generation key (p2/sh_inc/base/triples_f<k>.parquet, x2_placebo.py plan)
                  -> p2/sh_inc/export/f<k>; prep must carry --shuffle-spectra (--donor-rule pairlab, P1's L-e rule: PAIRLAB's
                  placebo of the base instance, observed peaks only, real precursor / adduct / condition)
  --part sh_res   the same for the C_strict residual generated rows (res_low ids as source 2, xc.GEN := res_low) -> p2/sh_res/export/f<k>
The exporter's own stage names and options pass through (prep / score / kat3 / all; --fold, --device, --workers, --block, ...). Its kat3
compares with the main CV archives: valid for --part inc only (x2_kat3.py checks the merged export, residual rows included); the placebo
parts are merged by x2_merge.py --sources placebo and checked by x2_placebo.py check (placebo_check against the merged real export).

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_export.py --part inc prep --fold 0,1,2,3,4
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_export.py --part inc score --fold 0 --device cuda --workers 10
"""
import os
import sys

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "2")
sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402


def main():
    argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] != "--part" or argv[1] not in ("inc", "inc_res", "sh_inc", "sh_res"):
        raise SystemExit("usage: x2_export.py --part inc|inc_res|sh_inc|sh_res <xenc_export.py arguments>")
    part, rest = argv[1], argv[2:]
    x2c.check_p1_files()
    import xc
    root = {"inc": x2c.INC, "inc_res": x2c.INC_RES, "sh_inc": x2c.SH_INC, "sh_res": x2c.SH_RES}[part]
    x2c.point_p1_at(root)
    if part in ("inc_res", "sh_res"):
        xc.GEN = x2c.RES_LOW
    if rest and rest[0] == "kat3" and part != "inc":
        raise SystemExit(f"--part {part}: the exporter's kat3 compares with the main archives; use x2_kat3.py on the merged export")
    if part.startswith("sh_"):
        if rest and rest[0] in ("all", "placebo_check"):
            raise SystemExit(f"--part {part}: run prep and score; the placebo check runs on the merged export (x2_placebo.py check)")
        if rest and rest[0] == "prep" and ("--shuffle-spectra" not in rest or any(a.startswith("--donor-rule") and a != "--donor-rule" for a in rest)
                                           or ("--donor-rule" in rest and rest[rest.index("--donor-rule") + 1] != "pairlab")):
            raise SystemExit(f"--part {part} prep: --shuffle-spectra with the pairlab donor rule (P1's L-e rule) is required")
    elif "--shuffle-spectra" in rest:
        raise SystemExit(f"--part {part}: the real increments are never shuffled")
    import xenc_export as XE
    if Path(XE.__file__).resolve() != (x2c.XENC / "xenc_export.py").resolve():
        raise SystemExit(f"imported another xenc_export: {XE.__file__}")
    if "--out" not in rest:
        rest = rest + ["--out", str(root / "export")]
    sys.argv = ["xenc_export.py"] + rest
    xc.log(f"x2_export part {part}: xc.OUT {xc.OUT}, xc.GEN {xc.GEN}; argv {sys.argv[1:]}")
    XE.main()


if __name__ == "__main__":
    main()
