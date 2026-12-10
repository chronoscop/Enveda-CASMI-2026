#!/usr/bin/env python
"""KAT-Mmask for the XENC-M submission (TUNE registration R22-f, N4-4; R22 supplement 10 condition 2): on the five external batches, the
CV's N2 mirror rule (x2_pins.py, supplement 7 N2: library view | restored A_x answer | official key in K_train of the CV library asset
and not the instance's answer key; external molecules: no answer is read, no A_x, the submission's library view = the training library,
inside K_train) gives the same mask as
  (a) the XENC-M overlay's K_train (runs/probes/xenc/m/deploy/overlay/k_train.txt; key set = the CV library asset's K_train, file = P2's),
  (b) the external pins the research used (p2/ext_export/base/pins_f<b>; the research data unit's MD.pinned is built from them), and
  (c) the pins the submission code itself applied in the level-1 replay (replay_xm.py: XencRun's official key in K_train; rows_f<b>.parquet,
      keyed by (qidx, the dump's pool_id)).
No answer, no X statistic.

    .venv/bin/python -I -B kat_mmask_m.py --overlay DIR --replay DIR --out FILE
"""
import argparse
import json
from pathlib import Path
import sys
import time

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))
P2_CODE = Path("/root/wt-xenc/scripts/probes/xenc/p2")
for p in (P2_CODE, P2_CODE.parent):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from casmi.submission import xenc as X  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
EXT = ROOT / "runs/probes/xenc/p2/ext_export"
P2_OVERLAY_KT = ROOT / "runs/probes/xenc/p2/deploy/overlay/k_train.txt"
BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import x2c
    x2c.check_p1_files()
    import x2_pins as XP2
    st = XP2.assets()
    kcv, krec = XP2.k_train_keys(st)
    kt_path = Path(args.overlay) / "k_train.txt"
    ksub = set(kt_path.read_text().split())
    spec = json.loads((Path(args.overlay) / X.SPEC_FILE).read_text())
    rec = {"cv_rule": XP2.RULE, "K_train (CV library asset)": {"n": krec["unique_keys"], "sha256 (with trailing newline)": krec["sha256_same_with_trailing_newline"]},
           "K_train (XENC-M overlay)": {"n": len(ksub), "sha256_file": X.file_sha256(kt_path), "spec": spec["k_train"]},
           "key sets equal (CV asset = XENC-M overlay)": kcv == ksub,
           "XENC-M overlay K_train file = P2 overlay's (bytes)": X.file_sha256(kt_path) == X.file_sha256(P2_OVERLAY_KT), "batches": {}}
    rec["CV asset sha256 = XENC-M overlay file sha256"] = krec["sha256_same_with_trailing_newline"] == X.file_sha256(kt_path) == spec["k_train"]["sha256"]
    ok = (rec["key sets equal (CV asset = XENC-M overlay)"] and rec["XENC-M overlay K_train file = P2 overlay's (bytes)"]
          and rec["CV asset sha256 = XENC-M overlay file sha256"])
    for b in range(5):
        pins = pd.read_parquet(EXT / "base" / f"pins_f{b}.parquet", columns=["qidx", "pos", "pinned", "official_key"])
        names = pd.read_parquet(EXT / "base" / f"names_f{b}.parquet", columns=["qidx", "pos", "id"])
        if not (np.array_equal(pins.qidx, names.qidx) and np.array_equal(pins.pos, names.pos)):
            raise SystemExit(f"batch {b}: pins / names not aligned")
        key = pins.official_key.astype(str).to_numpy(object)
        cv_mask = np.fromiter((k in kcv for k in key), bool, len(key))          # library view (inside K_train) | no A_x | K_train, no answer
        sub_mask = np.fromiter((k in ksub for k in key), bool, len(key))
        rows = pd.read_parquet(Path(args.replay) / f"rows_f{b}.parquet", columns=["qidx", "pool_id_dump", "pinned", "official_key", "pos_w"])
        m = names.assign(cv=cv_mask).merge(rows, left_on=["qidx", "id"], right_on=["qidx", "pool_id_dump"], how="left", validate="one_to_one")
        r = {"name": BATCHES[b], "rows": int(len(key)), "pinned (CV rule)": int(cv_mask.sum()),
             "CV rule = XENC-M K_train": bool(np.array_equal(cv_mask, sub_mask)),
             "CV rule = external pins (pins_f)": bool(np.array_equal(cv_mask, pins.pinned.to_numpy(bool))),
             "every row in the replay": bool(m.pinned.notna().all()),
             "CV rule = the submission's pins in the level-1 replay": bool(m.pinned.notna().all() and np.array_equal(m.cv.to_numpy(bool), m.pinned.to_numpy(bool))),
             "replay W positions = names' positions": bool(m.pinned.notna().all() and np.array_equal(m.pos.to_numpy(), m.pos_w.to_numpy()))}
        r["pass"] = bool(all(v for k, v in r.items() if isinstance(v, bool)))
        ok = ok and r["pass"]
        rec["batches"][b] = r
        print(json.dumps(r), flush=True)
    rec["pass"] = bool(ok)
    rec["script_sha256"] = X.file_sha256(__file__)
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    print("KAT-Mmask", "PASS" if ok else "FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
