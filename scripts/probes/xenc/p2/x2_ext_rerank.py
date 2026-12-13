#!/usr/bin/env python
"""XENC P2 deploy side, the research half of the equivalence gate (R20 supplement 7, task 2 of the deploy-side implementer): X's
re-ordering of the external molecules' lists by P1's research code, unchanged: xenc_feats.FoldInputs on the external export
(x2_ext_export.py: export/f<b>, base/names_f<b> / pins_f<b>), xenc_train.load_model / predict_rows (CPU, float32, eval mode: the
model's logit alpha a_c + e_c per row), the logits of the given matchers averaged (R20 supplement 5's final matcher when given the 15
fold matchers; P1's s0r_seed0 as the wiring stand-in), xenc_train.reorder_positions (pinned rows fixed). Output per batch: one row per
list row (batch, qidx, pool_id, pos_w, pos_x, pinned, a, s, e). No answer is read (the export's names carry is_answer = False); no RR,
no statistic of X.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_ext_rerank.py --models runs/probes/xenc/p1/models/s0r_seed0/model.pt \
        --out runs/probes/xenc/p2/deploy/equiv_standin/research
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXT_ROOT = xc.ROOT / "runs/probes/xenc/p2/ext_export"


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated model.pt paths (their logits are averaged)")
    ap.add_argument("--export-root", default=str(EXT_ROOT))
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    root = Path(args.export_root)
    x2c.point_p1_at(root)                      # FoldInputs reads xc.OUT / "base" (names / pins) when no base_dir is given
    import xenc_feats as XF
    import xenc_train as XT
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    models = []
    for p in args.models.split(","):
        m, norm, ck = XT.load_model(p, dev)
        models.append((m, norm, {"path": p, "sha256": xc.sha256(p), "alpha": ck.get("alpha"), "seed": ck.get("seed"), "fold_k": ck.get("fold_k")}))
    rec = {"models": [x[2] for x in models], "export_root": str(root), "batches": {}, "script_sha256": xc.sha256(__file__),
           "p1_files_sha256": {f: xc.sha256(x2c.XENC / f) for f in ("xenc_feats.py", "xenc_train.py", "xc.py")}}
    XT.dev_flags = lambda k, q: np.zeros(len(q), bool)          # external lists: no nested dev (never trained here)
    for b in [int(x) for x in args.batches.split(",") if x != ""]:
        t0 = time.monotonic()
        D = XT.Data([b], root / "export", build_tokens=True, w_hot=None, log=xc.log)
        lists = np.arange(D.n)
        logits, es = [], []
        for m, norm, _ in models:
            lo, e = XT.predict_rows(m, norm, D, lists, dev)
            logits.append(lo)
            es.append(e)
        s = np.mean(logits, axis=0)
        new = XT.reorder_positions(s, D.rows["inst"], D.rows["pos"], D.rows["pinned"])
        names = pd.read_parquet(root / "base" / f"names_f{b}.parquet", columns=["qidx", "id", "pos", "a"])
        if not (np.array_equal(names.pos.to_numpy(), D.rows["pos"]) and np.array_equal(names.a.to_numpy(), D.rows["a"])):
            raise SystemExit(f"batch {b}: FoldInputs rows are not names_f{b}'s")
        moved_pinned = int((new[D.rows["pinned"]] != D.rows["pos"][D.rows["pinned"]]).sum())
        frame = pd.DataFrame({"batch": b, "qidx": names.qidx.to_numpy(np.int64), "pool_id": names.id.to_numpy(np.int64),
                              "pos_w": D.rows["pos"].astype(np.int16), "pos_x": new.astype(np.int16), "pinned": D.rows["pinned"],
                              "a": D.rows["a"], "s": s, "e": np.mean(es, axis=0)})
        frame.to_parquet(out / f"rows_f{b}.parquet", index=False)
        rec["batches"][b] = {"lists": int(D.n), "rows": int(len(frame)), "pinned_rows": int(D.rows["pinned"].sum()), "pinned_moved": moved_pinned,
                             "rows_moved": int((frame.pos_x != frame.pos_w).sum()), "lists_changed": int(frame.groupby("qidx").apply(lambda g: (g.pos_x != g.pos_w).any()).sum()),
                             "seconds": round(time.monotonic() - t0, 1), "file_sha256": xc.sha256(out / f"rows_f{b}.parquet")}
        xc.log(f"batch {b}: {rec['batches'][b]}")
        if moved_pinned:
            raise SystemExit(f"batch {b}: pinned rows moved")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(out / "research.json", rec)


if __name__ == "__main__":
    main()
