"""MFG1: the five g1 ranker columns of fold k on fold k's dump rows (runs/repro_x17c/base_f<k>/inputs.parquet), in the dump's order.

Each dump row's (qidx_base, source, id) comes from the HOT0 template (runs/m3_20261025T063530Z/oof.parquet, fold k rows: the same
order as the dump, checked by qidx and is_answer); its g1 score from fold k's scores.parquet (mf_score.py: keyed (qidx = base query,
source, id); fold k's g1 model). The columns are casmi.ranker.features.add_forward_features (the gfwd / ffwd function) with prefix
mfg1 over the dump's qidx (view instance), pubchem and generated: mfg1_ll (the score), mfg1_gap, mfg1_rank, mfg1_gap_src, mfg1_rank_src;
mfg1_cos (= mfg1_ll bit for bit) is not written. Missing scores stay NaN.

    PYTHONPATH=<repo>/src python g1_features.py --fold k --scores <scores.parquet> --out <feats>/g1_f<k>.parquet
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.ranker.features import add_forward_features

R = Path("/root/Enveda-CASMI-2026")
HOT0 = R / "runs" / "m3_20261025T063530Z"
G1_FAMILY = ["mfg1_ll", "mfg1_gap", "mfg1_rank", "mfg1_gap_src", "mfg1_rank_src"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    k = a.fold
    tmpl = pq.read_table(HOT0 / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"], filters=[("fold", "==", k)]).to_pandas()
    dump = pq.read_table(R / "runs" / "repro_x17c" / f"base_f{k}" / "inputs.parquet", columns=["qidx", "is_answer", "fold", "pubchem", "generated"]).to_pandas()
    if len(tmpl) != len(dump) or not np.array_equal(tmpl.qidx.to_numpy(), dump.qidx.to_numpy()) \
            or not np.array_equal(tmpl.is_answer.to_numpy(bool), dump.is_answer.to_numpy(bool)) or not (dump.fold == k).all():
        raise SystemExit(f"fold {k}: the template rows differ from the dump's")
    src = np.where(dump.pubchem.to_numpy() > 0, 1, 0) + np.where(dump.generated.to_numpy() > 0, 2, 0)
    if not np.array_equal(src, tmpl.source.to_numpy()):
        raise SystemExit(f"fold {k}: the template's source differs from the dump's pubchem / generated")
    sc = pd.read_parquet(a.scores)
    cfg = json.loads((Path(a.scores).parent / "config.json").read_text())
    if cfg.get("shuffle_spectra") or (cfg.get("fold", 0) != k):
        raise SystemExit(f"{a.scores}: not the real arm of fold {k} ({cfg})")
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    pos = pd.Index(key(sc.qidx, sc.source, sc.id)).get_indexer(key(tmpl.qidx_base, tmpl.source, tmpl.id))
    found = pos >= 0
    if not found.all():
        raise SystemExit(f"fold {k}: {int((~found).sum()):,} dump rows have no g1 score row")
    g = sc.fwd_ll.to_numpy(np.float64)[pos]
    f = pd.DataFrame({"qidx": dump.qidx.to_numpy(), "pubchem": dump.pubchem.to_numpy(), "generated": dump.generated.to_numpy()})
    add_forward_features(f, g, g, "mfg1")
    if not np.array_equal(f.mfg1_ll.to_numpy(), f.mfg1_cos.to_numpy(), equal_nan=True):
        raise SystemExit("mfg1_cos differs from mfg1_ll")
    out = pd.DataFrame({"qidx": dump.qidx.to_numpy(), "is_answer": dump.is_answer.to_numpy()})
    for name in G1_FAMILY:
        out[name] = f[name].to_numpy(np.float32)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    stats = {"fold": k, "rows": int(len(out)), "scores_file": str(a.scores), "score_rows": int(len(sc)),
             "finite_share_rows": float(np.isfinite(g).mean()), "finite_share_score_rows": float(np.isfinite(sc.fwd_ll.to_numpy()).mean()),
             "nan_share": {n: float(np.isnan(out[n].to_numpy()).mean()) for n in G1_FAMILY}, "seconds": round(time.time() - t0, 1)}
    Path(a.out + ".json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    if stats["finite_share_score_rows"] < 0.99:
        raise SystemExit(f"fold {k}: coverage {stats['finite_share_score_rows']:.4f} < .99 (registration section 1)")


if __name__ == "__main__":
    main()
