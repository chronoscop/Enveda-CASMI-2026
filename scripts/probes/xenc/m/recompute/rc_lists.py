#!/usr/bin/env python
"""XENC-M recomputation, an extra check of the external inputs: the X lists rebuilt from the research-side rows with an own conversion
(nothing of m_ext_lists / p3a_ext_lists is imported):
  X_M   runs/probes/xenc/m/ext/rows_f<b>.parquet (m_ext_rerank, the 15 XENC-M fold matchers)              -> compare m/ext/lists_f<b> key_x
  X_P2  runs/probes/xenc/p2/deploy/equiv_final/research/rows_f<b>.parquet (P2's research side, R22-g S7) -> compare m/ext_p2research
Rule (the lists' documented format): each row's official key from P2's src_e2e rows ((qidx, pool_id_dump) -> official_key); the W list
key_w at position p = the key of the row with pos_w = p (checked against the lists' key_w); key_x at p = the key of the row with pos_x =
p, positions beyond the molecule's rows keep key_w. Also: pinned rows never move (pos_x = pos_w), finite scores, permutations.
Writes runs/probes/xenc/m/recompute/lists.json.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/m/recompute"
EQ = ROOT / "runs/probes/xenc/p2/deploy/equiv_final"
SETS = {"X_M": (ROOT / "runs/probes/xenc/m/ext", ROOT / "runs/probes/xenc/m/ext"),
        "X_P2 research": (EQ / "research", ROOT / "runs/probes/xenc/m/ext_p2research")}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = {"script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "sets": {}}
    for name, (rows_dir, lists_dir) in SETS.items():
        rec = {}
        for b in range(5):
            rows = pd.read_parquet(rows_dir / f"rows_f{b}.parquet")
            keys = pd.read_parquet(EQ / "src_e2e" / f"rows_f{b}.parquet", columns=["qidx", "pool_id_dump", "official_key"])
            lists = pd.read_parquet(lists_dir / f"lists_f{b}.parquet")
            src = pd.read_parquet(EQ / "src_e2e" / f"lists_f{b}.parquet")
            kmap = dict(zip(zip(keys.qidx.to_numpy(), keys.pool_id_dump.to_numpy()), keys.official_key.to_numpy(object)))
            rk = np.array([kmap.get((q, p)) for q, p in zip(rows.qidx.to_numpy(), rows.pool_id.to_numpy())], dtype=object)
            wmap = {(q, p): k for q, p, k in zip(rows.qidx.to_numpy(), rows.pos_w.to_numpy(), rk)}
            xmap = {(q, p): k for q, p, k in zip(rows.qidx.to_numpy(), rows.pos_x.to_numpy(), rk)}
            lq, lp = lists.qidx.to_numpy(), lists.pos.to_numpy()
            kw = np.array([wmap.get((q, p)) for q, p in zip(lq, lp)], dtype=object)
            kx = np.array([xmap.get((q, p)) for q, p in zip(lq, lp)], dtype=object)
            kx = np.where(pd.isna(kx), lists.key_w.to_numpy(object), kx)
            has_w = ~pd.isna(kw)
            g = rows.groupby("qidx")
            perm = bool(all(np.array_equal(np.sort(v.pos_x.to_numpy()), np.arange(1, len(v) + 1)) and
                            np.array_equal(np.sort(v.pos_w.to_numpy()), np.arange(1, len(v) + 1)) for _, v in g))
            score_cols = [c for c in ("a", "a_u", "s", "e") if c in rows.columns]
            rec[b] = {"rows": int(len(rows)), "rows without a key": int(pd.isna(rk).sum()), "permutations": perm,
                      "pinned rows moved": int((rows.pinned.to_numpy(bool) & (rows.pos_x.to_numpy() != rows.pos_w.to_numpy())).sum()),
                      "non-finite scores": int(sum((~np.isfinite(rows[c].to_numpy(np.float64))).sum() for c in score_cols)),
                      "key_w rebuilt = lists' key_w (positions)": [int((kw[has_w] == lists.key_w.to_numpy(object)[has_w]).sum()), int(has_w.sum())],
                      "lists' W side = src_e2e's": bool(np.array_equal(lists.key_w.to_numpy(object), src.key_w.to_numpy(object))
                                                         and np.array_equal(lists.qidx.to_numpy(), src.qidx.to_numpy())),
                      "key_x rebuilt = lists' key_x (positions differing)": int((kx != lists.key_x.to_numpy(object)).sum()),
                      "positions": int(len(lists)), "positions key_x != key_w (report)": int((lists.key_x != lists.key_w).sum()),
                      "rows_sha256": sha256(rows_dir / f"rows_f{b}.parquet"), "lists_sha256": sha256(lists_dir / f"lists_f{b}.parquet")}
        rec["pass"] = bool(all(v["rows without a key"] == 0 and v["permutations"] and v["pinned rows moved"] == 0 and v["non-finite scores"] == 0
                               and v["key_w rebuilt = lists' key_w (positions)"][0] == v["key_w rebuilt = lists' key_w (positions)"][1]
                               and v["lists' W side = src_e2e's"] and v["key_x rebuilt = lists' key_x (positions differing)"] == 0
                               for k, v in rec.items() if isinstance(k, int)))
        out["sets"][name] = rec
        print(name, "pass", rec["pass"], flush=True)
    (OUT / "lists.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
