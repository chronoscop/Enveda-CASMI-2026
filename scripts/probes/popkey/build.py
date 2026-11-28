#!/usr/bin/env python
"""POPKEY step 1 (CPU): final A and final B on the 93,348 CV view instances, old and new popularity, from the re-scored rankers.

FINAL-PAIR's constructions (scripts/probes/final_pair/cv_build.py; stage2b_read semantics): each group's seed mean -> query z -> weighted
sum -> veto -1e6 (ref_mismatch_t06) -> answer rank (descending score, ties by (source, id)); instances whose stored rank is 0 keep 0.
  A = .25 (H + HC + NM + NC), ungated;  B = s* >= .8 -> V (its own rows, seed mean of three, veto), else .5 H + .5 CC.
Old side: the stored out-of-fold scores of H, HC, CC (the runs FINAL-PAIR reads; rescore.py's E2 shows the fold models give them bit for
bit) and V, and the CPU scores of REPRO-A's nets on the old inputs (the F2 probe's nets kept no fold models). New side: rescore.py /
vrescore.py's scores on the new popularity columns. E4: the old A and B equal cv_ranks.parquet's rank_A / rank_B (counted, not forced).
Also per seed s (every group with its seed s only) and B with V left unchanged (B_lowonly).

    python -I scripts/probes/popkey/build.py
Writes runs/probes/popkey/ranks.parquet (qidx + rank columns) and build.json (checks).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
for _p in ("scripts/probes/final_pair", "scripts/probes", "scripts/probes/dreams_ft", "scripts"):
    sys.path.insert(0, str(ROOT / _p))
import stage2b_read as S2B  # noqa: E402
from blend_rankers import query_z  # noqa: E402
from cv_build import Lists, veto_mask  # noqa: E402

SC = C.OUT / "scores"
V16 = [ROOT / "runs" / r for r in ("m3_20261020T141723Z_3", "m3_20261020T141723Z_2", "m3_20261020T141723Z")]
STORED_RUNS = {"H": S2B.HOT, "HC": S2B.HOT_C, "CC": S2B.COLD_C}
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def main():
    t = S2B.Template()
    res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
    inst = res.qidx.to_numpy()
    f = t.frame
    L = Lists(f.qidx.to_numpy(), f.source.to_numpy(), f.id.to_numpy(), f.is_answer.to_numpy(bool), inst)
    listed = res.rank_m3.to_numpy() > 0
    hi = res.s_star.to_numpy(np.float64) >= 0.8
    checks = {}

    def placed(name):
        """A score file per fold (scores/f<k>/<name>.npy) placed at the template's fold rows."""
        out = np.full(len(f), np.nan)
        for k, pos in t.fold_pos.items():
            s = np.load(SC / f"f{k}" / f"{name}.npy").astype(np.float64)
            if len(s) != len(pos):
                raise SystemExit(f"{name} fold {k}: {len(s):,} rows, expected {len(pos):,}")
            out[pos] = s
        if not np.isfinite(out).all():
            raise SystemExit(f"{name}: rows without a score")
        return out

    def scores(group, side, s):
        if side == "old" and group in STORED_RUNS:
            return t.run_scores(STORED_RUNS[group][s])
        return placed(f"{group}_s{s}_{side}")

    def ranks(score):
        r, _ = L.rank_top(np.where(t.veto, score - 1e6, score))
        return np.where(listed, r, 0)

    # high branch V
    vf = pq.read_table(V16[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"]).to_pandas()
    vveto = veto_mask(vf)
    LV = Lists(vf.qidx.to_numpy(), vf.source.to_numpy(), vf.id.to_numpy(), vf.is_answer.to_numpy(bool), inst)
    vpos = np.load(SC / "v" / "rows.npy")
    v_stored = [pq.read_table(r / "oof.parquet", columns=["m3"])["m3"].to_numpy().astype(np.float64) for r in V16]
    hi_stored = pd.read_parquet(S2B.HIGH_B / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(inst).to_numpy()

    def v_ranks(side, seeds):
        per = []
        for s in seeds:
            sc = v_stored[s].copy()
            if side == "new":
                sc[vpos] = np.load(SC / "v" / f"V_{V16[s].name}_new.npy").astype(np.float64)
            per.append(sc)
        r, _ = LV.rank_top(np.where(vveto, np.mean(per, axis=0) - 1e6, np.mean(per, axis=0)))
        return np.where(hi_stored > 0, r, 0)

    out = pd.DataFrame({"qidx": inst, "high": hi})
    for label, seeds in (("", (0, 1, 2)), ("_s0", (0,)), ("_s1", (1,)), ("_s2", (2,))):
        for side in ("old", "new"):
            z = {g: query_z(t.q, np.mean([scores(g, side, s) for s in seeds], axis=0)) for g in ("H", "HC", "NM", "NC", "CC")}
            a = ranks(0.25 * (z["H"] + z["HC"] + z["NM"] + z["NC"]))
            low_b = ranks(0.5 * z["H"] + 0.5 * z["CC"])
            z = None
            vr = v_ranks(side, seeds)
            out[f"rank_A{label}_{side}"] = a
            out[f"rank_B{label}_{side}"] = np.where(hi, vr, low_b)
            out[f"rank_Bu{label}_{side}"] = low_b
            if side == "new":
                out[f"rank_Blowonly{label}_new"] = np.where(hi, out[f"rank_B{label}_old"].to_numpy(), low_b)
            log(f"{label or 'all seeds'} {side} built")
    cv = pd.read_parquet(C.ROOT / "runs/probes/final_pair/cv_ranks.parquet", columns=["qidx", "rank_A", "rank_B", "rank_B_u"])
    if not np.array_equal(cv.qidx.to_numpy(), inst):
        raise SystemExit("cv_ranks rows differ")
    for name, col in (("A", "rank_A"), ("B", "rank_B"), ("Bu", "rank_B_u")):
        eq = out[f"rank_{name}_old"].to_numpy() == cv[col].to_numpy()
        checks[f"E4_{name}_old_equals_stored"] = [int(eq.sum()), int(len(eq))]
        checks[f"E4_{name}_old_rr_diff"] = float(np.abs(np.where(out[f"rank_{name}_old"].between(1, 25), 1 / out[f"rank_{name}_old"].clip(lower=1), 0)
                                                        - np.where(cv[col].between(1, 25), 1 / cv[col].clip(lower=1), 0)).sum())
    checks["V_old_vs_v_hi16s_high"] = [int((out.rank_B_old.to_numpy()[hi] == hi_stored[hi]).sum()), int(hi.sum())]
    log("checks", checks)
    out.to_parquet(C.OUT / "ranks.parquet", index=False)
    (C.OUT / "build.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
