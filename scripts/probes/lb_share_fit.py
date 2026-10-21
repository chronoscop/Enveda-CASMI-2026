#!/usr/bin/env python
"""Six public-LB points -> class-3 share f3 and hot/cold weight w (registered in docs/experiments.md 2026-10-21 03:30 UTC; Fable round 28
question 2): for reading the scenario tables only, never for choosing versions, constants or submissions.

LB_v = 0.16 * A_v + f2 * B_v + f2 * Bpc_v + f3 * C_v with f2 = (0.84 - f3) / 2, A = 0.2 A_np + 0.8 A_x, and B, Bpc, C the views B, B_pc,
C_gen mixed (1 - w) * dm + w * dpm. Each version's absolute view MRRs come from the views table of one scenario log (three seeds averaged).
Grid least squares with a profile of the sum of squares (single-point noise SE 0.04 -> chi2 = SSE / 0.04^2), and leave-one-out residuals.

    python scripts/probes/lb_share_fit.py
"""
import re
from pathlib import Path

import numpy as np

POINTS = {   # version: (public LB, scenario log, which column)
    "v16": (0.425, "runs/logs/v16split_scenario.log", "base"),
    "v18": (0.414, "runs/logs/v16split_scenario.log", "new"),
    "v17": (0.394, "runs/logs/v21b_vs_v17.log", "base"),
    "v21b": (0.404, "runs/logs/v21b_vs_v17.log", "new"),
    "v22": (0.405, "runs/logs/v22_vs_v21b.log", "new"),
    "v19": (0.411, "runs/logs/blend_vs_v17_scenario.log", "new"),
}


def views(path, column):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (\w+) \| ([\w—]+) \| ([0-9.]+) \| ([0-9.]+) \|", line)
        if m:
            out[(m.group(1), m.group(2))] = float(m.group(3) if column == "base" else m.group(4))
    return out


def main():
    rows = {}
    for v, (lb, log, col) in POINTS.items():
        t = views(log, col)
        get = lambda name, wt: t.get((name, wt), np.nan)  # noqa: E731
        rows[v] = dict(lb=lb, A=0.2 * get("A_np", "—") + 0.8 * get("A_x", "—"), B_dm=get("B", "dm"), B_dpm=get("B", "dpm"),
                       P_dm=get("B_pc", "dm"), P_dpm=get("B_pc", "dpm"), C_dm=get("C_gen", "dm"), C_dpm=get("C_gen", "dpm"))
        print(v, {k: round(x, 4) for k, x in rows[v].items()})
    names = list(rows)
    lb = np.array([rows[v]["lb"] for v in names])
    f3s, ws = np.arange(0.0, 0.8401, 0.01), np.arange(0.0, 1.0001, 0.05)

    def predict(f3, w, idx):
        f2 = (0.84 - f3) / 2
        return np.array([0.16 * rows[names[i]]["A"] + f2 * ((1 - w) * rows[names[i]]["B_dm"] + w * rows[names[i]]["B_dpm"])
                         + f2 * ((1 - w) * rows[names[i]]["P_dm"] + w * rows[names[i]]["P_dpm"])
                         + f3 * ((1 - w) * rows[names[i]]["C_dm"] + w * rows[names[i]]["C_dpm"]) for i in idx])

    def fit(idx):
        sse = np.array([[np.sum((predict(f3, w, idx) - lb[idx]) ** 2) for w in ws] for f3 in f3s])
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        return f3s[i], ws[j], sse
    all_idx = list(range(len(names)))
    f3, w, sse = fit(all_idx)
    chi = (sse - sse.min()) / 0.04 ** 2
    ok_f3 = f3s[(chi.min(axis=1) <= 3.84)]
    ok_w = ws[(chi.min(axis=0) <= 3.84)]
    print(f"\nbest f3 {f3:.2f}, w {w:.2f}; residuals {np.round(predict(f3, w, all_idx) - lb, 4).tolist()}")
    print(f"profile 95% (single-point SE 0.04): f3 {ok_f3.min():.2f}-{ok_f3.max():.2f}, w {ok_w.min():.2f}-{ok_w.max():.2f}")
    for k in all_idx:
        idx = [i for i in all_idx if i != k]
        f3k, wk, _ = fit(idx)
        print(f"  leave out {names[k]}: f3 {f3k:.2f}, w {wk:.2f}, predicted {predict(f3k, wk, [k])[0]:.3f} vs LB {lb[k]:.3f}")


if __name__ == "__main__":
    main()
