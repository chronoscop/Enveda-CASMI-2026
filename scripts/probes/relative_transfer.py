#!/usr/bin/env python
"""Premise for 'relatives' measured spectra as a candidate's predicted spectrum' (docs/fable_prompt_round27.md, question A1),
on the queries of the isomer oracle (runs/probes/isomer_oracle.md): the B view queries where both the answer and M3's leader
(the wrong first candidate; the runner-up for the controls M3 gets right) have reference spectra.

For each of the two structures X: its library relatives R (ECFP4 Tanimoto >= 0.5 to X, R != X, R outside the answer's
leakage component, as the fold library of the B view), top 3 by Tanimoto; per relative, the modified cosine between each
query spectrum and each of R's spectra (peaks match at the same m/z or shifted by the neutral mass difference X - R,
greedy by intensity product, sqrt intensities of the search view, 0.02 Da), best over R's spectra, mean over the query's
spectra; S_rel(X) = the best relative's value (and S_plain(X) the same with the unshifted cosine). d_rel = S_rel(answer) -
S_rel(leader). If d_rel separates M3's errors (d > 0.05 clearly more often than d < -0.05), relatives carry evidence that M3
does not use yet; if both directions are about equal, they do not. Reports also how often the two structures share their
best relative (then d_rel cannot separate them).

    python scripts/probes/relative_transfer.py

Writes runs/probes/relative_transfer.md and runs/probes/relative_transfer.parquet.
"""
import json
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from casmi import paths
from casmi.models.fingerprint import unpack_fingerprints

M3_RUN = Path("runs/m3_20261016T213118Z_3")
M2_RUN = Path("runs/m2_20261011T051116Z")
TOL, MARGIN, TOP_REL, MIN_T = 0.02, 0.05, 3, 0.5


@numba.njit(cache=True)
def modified_cosine(q_mz, q_in, r_mz, r_in, shift, tol):
    n, m = q_mz.shape[0], r_mz.shape[0]
    cap = 4 * (n + m) + 16
    pi = np.empty(cap, np.int64)
    pj = np.empty(cap, np.int64)
    ps = np.empty(cap, np.float64)
    k = 0
    for i in range(n):
        for j in range(m):
            if abs(q_mz[i] - r_mz[j]) <= tol or (shift != 0.0 and abs(q_mz[i] - (r_mz[j] + shift)) <= tol):
                if k == cap:
                    break
                pi[k], pj[k], ps[k] = i, j, q_in[i] * r_in[j]
                k += 1
    order = np.argsort(-ps[:k])
    used_q = np.zeros(n, np.bool_)
    used_r = np.zeros(m, np.bool_)
    total = 0.0
    for t in range(k):
        a, b = pi[order[t]], pj[order[t]]
        if not used_q[a] and not used_r[b]:
            used_q[a] = True
            used_r[b] = True
            total += ps[order[t]]
    return total


def main():
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    oracle = pd.read_parquet("runs/probes/isomer_oracle.parquet", columns=["qidx", "m3_right", "w", "d"])
    res = pd.read_parquet(M3_RUN / "results.parquet", columns=["qidx", "query_id", "official_key", "component_id", "answer_pool_id"])
    res = res[res.qidx.isin(oracle.qidx)].set_index("qidx")
    oof = ds.dataset(M3_RUN / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(oracle.qidx.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    first = oof.groupby("qidx").head(2).copy()
    first["pos"] = first.groupby("qidx").cumcount()
    top, second = first[first.pos.eq(0)].set_index("qidx"), first[first.pos.eq(1)].set_index("qidx")
    right = top.is_answer.astype(bool)
    leader = pd.concat([top[~right], second.reindex(right[right].index)]).id.astype(np.int64)

    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "exact_mass"])
    key_to_id = pd.Series(np.arange(len(pool)), index=pool.official_key)
    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet", columns=["official_key"])
    meta["row"] = np.arange(len(meta))
    lib_rows = meta.groupby("official_key").row.apply(np.asarray)
    lib_keys = lib_rows.index[lib_rows.index.isin(key_to_id.index)]
    lib_ids = key_to_id.reindex(lib_keys).to_numpy(np.int64)
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"]).set_index("official_key").component_id
    lib_comp = comp.reindex(lib_keys).to_numpy()
    ecfp = np.load(Path(dirs["pool"]) / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(Path(dirs["pool"]) / "maccs167.npy", mmap_mode="r")
    dev = torch.device("cuda")
    lib_fp = torch.as_tensor(unpack_fingerprints(ecfp[lib_ids], maccs[lib_ids])[:, :2048], dtype=torch.float16, device=dev)
    lib_cnt = lib_fp.float().sum(1)

    view = Path(dirs["view"])
    mz, inten, offs = (np.load(view / f, mmap_mode="r") for f in ("mz.npy", "intensity.npy", "offsets.npy"))
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    mass = pool.exact_mass.to_numpy(np.float64)

    def peaks(r):
        lo, hi = int(offs[r]), int(offs[r + 1])
        x, y = np.asarray(mz[lo:hi], np.float64), np.sqrt(np.asarray(inten[lo:hi], np.float64))
        n = np.sqrt((y * y).sum())
        return x, (y / n if n > 0 else y)

    def relatives(pid, answer_comp):
        x = torch.as_tensor(unpack_fingerprints(ecfp[[pid]], maccs[[pid]])[:, :2048], dtype=torch.float16, device=dev)
        inter = (lib_fp @ x[0]).float()
        tani = (inter / (lib_cnt + x.float().sum() - inter).clamp(min=1)).cpu().numpy()
        tani[(lib_ids == pid) | (lib_comp == answer_comp)] = -1.0
        best = np.argsort(-tani)[:TOP_REL]
        return [(int(lib_ids[b]), lib_keys[b], float(tani[b])) for b in best if tani[b] >= MIN_T]

    def score(pid, qpeaks, answer_comp):
        out = {"s_rel": 0.0, "s_plain": 0.0, "best_rel": -1, "best_t": 0.0}
        for rid, rkey, t in relatives(pid, answer_comp):
            refs = [peaks(r) for r in lib_rows[rkey] if offs[r + 1] > offs[r]]
            if not refs:
                continue
            shift = mass[pid] - mass[rid]
            s_mod = float(np.mean([max(modified_cosine(q[0], q[1], r[0], r[1], shift, TOL) for r in refs) for q in qpeaks]))
            s_pln = float(np.mean([max(modified_cosine(q[0], q[1], r[0], r[1], 0.0, TOL) for r in refs) for q in qpeaks]))
            if s_mod > out["s_rel"]:
                out.update(s_rel=s_mod, best_rel=rid, best_t=t)
            out["s_plain"] = max(out["s_plain"], s_pln)
        return out

    rows = []
    for q, lead_id in leader.items():
        if q not in res.index:
            continue
        r = res.loc[q]
        qrows = np.asarray(cv_rows[r.query_id], np.int64)
        qpeaks = [peaks(x) for x in qrows if offs[x + 1] > offs[x]]
        if not qpeaks:
            continue
        a = score(int(r.answer_pool_id), qpeaks, r.component_id)
        b = score(int(lead_id), qpeaks, r.component_id)
        rows.append({"qidx": q, "a_rel": a["s_rel"], "l_rel": b["s_rel"], "a_plain": a["s_plain"], "l_plain": b["s_plain"],
                     "same_best": a["best_rel"] == b["best_rel"] and a["best_rel"] >= 0, "a_has": a["best_rel"] >= 0, "l_has": b["best_rel"] >= 0})
    t = pd.DataFrame(rows).merge(oracle, on="qidx")
    t["d_rel"], t["d_plain"] = t.a_rel - t.l_rel, t.a_plain - t.l_plain
    t.to_parquet(paths.repo_root() / "runs" / "probes" / "relative_transfer.parquet", index=False)
    lines = ["# Relatives' measured spectra as predicted spectra: does the answer beat M3's leader?", "",
             f"Oracle queries {len(oracle)}; scored {len(t)}; both with a relative (Tanimoto >= {MIN_T}): {int((t.a_has & t.l_has).sum())}; "
             f"same best relative: {t.same_best.mean():.3f}.", "",
             "| group | n | shifted: separates | ambiguous | wrong way | unshifted: separates | wrong way | oracle (own spectra): separates | wrong way |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, g in (("M3 wrong", t[~t.m3_right]), ("M3 right (control)", t[t.m3_right])):
        lines.append(f"| {name} | {len(g)} | {(g.d_rel > MARGIN).mean():.3f} | {(g.d_rel.abs() <= MARGIN).mean():.3f} | {(g.d_rel < -MARGIN).mean():.3f} | "
                     f"{(g.d_plain > MARGIN).mean():.3f} | {(g.d_plain < -MARGIN).mean():.3f} | {(g.d > MARGIN).mean():.3f} | {(g.d < -MARGIN).mean():.3f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "relative_transfer.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
