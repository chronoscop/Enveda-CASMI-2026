#!/usr/bin/env python
"""GNN-long five-fold stop-loss gate (registration_5fold.md section 4; appendix A): the same-formula exam of folds 0-4, restricted to
the view-B family (views B and B_pc), built exactly as the fold-0 exam (the MassFormer premise's exam_rebuild.py, whose NP population
gave the fold-0 +.0203 / +.0234 readings), with the fold as the only change.

Instances: runs/probes/overnight_a/queries.parquet rows of the fold with vname B or B_pc. Rows: the instance's candidate list in
runs/m3_20261025T063530Z/oof.parquet (the fold-0 exam's lists), kept when the candidate's formula string (pool.parquet /
pcx structures / gen structures `formula`, compared as strings across the three tables) equals the answer's, plus the answer row.
An instance without an answer row in its list keeps no row (listed = False). pop = exam_rebuild.population (NPtims = B / B_pc and
is_np; NPother = B / B_pc, not is_np, instrument orbitrap_ft / qtof / timstof / unknown).

Fold-0 check: the fold-0 rows (qidx, qidx_base, source, id, is_answer, in order) and the instances' pop / listed / n_sf must equal the
existing fold-0 exam (scratch fwdarch/massformer/exam) restricted to its B / B_pc instances; otherwise the script stops.

    .venv/bin/python -I scripts/probes/gnnlong5f/build_exam.py
Writes runs/probes/gnnlong/stoploss/exam/{rows.parquet, queries.parquet, build.json}.
"""
import json
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_n] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def main():
    C.EXAM.mkdir(parents=True, exist_ok=True)
    if C.file_sha256(C.REG) != C.REG_SHA:
        raise SystemExit("registration_5fold.md changed")
    qa = pd.read_parquet(C.QA)
    cfg = json.loads((C.HOT0 / "config.json").read_text())
    dirs = json.loads((C.ROOT / cfg["m1_run"] / "stage1.json").read_text())["dirs"]
    if (C.ROOT / cfg["m1_run"]).resolve() != C.M1.resolve() or (C.ROOT / cfg["pubchem"]["run"]).resolve() != C.PCX.resolve() \
            or Path(cfg["generated"]["run"]).resolve() != C.GEN.resolve():
        raise SystemExit("the HOT0 lists were not made from the M1 / PubChem / generation runs of the archived CV scores")
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["formula"])
    pc = pq.read_table(C.PCX / "structures.parquet", columns=["pc_id", "formula"]).to_pandas()
    gen = pq.read_table(C.GEN / "structures.parquet", columns=["gen_id", "formula"]).to_pandas()
    if not (np.array_equal(pc.pc_id.to_numpy(), np.arange(len(pc))) and np.array_equal(gen.gen_id.to_numpy(), np.arange(len(gen)))):
        raise SystemExit("structure ids are not 0..n-1 in file order")
    tables = {0: pool, 1: pc, 2: gen}
    allf = pd.Index(pd.unique(np.concatenate([tab.formula.astype(str).to_numpy() for tab in tables.values()])))
    fcode = {s: allf.get_indexer(tab.formula.astype(str).to_numpy()).astype(np.int32) for s, tab in tables.items()}
    del pool, pc, gen, tables
    rows_all, q_all, rec = [], [], {"registration_sha256": C.REG_SHA, "code_sha256": {
        "build_exam.py": C.file_sha256(__file__), "gl5_common.py": C.file_sha256(C.__file__)},
        "inputs": {"queries": str(C.QA), "queries_sha256": C.file_sha256(C.QA), "lists": str(C.HOT0 / "oof.parquet")}, "folds": {}}
    for fold in range(5):
        sel = qa[(qa.fold == fold) & qa.vname.isin(["B", "B_pc"])].copy()
        t = pq.read_table(C.HOT0 / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"],
                          filters=[("fold", "==", fold)]).to_pandas()
        n_fold_rows = len(t)
        t = t[t.qidx.isin(sel.qidx.to_numpy())].reset_index(drop=True)
        src, cid = t.source.to_numpy(), t.id.to_numpy(np.int64)
        code = np.empty(len(t), np.int32)
        for s in (0, 1, 2):
            m = src == s
            code[m] = fcode[s][cid[m]]
        a_rows = np.flatnonzero(t.is_answer.astype(bool).to_numpy())
        a_code = pd.Series(code[a_rows], index=t.qidx.to_numpy()[a_rows])
        a_code = a_code[~a_code.index.duplicated()]
        afor = t.qidx.map(a_code).to_numpy()
        keep = (code == afor) | t.is_answer.astype(bool).to_numpy()
        t = t[keep].reset_index(drop=True)
        t["is_answer"] = t.is_answer.astype(bool)
        q = sel.copy()
        q["pop"] = C.population(q)
        n_sf = t.groupby("qidx").size()
        q["n_sf"] = q.qidx.map(n_sf).fillna(0).astype(int)
        q["listed"] = q.qidx.isin(t.qidx[t.is_answer].to_numpy())
        np_sel = q["pop"].isin(C.NP_POPS) & q.listed
        rec["folds"][str(fold)] = {"fold_list_rows": int(n_fold_rows), "instances": int(len(q)), "exam_rows": int(len(t)),
                                   "by_pop_listed": {p or "(none)": [int(g.listed.sum()), int(len(g))] for p, g in q.groupby("pop")},
                                   "np_listed": int(np_sel.sum()), "np_listed_B": int((np_sel & (q.vname == "B")).sum()),
                                   "np_listed_B_pc": int((np_sel & (q.vname == "B_pc")).sum()),
                                   "np_components": int(q.component_id[np_sel].nunique()),
                                   "np_multi": int((np_sel & (q.n_sf >= 2)).sum())}
        log(f"fold {fold}: {len(q):,} B / B_pc instances, {len(t):,} same-formula rows; NP listed {int(np_sel.sum()):,}")
        rows_all.append(t[["qidx", "qidx_base", "source", "id", "fold", "is_answer"]])
        q_all.append(q[["qidx", "qidx_base", "fold", "vname", "pop", "is_np", "query_instrument", "component_id", "listed", "n_sf"]])
        if fold == 0:
            if (C.OLD_EXAM / "rows.parquet").is_file():
                oq = pd.read_parquet(C.OLD_EXAM / "queries.parquet", columns=["qidx", "vname", "pop", "listed", "n_sf"])
                oq = oq[oq.vname.isin(["B", "B_pc"])]
                orow = pd.read_parquet(C.OLD_EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"])
                orow = orow[orow.qidx.isin(oq.qidx.to_numpy())].reset_index(drop=True)
                same_rows = len(orow) == len(t) and all(np.array_equal(orow[c].to_numpy(), t[c].to_numpy())
                                                        for c in ("qidx", "qidx_base", "source", "id", "is_answer"))
                mq = q.set_index("qidx").reindex(oq.qidx.to_numpy())
                same_q = len(oq) == len(q) and np.array_equal(mq["pop"].to_numpy(), oq["pop"].to_numpy()) \
                    and np.array_equal(mq.listed.to_numpy(), oq.listed.to_numpy()) and np.array_equal(mq.n_sf.to_numpy(), oq.n_sf.to_numpy())
                rec["fold0_check"] = {"old_exam": str(C.OLD_EXAM), "rows_equal": bool(same_rows), "instances_equal": bool(same_q),
                                      "old_rows": int(len(orow)), "old_instances": int(len(oq)),
                                      "old_np_listed": int((oq["pop"].isin(C.NP_POPS) & oq.listed).sum())}
                log(f"fold-0 check against the existing exam: rows equal {same_rows}, instances equal {same_q}")
                if not (same_rows and same_q):
                    (C.EXAM / "build.json").write_text(json.dumps(rec, indent=1))
                    raise SystemExit("fold-0 rows differ from the existing fold-0 exam")
            else:
                rec["fold0_check"] = {"old_exam": str(C.OLD_EXAM), "missing": True}
                log("WARNING the existing fold-0 exam is gone; fold-0 check skipped")
    rows = pd.concat(rows_all, ignore_index=True)
    queries = pd.concat(q_all, ignore_index=True)
    rows.to_parquet(C.EXAM / "rows.parquet", index=False)
    queries.to_parquet(C.EXAM / "queries.parquet", index=False)
    rec["outputs"] = {"rows": int(len(rows)), "queries": int(len(queries)), "rows_sha256": C.file_sha256(C.EXAM / "rows.parquet"),
                      "queries_sha256": C.file_sha256(C.EXAM / "queries.parquet")}
    rec["minutes"] = round((time.monotonic() - T0) / 60, 2)
    (C.EXAM / "build.json").write_text(json.dumps(rec, indent=1))
    log("done")


if __name__ == "__main__":
    main()
