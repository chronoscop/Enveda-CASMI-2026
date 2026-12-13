#!/usr/bin/env python
"""TRAIN-AUDIT2 / FF-LEN (registration runs/probes/train_audit2/fragforward/registration.md): FragForward scores of a
scripts/train_fragforward.py checkpoint on the fold-0 same-formula exam rows (scratch fwdarch/massformer/exam/rows.parquet), by the
scoring path of the stored ffwd column.

Derived from runs/probes/gnnlong/code/gnn_exam_score.py (GNN-LONG); only the model and the structure input differ. The stored
ffwd column of the exam (= runs/fwdcv_20261020T132042Z_3/scores.parquet, production fold-0 FragForward runs/ffwd_20261013T194211Z)
was made by scripts/forward_cv.py: per base query its spectra (cv queries row_ids -> library mz / intensity, precursor_mz, adduct,
the binned asset's cond.npy row), per candidate its output_smiles featurized as forward_cv.structure_input with the run's fragment
support ((models.graph.featurize, chem.fragments.fragment_sets(support)) ), and models.fragforward.FragForwardScorer (float32,
defaults) -> ll averaged over the query's spectra (-inf if the ion cannot be formed). This script does the same for the distinct
(qidx_base, source, id) triples of the exam rows (a candidate's score does not depend on the other candidates of its list).

--weights best.pt loads the run's best.pt (load_fragforward). --weights last.pt loads best.pt's architecture and then the model
state of last.pt (the last finished epoch).

    PYTHONPATH=/root/Enveda-CASMI-2026/src:/root/Enveda-CASMI-2026/scripts .venv/bin/python ff_exam_score.py \
        --run runs/ffwd_<UTC> --weights best.pt --out <dir> [--device cuda --memfrac 0.45] [--max-bases N]
Writes <out>/scores.parquet (qidx = base qidx, source, id, fwd_ll, fwd_cos; the forward_cv.py format) and <out>/config.json.
"""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
EX = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad/fwdarch/massformer/exam")
PCX = ROOT / "runs" / "pcx_20261014T172314Z"
GEN = ROOT / "runs" / "gen_20261020T084817Z"
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:8.1f}s]", *a, flush=True)


def _featurize_chunk(smiles, support="v1"):
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    return [(featurize(s), fragment_sets(s, support=support)) for s in smiles]


def file_sha(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", default="best.pt", choices=("best.pt", "last.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memfrac", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=10, help="featurizing processes (one thread each)")
    ap.add_argument("--threads", type=int, default=2, help="torch intra-op threads of this process")
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--block", type=int, default=256, help="base queries per featurizing block")
    ap.add_argument("--max-bases", type=int, default=0, help="smoke test: the first N base queries only")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memfrac)
    from casmi.assets import read_json
    from casmi.chem.structures import limit_child_threads
    from casmi.models.fragforward import FragForwardScorer, load_fragforward

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    model = load_fragforward(run, device)   # best.pt: architecture + weights
    support = model.support
    ckpt_epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    if args.weights == "last.pt":
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        ckpt_epoch = int(state["epoch"])
        del state
    scorer = FragForwardScorer(model, device)
    log(f"model {run.name} {args.weights} (epoch {ckpt_epoch}) on {device}")

    pc_config = read_json(PCX / "config.json")
    m1_run = ROOT / pc_config["m1_run"]
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    rows = pd.read_parquet(EX / "rows.parquet", columns=["qidx_base", "source", "id"])
    trip = rows.drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
    bases = trip.qidx_base.unique()
    if args.max_bases:
        bases = bases[:args.max_bases]
        trip = trip[trip.qidx_base.isin(bases)].reset_index(drop=True)
    log(f"{len(trip):,} distinct (base query, candidate) pairs over {len(bases):,} base queries")

    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold"]).set_index("qidx")
    if not (queries.fold.reindex(bases) == 0).all():
        raise SystemExit("a base query is not in fold 0")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    binned_dir = read_json(run / "config.json")["binned_dir"]
    cond_all = np.load(Path(binned_dir) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids

    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    pc = pd.read_parquet(PCX / "structures.parquet", columns=["pc_id", "formula", "output_smiles"]).sort_values("pc_id")
    gen = pd.read_parquet(GEN / "structures.parquet", columns=["gen_id", "formula", "output_smiles"]).sort_values("gen_id")
    if not (np.array_equal(pc.pc_id.to_numpy(), np.arange(len(pc))) and np.array_equal(gen.gen_id.to_numpy(), np.arange(len(gen)))):
        raise SystemExit("structure ids are not 0..n-1")
    formula = {0: pool.formula.to_numpy(), 1: pc.formula.to_numpy(), 2: gen.formula.to_numpy()}
    smiles = {0: pool.output_smiles.to_numpy(), 1: pc.output_smiles.to_numpy(), 2: gen.output_smiles.to_numpy()}
    del pool, pc, gen
    src_all, id_all = trip.source.to_numpy(np.int64), trip.id.to_numpy(np.int64)
    smi_all = np.empty(len(trip), object)
    f_all = np.empty(len(trip), object)
    for s in (0, 1, 2):
        m = src_all == s
        smi_all[m] = smiles[s][id_all[m]]
        f_all[m] = formula[s][id_all[m]]
    del smiles, formula
    starts = np.flatnonzero(np.r_[True, trip.qidx_base.to_numpy()[1:] != trip.qidx_base.to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(trip)]
    log(f"tables loaded; candidates resolved (missing SMILES {int(pd.isna(smi_all).sum())})")

    limit_child_threads()
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(b0, b1):
        if b0 >= len(bases):
            return None
        uniq = pd.unique(smi_all[starts[b0]:ends[min(b1, len(bases)) - 1]])
        chunks = [uniq[i:i + 500].tolist() for i in range(0, len(uniq), 500)]
        return uniq, [executor.submit(_featurize_chunk, c, support) for c in chunks]

    ll_out = np.full(len(trip), np.nan, np.float32)
    cos_out = np.full(len(trip), np.nan, np.float32)
    pending = submit(0, args.block)
    t = time.monotonic()
    for b0 in range(0, len(bases), args.block):
        uniq, futs = pending
        graphs = dict(zip(uniq.tolist(), [g for f in futs for g in f.result()]))
        pending = submit(b0 + args.block, b0 + 2 * args.block)
        b1 = min(b0 + args.block, len(bases))
        for g0 in range(b0, b1, args.group):
            items, spans = [], []
            for k in range(g0, min(g0 + args.group, b1)):
                qid = queries.query_id[bases[k]]
                spectra = []
                for row in np.asarray(cv_rows[qid], np.int64):
                    a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                    spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(precursor[row]), adduct[row], cond_all[row]))
                sl = slice(starts[k], ends[k])
                items.append(([graphs[x] for x in smi_all[sl].tolist()], list(f_all[sl]), spectra))
                spans.append(sl)
            for sl, (ll, cos) in zip(spans, scorer.score_many(items)):
                ll_out[sl], cos_out[sl] = ll.astype(np.float32), cos.astype(np.float32)
        del graphs
        log(f"{b1:,}/{len(bases):,} base queries; {(time.monotonic() - t) / 60:.1f} min")
    executor.shutdown()
    res = pd.DataFrame({"qidx": trip.qidx_base.to_numpy(np.int64), "source": src_all.astype(np.int8), "id": id_all,
                        "fwd_ll": ll_out, "fwd_cos": cos_out})
    res.to_parquet(out / "scores.parquet.tmp", index=False)
    os.replace(out / "scores.parquet.tmp", out / "scores.parquet")
    cfg = {"run": str(run), "weights": args.weights, "epoch": ckpt_epoch, "support": support, "weights_sha256": file_sha(run / args.weights),
           "device": str(device), "memfrac": args.memfrac, "n_rows": int(len(res)), "n_bases": int(len(bases)),
           "nonfinite_ll": int((~np.isfinite(ll_out)).sum()), "minutes": round((time.monotonic() - T0) / 60, 2),
           "exam": str(EX), "pubchem_run": str(PCX), "generated_run": str(GEN), "m1_run": str(m1_run), "binned_dir": binned_dir}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"done: {len(res):,} rows, non-finite ll {cfg['nonfinite_ll']:,}")


if __name__ == "__main__":
    main()
