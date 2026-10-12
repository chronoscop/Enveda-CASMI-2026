#!/usr/bin/env python
"""Probe inputs: fold-0 B queries and their PubChem lists for scoring with GLACIER (MassSpecGym-trained, coleygroup/ms-pred).

    python scripts/probes/glacier_inputs.py [--clean 100] [--msg 30]
    python scripts/probes/glacier_inputs.py --role E --fold -1 --pcx runs/pcx_<UTC> --m1-run runs/m1_<UTC> --fwd runs/fwdcv_A --gfwd runs/fwdcv_B

--role E takes the E queries of the rebuilt design (enveda-180 structures on timsTOF, evaluated as class 2 through
PubChem; none of them is in MassSpecGym) instead of the B queries.

Per maxT band (<0.5, 0.5-0.7, >=0.7): up to --clean queries whose answer has no MassSpecGym spectra in its train or val
fold (the model has not seen them; artifacts/massspecgym/official_keys.parquet from scripts/probes/massspecgym_overlap.py)
and up to --msg queries whose answer has (leak check), among fold-0 B queries with the answer on the PubChem list of the night-2
PubChem run. Outputs runs/glprobe_<UTC>/: queries.parquet, candidates.parquet (PubChem list with SMILES, M2 score,
MLP and GNN forward ll of the fp32 CV runs), spectra.parquet (each query spectrum: peaks, precursor, adduct, mode,
collision energy, instrument family). Scored by scripts/glacier/score_probe.py in the ms-pred environment.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

PCX, M1_RUN = "runs/pcx_20261010T195646Z", "runs/m1_20261008T190411Z"
FWD, GFWD = "runs/fwdcv_20261011T013447Z", "runs/fwdcv_20261011T014608Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", type=int, default=100)
    parser.add_argument("--msg", type=int, default=30)
    parser.add_argument("--fold", type=int, default=0, help="-1: all folds")
    parser.add_argument("--role", choices=("B", "E"), default="B")
    parser.add_argument("--pcx", default=PCX)
    parser.add_argument("--m1-run", default=M1_RUN)
    parser.add_argument("--fwd", default=FWD)
    parser.add_argument("--gfwd", default=GFWD)
    args = parser.parse_args()
    pcx, m1_run = args.pcx, args.m1_run
    out = paths.new_run_dir("glprobe")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(m1_run) / "stage1.json")["dirs"].items()}
    keys = pd.read_parquet(paths.repo_root() / "artifacts" / "massspecgym" / "official_keys.parquet")
    msg = set(keys.official_key[keys.msg_folds.str.contains("train|val")])   # seen in training or model selection
    q = pd.read_parquet(Path(pcx) / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "official_key", "answer_list_rank"])
    q = q[q.view.eq("B") & (q.fold.eq(args.fold) | (args.fold < 0)) & (q.answer_list_rank > 0)].copy()
    roles = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "role_class"])
    e_keys = set(roles.official_key[roles.role_class.eq("E")])
    q = q[q.official_key.isin(e_keys) == (args.role == "E")]
    density = pd.read_parquet(Path(m1_run) / "answer_density.parquet").set_index("qidx").maxT
    q["maxT"] = density.reindex(q.qidx).to_numpy()
    q["band"] = pd.cut(q.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"]).astype(str)
    q["in_msg"] = q.official_key.isin(msg)
    parts = []
    for (band, in_msg), g in q.groupby(["band", "in_msg"]):
        parts.append(g.sample(min(args.msg if in_msg else args.clean, len(g)), random_state=0))
    sample = pd.concat(parts, ignore_index=True)
    print(sample.groupby(["band", "in_msg"]).size().to_string(), flush=True)
    cand = pd.read_parquet(Path(pcx) / "candidates.parquet", columns=["qidx", "pc_id", "is_answer", "m2"])
    cand = cand[cand.qidx.isin(sample.qidx)]
    smiles = pd.read_parquet(Path(pcx) / "structures.parquet", columns=["pc_id", "output_smiles"]).set_index("pc_id").output_smiles
    cand["smiles"] = smiles.reindex(cand.pc_id).to_numpy()
    for name, run in (("fwd_ll", args.fwd), ("gfwd_ll", args.gfwd)):
        s = pd.read_parquet(Path(run) / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        s = s[s.source.eq(1) & s.qidx.isin(sample.qidx)].rename(columns={"id": "pc_id", "fwd_ll": name}).drop(columns="source")
        cand = cand.merge(s, on=["qidx", "pc_id"], how="left")
    cand.to_parquet(out / "candidates.parquet", index=False)
    sample.assign(n_cand=sample.qidx.map(cand.groupby("qidx").size())).to_parquet(out / "queries.parquet", index=False)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["precursor_mz", "adduct", "ionization_mode", "ce_min", "ce_max", "instrument_family"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = []
    for r in sample.itertuples(index=False):
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            m = meta.iloc[row]
            rows.append({"qidx": r.qidx, "row": int(row), "mz": np.asarray(lib["mz"][a:b], np.float64),
                         "intensity": np.asarray(lib["intensity"][a:b], np.float64), "precursor_mz": float(m.precursor_mz),
                         "adduct": str(m.adduct), "mode": str(m.ionization_mode),
                         "ce": float(np.nanmean([m.ce_min, m.ce_max])) if np.isfinite([m.ce_min, m.ce_max]).any() else np.nan,
                         "instrument": str(m.instrument_family)})
    spectra = pd.DataFrame(rows)
    spectra.to_parquet(out / "spectra.parquet", index=False)
    print(f"{len(sample)} queries, {len(cand):,} candidates, {len(spectra):,} spectra "
          f"(positive {spectra['mode'].eq('positive').mean():.2f}); adducts {spectra.adduct.value_counts().head(5).to_dict()}",
          flush=True)


if __name__ == "__main__":
    main()
