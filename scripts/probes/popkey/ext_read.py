#!/usr/bin/env python
"""POPKEY external-set reading: final A and final B with the popularity alias on and off, external set v2 (800) + R2 (392), no answer
masking, from the arms' candidate dumps of ext_chain.sh (one pipeline run per subset and branch: candidate_dump = alias on,
candidate_dump_alias_off = official keys; same candidate rows and inputs, so the pair differs only by the popularity columns).

Per molecule: the answer = the candidate row whose official key is the label's (ext_v2 labels.parquet, casmi22_exam rr.parquet), rank =
the dump's own rank (the submission's order), RR@25. Final A: every molecule from its A dump. Final B: s* >= 0.8 (the stored pre-pass)
from the high branch (casmi-v3-v16sv), the others from the low branch (casmi-v3-x17c), as FINAL-PAIR's ext_build.py. Checks: the off
arms against FINAL-PAIR's stored rr_A / rr_B (runs/probes/final_pair/ext_rr.parquet; other runs of the same code, so the difference is
the run-to-run noise). Paired differences on - off with a molecule bootstrap (2,000, seed 0): all, ext v2 e180 / np_like / other, R2
(AnalytiCon / eMolecules), the s* >= 0.8 molecules (the class-1-like proxy: no external answer is a training structure), populations.

    python -I scripts/probes/popkey/ext_read.py [--stored-check-only]
Writes runs/probes/popkey/ext_read.json and ext_rr_alias.parquet (molecule_id, set, subset, high, rr_{A,B}_{off,on}, rr_{A,B}_pk = the
stored RR plus the paired alias effect, for FINAL-REVIEW's add.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
P = ROOT / "runs/probes/popkey"
EXT = P / "ext"
SUBSETS = ("e180", "otherlight", "othernp")


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def answer_rr(dump_dir, labels):
    """Per molecule of the dump: RR@25 of the label's key (0 when the key is not a candidate)."""
    c = pd.read_parquet(Path(dump_dir) / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    q = pd.read_parquet(Path(dump_dir) / "queries.parquet", columns=["molecule_id"])
    lab = labels.reindex(c.molecule_id).to_numpy(object)
    hit = c[c.official_key.to_numpy(object) == lab]
    best = hit.groupby("molecule_id")["rank"].min()
    mols = q.molecule_id.astype(str).to_numpy()
    return pd.Series(rr(best.reindex(mols).fillna(0).to_numpy()), index=mols)


def boot(d, reps=2000, seed=0):
    d = np.asarray(d, np.float64)
    if not len(d):
        return None
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-check-only", action="store_true", help="read FINAL-PAIR's stored dumps as both arms (a check of this script)")
    args = ap.parse_args()
    ext_lab = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id")
    r2_lab = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id")
    labels = pd.concat([ext_lab.official_key, r2_lab.official_key])
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id")
    if args.stored_check_only:
        A = {"ext": [ROOT / f"runs/z1_deploy_checks/r4/{s}/candidate_dump" for s in SUBSETS],
             "r2": [ROOT / "runs/probes/casmi22_exam/runs/A/candidate_dump"]}
        arms = {"on": A, "off": A}
        BL = {"ext": [ROOT / f"runs/probes/src_shift_ext/runs/B_{s}/branch_low/candidate_dump" for s in SUBSETS],
              "r2": [ROOT / "runs/probes/casmi22_exam/runs/B/branch_low/candidate_dump"]}
        BH = {"ext": [ROOT / "runs/probes/src_shift_ext/f3/B/branch_high/candidate_dump"], "r2": [ROOT / "runs/probes/casmi22_exam/runs/B/branch_high/candidate_dump"]}
        barms = {"on": (BL, BH), "off": (BL, BH)}
    else:
        def dumps(names, arm):
            folder = "candidate_dump" if arm == "on" else "candidate_dump_alias_off"
            return [EXT / n / folder for n in names]
        arms = {arm: {"ext": dumps([f"A_{s}" for s in SUBSETS], arm), "r2": dumps(["A_r2"], arm)} for arm in ("on", "off")}
        barms = {arm: ({"ext": dumps([f"Blow_{s}" for s in SUBSETS], arm), "r2": dumps(["Blow_r2"], arm)},
                       {"ext": dumps(["Bhigh_ext86"], arm), "r2": dumps(["Bhigh_r2"], arm)}) for arm in ("on", "off")}
    frame = stored[["set", "subset", "high", "s_star", "rr_A", "rr_B"]].copy()
    frame["population"] = pd.concat([ext_lab.population, r2_lab.population]).reindex(frame.index).to_numpy(object)
    rec = {"source": "stored dumps (check)" if args.stored_check_only else "ext_chain.sh arms", "checks": {}}
    for arm in ("off", "on"):
        a = pd.concat([answer_rr(d, labels) for s in ("ext", "r2") for d in arms[arm][s]])
        if a.index.duplicated().any():
            raise SystemExit(f"A {arm}: molecules in two dumps")
        frame[f"rr_A_{arm}"] = a.reindex(frame.index).to_numpy()
        low, high = barms[arm]
        bl = pd.concat([answer_rr(d, labels) for s in ("ext", "r2") for d in low[s]])
        bh = pd.concat([answer_rr(d, labels) for s in ("ext", "r2") for d in high[s]])
        hi = frame.high.to_numpy(bool)
        frame[f"rr_B_{arm}"] = np.where(hi, bh.reindex(frame.index).to_numpy(), bl.reindex(frame.index).to_numpy())
        for k in ("A", "B"):
            col = frame[f"rr_{k}_{arm}"]
            rec["checks"][f"{k}_{arm}"] = {"molecules_with_rr": int(col.notna().sum()), "of": int(len(frame)),
                                           "equal_stored": int(np.isclose(col.fillna(-1), frame[f"rr_{k}"]).sum()),
                                           "mean": round(float(col.mean()), 4), "stored_mean": round(float(frame[f"rr_{k}"].mean()), 4)}
    if frame[[f"rr_{k}_{a}" for k in ("A", "B") for a in ("on", "off")]].isna().any().any():
        raise SystemExit(f"molecules without a reading: {rec['checks']}")
    groups = {"all": np.ones(len(frame), bool), "ext": (frame.set == "ext").to_numpy(), "r2": (frame.set == "r2").to_numpy()}
    for s in ("e180", "np_like", "other"):
        groups[f"ext {s}"] = ((frame.set == "ext") & (frame.subset == s)).to_numpy()
    for s in ("AnalytiCon", "eMolecules"):
        groups[f"r2 {s}"] = ((frame.set == "r2") & (frame.subset == s)).to_numpy()
    groups["s* >= 0.8 (class-1-like)"] = frame.high.to_numpy(bool)
    groups["s* < 0.8"] = ~frame.high.to_numpy(bool)
    for pop in pd.unique(frame.population.dropna()):
        groups[f"population {pop}"] = (frame.population == pop).to_numpy()
    out = {}
    for k in ("A", "B"):
        d = (frame[f"rr_{k}_on"] - frame[f"rr_{k}_off"]).to_numpy()
        out[k] = {}
        for g, m in groups.items():
            if not m.any():
                continue
            out[k][g] = {"n": int(m.sum()), "off": round(float(frame[f"rr_{k}_off"].to_numpy()[m].mean()), 4),
                         "on": round(float(frame[f"rr_{k}_on"].to_numpy()[m].mean()), 4), "delta": boot(d[m]),
                         "up": int((d[m] > 0).sum()), "down": int((d[m] < 0).sum())}
        # the stored RR plus the paired effect (run-to-run noise of the stored run left out of the comparison with stored A / B)
        frame[f"rr_{k}_pk"] = np.clip(frame[f"rr_{k}"].to_numpy() + d, 0.0, 1.0)
    rec["delta"] = out
    frame.reset_index().to_parquet(P / ("ext_rr_alias_check.parquet" if args.stored_check_only else "ext_rr_alias.parquet"), index=False)
    (P / ("ext_read_check.json" if args.stored_check_only else "ext_read.json")).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["checks"], indent=1))
    for k in ("A", "B"):
        for g in ("all", "ext e180", "ext np_like", "ext other", "r2", "s* >= 0.8 (class-1-like)"):
            if g in out[k]:
                print(k, g, out[k][g])


if __name__ == "__main__":
    main()
