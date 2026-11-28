#!/usr/bin/env python
"""POPKEY P2 reading (registration runs/probes/popkey/adoption_decisions.md section 6.3): final A with the popularity alias off and on on
external set v2 (800) + R2 (392), no answer masking, after ext_gates.py (which writes the answer-raised list before any rank is read;
this script refuses to run without it or when a gate stopped).

Runs (ext_chain_p2.sh; the same reviewed code, bundle and session): ext/A_off_<batch> (alias off) and ext/A_on_<batch> (alias on; its
candidate_dump_alias_off is the in-run off arm on the same rows, reported as the noise-free pair). Per molecule: the answer = the row
whose official key is the label's (ext_v2 labels.parquet, casmi22_exam rr.parquet), rank = the dump's own rank, RR@25.
Lines (6.3 P2): not-hurt -- A' - A paired mean >= -.002 and the class-1-like subset (s* >= .8, the stored pre-pass) >= -.005, reported for
e180 / np_like / other / R2; mechanism -- with >= 15 listed molecules, their mean delta RR > 0 and the unlisted molecules' >= -.003.
Molecule bootstrap (2,000, seed 0) for every mean.

    python -I scripts/probes/popkey/ext_read.py [--final A]
Writes runs/probes/popkey/ext_read.json and ext_rr_alias.parquet (molecule_id, set, subset, high, rr_A_off / rr_A_on / rr_A_inrun_off,
rr_A_pk = the stored final A's RR plus the paired alias effect, for world.py / FINAL-REVIEW's add.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
P = ROOT / "runs/probes/popkey"
EXT = P / "ext"
BATCHES = ("e180", "otherlight", "othernp", "r2")


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def answer_rr(dump_dir, labels):
    c = pd.read_parquet(Path(dump_dir) / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    q = pd.read_parquet(Path(dump_dir) / "queries.parquet", columns=["molecule_id"])
    hit = c[c.official_key.to_numpy(object) == labels.reindex(c.molecule_id).to_numpy(object)]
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
    ap.add_argument("--final", default="A", choices=["A"])
    ap.parse_args()
    gates = json.loads((P / "ext_gates.json").read_text())
    if gates.get("stop") or not (EXT / "raised.parquet").is_file():
        raise SystemExit(f"ext_gates.py stopped or did not write the answer-raised list: {gates.get('stop')}")
    raised = set(pd.read_parquet(EXT / "raised.parquet").molecule_id.astype(str))
    ext_lab = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id")
    r2_lab = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id")
    labels = pd.concat([ext_lab.official_key, r2_lab.official_key])
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id")
    frame = stored[["set", "subset", "high", "s_star", "rr_A"]].copy()
    frame["population"] = pd.concat([ext_lab.population, r2_lab.population]).reindex(frame.index).to_numpy(object)
    for arm, folder in (("off", "A_off_{}/candidate_dump"), ("on", "A_on_{}/candidate_dump"), ("inrun_off", "A_on_{}/candidate_dump_alias_off")):
        s = pd.concat([answer_rr(EXT / folder.format(b), labels) for b in BATCHES])
        if s.index.duplicated().any():
            raise SystemExit(f"{arm}: a molecule in two batches")
        frame[f"rr_A_{arm}"] = s.reindex(frame.index).to_numpy()
    if frame[["rr_A_off", "rr_A_on", "rr_A_inrun_off"]].isna().any().any():
        raise SystemExit("molecules without a reading")
    frame["raised"] = frame.index.isin(raised)
    groups = {"all": np.ones(len(frame), bool)}
    for s in ("e180", "np_like", "other"):
        groups[f"ext {s}"] = ((frame.set == "ext") & (frame.subset == s)).to_numpy()
    groups["r2"] = (frame.set == "r2").to_numpy()
    for s in ("AnalytiCon", "eMolecules"):
        groups[f"r2 {s}"] = ((frame.set == "r2") & (frame.subset == s)).to_numpy()
    groups["class-1-like (s* >= 0.8)"] = frame.high.to_numpy(bool)
    groups["listed (answer raised)"] = frame.raised.to_numpy(bool)
    groups["not listed"] = ~frame.raised.to_numpy(bool)
    for pop in pd.unique(frame.population.dropna()):
        groups[f"population {pop}"] = (frame.population == pop).to_numpy()
    out = {}
    for pair, (a, b) in {"on - off (separate runs)": ("on", "off"), "on - in-run off (same rows)": ("on", "inrun_off")}.items():
        d = (frame[f"rr_A_{a}"] - frame[f"rr_A_{b}"]).to_numpy()
        out[pair] = {g: {"n": int(m.sum()), "off": round(float(frame[f"rr_A_{b}"].to_numpy()[m].mean()), 4),
                         "on": round(float(frame[f"rr_A_{a}"].to_numpy()[m].mean()), 4), "delta": boot(d[m]),
                         "up": int((d[m] > 0).sum()), "down": int((d[m] < 0).sum())} for g, m in groups.items() if m.any()}
    main_pair = out["on - off (separate runs)"]
    n_listed = main_pair.get("listed (answer raised)", {}).get("n", 0)
    lines = {"not_hurt_all": main_pair["all"]["delta"][0] >= -0.002,
             "not_hurt_class1_like": main_pair["class-1-like (s* >= 0.8)"]["delta"][0] >= -0.005,
             "mechanism_listed_n_ge_15": n_listed >= 15,
             "mechanism_listed_gt_0": n_listed >= 15 and main_pair["listed (answer raised)"]["delta"][0] > 0,
             "mechanism_unlisted_ge_-.003": main_pair["not listed"]["delta"][0] >= -0.003}
    lines["passes"] = all(lines.values())
    frame["rr_A_pk"] = np.clip(frame.rr_A.to_numpy() + (frame.rr_A_on - frame.rr_A_off).to_numpy(), 0.0, 1.0)
    frame.reset_index().to_parquet(P / "ext_rr_alias.parquet", index=False)
    rec = {"pairs": out, "lines": lines, "listed": n_listed, "gates": {k: gates[k] for k in ("off_vs_stored",)}}
    (P / "ext_read.json").write_text(json.dumps(rec, indent=1, default=float))
    for g in ("all", "ext e180", "ext np_like", "ext other", "r2", "class-1-like (s* >= 0.8)", "listed (answer raised)", "not listed"):
        print(g, main_pair.get(g))
    print(json.dumps(lines))


if __name__ == "__main__":
    main()
