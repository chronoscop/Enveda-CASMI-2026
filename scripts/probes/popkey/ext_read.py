#!/usr/bin/env python
"""POPKEY P2 reading (registration runs/probes/popkey/adoption_decisions.md sections 6.3, 6.8 and 6.9): final A with the popularity alias
off and on, external set v2 (800) + R2 (392), no answer masking, after ext_gates.py (which writes the answer-raised list before any on-arm
rank is read; this script refuses to run without it or when a gate stopped).

Runs (ext_sched.py): ext/<on-name>_<batch> (alias on; its candidate_dump_alias_off is the same run's official-key table on the same rows;
6.9: A_on69, the revised code, the earlier A_on_<batch> sealed) and ext/A_off_<batch> (alias off, an independent run). Per molecule: the answer = the row whose official key is the
label's (ext_v2 labels.parquet, casmi22_exam rr.parquet), rank = the dump's own rank, RR@25.
Pairs (6.8 M3): the main pair is on - same-run off (it decides the lines and rr_A_pk); on - independent off run is reported with it.
Lines: not-hurt -- A' - A mean >= -.002, the class-1-like subset (s* >= .8, the stored pre-pass) >= -.005, e180 / np_like / other / R2
reported; mechanism -- with >= 15 listed molecules (the feature-column list), their mean delta > 0 and the unlisted molecules' >= -.003
(< 15 listed: "not applicable, to the main session", not a failure); consistency (6.8) -- |mean RR(independent off) - mean RR(same-run
off)| <= .003. Molecule bootstrap (2,000, seed 0) for every mean.

    python -I scripts/probes/popkey/ext_read.py [--tag s69] [--on-name A_on69]
Writes runs/probes/popkey/ext_read_<tag>.json and ext_rr_alias_<tag>.parquet (molecule_id, set, subset, high, rr_A_on / rr_A_same_run_off /
rr_A_off_run, rr_A_pk = the stored final A's RR plus the same-run alias effect, for world.py --ext / FINAL-REVIEW's add.py).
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
    ap.add_argument("--tag", default="s69")
    ap.add_argument("--on-name", default="A_on69", help="run name prefix of the alias-on runs (6.9; the A_on_<batch> of 6.8 are sealed)")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    gates = json.loads((P / f"ext_gates{suffix}.json").read_text())
    if gates.get("stop") or not (EXT / f"raised{suffix}.parquet").is_file():
        raise SystemExit(f"ext_gates.py stopped or did not write the answer-raised list: {gates.get('stop')}")
    lst = pd.read_parquet(EXT / f"raised{suffix}.parquet")
    raised = set(lst.molecule_id[lst.raised_features].astype(str))
    raised_any = set(lst.molecule_id[lst.raised_any].astype(str))
    ext_lab = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id")
    r2_lab = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id")
    labels = pd.concat([ext_lab.official_key, r2_lab.official_key])
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id")
    frame = stored[["set", "subset", "high", "s_star", "rr_A"]].copy()
    frame["population"] = pd.concat([ext_lab.population, r2_lab.population]).reindex(frame.index).to_numpy(object)
    for arm, folder in (("on", args.on_name + "_{}/candidate_dump"), ("same_run_off", args.on_name + "_{}/candidate_dump_alias_off"),
                        ("off_run", "A_off_{}/candidate_dump")):
        s = pd.concat([answer_rr(EXT / folder.format(b), labels) for b in BATCHES])
        if s.index.duplicated().any():
            raise SystemExit(f"{arm}: a molecule in two batches")
        frame[f"rr_A_{arm}"] = s.reindex(frame.index).to_numpy()
    if frame[["rr_A_on", "rr_A_same_run_off", "rr_A_off_run"]].isna().any().any():
        raise SystemExit("molecules without a reading")
    frame["raised"] = frame.index.isin(raised)
    frame["raised_any"] = frame.index.isin(raised_any)
    groups = {"all": np.ones(len(frame), bool)}
    for s in ("e180", "np_like", "other"):
        groups[f"ext {s}"] = ((frame.set == "ext") & (frame.subset == s)).to_numpy()
    groups["r2"] = (frame.set == "r2").to_numpy()
    for s in ("AnalytiCon", "eMolecules"):
        groups[f"r2 {s}"] = ((frame.set == "r2") & (frame.subset == s)).to_numpy()
    groups["class-1-like (s* >= 0.8)"] = frame.high.to_numpy(bool)
    groups["listed (answer raised, feature columns)"] = frame.raised.to_numpy(bool)
    groups["not listed"] = ~frame.raised.to_numpy(bool)
    groups["listed broad (any count)"] = frame.raised_any.to_numpy(bool)
    for pop in pd.unique(frame.population.dropna()):
        groups[f"population {pop}"] = (frame.population == pop).to_numpy()
    out = {}
    pairs = {"on - same-run off (main)": ("on", "same_run_off"), "on - independent off run": ("on", "off_run"),
             "independent off run - same-run off (consistency)": ("off_run", "same_run_off")}
    for pair, (a, b) in pairs.items():
        d = (frame[f"rr_A_{a}"] - frame[f"rr_A_{b}"]).to_numpy()
        out[pair] = {g: {"n": int(m.sum()), b: round(float(frame[f"rr_A_{b}"].to_numpy()[m].mean()), 4),
                         a: round(float(frame[f"rr_A_{a}"].to_numpy()[m].mean()), 4), "delta": boot(d[m]),
                         "up": int((d[m] > 0).sum()), "down": int((d[m] < 0).sum())} for g, m in groups.items() if m.any()}
    main_pair = out["on - same-run off (main)"]
    listed = "listed (answer raised, feature columns)"
    n_listed = main_pair.get(listed, {}).get("n", 0)
    lines = {"not_hurt_all": main_pair["all"]["delta"][0] >= -0.002,
             "not_hurt_class1_like": main_pair["class-1-like (s* >= 0.8)"]["delta"][0] >= -0.005,
             "consistency_independent_vs_same_run_off": abs(out["independent off run - same-run off (consistency)"]["all"]["delta"][0]) <= 0.003}
    if n_listed >= 15:
        lines["mechanism_listed_gt_0"] = main_pair[listed]["delta"][0] > 0
        lines["mechanism_unlisted_ge_-.003"] = main_pair["not listed"]["delta"][0] >= -0.003
        mechanism = "applies"
    else:
        mechanism = f"not applicable ({n_listed} listed < 15): to the main session"
    lines["passes"] = all(v for v in lines.values() if isinstance(v, bool))
    frame["rr_A_pk"] = np.clip(frame.rr_A.to_numpy() + (frame.rr_A_on - frame.rr_A_same_run_off).to_numpy(), 0.0, 1.0)
    frame.reset_index().to_parquet(P / f"ext_rr_alias{suffix}.parquet", index=False)
    rec = {"pairs": out, "lines": lines, "mechanism": mechanism, "listed": n_listed, "gates_tag": args.tag, "on_name": args.on_name,
           "gates": {k: gates[k] for k in ("off_vs_stored", "provenance")}}
    (P / f"ext_read{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    for g in ("all", "ext e180", "ext np_like", "ext other", "r2", "class-1-like (s* >= 0.8)", listed, "not listed"):
        print(g, main_pair.get(g))
    print(json.dumps(lines), mechanism)


if __name__ == "__main__":
    main()
