#!/usr/bin/env python
"""POPKEY B' reading (registration runs/probes/popkey/adoption_decisions.md appendix V; lines as A''s, 6.3 / 6.8): the gated final B with the
popularity alias and each branch's same-run official-key table, external set v2 (800) + R2 (392), after ext_gates_b.py (which writes the
answer-raised list before any B' rank is read; this script refuses to run without it or when a gate stopped).

Per molecule: the answer = the row whose official key is the label's, rank = the dump's own rank in the molecule's branch (high: s* >= .8),
RR@25. Pairs: the main pair is on - same-run off; on - stored final B (runs/probes/final_pair/ext_rr.parquet rr_B, the independent off arm)
is reported with it. Lines: not-hurt -- mean >= -.002, the class-1-like subset (the stored table's high, s* >= .8) >= -.005, e180 /
np_like / other / R2 reported; mechanism -- with >= 15 listed molecules, their mean delta > 0 and the unlisted molecules' >= -.003 (< 15:
"not applicable, to the main session"); consistency -- |mean RR(stored B) - mean RR(same-run off)| <= .003. Molecule bootstrap (2,000,
seed 0) for every mean.

    python -I scripts/probes/popkey/ext_read_b.py [--tag B69] [--on-name B_on69] [--a-table ext_rr_alias_s69.parquet]
Writes runs/probes/popkey/ext_read_<tag>.json and ext_rr_alias_<tag>.parquet: A''s table (ext_read.py, rr_A_pk) with rr_B_on,
rr_B_same_run_off, rr_B_stored and rr_B_pk = the stored final B's RR plus the same-run alias effect (for world.py --ext).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_read as R  # noqa: E402

ROOT = R.ROOT
P = R.P
EXT = R.EXT
BATCHES = R.BATCHES
BRANCHES = ("high", "low")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="B69")
    ap.add_argument("--on-name", default="B_on69")
    ap.add_argument("--a-table", default=str(P / "ext_rr_alias_s69.parquet"), help="A''s reading (rr_A_pk), the base of the output table")
    args = ap.parse_args()
    suffix = f"_{args.tag}"
    gates = json.loads((P / f"ext_gates{suffix}.json").read_text())
    if gates.get("stop") or not (EXT / f"raised{suffix}.parquet").is_file():
        raise SystemExit(f"ext_gates_b.py stopped or did not write the answer-raised list: {gates.get('stop')}")
    lst = pd.read_parquet(EXT / f"raised{suffix}.parquet")
    raised = set(lst.molecule_id[lst.raised_features].astype(str))
    raised_any = set(lst.molecule_id[lst.raised_any].astype(str))
    ext_lab = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id")
    r2_lab = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id")
    labels = pd.concat([ext_lab.official_key, r2_lab.official_key])
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id")
    frame = pd.read_parquet(args.a_table).set_index("molecule_id")
    if not frame.index.equals(stored.index):
        frame = frame.reindex(stored.index)
    frame["rr_B_stored"] = stored.rr_B.reindex(frame.index).to_numpy()
    for arm, sub in (("on", "candidate_dump"), ("same_run_off", "candidate_dump_alias_off")):
        s = pd.concat([R.answer_rr(EXT / f"{args.on_name}_{b}" / f"branch_{br}" / sub, labels) for b in BATCHES for br in BRANCHES])
        if s.index.duplicated().any():
            raise SystemExit(f"{arm}: a molecule in two branches or batches")
        frame[f"rr_B_{arm}"] = s.reindex(frame.index).to_numpy()
    if frame[["rr_B_on", "rr_B_same_run_off", "rr_B_stored"]].isna().any().any():
        raise SystemExit("molecules without a reading")
    frame["raised_B"] = frame.index.isin(raised)
    frame["raised_any_B"] = frame.index.isin(raised_any)
    groups = {"all": np.ones(len(frame), bool)}
    for s in ("e180", "np_like", "other"):
        groups[f"ext {s}"] = ((frame.set == "ext") & (frame.subset == s)).to_numpy()
    groups["r2"] = (frame.set == "r2").to_numpy()
    for s in ("AnalytiCon", "eMolecules"):
        groups[f"r2 {s}"] = ((frame.set == "r2") & (frame.subset == s)).to_numpy()
    groups["class-1-like (s* >= 0.8)"] = frame.high.to_numpy(bool)
    listed = "listed (answer raised, feature columns)"
    groups[listed] = frame.raised_B.to_numpy(bool)
    groups["not listed"] = ~frame.raised_B.to_numpy(bool)
    groups["listed broad (any count)"] = frame.raised_any_B.to_numpy(bool)
    out = {}
    pairs = {"on - same-run off (main)": ("on", "same_run_off"), "on - stored final B": ("on", "stored"),
             "stored final B - same-run off (consistency)": ("stored", "same_run_off")}
    for pair, (a, b) in pairs.items():
        d = (frame[f"rr_B_{a}"] - frame[f"rr_B_{b}"]).to_numpy()
        out[pair] = {g: {"n": int(m.sum()), b: round(float(frame[f"rr_B_{b}"].to_numpy()[m].mean()), 4),
                         a: round(float(frame[f"rr_B_{a}"].to_numpy()[m].mean()), 4), "delta": R.boot(d[m]),
                         "up": int((d[m] > 0).sum()), "down": int((d[m] < 0).sum())} for g, m in groups.items() if m.any()}
    main_pair = out["on - same-run off (main)"]
    n_listed = main_pair.get(listed, {}).get("n", 0)
    lines = {"not_hurt_all": main_pair["all"]["delta"][0] >= -0.002,
             "not_hurt_class1_like": main_pair["class-1-like (s* >= 0.8)"]["delta"][0] >= -0.005,
             "consistency_stored_B_vs_same_run_off": abs(out["stored final B - same-run off (consistency)"]["all"]["delta"][0]) <= 0.003}
    if n_listed >= 15:
        lines["mechanism_listed_gt_0"] = main_pair[listed]["delta"][0] > 0
        lines["mechanism_unlisted_ge_-.003"] = main_pair["not listed"]["delta"][0] >= -0.003
        mechanism = "applies"
    else:
        mechanism = f"not applicable ({n_listed} listed < 15): to the main session"
    lines["passes"] = all(v for v in lines.values() if isinstance(v, bool))
    frame["rr_B_pk"] = np.clip(frame.rr_B_stored.to_numpy() + (frame.rr_B_on - frame.rr_B_same_run_off).to_numpy(), 0.0, 1.0)
    frame.reset_index().to_parquet(P / f"ext_rr_alias{suffix}.parquet", index=False)
    rec = {"pairs": out, "lines": lines, "mechanism": mechanism, "listed": n_listed, "gates_tag": args.tag, "on_name": args.on_name,
           "a_table": args.a_table, "gates": {k: gates[k] for k in ("off_vs_stored_B", "provenance", "branches")}}
    (P / f"ext_read{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    for g in ("all", "ext e180", "ext np_like", "ext other", "r2", "class-1-like (s* >= 0.8)", listed, "not listed"):
        print(g, main_pair.get(g))
    print(json.dumps(lines), mechanism)


if __name__ == "__main__":
    main()
