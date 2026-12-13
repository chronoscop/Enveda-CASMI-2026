#!/usr/bin/env python
"""XENC-M: the external molecules' X_M lists in the external reading's format (TUNE registration appendix R22-f / R22-g). P3a's converter
scripts/probes/xenc/p3/p3a_ext_lists.py (sha256 pinned below) is imported UNCHANGED for its pure functions convert / src / same_w_side
(p3a_ext_lists.py:56-100): the W side (molecule_id, qidx, s_star, gate_out, pos, key_w) = P2's submission-side replay lists
runs/probes/xenc/p2/deploy/equiv_final/src_e2e/lists_f<b>.parquet unchanged (the same G6 run and S lists P2's reading pairs its X with),
the key of a listed row from src_e2e's rows ((qidx, pool_id_dump) -> official_key), key_x at p = the key of the listed row with pos_x = p
(p <= the molecule's listed rows), else key_w at p. No answer is read and no RR is computed here.
Inputs: m_ext_rerank.py's rows_f<b>.parquet (batch, qidx, pool_id = the G6 dump's pool id, pos_w, pos_x, pinned, ...).
Gates (--gate; X-free; the converter's correctness and the stand-ins, not X_M against W):
  L1  (R22-f "名单闸 L1") the converter on P2's research rows (S0r's 15 matchers: deploy/equiv_final/research) = P2's src_l1 lists exactly
      (every molecule and position; src_l1 = the submission code on the research evidence, P2's level-1 gate 1,353 / 1,353), its W side
      = src_l1's, and = src_e2e on every molecule P2's level-2 comparison found identical (equiv_l2.json);
  W   key_w rebuilt from the stand-in rows' pos_w = the src lists' key_w at every listed position (zero and random rows);
  Z   the zero stand-in rows (m/ext_gate/zero, E1): key_x = key_w on every molecule and position;
  R   the random stand-in rows (m/ext_gate/random, E2): key_x at a pinned row's position = key_w there; key_x at a listed position is a key
      of one of the molecule's listed rows; some positions move.
X_P2's research-side lists for R22-g (ii) (S7: the same ext_export evidence as X_M's): --p2-research converts P2's research rows the same
way (by L1 they equal src_l1 position for position) -> runs/probes/xenc/m/ext_p2research/lists_f<b>.parquet; only the reading's --vs-p2
external pairing reads them.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_ext_lists.py --gate --out runs/probes/xenc/m/ext_lists_gate
    .venv/bin/python -I -B .../m_ext_lists.py --rows runs/probes/xenc/m/ext --out runs/probes/xenc/m/ext      (after the real re-ordering)
    .venv/bin/python -I -B .../m_ext_lists.py --p2-research --out runs/probes/xenc/m/ext_p2research
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/root/Enveda-CASMI-2026")
OUT = Path(os.environ.get("XENC_M_OUT", str(ROOT / "runs/probes/xenc/m")))
P3A_LISTS = HERE.parent / "p3" / "p3a_ext_lists.py"
P3A_LISTS_SHA = "8dc25f31dc33c14717ef321aaa5ac1d327c98a6741ebb0b6d74afc45f5223da2"     # handback_p3a.md section 5 (gate a680c456...)
EQ = ROOT / "runs/probes/xenc/p2/deploy/equiv_final"
SRC_E2E, SRC_L1, P2_RESEARCH = EQ / "src_e2e", EQ / "src_l1", EQ / "research"
GATE_ROOT = Path(os.environ.get("XENC_M_EXT_GATE", str(OUT / "ext_gate")))
GATE_OUT = OUT / "ext_lists_gate"
BATCHES = (0, 1, 2, 3, 4)
NAMES = ("e180", "myco", "otherlight", "othernp", "r2")


def _load_p3a():
    import hashlib
    h = hashlib.sha256(P3A_LISTS.read_bytes()).hexdigest()
    if h != P3A_LISTS_SHA:
        raise SystemExit(f"{P3A_LISTS}: sha256 {h} is not the pinned {P3A_LISTS_SHA}")
    spec = importlib.util.spec_from_file_location("p3a_ext_lists_pinned", P3A_LISTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _load_p3a()
convert, src, same_w_side, sha256, log = PL.convert, PL.src, PL.same_w_side, PL.sha256, PL.log


def gate(out, gate_root=GATE_ROOT):
    rec = {"inputs": {}, "L1": {}, "W": {}, "Z": {}, "R": {}, "stand-in rows": str(gate_root)}
    l2 = json.loads((EQ / "equiv_l2.json").read_text())
    for b in BATCHES:
        lists, keys = src(b)
        l1_lists, _ = src(b, SRC_L1)
        rec["inputs"][b] = {"src_e2e_lists": sha256(SRC_E2E / f"lists_f{b}.parquet"), "src_e2e_rows": sha256(SRC_E2E / f"rows_f{b}.parquet"),
                            "src_l1_lists": sha256(SRC_L1 / f"lists_f{b}.parquet"), "p2_research_rows": sha256(P2_RESEARCH / f"rows_f{b}.parquet"),
                            "zero_rows": sha256(gate_root / "zero" / f"rows_f{b}.parquet"), "random_rows": sha256(gate_root / "random" / f"rows_f{b}.parquet")}
        x, chk = convert(pd.read_parquet(P2_RESEARCH / f"rows_f{b}.parquet"), lists, keys)
        a = x.sort_values(["qidx", "pos"]).reset_index(drop=True)
        l1 = l1_lists.sort_values(["qidx", "pos"]).reset_index(drop=True)
        e2 = lists.sort_values(["qidx", "pos"]).reset_index(drop=True)
        diff_mols = {int(d_["qidx"]) for d_ in l2["batches"][str(b)].get("molecules_near_tie_only", []) + l2["batches"][str(b)].get("molecules_not_near_tie", [])}
        mol_e2_diff = set(a.qidx[(a.key_x.to_numpy() != e2.key_x.to_numpy())].astype(int))
        rec["L1"][b] = {"converter_checks": chk, "w_side_equal_src_l1": same_w_side(x, l1_lists),
                        "key_x_equal_src_l1": [int((a.key_x.to_numpy() == l1.key_x.to_numpy()).sum()), int(len(a))],
                        "molecules_key_x_differ_src_e2e": sorted(mol_e2_diff), "molecules_differing_in_p2_level2": sorted(diff_mols),
                        "src_e2e_differences_within_p2_level2_list": bool(mol_e2_diff <= diff_mols)}
        rec["L1"][b]["pass"] = bool(chk["ok"] and rec["L1"][b]["w_side_equal_src_l1"] and rec["L1"][b]["key_x_equal_src_l1"][0] == len(a)
                                    and len(a) == len(l1) and rec["L1"][b]["src_e2e_differences_within_p2_level2_list"])
        for kind, tag in (("zero", "Z"), ("random", "R")):
            xs, cs = convert(pd.read_parquet(gate_root / kind / f"rows_f{b}.parquet"), lists, keys)
            rec["W"][f"{kind}_{b}"] = cs["key_w_rebuilt_equal"]
            if kind == "zero":
                rec["Z"][b] = {"converter_checks": cs, "positions_x_ne_w": int((xs.key_x != xs.key_w).sum()),
                               "pass": bool(cs["ok"] and (xs.key_x == xs.key_w).all())}
            else:
                rec["R"][b] = {"converter_checks": cs, "positions_x_ne_w": int((xs.key_x != xs.key_w).sum()),
                               "pass": bool(cs["ok"] and cs["pinned_positions_key_changed"] == 0 and cs["positions_key_x_differs_from_key_w"] > 0)}
        log(f"batch {b} ({NAMES[b]}): L1 {rec['L1'][b]['pass']} (src_l1 {rec['L1'][b]['key_x_equal_src_l1']}); Z {rec['Z'][b]['pass']}; "
            f"R {rec['R'][b]['pass']} (moved positions {rec['R'][b]['positions_x_ne_w']})")
    rec["W_pass"] = bool(all(v[0] == v[1] for v in rec["W"].values()))
    rec["pass"] = bool(all(v["pass"] for v in rec["L1"].values()) and all(v["pass"] for v in rec["Z"].values())
                       and all(v["pass"] for v in rec["R"].values()) and rec["W_pass"])
    rec["script_sha256"] = sha256(__file__)
    rec["p3a_ext_lists_sha256 (imported)"] = sha256(P3A_LISTS)
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"external-lists converter gates: L1 {all(v['pass'] for v in rec['L1'].values())}, W {rec['W_pass']}, Z {all(v['pass'] for v in rec['Z'].values())}, "
        f"R {all(v['pass'] for v in rec['R'].values())} -> {'PASS' if rec['pass'] else 'FAIL'}")
    return rec["pass"]


def gate_ok():
    gp = GATE_OUT / "gate.json"
    g = json.loads(gp.read_text()) if gp.is_file() else {}
    if g.get("pass") is not True or g.get("script_sha256") != sha256(__file__):
        raise SystemExit(f"{gp}: no passing gate record of this converter (sha256 {sha256(__file__)})")
    return gp


def convert_dir(rows_dir, out, what):
    gp = gate_ok()
    rr = json.loads((rows_dir / "research.json").read_text())
    rec = {"what": what, "rows_dir": str(rows_dir), "research_json_sha256": sha256(rows_dir / "research.json"), "models": rr.get("models"),
           "gate_json_sha256": sha256(gp), "script_sha256": sha256(__file__), "batches": {}}
    out.mkdir(parents=True, exist_ok=True)
    for b in BATCHES:
        lists, keys = src(b)
        x, chk = convert(pd.read_parquet(rows_dir / f"rows_f{b}.parquet"), lists, keys)
        if not chk["ok"]:
            raise SystemExit(f"batch {b}: converter checks failed {chk}")
        x.to_parquet(out / f"lists_f{b}.parquet", index=False)
        rec["batches"][b] = {"converter_checks": chk, "src_e2e_lists_sha256": sha256(SRC_E2E / f"lists_f{b}.parquet"),
                             "rows_sha256": sha256(rows_dir / f"rows_f{b}.parquet"), "lists_sha256": sha256(out / f"lists_f{b}.parquet")}
        if what == "X_P2 research-side lists (R22-g (ii), S7)":
            l1 = src(b, SRC_L1)[0].sort_values(["qidx", "pos"]).reset_index(drop=True)
            a = x.sort_values(["qidx", "pos"]).reset_index(drop=True)
            rec["batches"][b]["equal_src_l1 (L1)"] = bool(len(a) == len(l1) and np.array_equal(a.key_x.to_numpy(), l1.key_x.to_numpy())
                                                         and same_w_side(x, src(b, SRC_L1)[0]))
            if not rec["batches"][b]["equal_src_l1 (L1)"]:
                raise SystemExit(f"batch {b}: P2's research lists differ from src_l1")
        log(f"batch {b} ({NAMES[b]}): {len(x)} positions, {x.qidx.nunique()} molecules -> lists_f{b}.parquet")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "lists.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gate", action="store_true")
    g.add_argument("--rows", help="m_ext_rerank.py's output directory (rows_f<b>.parquet + research.json)")
    g.add_argument("--p2-research", action="store_true", help="X_P2's research-side lists from P2's equiv_final/research rows")
    ap.add_argument("--gate-root", default=str(GATE_ROOT), help="--gate: the stand-in rows (m_ext_rerank --gate output)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.gate:
        sys.exit(0 if gate(Path(args.out), Path(args.gate_root)) else 1)
    if args.p2_research:
        convert_dir(P2_RESEARCH, Path(args.out), "X_P2 research-side lists (R22-g (ii), S7)")
        return
    convert_dir(Path(args.rows), Path(args.out), "X_M research-side lists")


if __name__ == "__main__":
    main()
