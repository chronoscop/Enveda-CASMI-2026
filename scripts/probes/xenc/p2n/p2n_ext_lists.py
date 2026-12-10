#!/usr/bin/env python
"""XENC P2': the external molecules' X_P2' lists in the format of P2's external reader read_x_ext.py (TUNE registration appendix R23:
"研究侧重排 → 名单 → P2 的外部读数器"). The converter is P3a's scripts/probes/xenc/p3/p3a_ext_lists.py (sha256 8dc25f31..., its
convert / src / same_w_side imported UNCHANGED, sha256 checked): per molecule and position 1..25 - batch, molecule_id, qidx, s_star,
gate_out, pos, key_w (P2's src_e2e lists unchanged: the W side of P2's external reading) and key_x (the key of the listed row with pos_x = p
when p <= the molecule's listed rows, else key_w at p); the keys of listed rows from P2's src_e2e rows (qidx, pool_id_dump) -> official_key.
No answer is read and no RR is computed here.
Gates (--gate; X-free: the converter's correctness, not X against W; p3a_ext_lists.gate's checks with P2''s stand-in rows):
  L1  the converter on P2's research rows (P2's 15 S0r matchers: deploy/equiv_final/research) = P2's src_l1 lists exactly (every molecule
      and position) and = src_e2e's lists on every molecule P2's level-2 comparison found identical;
  W   key_w rebuilt from the rows' pos_w = the src lists' key_w at every position <= the listed rows;
  Z   P2''s zero stand-in rows (p2n/ext_gate/zero, E1): key_x = key_w on every molecule and position (written: ext_lists_gate/zero/lists_f<b>,
      the input of the external reading's dry-zero run);
  R   P2''s random stand-in rows (p2n/ext_gate/random, E2): pinned positions keep key_w; every key_x of a listed position is one of the
      molecule's listed keys; some positions move.
Modes:
  --gate --out runs/probes/xenc/p2n/ext_lists_gate
  --rows <dir> --out <dir>   a research re-ordering's rows_f<b>.parquet + research.json -> lists_f<b>.parquet + lists.json (refused unless
      the gate record passed with this file's sha256). The X_P2' lists: --rows p2n/ext --out p2n/ext (after p2n_ext_rerank.py --models);
      X_P2's research-side lists (R22-g / R23 (b): the X_P2 side of the external pairing): --rows runs/probes/xenc/p2/deploy/equiv_final/research
      --out runs/probes/xenc/p2n/ext_p2r (= P2's src_l1 lists by gate L1).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ext_lists.py --gate --out runs/probes/xenc/p2n/ext_lists_gate
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
P3 = HERE.parent / "p3"
P3A_LISTS_SHA = "8dc25f31dc33c14717ef321aaa5ac1d327c98a6741ebb0b6d74afc45f5223da2"
EQ = ROOT / "runs/probes/xenc/p2/deploy/equiv_final"
SRC_E2E, SRC_L1, P2_RESEARCH = EQ / "src_e2e", EQ / "src_l1", EQ / "research"
P2N = ROOT / "runs/probes/xenc/p2n"
GATE_ROOT = P2N / "ext_gate"
GATE_OUT = P2N / "ext_lists_gate"
BATCHES = (0, 1, 2, 3, 4)
NAMES = ("e180", "myco", "otherlight", "othernp", "r2")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if sha256(P3 / "p3a_ext_lists.py") != P3A_LISTS_SHA:
    raise SystemExit("p3a_ext_lists.py differs from its tested sha256 8dc25f31...")
sys.path.insert(0, str(P3))
import p3a_ext_lists as P3L  # noqa: E402

sys.path.remove(str(P3))
if Path(P3L.__file__).resolve() != (P3 / "p3a_ext_lists.py").resolve():
    raise SystemExit(f"imported another p3a_ext_lists: {P3L.__file__}")
convert, src, same_w_side = P3L.convert, P3L.src, P3L.same_w_side


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gate(out):
    rec = {"inputs": {}, "L1": {}, "W": {}, "Z": {}, "R": {}, "converter": {"p3a_ext_lists.py": sha256(P3 / "p3a_ext_lists.py")}}
    l2 = json.loads((EQ / "equiv_l2.json").read_text())
    ge = json.loads((GATE_ROOT / "gate.json").read_text()) if (GATE_ROOT / "gate.json").is_file() else {}
    rec["ext_gate (E1-E3)"] = {"file": str(GATE_ROOT / "gate.json"), "sha256": sha256(GATE_ROOT / "gate.json") if (GATE_ROOT / "gate.json").is_file() else None,
                               "pass": ge.get("pass")}
    zdir = out / "zero"
    zdir.mkdir(parents=True, exist_ok=True)
    for b in BATCHES:
        lists, keys = src(b)
        l1_lists, _ = src(b, SRC_L1)
        rec["inputs"][b] = {"src_e2e_lists": sha256(SRC_E2E / f"lists_f{b}.parquet"), "src_e2e_rows": sha256(SRC_E2E / f"rows_f{b}.parquet"),
                            "src_l1_lists": sha256(SRC_L1 / f"lists_f{b}.parquet"), "p2_research_rows": sha256(P2_RESEARCH / f"rows_f{b}.parquet"),
                            "zero_rows": sha256(GATE_ROOT / "zero" / f"rows_f{b}.parquet"), "random_rows": sha256(GATE_ROOT / "random" / f"rows_f{b}.parquet")}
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
            xs, cs = convert(pd.read_parquet(GATE_ROOT / kind / f"rows_f{b}.parquet"), lists, keys)
            rec["W"][f"{kind}_{b}"] = cs["key_w_rebuilt_equal"]
            if kind == "zero":
                rec["Z"][b] = {"converter_checks": cs, "pass": bool(cs["ok"] and (xs.key_x == xs.key_w).all() and same_w_side(xs, lists))}
                xs.to_parquet(zdir / f"lists_f{b}.parquet", index=False)
                rec["Z"][b]["lists_sha256"] = sha256(zdir / f"lists_f{b}.parquet")
            else:
                rec["R"][b] = {"converter_checks": cs, "some positions move": bool(cs["positions_key_x_differs_from_key_w"] > 0),
                               "pass": bool(cs["ok"] and cs["pinned_positions_key_changed"] == 0)}
        log(f"batch {b} ({NAMES[b]}): L1 {rec['L1'][b]['pass']} (src_l1 {rec['L1'][b]['key_x_equal_src_l1']}); Z {rec['Z'][b]['pass']}; R {rec['R'][b]['pass']}")
    rec["R_some_positions_move_in_some_batch"] = bool(any(v["some positions move"] for v in rec["R"].values()))
    rec["W_pass"] = bool(all(v[0] == v[1] for v in rec["W"].values()))
    rec["pass"] = bool(all(v["pass"] for v in rec["L1"].values()) and all(v["pass"] for v in rec["Z"].values())
                       and all(v["pass"] for v in rec["R"].values()) and rec["W_pass"] and rec["R_some_positions_move_in_some_batch"]
                       and ge.get("pass") is True)
    (zdir / "lists.json").write_text(json.dumps({"rows_dir": str(GATE_ROOT / "zero"), "kind": "P2' zero stand-in (E1) lists",
                                                 "lists_sha256": {b: rec["Z"][b]["lists_sha256"] for b in BATCHES},
                                                 "script_sha256": sha256(__file__)}, indent=1) + "\n")
    rec["script_sha256"] = sha256(__file__)
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"external-lists converter gates: L1 {all(v['pass'] for v in rec['L1'].values())}, W {rec['W_pass']}, Z {all(v['pass'] for v in rec['Z'].values())}, "
        f"R {all(v['pass'] for v in rec['R'].values())}, E1-E3 {ge.get('pass')} -> {'PASS' if rec['pass'] else 'FAIL'}")
    return rec["pass"]


def real(rows_dir, out):
    gate_p = GATE_OUT / "gate.json"
    g = json.loads(gate_p.read_text()) if gate_p.is_file() else {}
    if g.get("pass") is not True or g.get("script_sha256") != sha256(__file__):
        raise SystemExit(f"{gate_p}: no passing gate record of this converter (sha256 {sha256(__file__)})")
    rr = json.loads((rows_dir / "research.json").read_text())
    rec = {"rows_dir": str(rows_dir), "research_json_sha256": sha256(rows_dir / "research.json"), "models": rr.get("models"),
           "mask": rr.get("mask"), "gate_json_sha256": sha256(gate_p), "script_sha256": sha256(__file__),
           "converter_sha256": sha256(P3 / "p3a_ext_lists.py"), "batches": {}}
    out.mkdir(parents=True, exist_ok=True)
    for b in BATCHES:
        lists, keys = src(b)
        x, chk = convert(pd.read_parquet(rows_dir / f"rows_f{b}.parquet"), lists, keys)
        if not (chk["ok"] and same_w_side(x, lists)):
            raise SystemExit(f"batch {b}: converter checks failed {chk}")
        x.to_parquet(out / f"lists_f{b}.parquet", index=False)
        rec["batches"][b] = {"converter_checks": {k: v for k, v in chk.items() if k != "positions_key_x_differs_from_key_w"},
                             "src_e2e_lists_sha256": sha256(SRC_E2E / f"lists_f{b}.parquet"), "rows_sha256": sha256(rows_dir / f"rows_f{b}.parquet"),
                             "lists_sha256": sha256(out / f"lists_f{b}.parquet")}
        log(f"batch {b} ({NAMES[b]}): {len(x)} positions, {x.qidx.nunique()} molecules -> lists_f{b}.parquet")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "lists.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gate", action="store_true")
    g.add_argument("--rows", help="a research re-ordering's directory (rows_f<b>.parquet + research.json)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.gate:
        sys.exit(0 if gate(Path(args.out)) else 1)
    real(Path(args.rows), Path(args.out))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
