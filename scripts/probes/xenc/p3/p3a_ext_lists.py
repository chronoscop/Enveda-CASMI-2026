#!/usr/bin/env python
"""XENC P3a: the external molecules' X_a lists in the external reading's format (TUNE registration appendix R21: d_ext, T_tims, T_NP and
X6 read X_a's external lists the way P2 reads X's). P2's external reading input is the submission-side replay's
runs/probes/xenc/p2/deploy/equiv_final/src_e2e/lists_f<b>.parquet (per molecule and position 1..25: molecule_id, qidx, s_star, gate_out,
key_w = W's S list, key_x = XENC's S list; P2 handback_deploy.md 4.x). P3a has no submission-side T1r, so X_a's lists come from the
research re-ordering (p3a_ext_rerank.py rows_f<b>.parquet: batch, qidx, pool_id = the G6 dump's pool id, pos_w, pos_x, ...) through this
converter:
  W side      molecule_id, qidx, s_star, gate_out, pos, key_w: P2's src_e2e lists unchanged (the same G6 run and S lists P2's reading pairs
              its X with, so P3a's d_ext is paired with the same W);
  key of a listed row   P2's src_e2e rows: (qidx, pool_id_dump) -> official_key;
  key_x at p  the key of the listed row with pos_x = p when p <= the molecule's listed rows (the top K = 50 non-vetoed rows), else key_w
              at p (rows after K keep W's order; vetoed rows never sit between non-vetoed ones: P2's export check).
No answer is read and no RR is computed here.
Gates (--gate; X-free; the converter's correctness, not X against W):
  L1  the converter on P2's research rows (S0r's 15 matchers: equiv_final/research) = P2's src_l1 lists exactly (every molecule and
      position; src_l1 = the submission code on the research evidence, P2's level-1 gate passed 1,353 / 1,353), and = src_e2e's lists
      on every molecule P2's level-2 comparison found identical (equiv_l2.json; the differing ones are listed, not required);
  W   key_w rebuilt from research rows' pos_w = the src lists' key_w at every position <= the listed rows (P2's and P3a's rows);
  Z   P3a's zero stand-in rows (ext_gate/zero, E1): key_x = key_w on every molecule and position;
  R   P3a's random stand-in rows (ext_gate/random, E2): key_x at a pinned row's position = key_w there; key_x at a listed position is
      a key of one of the molecule's listed rows; some positions move.
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_ext_lists.py --gate --out runs/probes/xenc/p3/t1r/ext_lists_gate
    .venv/bin/python -I -B .../p3a_ext_lists.py --rows runs/probes/xenc/p3/t1r/ext --out runs/probes/xenc/p3/t1r/ext   (after the real
        re-ordering; writes lists_f<b>.parquet + lists.json next to rows_f<b>.parquet)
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
EQ = ROOT / "runs/probes/xenc/p2/deploy/equiv_final"
SRC_E2E, SRC_L1, P2_RESEARCH = EQ / "src_e2e", EQ / "src_l1", EQ / "research"
GATE_ROOT = ROOT / "runs/probes/xenc/p3/t1r/ext_gate"
BATCHES = (0, 1, 2, 3, 4)
NAMES = ("e180", "myco", "otherlight", "othernp", "r2")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def convert(rows, lists, keys):
    """(X lists in P2's lists format, checks). rows: research rows of one batch; lists / keys: P2's src_e2e lists / rows of that batch."""
    r = rows[["qidx", "pool_id", "pos_w", "pos_x", "pinned"]].copy()
    k = keys[["qidx", "pool_id_dump", "official_key", "pos_w"]].rename(columns={"pool_id_dump": "pool_id", "pos_w": "pos_w_src"})
    if k.duplicated(["qidx", "pool_id"]).any() or r.duplicated(["qidx", "pool_id"]).any():
        raise SystemExit("duplicate (qidx, pool_id) rows")
    m = r.merge(k, on=["qidx", "pool_id"], how="left", validate="one_to_one")
    chk = {"rows": int(len(r)), "rows_without_key": int(m.official_key.isna().sum()),
           "rows_pos_w_differ_from_src": int((m.pos_w.to_numpy() != m.pos_w_src.to_numpy()).sum()),
           "molecules_lists": int(lists.qidx.nunique()), "molecules_rows": int(r.qidx.nunique())}
    gq = r.groupby("qidx")
    if not (all(sorted(v) == list(range(1, len(v) + 1)) for v in gq.pos_x.apply(list))
            and all(sorted(v) == list(range(1, len(v) + 1)) for v in gq.pos_w.apply(list))):
        raise SystemExit("pos_w / pos_x are not a permutation of 1..n within every molecule")
    xk = m[["qidx", "pos_x", "official_key"]].rename(columns={"pos_x": "pos", "official_key": "key_x_new"})
    wk = m[["qidx", "pos_w", "official_key"]].rename(columns={"pos_w": "pos", "official_key": "key_w_rows"})
    out = lists.drop(columns=["key_x"]).merge(xk, on=["qidx", "pos"], how="left").merge(wk, on=["qidx", "pos"], how="left")
    listed = out.key_w_rows.notna().to_numpy()
    chk["positions"] = int(len(out))
    chk["positions_from_listed_rows"] = int(listed.sum())
    chk["key_w_rebuilt_equal"] = [int((out.key_w_rows.to_numpy()[listed] == out.key_w.to_numpy()[listed]).sum()), int(listed.sum())]
    out["key_x"] = np.where(out.key_x_new.notna().to_numpy(), out.key_x_new.to_numpy(object), out.key_w.to_numpy(object))
    chk["positions_key_x_beyond_listed_rows"] = int((~out.key_x_new.notna()).sum())
    out = out[["batch", "molecule_id", "qidx", "s_star", "gate_out", "pos", "key_w", "key_x"]]
    pin = m[m.pinned & (m.pos_w <= 25)][["qidx", "pos_w"]].rename(columns={"pos_w": "pos"})
    pin = pin.merge(out[["qidx", "pos", "key_w", "key_x"]], on=["qidx", "pos"], how="left")
    chk["pinned_positions_le25"] = int(len(pin))
    chk["pinned_positions_key_changed"] = int((pin.key_w != pin.key_x).sum())
    keys_of = m.groupby("qidx").official_key.apply(set).to_dict()
    perm_bad = int(sum(1 for q, g in out[listed].groupby("qidx") if not set(g.key_x) <= keys_of.get(q, set())))
    chk["molecules_key_x_outside_their_listed_rows"] = perm_bad
    chk["positions_key_x_differs_from_key_w"] = int((out.key_x != out.key_w).sum())
    chk["ok"] = bool(chk["rows_without_key"] == 0 and chk["rows_pos_w_differ_from_src"] == 0 and chk["key_w_rebuilt_equal"][0] == chk["key_w_rebuilt_equal"][1]
                     and chk["molecules_rows"] <= chk["molecules_lists"] and perm_bad == 0 and chk["pinned_positions_key_changed"] == 0)
    return out, chk


def src(b, d=SRC_E2E):
    return pd.read_parquet(d / f"lists_f{b}.parquet"), pd.read_parquet(d / f"rows_f{b}.parquet")


def same_w_side(a, b):
    cols = ["batch", "molecule_id", "qidx", "s_star", "gate_out", "pos", "key_w"]
    a, b = a[cols].sort_values(["qidx", "pos"]).reset_index(drop=True), b[cols].sort_values(["qidx", "pos"]).reset_index(drop=True)
    return bool(a.equals(b))


def gate(out):
    rec = {"inputs": {}, "L1": {}, "W": {}, "Z": {}, "R": {}}
    l2 = json.loads((EQ / "equiv_l2.json").read_text())
    for b in BATCHES:
        lists, keys = src(b)
        l1_lists, _ = src(b, SRC_L1)
        rec["inputs"][b] = {"src_e2e_lists": sha256(SRC_E2E / f"lists_f{b}.parquet"), "src_e2e_rows": sha256(SRC_E2E / f"rows_f{b}.parquet"),
                            "src_l1_lists": sha256(SRC_L1 / f"lists_f{b}.parquet"), "p2_research_rows": sha256(P2_RESEARCH / f"rows_f{b}.parquet"),
                            "zero_rows": sha256(GATE_ROOT / "zero" / f"rows_f{b}.parquet"), "random_rows": sha256(GATE_ROOT / "random" / f"rows_f{b}.parquet")}
        # L1: P2's research rows through the converter = P2's src_l1 lists (exact), = src_e2e on its level-2-identical molecules
        x, chk = convert(pd.read_parquet(P2_RESEARCH / f"rows_f{b}.parquet"), lists, keys)
        a = x.sort_values(["qidx", "pos"]).reset_index(drop=True)
        l1 = l1_lists.sort_values(["qidx", "pos"]).reset_index(drop=True)
        e2 = lists.sort_values(["qidx", "pos"]).reset_index(drop=True)
        diff_mols = {int(d_["qidx"]) for d_ in l2["batches"][str(b)].get("molecules_near_tie_only", []) + l2["batches"][str(b)].get("molecules_not_near_tie", [])}
        mol_e2_diff = set(a.qidx[(a.key_x.to_numpy() != e2.key_x.to_numpy())].astype(int))
        rec["L1"][b] = {"converter_checks": chk, "w_side_equal_src_l1": same_w_side(x, l1_lists),
                        "key_x_equal_src_l1": [int((a.key_x.to_numpy() == l1.key_x.to_numpy()).sum()), int(len(a))],
                        "molecules_key_x_differ_src_e2e": sorted(mol_e2_diff), "molecules_differing_in_p2_level2": sorted(diff_mols),
                        "src_e2e_differences_within_p2_level2_list": bool(mol_e2_diff <= diff_mols),
                        "positions_x_ne_w": int((a.key_x != a.key_w).sum())}
        rec["L1"][b]["pass"] = bool(chk["ok"] and rec["L1"][b]["w_side_equal_src_l1"] and rec["L1"][b]["key_x_equal_src_l1"][0] == len(a)
                                    and len(a) == len(l1) and rec["L1"][b]["src_e2e_differences_within_p2_level2_list"])
        # Z / R / W on P3a's stand-in rows
        for kind, tag in (("zero", "Z"), ("random", "R")):
            xs, cs = convert(pd.read_parquet(GATE_ROOT / kind / f"rows_f{b}.parquet"), lists, keys)
            rec["W"][f"{kind}_{b}"] = cs["key_w_rebuilt_equal"]
            if kind == "zero":
                rec["Z"][b] = {"converter_checks": cs, "positions_x_ne_w": int((xs.key_x != xs.key_w).sum()),
                               "pass": bool(cs["ok"] and (xs.key_x == xs.key_w).all())}
            else:
                rec["R"][b] = {"converter_checks": cs, "positions_x_ne_w": int((xs.key_x != xs.key_w).sum()),
                               "pass": bool(cs["ok"] and cs["pinned_positions_key_changed"] == 0 and cs["positions_key_x_differs_from_key_w"] > 0)}
        log(f"batch {b} ({NAMES[b]}): L1 {rec['L1'][b]['pass']} (src_l1 {rec['L1'][b]['key_x_equal_src_l1']}, src_e2e differing molecules "
            f"{rec['L1'][b]['molecules_key_x_differ_src_e2e']} within P2's level-2 list {sorted(diff_mols)}); Z {rec['Z'][b]['pass']}; R {rec['R'][b]['pass']} "
            f"(moved positions {rec['R'][b]['positions_x_ne_w']})")
    rec["W_pass"] = bool(all(v[0] == v[1] for v in rec["W"].values()))
    rec["pass"] = bool(all(v["pass"] for v in rec["L1"].values()) and all(v["pass"] for v in rec["Z"].values())
                       and all(v["pass"] for v in rec["R"].values()) and rec["W_pass"])
    rec["script_sha256"] = sha256(__file__)
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"external-lists converter gates: L1 {all(v['pass'] for v in rec['L1'].values())}, W {rec['W_pass']}, Z {all(v['pass'] for v in rec['Z'].values())}, "
        f"R {all(v['pass'] for v in rec['R'].values())} -> {'PASS' if rec['pass'] else 'FAIL'}")
    return rec["pass"]


def real(rows_dir, out):
    gate_p = ROOT / "runs/probes/xenc/p3/t1r/ext_lists_gate/gate.json"
    g = json.loads(gate_p.read_text()) if gate_p.is_file() else {}
    if g.get("pass") is not True or g.get("script_sha256") != sha256(__file__):
        raise SystemExit(f"{gate_p}: no passing gate record of this converter (sha256 {sha256(__file__)})")
    rr = json.loads((rows_dir / "research.json").read_text())
    rec = {"rows_dir": str(rows_dir), "research_json_sha256": sha256(rows_dir / "research.json"), "models": rr.get("models"),
           "gate_json_sha256": sha256(gate_p), "script_sha256": sha256(__file__), "batches": {}}
    out.mkdir(parents=True, exist_ok=True)
    for b in BATCHES:
        lists, keys = src(b)
        x, chk = convert(pd.read_parquet(rows_dir / f"rows_f{b}.parquet"), lists, keys)
        if not chk["ok"]:
            raise SystemExit(f"batch {b}: converter checks failed {chk}")
        x.to_parquet(out / f"lists_f{b}.parquet", index=False)
        rec["batches"][b] = {"converter_checks": chk, "src_e2e_lists_sha256": sha256(SRC_E2E / f"lists_f{b}.parquet"),
                             "rows_sha256": sha256(rows_dir / f"rows_f{b}.parquet"), "lists_sha256": sha256(out / f"lists_f{b}.parquet")}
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
    main()
