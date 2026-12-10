#!/usr/bin/env python
"""Re-checker's rerun harness for the revised read_x_ext.py (recheck of review_ext.md F1 / F2, 2026-12-09 20:4x AZ; not part of the
reading).

Runs read_x_ext.py UNCHANGED (its SHA256 pinned below = the revised a58f18f9...; imported as a module, run() called) with every output
path redirected to runs/probes/xenc/p2/ext_read/recheck/rerun/ (never kat/, dry/, review/, revise/ or the formal outputs; the formal
mode itself is not reachable from here):
  kat        read_x_ext --kat                       -> recheck/rerun/kat/kat.json
  dry-w      read_x_ext --dry w                     -> recheck/rerun/dry/w/
  dry-zero   read_x_ext --dry zero                  -> recheck/rerun/dry/zero/
  g5x        RECHECK SUBSTITUTE (not X): key_x := G5x's S-arm dump keys in rank order at the replay's W positions ('' beyond G5x's
             list), exactly as review_ext_rerun.py g5x / revise_ext_check.py g5x build them -> recheck/rerun/dry_g5x/w/
  rev        RECHECK SUBSTITUTE (not X), built to make the clip of F2 active: key_x := key_w reversed within each gate-out molecule's
             list (no answer is read to build it; gate-in molecules keep A' for X and W alike) -> recheck/rerun/dry_rev/w/
For g5x / rev the dry expectations fail by design (d != 0): exit 1 with every quantity written. In every mode the external columns the
world model receives inside x_world (line_world: X / W / P0; switch_world: the same three) are captured and written to
recheck/rerun/<mode>_world_ext_columns.parquet, so that the X column the world model saw can be compared with clip(W + d, 0, 1).
The formal lists' key_x column is never read: read_x_ext.load_lists is only called with x_source 'w' (key_x := key_w, the column is not
loaded) or 'standin' (deploy/kat_e0's zero-output stand-in lists).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/recheck_ext_rerun.py {kat|dry-w|dry-zero|g5x|rev}
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = Path("/root/wt-xenc/scripts/probes/xenc/p2/read_x_ext.py")
SRC_SHA = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"
MODES = ("kat", "dry-w", "dry-zero", "g5x", "rev")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def g5x_keys(M, lists):
    """key_x := G5x's S-arm dump keys in rank order at the lists' (molecule, position); '' where G5x's list is shorter
    (review_ext_rerun.g5x_keys, copied)."""
    import pandas as pd
    parts = []
    for name in M.BATCH_ORDER:
        c = pd.read_parquet(M.ROOT / "runs/probes/deploy5/ext_g5x" / f"G5_{name}" / "candidate_dump" / "candidates.parquet",
                            columns=["molecule_id", "official_key", "rank"])
        c["molecule_id"] = c.molecule_id.astype(str)
        c["official_key"] = c.official_key.astype(str)
        c = c.sort_values(["molecule_id", "rank"], kind="stable")
        top = c.groupby("molecule_id", sort=False).head(M.N_LIST).copy()
        top["pos"] = top.groupby("molecule_id", sort=False).cumcount() + 1
        parts.append(top[["molecule_id", "pos", "official_key"]])
    g = pd.concat(parts, ignore_index=True)
    if g.duplicated(["molecule_id", "pos"]).any():
        raise SystemExit("G5x dumps: a molecule in two batches")
    s = g.set_index(["molecule_id", "pos"]).official_key
    idx = pd.MultiIndex.from_arrays([lists.molecule_id.to_numpy(), lists.pos.to_numpy()])
    return s.reindex(idx).fillna("").to_numpy(object)


def reversed_keys(lists):
    """key_x := key_w reversed within each gate-out molecule's list (positions 1..n -> n..1); gate-in molecules keep key_w."""
    import numpy as np
    out = lists.key_w.to_numpy(object).copy()
    for _, idx in lists.groupby("molecule_id", sort=False).indices.items():
        if bool(lists.gate_out.to_numpy()[idx[0]]):
            order = np.argsort(lists.pos.to_numpy()[idx], kind="stable")
            pos_idx = idx[order]
            out[pos_idx] = lists.key_w.to_numpy(object)[pos_idx[::-1]]
    return out


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: recheck_ext_rerun.py {{{'|'.join(MODES)}}}")
    mode = sys.argv[1]
    if sha256(SRC) != SRC_SHA:
        raise SystemExit("read_x_ext.py is not the revised file under recheck (a58f18f9...)")
    import numpy as np
    import pandas as pd
    spec = importlib.util.spec_from_file_location("read_x_ext", SRC)
    M = importlib.util.module_from_spec(spec)
    sys.modules["read_x_ext"] = M
    spec.loader.exec_module(M)
    rev = M.P2 / "ext_read" / "recheck" / "rerun"
    M.OUT = rev
    M.KAT_DIR = rev / "kat"
    M.DRY_DIR = rev / {"g5x": "dry_g5x", "rev": "dry_rev"}.get(mode, "dry")
    M.OUT_JSON, M.OUT_MD = rev / "NO_formal.json", rev / "NO_formal.md"
    M.OUT_STARTED, M.OUT_STOPPED = rev / "NO_formal.started", rev / "NO_formal_stopped.json"
    M.OUT_RR, M.OUT_RR_MYCO = rev / "NO_formal_rr.parquet", rev / "NO_formal_rr_myco.parquet"
    M.FORMAL_OUTPUTS = (M.OUT_JSON, M.OUT_MD, M.OUT_STARTED, M.OUT_STOPPED, M.OUT_RR, M.OUT_RR_MYCO)
    run_mode = mode
    if mode in ("g5x", "rev"):
        orig = M.load_lists

        def load_lists_sub(x_source):
            if x_source != "w":
                raise SystemExit("the substitute run expects x_source 'w'")
            lists, rep, rec = orig("w")            # key_x := key_w; the formal key_x column is not loaded
            if mode == "g5x":
                lists["key_x"] = g5x_keys(M, lists)
                rec["x_source"] = ("RECHECK SUBSTITUTE (not X): key_x := G5x's S-arm dump keys in rank order at the replay's W positions "
                                   "(S_g5 on the 5090, runs/probes/deploy5/ext_g5x); '' beyond G5x's list")
            else:
                lists["key_x"] = reversed_keys(lists)
                rec["x_source"] = "RECHECK SUBSTITUTE (not X): key_x := key_w reversed within each gate-out molecule's list"
            return lists, rep, rec
        M.load_lists = load_lists_sub
        run_mode = "dry-w"
    # capture the external columns the world model receives inside x_world (X, W, P0 for the line and for the partner switch)
    captured, state = [], {"in_x_world": False}
    orig_line, orig_switch, orig_xw = M.line_world, M.switch_world, M.x_world

    def line_world_cap(C, cold, x, w, p0, with_ext=True):
        if state["in_x_world"] and with_ext:
            captured.append(("line", cold, x[2], w[2], p0[2]))
        return orig_line(C, cold, x, w, p0, with_ext=with_ext)

    def switch_world_cap(C, cold, x, w, p0):
        if state["in_x_world"]:
            captured.append(("switch", cold, x[2], w[2], p0[2]))
        return orig_switch(C, cold, x, w, p0)

    def x_world_cap(C):
        state["in_x_world"] = True
        try:
            return orig_xw(C)
        finally:
            state["in_x_world"] = False
    M.line_world, M.switch_world, M.x_world = line_world_cap, switch_world_cap, x_world_cap
    rev.mkdir(parents=True, exist_ok=True)
    rc = M.run(run_mode)
    if captured:
        cols = {}
        for kind, cold, xs, ws, ps in captured:
            for nm, s in (("X", xs), ("W", ws), ("P0", ps)):
                cols[f"{kind}_{cold}_{nm}"] = s
        df = pd.DataFrame(cols)
        df.index.name = "molecule_id"
        p = rev / f"{mode}_world_ext_columns.parquet"
        df.reset_index().to_parquet(p, index=False)
        print(f"captured {len(captured)} world calls inside x_world -> {p} ({sha256(p)}); finite {bool(np.isfinite(df.to_numpy()).all())}",
              flush=True)
    print(f"recheck rerun {mode}: exit {rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
