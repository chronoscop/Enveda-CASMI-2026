#!/usr/bin/env python
"""XENC-M offline replay on the external sets with the submission's own code (casmi.submission.xenc with an "arch": "xenc_m" overlay;
TUNE registration R22-h, R22 supplement 10): replay_xenc.py's inputs (batch_objects: the S_g6' run G6's candidate dumps and each batch's
data_dir turned into the objects v3.run hands to XENC; research_evidence_hook: the research export's per-peak evidence in the submission's
layout) with the molecule's s* given to XencRun (XencRun.s_star = the dump's queries s_star, as v3.run gives the gate's), then the same
XencRun call the notebook makes. Outputs as replay_xenc.py: rows_f<b>.parquet (XencRun.rows_frame + a_u, batch, qidx, the dump's pool_id),
lists_f<b>.parquet, replay.json.
  --evidence-from ROOT   level 1 (the research evidence; with --matcher-device cpu the research's own scoring chunks and device)
  (default)              level 2 (the submission computes its evidence with the five final forward models)
  --kat-mshift           KAT-Mshift / KAT-Mmask, the submission half (R22-f; with --evidence-from): every block's XENC-M inputs captured
                         (XencRun.input_hook) and compared, list by list, with the research data unit ext_b<b> of the same molecule
                         (/root/wt-xenc/scripts/probes/xenc/m/m_data.py): the rows (dump pool id, position), the pins (= the research's
                         CV N2-rule pins, K_train of the overlay), u, final, a_lin, a_u, n_mov, n_spec, active, leader, phi, s*, the
                         CLS entries and every array of make_batch (per list) bit for bit; shifted lists: rows with a_u != a_lin = rows
                         with final != u; unshifted lists: a_u = a_lin on every row; the batches othernp and R2 must carry shifted rows.
No answer is read; no RR or other statistic of X is computed here.

    .venv/bin/python -I -B replay_xm.py --overlay DIR --out DIR [--evidence-from runs/probes/xenc/p2/ext_export --matcher-device cpu --kat-mshift]
    .venv/bin/python -I -B replay_xm.py --overlay DIR --batches 1 --run-dir DIR --data-dir DIR --out DIR     (the integrated equivalence run)
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import replay_xenc as RX  # noqa: E402
from casmi.submission import xenc as X  # noqa: E402

RESEARCH_M = Path("/root/wt-xenc/scripts/probes/xenc/m")
BATCH_KEYS = ("n_lists", "Km", "row_valid", "a_lin", "phi_raw", "active", "n_spec", "U", "Pm", "unit_list", "unit_j", "npk", "peak_valid",
              "cell_valid", "ev35", "peak38", "y", "rel", "cls", "cond", "gs", "unit_row_valid", "miss", "miss_valid", "M")
log = RX.log


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=True)) if (a.dtype.kind == "f" or b.dtype.kind == "f") else bool(np.array_equal(a, b))


def kat_mshift_batch(b, obj, captured):
    """The submission half of KAT-Mshift / KAT-Mmask on batch b: the captured MInputs against the research unit ext_b<b>."""
    if str(RESEARCH_M) not in sys.path:
        sys.path.insert(0, str(RESEARCH_M))
    import m_data as MDM
    from casmi.submission import xenc_m as XM
    MD = MDM.load_unit(f"ext_b{b}")
    l_of_q = {int(q): i for i, q in enumerate(MD.qidx)}
    bad = {"rows": 0, "pins": 0, "u_final": 0, "a_lin": 0, "a_u": 0, "list": 0, "cls": 0, "make_batch": 0}
    bad_keys = set()
    n_mol = shifted_rows = ne_rows = ne_rows_unshifted_lists = ne_rows_shifted_lists = shift_rows_shifted_lists = 0
    exact_shift_rows = True
    for group, inp in captured:
        for j, m in enumerate(group):
            q = int(obj["keep"][m["i"]])
            li = l_of_q[q]
            r_md = MD.rows_of([li])
            r_in = inp.rows_of([j])
            n_mol += 1
            dump_ids = np.asarray([obj["new_to_dump"][int(x)] for x in m["rows"]], np.int64)
            bad["rows"] += int(not (_eq(MD.id[r_md], dump_ids) and _eq(MD.pos[r_md], inp.pos[r_in])))
            bad["pins"] += int(not _eq(MD.pinned[r_md], inp.pinned[r_in]))
            bad["u_final"] += int(not (_eq(MD.u[r_md], inp.u[r_in]) and _eq(MD.final[r_md], inp.final[r_in])))
            bad["a_lin"] += int(not _eq(MD.a_lin[r_md], inp.a_lin[r_in]))
            bad["a_u"] += int(not _eq(MD.a_u[r_md], inp.a_u[r_in]))
            bad["list"] += int(not all(_eq(getattr(MD, k)[li], getattr(inp, k)[j]) for k in ("n_mov", "n_spec", "active", "leader", "phi_raw", "s_star", "pmax")))
            lp_md = np.concatenate([MD.row_lp0[r] + np.arange(MD.n_spec[MD.row_list[r]]) for r in r_md]) if MD.n_spec[li] else np.zeros(0, np.int64)
            lp_in = np.concatenate([inp.row_lp0[r] + np.arange(inp.n_spec[inp.row_list[r]]) for r in r_in]) if inp.n_spec[j] else np.zeros(0, np.int64)
            bad["cls"] += int(not _eq(MD.lp_cls[lp_md], inp.lp_cls[lp_in]))
            a = MDM.make_batch(MD, [li], miss=True, n_miss=8, loss_flags=True)
            c = XM.make_batch(inp, [j], miss=True, n_miss=8, loss_flags=True)
            diff = [k for k in BATCH_KEYS if not _eq(a[k], c[k])]
            bad["make_batch"] += int(bool(diff))
            bad_keys.update(diff)
            sh = inp.final[r_in] != inp.u[r_in]
            ne = inp.a_u[r_in] != inp.a_lin[r_in]
            shifted_rows += int(sh.sum())
            ne_rows += int(ne.sum())
            if sh.any():
                ne_rows_shifted_lists += int(ne.sum())
                shift_rows_shifted_lists += int(sh.sum())
                exact_shift_rows &= bool(np.array_equal(ne, sh))
            else:
                ne_rows_unshifted_lists += int(ne.sum())
    rec = {"molecules": n_mol, "research_lists": int(MD.n), "differing_molecules": bad, "make_batch_differing_keys": sorted(bad_keys),
           "shifted_rows": shifted_rows, "rows_a_u_ne_a_lin": ne_rows, "unshifted lists: rows with a_u != a_lin (must be 0)": ne_rows_unshifted_lists,
           "shifted lists: rows with a_u != a_lin": ne_rows_shifted_lists, "shifted lists: rows with final != u": shift_rows_shifted_lists,
           "shifted lists: a_u != a_lin exactly on the shifted rows": exact_shift_rows,
           "research unit pins = submission pins (K_train)": bad["pins"] == 0}
    rec["pass"] = bool(n_mol == MD.n and all(v == 0 for v in bad.values()) and ne_rows_unshifted_lists == 0
                       and ne_rows_shifted_lists == shift_rows_shifted_lists and exact_shift_rows)
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--allow-standin", action="store_true")
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--matcher-device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--evidence-from")
    ap.add_argument("--kat-mshift", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    if args.kat_mshift and not args.evidence_from:
        ap.error("--kat-mshift compares the inputs on the research evidence: give --evidence-from")
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((RX.BUNDLE / "casmi_bundle.json").read_text())
    slots = config["gnnlong"]["forwards"]
    dev = torch.device(args.matcher_device if (args.matcher_device != "cuda" or torch.cuda.is_available()) else "cpu")
    overlay = X.XencOverlay(args.overlay, RX.BUNDLE, config, slots, dev, allow_standin=args.allow_standin)
    if overlay.arch != X.ARCH_M:
        raise SystemExit(f"{args.overlay}: arch {overlay.arch}, not {X.ARCH_M}")
    labels = pd.read_parquet(RX.BUNDLE / "label_keys.parquet", columns=["official_key"]).official_key
    k_train = overlay.check_keys(labels.tolist())
    from casmi.submission import v3 as V3
    rec = {"overlay": overlay.summary(), "evidence_from": args.evidence_from, "matcher_device": str(dev), "torch_threads": torch.get_num_threads(),
           "script_sha256": X.file_sha256(__file__), "replay_xenc_sha256": X.file_sha256(RX.__file__),
           "module_sha256": {n: X.file_sha256(WT / "src" / n) for n in X.M_MODULES}, "batches": {}}
    kat = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for b in [int(x) for x in args.batches.split(",") if x != ""]:
        t0 = time.monotonic()
        with RX.GpuLock():
            obj = RX.batch_objects(b, config, args.workers, 0, args.run_dir, args.data_dir)
            t_inputs = time.monotonic() - t0
            run = X.XencRun(overlay, k_train, True, lambda cfg: V3._forward_scorer(RX.BUNDLE, cfg), obj["structures"], obj["spectra"], obj["mol_ids"],
                            workers=args.workers, log=log)
            run.references, run.slots = obj["references"], obj["slots"]
            run.s_star = obj["s_star"]
            if args.evidence_from:
                run.evidence_hook = RX.research_evidence_hook(args.evidence_from, b, obj)
            captured = []
            if args.kat_mshift:
                run.input_hook = lambda group, inp: captured.append((group, inp))
            t1 = time.monotonic()
            new_lists = run(obj["s_lists"], obj["table"], obj["s_dump"], obj["slot_scores"], obj["queries"])
            t_xenc = time.monotonic() - t1
        rows = run.rows_frame()
        rows.insert(0, "batch", b)
        mpos = {m: i for i, m in enumerate(obj["mol_ids"])}
        rows.insert(1, "qidx", obj["keep"][rows.molecule_id.map(mpos).to_numpy()].astype(np.int64))
        rows["pool_id_dump"] = [obj["new_to_dump"][int(x)] for x in rows.pool_id]
        rows.to_parquet(out / f"rows_f{b}.parquet", index=False)
        lk = []
        for i, (w, x) in enumerate(zip(obj["s_lists"], new_lists)):
            kw = [obj["dump_keys"][int(v)] for v in w[:25]]
            kx = [obj["dump_keys"][int(v)] for v in x[:25]]
            lk.append(pd.DataFrame({"batch": b, "molecule_id": obj["mol_ids"][i], "qidx": int(obj["keep"][i]), "s_star": obj["s_star"][i],
                                    "gate_out": not (obj["s_star"][i] >= 0.8), "pos": np.arange(1, len(kw) + 1), "key_w": kw,
                                    "key_x": kx + [""] * (len(kw) - len(kx))}))
        pd.concat(lk, ignore_index=True).to_parquet(out / f"lists_f{b}.parquet", index=False)
        rd = Path(obj["meta"]["run_dir"])
        gate_s = pd.read_csv(rd / "gl_gate_arm_s_w.csv" if (rd / "gl_gate_arm_s_w.csv").is_file() else rd / "gl_gate_arm_s.csv")
        gate_s = dict(zip(gate_s.molecule_id.astype(str), gate_s.smiles.astype(str)))
        smi_of = obj["dump_smiles"]
        kat_s = sum(";".join(smi_of[int(v)] for v in w[:25]) == gate_s.get(mid) for mid, w in zip(obj["mol_ids"], obj["s_lists"]))
        rec["batches"][b] = {**obj["meta"], "info": run.info, "kat_w_s_lists_equal_gl_gate_arm_s": [int(kat_s), len(obj["mol_ids"])],
                             "seconds_inputs": round(t_inputs, 1), "seconds_xenc": round(t_xenc, 1),
                             "rows_sha256": X.file_sha256(out / f"rows_f{b}.parquet"), "lists_sha256": X.file_sha256(out / f"lists_f{b}.parquet"),
                             "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None}
        if args.kat_mshift:
            kat[b] = kat_mshift_batch(b, obj, captured)
            log(f"KAT-Mshift batch {b}: {json.dumps({k: v for k, v in kat[b].items() if k != 'differing_molecules'})}")
        log(f"batch {b}: {json.dumps({k: rec['batches'][b][k] for k in ('molecules', 'seconds_inputs', 'seconds_xenc', 'gpu_peak_gib')})}")
        del obj, run
        captured.clear()
    if args.kat_mshift:
        must = {b: kat[b]["shifted_rows"] > 0 for b in (3, 4) if b in kat}
        rec["kat_mshift"] = {"batches": kat, "othernp and R2 carry shifted rows": must,
                             "pass": bool(all(v["pass"] for v in kat.values()) and len(must) == 2 and all(must.values()))}
        log(f"KAT-Mshift (submission half): {'PASS' if rec['kat_mshift']['pass'] else 'FAIL'}")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "replay.json").write_text(json.dumps(rec, indent=1, default=str))
    if args.kat_mshift and not rec["kat_mshift"]["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
