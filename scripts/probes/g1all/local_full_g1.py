#!/usr/bin/env python
"""R52 supplement 3 (G1-ALL) local gates G2 / G3: a full local run (the scoring rerun's configuration: smoke 0, every molecule of the
test file given with --data, not strict, the bundle's gate) of v3.run from the g1all worktree through its local_run_x.py (kernel v58-v61's
local runner, unchanged), with bundle_dir replaced by --bundle (as scripts/probes/gateoff/local_full_go.py) and observers that change no
computation:

  - GLGate / XencRun / list_text as local_full_go.py: the gate's arms, XENC's rows and the smiles array, so that a non-strict run leaves
    the records a strict run writes (gl_gate*.csv by v3.write_gate_files, xenc_rows.parquet as v3.run writes it);
  - shadow (both modes): every SourceShift.apply call of the run (the A path's estimating call on the official-key table, its fixed call
    on the alias table, the S arm's fixed call) is repeated on the same inputs by the deployed module (xenc-deploy 61f5842's
    src/casmi/ranker/source_shift.py, kernel v61's code, loaded beside the new one) with the same estimator state and the record without
    the gate-in fields; per call: the new scores bit for bit equal to the deployed ones outside the gate-in generated rows, those rows =
    base + min(o_gen, 0) x T (base: the call's unshifted score; T: the call's shift temperature), the deployed module leaving them at
    base, the record = the deployed record plus the gate-in fields (shadow_calls.json);
  - S-arm dump: run_gl_arm's dump (final, unshifted, veto per S-table row) and the S table's ids (s_dump_<label>.parquet).
  - twin (--twin, G3): apply_gl_arm runs twice in the same process on the same A-path objects: first the v61 counterfactual (the
    estimator's gate_in off, the A path's record and fixed record without the gate-in fields, a fresh gate, a copy of the XENC run with
    fresh records), then the run's own call (v62) unchanged; the slots' forward scores are computed once and shared (a GPU recomputation
    would add run-to-run drift); out <out>/twin_v61/: gl_gate*.csv (arm s = the v61 submission; arm a_prime = the run's own A path,
    which the inf gate never takes), xenc_rows.parquet, lists. The A path itself is the run's (v62's: its lists move too, unused).

    CASMI_CPUS=8 NUMBA_NUM_THREADS=8 taskset -c 0-7 .venv/bin/python -I -B scripts/probes/g1all/local_full_g1.py \
        --bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1 --expect-head <sha> --mode g3 --twin -- \
        --overlay runs/probes/v60/overlay --out <dir> --work <dir> --smoke 0 --data data/external_val/v2_e180
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path("/root/wt-g1all")
WT_OLD = Path("/root/wt-xenc-deploy")
OLD_HEAD = "61f58421294797e334ea84da8999c84b0b2d1de9"
RUNNER = WT / "scripts/probes/xenc_deploy/local_run_x.py"
GATE_IN_FIELDS = ("gate_in", "o_gen_gate_in", "gate_in_queries", "gate_in_queries_shifted", "gate_in_generated_rows_shifted")


def strip(rec):
    return None if rec is None else {k: v for k, v in rec.items() if k not in GATE_IN_FIELDS}


def same_json(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: local_full_g1.py --bundle DIR --expect-head SHA --mode g2|g3 [--twin] -- <local_run_x.py arguments>")
    mine, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    twin_on = "--twin" in mine
    mine = [a for a in mine if a != "--twin"]
    opts = dict(zip(mine[::2], mine[1::2]))
    bundle, want, mode = str(Path(opts["--bundle"]).resolve()), opts["--expect-head"], opts["--mode"]
    if mode not in ("g2", "g3") or (twin_on and mode != "g3"):
        raise SystemExit("--mode g2 (key absent: the shadow must be equal everywhere) or g3 (--twin allowed)")
    if "--smoke" not in rest or rest[rest.index("--smoke") + 1] != "0":
        raise SystemExit("a full run: pass --smoke 0")
    git = lambda wt, *a: subprocess.run(["git", "-C", str(wt), *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    head, dirty = git(WT, "rev-parse", "HEAD"), git(WT, "status", "--porcelain", "--", "src")
    if not head.startswith(want) or dirty:
        raise SystemExit(f"{WT}: HEAD {head} (want {want}), uncommitted under src: {dirty!r}")
    old_file = WT_OLD / "src/casmi/ranker/source_shift.py"
    blob = git(WT_OLD, "show", f"{OLD_HEAD}:src/casmi/ranker/source_shift.py")
    old_text = old_file.read_text(encoding="utf-8")
    if git(WT_OLD, "rev-parse", "HEAD") != OLD_HEAD or old_text.rstrip("\n") != blob.rstrip("\n"):
        raise SystemExit(f"{old_file} is not {OLD_HEAD}'s")
    sys.path.insert(0, str(WT / "src"))
    import numpy as np
    import pandas as pd
    import casmi
    from casmi.ranker import source_shift as SS
    from casmi.submission import gl_arm as GA
    from casmi.submission import v3
    from casmi.submission import xenc as X
    if not Path(casmi.__file__).resolve().is_relative_to(WT / "src"):
        raise SystemExit(f"casmi imported from {casmi.__file__}")
    spec = importlib.util.spec_from_loader("source_shift_v61", loader=None)
    OLD = importlib.util.module_from_spec(spec)
    exec(compile(old_text, str(old_file), "exec"), OLD.__dict__)
    out = Path(rest[rest.index("--out") + 1])
    seen = {"gates": [], "xenc": [], "smiles": None, "smiles_ids": set(), "list_text_calls": 0}
    shadow, dumps, label, twin = [], [], ["main"], {}

    def bits(x):
        return np.ascontiguousarray(np.asarray(x, np.float64)).view(np.int64)

    # ---- shadow: every SourceShift.apply call against the deployed module
    orig_apply = SS.SourceShift.apply

    def shadow_apply(self, qidx, source, score, queries, veto=None, target=None):
        fixed_in = None if self.fixed is None else dict(self.fixed)
        t0 = time.monotonic()
        res_new, info = orig_apply(self, qidx, source, score, queries, veto, target)
        rec = {"call": len(shadow), "label": label[0], "fixed": fixed_in is not None, "target": target is not None, "gate_in": self.gate_in}
        try:
            old = OLD.SourceShift.__new__(OLD.SourceShift)
            old.__dict__.update({k: v for k, v in self.__dict__.items() if k not in ("gate_in", "info", "fixed")})
            old.info, old.fixed = None, strip(fixed_in)
            res_old, info_old = OLD.SourceShift.apply(old, qidx, source, score, queries, veto, target)
            q, src = np.asarray(qidx), np.asarray(source)
            base = np.asarray(target if target is not None else score, np.float64)
            T = self.T if target is None else (self.shift_T if self.shift_T is not None else self.T)
            o_in = info.get("o_gen_gate_in")
            moved = ((src == SS.GENERATED) & np.isin(q, self.gate_in_members(queries).qidx.to_numpy())
                     if self.gate_in is not None and o_in is not None and o_in < 0 else np.zeros(len(q), bool))
            gin = np.isin(q, self.gate_in_members(queries).qidx.to_numpy()) if self.s_star_below is not None else np.zeros(len(q), bool)
            rec.update(rows=int(len(q)), o_gen=info.get("o_gen"), o_gen_gate_in=o_in, T=T, moved_rows=int(moved.sum()),
                       gate_in_rows=int(gin.sum()), gate_in_generated_rows=int((gin & (src == SS.GENERATED)).sum()),
                       generated_rows_shifted=info.get("generated_rows_shifted"),
                       outside_moved_equal_deployed=bool(np.array_equal(bits(np.asarray(res_new)[~moved]), bits(np.asarray(res_old)[~moved]))),
                       moved_equal_base_plus_shift=bool(np.array_equal(bits(np.asarray(res_new)[moved]), bits(base[moved] + o_in * T)))
                       if moved.any() else None,
                       deployed_leaves_moved_at_base=bool(np.array_equal(bits(np.asarray(res_old)[moved]), bits(base[moved])))
                       if moved.any() else None,
                       record_equal_deployed_plus_fields=same_json(strip(info), info_old),
                       record_gate_in_fields={k: info[k] for k in GATE_IN_FIELDS if k in info},
                       max_abs_moved_minus_base=float(np.abs(np.asarray(res_new)[moved] - base[moved]).max()) if moved.any() else 0.0,
                       seconds=round(time.monotonic() - t0, 2))
        except Exception as error:   # recorded and judged after the run (never raised into the run: a non-strict run would fall back)
            rec["error"] = repr(error)
        shadow.append(rec)
        return res_new, info

    SS.SourceShift.apply = shadow_apply

    # ---- observers (local_full_go.py)
    class RecGate(v3.GLGate):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["gates"].append(self)

    class RecXenc(X.XencRun):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["xenc"].append(self)

    list_text = v3.list_text

    def rec_list_text(final, smiles, top_k):
        seen["smiles"] = smiles
        seen["smiles_ids"].add(id(smiles))
        seen["list_text_calls"] += 1
        return list_text(final, smiles, top_k)

    v3.GLGate, X.XencRun, v3.list_text = RecGate, RecXenc, rec_list_text

    # ---- the S arm's dump of every apply_gl_arm call
    orig_run_gl = GA.run_gl_arm

    def rec_run_gl_arm(*a, **k):
        res = orig_run_gl(*a, **k)
        dump, table = a[8], res[1]
        dumps.append({"label": label[0], "dump": dump, "table": table[["qidx", "pool_id", "pubchem", "generated", "mass_ppm"]].copy(),
                      "queries": a[4][["qidx", "s_star"]].copy()})
        return res

    GA.run_gl_arm = rec_run_gl_arm

    # ---- twin: the v61 counterfactual S arm + XENC on the same A-path objects, then the run's own call
    orig_gl = v3.apply_gl_arm

    def twin_apply_gl_arm(arm, strict, a_lists, a_table, a_dump, shift, queries, reference, prior, m2_alt, score_fn, references, info,
                          timings, gate, log=print, ref_out=None, xenc=None):
        cache = {}

        def cached(slot):
            if slot["prefix"] not in cache:
                cache[slot["prefix"]] = score_fn(slot)
            return cache[slot["prefix"]]
        if shift is None or gate is None or shift.gate_in is None:
            twin["error"] = f"twin needs the source shift with gate_in and the gate (shift {shift is not None}, gate {gate is not None})"
        else:
            rec62, fix62, mode62 = shift.info, shift.fixed, shift.gate_in
            try:
                shift.gate_in = None
                shift.info, shift.fixed = strip(rec62), strip(fix62)
                gate61 = GA.GLGate(gate.threshold, gate.s_star, gate.molecule_ids)
                x61 = None
                if xenc is not None:
                    x61 = copy.copy(xenc)
                    x61.info, x61.rows, x61.ll_summary = copy.deepcopy(xenc.info), None, copy.deepcopy(xenc.ll_summary)
                label[0] = "v61"
                info61, t61 = dict(info), {}
                t0 = time.monotonic()
                res = orig_gl(arm, True, a_lists, a_table, None, shift, queries, reference, prior, m2_alt, cached, references, info61, t61,
                              gate61, lambda *m, **k: log("[twin v61]", *m, **k), None, x61)
                twin.update(lists=res[0], gate=gate61, xenc=x61, info={k: v for k, v in info61.items() if k in ("gate", "source_shift_equal",
                            "generated_rows_shifted", "active", "fallback")}, timings=t61, seconds=round(time.monotonic() - t0, 1),
                            a_record=shift.info, record_after=dict(shift.info or {}))
            except Exception as error:
                twin["error"] = repr(error)
            finally:
                shift.gate_in, shift.info, shift.fixed = mode62, rec62, fix62
                label[0] = "main"
        label[0] = "v62" if mode == "g3" else "main"
        try:
            return orig_gl(arm, strict, a_lists, a_table, a_dump, shift, queries, reference, prior, m2_alt, cached, references, info, timings,
                           gate, log, ref_out, xenc)
        finally:
            label[0] = "main"

    if twin_on:
        v3.apply_gl_arm = twin_apply_gl_arm
    original = v3.run

    def run(*args, **kwargs):
        kwargs["bundle_dir"] = bundle
        return original(*args, **kwargs)

    v3.run = run
    print(f"local_full_g1: bundle {bundle}; worktree {head}; mode {mode}, twin {twin_on}; observers GLGate / XencRun / list_text, shadow "
          f"SourceShift.apply vs {OLD_HEAD[:7]}, S-arm dumps", flush=True)
    sys.argv = [str(RUNNER), *rest]
    runpy.run_path(str(RUNNER), run_name="__main__")
    v3.list_text, SS.SourceShift.apply, GA.run_gl_arm, v3.apply_gl_arm = list_text, orig_apply, orig_run_gl, orig_gl

    # ---- records
    obs = {"gates": len(seen["gates"]), "xenc_runs": len(seen["xenc"]), "list_text_calls": seen["list_text_calls"],
           "smiles_arrays": len(seen["smiles_ids"]), "shadow_calls": len(shadow), "s_dumps": [d["label"] for d in dumps]}
    if len(seen["gates"]) != 1 or len(seen["smiles_ids"]) != 1:
        raise SystemExit(f"observers: {obs} (want one gate and one smiles array)")
    gate = seen["gates"][0]
    if gate.take_a is None:
        raise SystemExit("the gate was not applied (the S arm fell back?)")
    smiles = seen["smiles"]
    submission = pd.read_csv(out / "submission.csv", dtype=str, keep_default_na=False)
    obs["gate_files"] = v3.write_gate_files(out, submission, gate, smiles, 25)
    obs["gate_record"] = gate.record()
    if seen["xenc"]:
        xr = seen["xenc"][0]
        frame = xr.rows_frame()
        frame["arm"] = frame.molecule_id.map(dict(zip(gate.molecule_ids, np.where(gate.take_a, "a_prime", "s"))))
        frame.to_parquet(out / "xenc_rows.parquet", index=False)
        obs["xenc_rows"] = int(len(frame))
        obs["xenc_info"] = {k: v for k, v in xr.info.items() if k in ("active", "molecules", "processed", "failed", "kappa", "seconds",
                                                                        "disabled")}

    def lists_frame(gate_obj, arms):
        rows = []
        for arm in arms:
            for m, lst in zip(gate_obj.molecule_ids, gate_obj.arms[arm]):
                lst = np.asarray(lst, np.int64)
                rows.append(pd.DataFrame({"molecule_id": m, "arm": arm, "pos": np.arange(1, len(lst) + 1, dtype=np.int32), "pool_id": lst}))
        return pd.concat(rows, ignore_index=True)
    lists_frame(gate, [a for a in ("s_w", "s") if a in gate.arms]).to_parquet(out / "lists.parquet", index=False)
    pd.DataFrame({"molecule_id": gate.molecule_ids, "s_star": gate.s_star}).to_parquet(out / "s_star.parquet", index=False)
    for d in dumps:
        frame = d["table"].reset_index(drop=True)
        for k in ("final", "unshifted", "veto"):
            frame[k] = np.asarray(d["dump"][k])
        frame.to_parquet(out / f"s_dump_{d['label']}.parquet", index=False)
        d["queries"].assign(molecule_id=gate.molecule_ids if len(d["queries"]) == len(gate.molecule_ids) else None) \
            .to_parquet(out / f"s_queries_{d['label']}.parquet", index=False)
    (out / "shadow_calls.json").write_text(json.dumps(shadow, indent=1, default=str))
    rec = json.loads((out / "local_run.json").read_text())
    if twin_on:
        tw = out / "twin_v61"
        tw.mkdir(exist_ok=True)
        if "error" in twin or "gate" not in twin:
            obs["twin"] = {"error": twin.get("error", "the twin call did not run")}
        else:
            g61 = twin["gate"]
            obs["twin"] = {"gate_files": v3.write_gate_files(tw, submission, g61, smiles, 25), "gate_record": g61.record(),
                           "info": twin["info"], "seconds": twin["seconds"], "timings": twin["timings"], "a_record": twin["a_record"]}
            if twin["xenc"] is not None:
                f61 = twin["xenc"].rows_frame()
                f61["arm"] = f61.molecule_id.map(dict(zip(g61.molecule_ids, np.where(g61.take_a, "a_prime", "s"))))
                f61.to_parquet(tw / "xenc_rows.parquet", index=False)
                obs["twin"]["xenc_rows"] = int(len(f61))
                obs["twin"]["xenc_info"] = {k: v for k, v in twin["xenc"].info.items() if k in ("active", "molecules", "processed", "failed",
                                                                                                  "kappa", "seconds", "disabled")}
            lists_frame(g61, [a for a in ("s_w", "s") if a in g61.arms]).to_parquet(tw / "lists.parquet", index=False)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".csv", ".parquet", ".json"))
    obs["files_sha256"] = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.name != "local_run.json"}
    rec["g1all"] = {"bundle": bundle, "mode": mode, "twin": twin_on, "worktree_head": head, "deployed_module": f"{OLD_HEAD} {old_file}",
                    "runner": str(RUNNER), "casmi": str(Path(casmi.__file__).parent), "observers": obs}
    (out / "local_run.json").write_text(json.dumps(rec, indent=1, default=str))
    print("local_full_g1 observers: " + json.dumps({k: v for k, v in obs.items() if k != "files_sha256"}, default=str)[:4000], flush=True)


if __name__ == "__main__":
    main()
