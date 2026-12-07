#!/usr/bin/env python
"""S_g6 deployment (runs/probes/deploy5/design.md section 8; deploy5 review item 3): S_g6's ranker input table of one fold for the four
groups' finals, rebuilt elsewhere by S_g6's own builder and checked against the S_g6 pipeline's record. The S_g6 driver deletes its
RAM tables after RANKS_DONE (/root/wt-sg6/scripts/probes/sg6/s6_train.sh); its record runs/probes/sg6/<tag>/gates/inputs6_f<k>.json
keeps the table's SHA256 (table_sha256), the arms and the builder's SHA256 (script_sha256).

The builder /root/wt-sg6/scripts/probes/sg6/s6_inputs.py (imported read-only, no bytecode written; its SHA256 must be the record's
script_sha256) runs in this process: s6_inputs.build(ctx, k, ...) with a g6c.Ctx of the record's tag and arms whose outputs are
rebound to this pipeline (gate records -> --gates/sg6_<tag>/, RAM scratch -> /dev/shm/casmi_deploy5/regen6_scratch/<tag>/, the table
-> --out-dir/base_f<k>/inputs.parquet); the assembled family runs it reads stay the S_g6 pipeline's (runs/probes/sg6/<tag>/cv, read
only). Its S_g5 step (s6_inputs.regen5: S_g5's table by the pinned s2_inputs5.build, gate E5) runs in a child process of this script
with the same rebound context, as s6_inputs.run_regen5 does for the pipeline (whose child would write to the pipeline's own folders).
The S_g6 pipeline's records, RAM folder and run directory are never written. Passes when the build's gates pass (E5 / H1 / H2 / H3,
and EQ for the equivalence tag) and the table's SHA256 equals the S_g6 record's. Idempotent: a present table whose SHA256 equals the
record is kept (recorded as kept).

  --tag s2       the S_g6 run (runs/probes/sg6/s2; the arms of its records = its arms.json) -> /dev/shm/casmi_deploy5/inputs6
  --tag equiv    the equivalence case (MLP-star := PROD, GNN-star := L24; runs/probes/sg6/equiv): the table is S_g5's (its SHA256 =
                 S_g5's record); this script's dry run (--drop-table: the table is deleted after its record, deletions.log)
  --print-sha    print the five S_g6 record SHA256 (fold order, comma separated; finals5.sh GL5_TABLE_SHA) and exit

    .venv/bin/python -I -B scripts/probes/deploy5/regen_inputs6.py --tag s2 --fold K       (each K = 0..4; about 5 min, peak ~12 GB)
    GL5_REGEN=0 GL5_INPUTS_DIR=/dev/shm/casmi_deploy5/inputs6 GL5_OUT=runs/probes/deploy5/finals6 \
        GL5_TABLE_SHA=$(.venv/bin/python -I -B scripts/probes/deploy5/regen_inputs6.py --tag s2 --print-sha) bash finals5.sh
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path("/root/Enveda-CASMI-2026")
SG6 = Path("/root/wt-sg6/scripts/probes/sg6")
P6 = ROOT / "runs/probes/sg6"
SCRATCH = Path("/dev/shm/casmi_deploy5")
OUT_DEFAULT = {"s2": SCRATCH / "inputs6", "equiv": SCRATCH / "regen6_equiv"}
GATES_DEFAULT = ROOT / "runs/probes/deploy5/finals6/gates"
TAGS = ("s2", "equiv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sg6_record(tag, k):
    """The S_g6 pipeline's passed record of fold k (path, record)."""
    p = P6 / tag / "gates" / f"inputs6_f{k}.json"
    if not p.is_file():
        raise SystemExit(f"{p} missing: the S_g6 pipeline has not built fold {k}'s table")
    rec = json.loads(p.read_text())
    if rec.get("pass") is not True or rec.get("tag") != tag or len(str(rec.get("table_sha256", ""))) != 64:
        raise SystemExit(f"{p}: not a passed {tag} record with a table SHA256")
    return p, rec


def record_arms(tag, rec):
    """The record's arms, which must equal the S_g6 run directory's arms.json."""
    arms = rec.get("arms") or {}
    aj = P6 / tag / "arms.json"
    if not aj.is_file() or json.loads(aj.read_text()) != arms:
        raise SystemExit(f"the record's arms {arms} are not {aj}'s")
    return arms


def load_builder(want_sha, allow_change):
    """s6_inputs (and its g6c) imported read-only from the S_g6 worktree; its SHA256 must be the record's builder."""
    now = sha256(SG6 / "s6_inputs.py")
    if now != want_sha and not allow_change:
        raise SystemExit(f"{SG6 / 's6_inputs.py'} is {now[:16]}..., the record's builder is {str(want_sha)[:16]}... "
                         "(--allow-builder-change: rebuild anyway; the table SHA256 must still equal the record's)")
    sys.path.insert(0, str(SG6))
    import s6_inputs as S6I
    import g6c as Q
    if Path(S6I.__file__).resolve() != (SG6 / "s6_inputs.py").resolve() or S6I.Q is not Q:
        raise SystemExit(f"imported another s6_inputs / g6c: {S6I.__file__}")
    return S6I, Q, now


def rebound_ctx(Q, tag, arms, gates, out_dir):
    """g6c.Ctx(tag, arms) (checks the arms; writes nothing) with every output path moved to this pipeline; ctx.cv (the assembled family
    runs the builder reads) stays the S_g6 pipeline's."""
    ctx = Q.Ctx(tag, arms.get("mlp"), arms.get("gnn"))
    mine = SCRATCH / "regen6_scratch" / tag
    ctx.root = gates.parent / f"sg6_{tag}_ctx"          # unused by the builder (arms_record is never called here)
    ctx.gates = gates / f"sg6_{tag}"
    ctx.logs, ctx.runs, ctx.build, ctx.read, ctx.dry = (ctx.root / x for x in ("logs", "runs", "build", "read", "dry"))
    ctx.input = Path(out_dir) / "base_f{k}/inputs.parquet"
    ctx.s5regen = mine / "s5regen/base_f{k}/inputs.parquet"
    ctx.s4regen = mine / "s4regen/base_f{k}/inputs.parquet"
    ctx.sgregen = mine / "sg_regen"
    ctx.models = mine / "models"
    ctx.rankers, ctx.nets = ctx.models / "rankers", ctx.models / "nets"
    if ctx.cv.resolve() != (P6 / tag / "cv").resolve():
        raise SystemExit(f"ctx.cv is {ctx.cv}, not the S_g6 pipeline's")
    return ctx


def gate_pass(v):
    """A build gate's verdict: its "pass", or for a per-family gate (H1 / H2: {family: {..., "pass"}}) every family's."""
    if isinstance(v, dict) and "pass" in v:
        return v["pass"]
    if isinstance(v, dict) and v and all(isinstance(x, dict) and "pass" in x for x in v.values()):
        return all(x["pass"] is True for x in v.values())
    return None


def child_regen5(args, k):
    """s6_inputs.run_regen5's role, with this script's rebound context (a child process, as the pipeline's)."""
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--stage", "regen5", "--tag", args.tag, "--fold", str(k),
           "--out-dir", str(args.out_dir), "--gates", str(args.gates)] + (["--allow-builder-change"] if args.allow_builder_change else [])
    print(f"fold {k}: regenerating S_g5's table (child process)", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"fold {k}: S_g5 table regeneration failed (rc {r.returncode}); no S_g6 table written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", choices=TAGS, required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--out-dir", help="default /dev/shm/casmi_deploy5/inputs6 (s2) or regen6_equiv (equiv)")
    ap.add_argument("--gates", default=str(GATES_DEFAULT))
    ap.add_argument("--drop-table", action="store_true", help="delete the table after its record (dry runs)")
    ap.add_argument("--allow-builder-change", action="store_true")
    ap.add_argument("--print-sha", action="store_true")
    ap.add_argument("--stage", choices=["table", "regen5"], default="table", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.print_sha:
        print(",".join(sg6_record(args.tag, k)[1]["table_sha256"] for k in range(5)))
        return
    if args.fold not in range(5):
        raise SystemExit("--fold 0..4")
    k = args.fold
    args.out_dir = Path(args.out_dir) if args.out_dir else OUT_DEFAULT[args.tag]
    args.gates = Path(args.gates)
    rec_path6, rec6 = sg6_record(args.tag, k)
    arms = record_arms(args.tag, rec6)
    want = rec6["table_sha256"]
    S6I, Q, builder_sha = load_builder(rec6.get("script_sha256"), args.allow_builder_change)
    ctx = rebound_ctx(Q, args.tag, arms, args.gates, args.out_dir)
    if args.stage == "regen5":
        S6I.regen5(ctx, k)
        return
    out = ctx.input_path(k)
    args.gates.mkdir(parents=True, exist_ok=True)
    rec_path = args.gates / f"regen6_{args.tag}_f{k}.json"
    t0 = time.monotonic()
    rec = {"fold": k, "tag": args.tag, "arms": arms, "table": str(out), "sg6_record": str(rec_path6), "sg6_record_sha256": sha256(rec_path6),
           "sg6_table_sha256": want, "builder": str(SG6 / "s6_inputs.py"), "builder_sha256": builder_sha,
           "builder_equals_record": builder_sha == rec6.get("script_sha256"), "g6c_sha256": sha256(SG6 / "g6c.py"),
           "g6c_equals_record (report)": sha256(SG6 / "g6c.py") == rec6.get("g6c_sha256"), "script_sha256": sha256(__file__),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid()}
    if out.is_file() and sha256(out) == want:
        rec.update(kept=True, table_sha256=want, equal=True, build_record=None, build_pass=None)
    else:
        inner = ctx.gates / f"inputs6_f{k}.json"
        for p in (out.parent, inner):
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        S6I.run_regen5 = lambda _ctx, kk: child_regen5(args, kk)   # the S_g5 step: this script's child, rebound (not the pipeline's)
        S6I.build(ctx, k, inner, out, expect_sha=None, keep_table=True)   # raises SystemExit on any of its gates
        got = sha256(out)
        b = json.loads(inner.read_text())
        rec.update(kept=False, table_sha256=got, equal=got == want, build_record=str(inner), build_pass=b.get("pass"),
                   build_gates={key: gate_pass(v) for key, v in b.items() if key.startswith(("E5", "H1", "H2", "H3", "EQ"))})
    rec["pass"] = bool(rec["equal"] and (rec["kept"] or rec["build_pass"] is True))
    rec["minutes"] = round((time.monotonic() - t0) / 60, 2)
    if args.drop_table and out.is_file():
        sz = out.stat().st_size
        shutil.rmtree(out.parent)
        with open(ROOT / "deletions.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} DEPLOY5 regen_inputs6.py deleted {out.parent} ({sz / 1e6:.0f} MB, "
                    f"RAM: the {args.tag} table of fold {k} rebuilt by s6_inputs.build, sha256 {rec['table_sha256'][:16]}... = the S_g6 "
                    f"record's: {rec['equal']}; dry run, recorded in {rec_path}; regenerable)\n")
        rec["table_deleted_after_record"] = True
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = rec_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    tmp.replace(rec_path)
    print(json.dumps({k2: rec[k2] for k2 in ("fold", "tag", "arms", "table_sha256", "sg6_table_sha256", "equal", "kept", "build_pass", "pass",
                                             "minutes")}), flush=True)
    if not rec["pass"]:
        raise SystemExit(f"fold {k}: the rebuilt table is not the S_g6 record's ({rec['table_sha256'][:16]} vs {want[:16]})")


if __name__ == "__main__":
    main()
