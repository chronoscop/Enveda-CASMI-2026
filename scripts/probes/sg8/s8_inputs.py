#!/usr/bin/env python
"""S_g8's ranker input tables and their records (TUNE R16 draft; g8c.py).

  case a (tag s3a / smoke8a*): S_g7's table of fold k, made by S_g7's pinned builder (sg7/s7_inputs.py b41ccf6b..., its build() imported
      unchanged: E5 / H1 / H2 / X6 / H3 gates, S_g5's disk copies + fwd48_* from ML48) into THIS run's RAM <ctx.shm>/inputs/base_f<k>
      with its record <run>/gates/inputs7_f<k>.json; then gate X-s2: the table's sha256 = S_g7's own record
      runs/probes/sg7/cv/s2/gates/inputs7_f<k>.json (S_g7's tables are deleted after its RANKS_DONE; this is the rebuild the
      registration names) -> <run>/gates/inputs8_f<k>.json. S_g7's RAM tables are never read.
  case b (tag s3b / smoke8b*): S_g5's disk copy of fold k is read in place: sha256 = g6c.S5_TABLE_SHA[k] = S_g5's record
      runs/probes/ffadd/s2/gates/inputs5_f<k>.json -> <run>/gates/inputs5_f<k>.json (the record build_s5.inputs_ok reads after
      build_s8b rebinds g5c.GATES to this run).
Idempotent: a table / record that is present and equal to its record is kept; a missing case-a table is rebuilt and must reproduce
its record's sha256 (s7_inputs.build's expect_sha) and S_g7's.

    .venv/bin/python -I /root/wt-sg8/scripts/probes/sg8/s8_inputs.py --tag s3a --fold K       [--check: report only]
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402


def case_a(ctx, k, check):
    rec_path = ctx.gates / f"inputs7_f{k}.json"
    out = ctx.input_path(k)
    s2rec = Q.S7_RUN / f"gates/inputs7_f{k}.json"
    want = Q.read_json(s2rec)["table_sha256"] if Q.ok_json(s2rec) else None
    if want is None:
        raise SystemExit(f"S_g7's record {s2rec} is absent or did not pass")
    have = Q.sha256(out) if out.is_file() else None
    ok_now = bool(Q.ok_json(rec_path) and have is not None and have == Q.read_json(rec_path)["table_sha256"] == want)
    if check:
        print(f"fold {k}: table {'present, = record = S_g7' if ok_now else ('present, NOT equal' if have else 'absent')} ({out})")
        return ok_now
    if not Q.Q7.hot91_ok(Q.S7_RUN):
        raise SystemExit("S_g7's hot91 views are not the passed, unchanged ones (runs/probes/sg7/cv/s2/gates/hot91.json)")
    if not ok_now:
        sys.path.insert(0, str(Q.SG7_DIR))
        import s7_inputs as S7I
        if Path(S7I.__file__).resolve() != (Q.SG7_DIR / "s7_inputs.py").resolve():
            raise SystemExit(f"imported another s7_inputs: {S7I.__file__}")
        ctx.gates.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        if rec_path.is_file():
            r = Q.read_json(rec_path)
            if not r.get("pass"):
                raise SystemExit(f"{rec_path} exists and did not pass: no rerun (inspect it)")
            S7I.build(ctx, k, rec_path, out, expect_sha=r["table_sha256"])
        else:
            S7I.build(ctx, k, rec_path, out)
        have = Q.sha256(out)
    rec = {"gate": "X-s2 (S_g8 case a: this run's S_g7 table = S_g7's record)", "fold": k, "tag": ctx.tag, "table": str(out),
           "table_sha256": have, "s7_record": str(s2rec), "s7_record_table_sha256": want,
           "own_record_table_sha256": Q.read_json(rec_path)["table_sha256"], "own_record_pass": Q.ok_json(rec_path),
           "script_sha256": Q.sha256(__file__), "g8c_sha256": Q.sha256(Q.HERE / "g8c.py"),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(rec["own_record_pass"] and have == want == rec["own_record_table_sha256"])
    Q.write_json(ctx.gates / f"inputs8_f{k}.json", rec)
    if not rec["pass"]:
        raise SystemExit(f"fold {k}: this run's S_g7 table differs from S_g7's record ({have} vs {want})")
    print(f"fold {k}: S_g7 table in {out}, sha256 {have[:16]} = S_g7's record")
    return True


def case_b(ctx, k, check):
    p = ctx.input_path(k)
    want = Q.S5_TABLE_SHA[k]
    s5rec = Q.Q7.S5_GATES / f"inputs5_f{k}.json"
    rec_path = ctx.gates / f"inputs5_f{k}.json"
    if check:
        ok = Q.ok_json(rec_path) and Q.read_json(rec_path).get("table_sha256") == want
        print(f"fold {k}: record {'present' if ok else 'absent'}; disk copy {p} {'present' if p.is_file() else 'ABSENT'}")
        return bool(ok and p.is_file())
    have = Q.sha256(p) if p.is_file() else None
    rec = {"gate": "E5-b (S_g8 case b: S_g5's disk copy = S_g5's record; read in place)", "fold": k, "tag": ctx.tag, "table": str(p),
           "table_sha256": have, "pinned_sha256 (g6c.S5_TABLE_SHA)": want,
           "s5_record_table_sha256": Q.read_json(s5rec).get("table_sha256") if s5rec.is_file() else None,
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(have == want == rec["s5_record_table_sha256"])
    ctx.gates.mkdir(parents=True, exist_ok=True)
    Q.write_json(rec_path, rec)
    if not rec["pass"]:
        raise SystemExit(f"fold {k}: S_g5's disk copy is not S_g5's table ({have} vs {want})")
    print(f"fold {k}: S_g5 table {p} = S_g5's record ({want[:16]})")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    ctx = Q.Ctx8(args.tag)
    ok = (case_a if ctx.case == "a" else case_b)(ctx, args.fold, args.check)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
