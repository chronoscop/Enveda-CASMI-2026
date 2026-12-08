#!/usr/bin/env python
"""TUNE-1206 registration appendix R13 item 4 (runs/probes/tune1206/registration.md): G5x = S_g5's five external batches rerun on the
RTX 5090 host with S_g5's deployment bundle, commands identical to deploy5 step 3 (g5x_run.sh), into runs/probes/deploy5/ext_g5x. G5x is
the S_g5 reference of R12 (1) (r12_check.py) and its A' noise floor n' sets the A' consistency stop line max(36, 2 n').

  record  --dir D   D/g5x_record.json: per batch the SHA256 of every output file under D/G5_<b> (and a digest over them), of
                    D/run_G5_<b>.json and of g5x_run.sh's per-batch metadata D/logs/meta_G5_<b>.json (start / end, exit, guard); the
                    SHA256 of the code and of the bundle's casmi_bundle.json; the GPU. Written once (refused when present).
  noise   --dir D   D/g5x_noise.json: n' = the molecules whose A' answer rank differs between G5x and S_g's archived external run
                    (runs/probes/gnnlong/step2/ext GL), counted exactly as ext_read_g6.py counts its A' consistency statistic: its own
                    compare_a / noise_floor_measure (ext_read_g6.py af302d6d..., loaded pinned and unchanged), the loop of its main()
                    ("1. the A' comparison (nothing of S_g6 read yet)", ext_read_g6.py:376-386) with G5x in the place of the S_g6 run;
                    threshold = max(36, 2 n'). When D/noise_dry/ext_read_g6_dry.json (ext_read_g6.py --dry on G5x, g5x_run.sh) exists,
                    its count must equal n'. Reported: the 4090 noise floor (n = 18, R8 supplement 2) and G5x's A' against S_g5's 4090
                    run (runs/probes/deploy5/ext G5). Written once (refused when present).
  verify  --dir D [--formal]   the two records consistent with the files (every output file re-hashed, n' recounted); --formal also
                    needs D = runs/probes/deploy5/ext_g5x (no symlink), every batch's g5x_run.sh metadata with exit 0, the pinned code and
                    bundle, an RTX 5090. Exit 0 / 3 (the problems printed). r12_check.py calls verify() (fail closed: no fallback to the
                    4090 reference).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy5/scripts/probes/deploy5/g5x_noise.py noise --dir runs/probes/deploy5/ext_g5x
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
W = HERE.parents[2]
G5X = ROOT / "runs/probes/deploy5/ext_g5x"
EXT5, EXT5_NAME = ROOT / "runs/probes/deploy5/ext", "G5"
NAME = "G5"
BATCHES = ("e180", "otherlight", "othernp", "r2", "myco")
R13_MIN, R13_FACTOR = 36, 2                    # R13 item 4: threshold = max(36, 2 n')
NOISE_4090 = (ROOT / "runs/probes/deploy5/ext6_noise/ext_read_g6_dry.json",
              "e35fdf5438eec5f17bb376e77434c0b9df83e5c03d913cc47323a67caa041fa4", 18)   # R8 supplement 2: n = 18
EXT_READ_G6_SHA = "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa"     # TUNE appendix R11
REF_BUNDLE = "runs/probes/deploy5/bundles/casmi-v3-s3t17c-nn-g5-ref"
CODE_PINS = {   # what deploy5 step 3 ran (s5_step3.sh aba2d94 PINS / GL_ARM_SHA / V3_SHA) and the bundles
    "gl_pipe_run.py": (W / "scripts/probes/gnnlong_step2/gl_pipe_run.py", "76edb558d8d683fb79efdbdc89f5a1f4ff42e0a65c5cfb3dd75d6aaf64037876"),
    "check_gate_gl.py": (W / "scripts/probes/gnnlong_step2/check_gate_gl.py", "25c53b6cc63750dd7acde1dc427d46434992d92af042fd90fd2677bb3464ed81"),
    "guard.py": (ROOT / "scripts/probes/ext_v2/guard.py", "85d91a282c3d9134e9c14a61013edbe18865995507200a267f8e63801f71303e"),
    "gl_arm.py": (W / "src/casmi/submission/gl_arm.py", "a8d3f56b35dbc5543988e56a2a7aed8abaae2057d341607441c7110f39f5c78d"),
    "v3.py": (W / "src/casmi/submission/v3.py", "16b1b02f3eb6189d8b5259ef89caea0ecc2131bc94f24e6b1121c1b311d0a88f"),
    "ext_read_g6.py": (HERE / "ext_read_g6.py", EXT_READ_G6_SHA),
    "ref bundle casmi_bundle.json": (ROOT / REF_BUNDLE / "casmi_bundle.json", "d2fcd837f578e9c9afb008deda719dde0e8d0cf0da6ad11aa55d0c7aedcbe3e6"),
    "S_g5 deployment bundle casmi_bundle.json": (ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g5/casmi_bundle.json",
                                                 "18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363")}
SRC_TREE = "df4a72357b565d8f6b8ad6ba49aa066f4c8cec79"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ext_read_g6():
    p = HERE / "ext_read_g6.py"
    if sha256(p) != EXT_READ_G6_SHA:
        raise SystemExit(f"{p}: SHA256 {sha256(p)} is not the pinned {EXT_READ_G6_SHA}")
    spec = importlib.util.spec_from_file_location("deploy5_ext_read_g6_for_g5x", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def files_digest(run_dir):
    """{relative path: SHA256} of every file under run_dir and one digest over the sorted list."""
    run_dir = Path(run_dir)
    files = {str(p.relative_to(run_dir)): sha256(p) for p in sorted(run_dir.rglob("*")) if p.is_file()}
    digest = hashlib.sha256("".join(f"{h}  {r}\n" for r, h in sorted(files.items())).encode()).hexdigest()
    return files, digest


def write_once(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists (written once; the main session decides)")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)
    return sha256(path)


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:   # noqa: BLE001
        return f"unknown ({e})"


# ---------------------------------------------------------------------------------------------------------------- record
def make_record(d):
    d = Path(d)
    rec = {"kind": "g5x_record", "registration": "TUNE-1206 appendix R13 item 4", "dir": str(d), "name": NAME, "batches": {},
           "script_sha256": sha256(__file__), "gpu": gpu_name(), "hostname": os.uname().nodename}
    for b in BATCHES:
        out, rj, meta = d / f"{NAME}_{b}", d / f"run_{NAME}_{b}.json", d / "logs" / f"meta_{NAME}_{b}.json"
        if not ((out / "submission_manifest.json").is_file() and rj.is_file()):
            raise SystemExit(f"{b}: {out} not finished (submission_manifest.json and {rj.name} needed)")
        files, digest = files_digest(out)
        rec["batches"][b] = {"out": str(out), "files": files, "digest": digest, "run_json_sha256": sha256(rj),
                             "run_json": json.loads(rj.read_text()),
                             "meta": json.loads(meta.read_text()) if meta.is_file() else None,
                             "meta_sha256": sha256(meta) if meta.is_file() else None}
    rec["code_sha256"] = {k: sha256(p) if p.is_file() else None for k, (p, _) in CODE_PINS.items()}
    run_sh = HERE / "g5x_run.sh"
    rec["code_sha256"]["g5x_run.sh"] = sha256(run_sh) if run_sh.is_file() else None
    try:
        rec["src_tree"] = subprocess.run(["git", "-C", str(W), "rev-parse", "HEAD:src"], capture_output=True, text=True).stdout.strip()
    except Exception:   # noqa: BLE001
        rec["src_tree"] = None
    return rec


# ---------------------------------------------------------------------------------------------------------------- n'
def labels(EX6):
    """The labels exactly as ext_read_g6.py main() (its FILES pinned)."""
    import pandas as pd
    for k, (p, want) in EX6.FILES.items():
        if want and sha256(p) != want:
            raise SystemExit(f"{p} changed")
    lab = pd.concat([pd.read_parquet(EX6.FILES[k][0]).set_index("molecule_id").official_key for k in ("labels_ext", "labels_r2", "labels_myco")])
    lab.index = lab.index.astype(str)
    return lab


def a_prime_comparison(EX6, run_dir, run_name, ref_dir, ref_name, lab):
    """ext_read_g6.py main()'s A' comparison loop (ext_read_g6.py:376-386) with run_dir in the place of the S_g6 run and ref_dir in the
    place of S_g's archive; compare_a / noise_floor_measure are ext_read_g6.py's own."""
    acmp = {}
    for b in list(EX6.BATCHES) + ["myco"]:
        run6, runS = Path(run_dir) / f"{run_name}_{b}", Path(ref_dir) / f"{ref_name}_{b}"
        rec, a6, aS, g6, gS = EX6.compare_a(b, run6, runS, lab)
        n_want = EX6.MYCO_N if b == "myco" else EX6.BATCHES[b]
        if len(a6) != n_want:
            raise SystemExit(f"{b}: {len(a6)} molecules, expected {n_want}")
        acmp[b] = rec
    acmp["total"] = {k: int(sum(v[k] for v in acmp.values())) for k in
                     ("a_lists_differ", "s_star_differ", "gate_differ", "a_answer_rank_differ", "a_top1_differ", "a_answer_source_differ")}
    return acmp, EX6.noise_floor_measure(acmp)


def threshold(n_prime):
    return max(R13_MIN, R13_FACTOR * int(n_prime))


def measure(d, EX6=None):
    EX6 = EX6 or load_ext_read_g6()
    lab = labels(EX6)
    acmp, nf = a_prime_comparison(EX6, d, NAME, EX6.SG_EXT, EX6.SG_NAME, lab)
    return EX6, lab, acmp, nf


def make_noise(d):
    d = Path(d)
    rec_p = d / "g5x_record.json"
    probs = record_problems(d, formal=False)
    if probs:
        raise SystemExit("g5x_record.json: " + "; ".join(probs))
    EX6, lab, acmp, nf = measure(d)
    n = int(nf["a_answer_rank_differ"])
    out = {"kind": "g5x_noise", "registration": "TUNE-1206 appendix R13 item 4", "dir": str(d), "name": NAME,
           "script_sha256": sha256(__file__), "ext_read_g6_sha256": EXT_READ_G6_SHA,
           "record": str(rec_p), "record_sha256": sha256(rec_p),
           "statistic": EX6.STATISTIC, "n_prime": n, "threshold": threshold(n),
           "rule": f"stop when the statistic > max({R13_MIN}, {R13_FACTOR} x n')",
           "ext_read_g6_equivalent_noise_floor (report)": max(NOISE_4090[2], n),
           "noise_floor_measure": nf, "a_prime_comparison": acmp}
    dry = d / "noise_dry" / "ext_read_g6_dry.json"
    if dry.is_file():
        r = json.loads(dry.read_text())
        v = (r.get("noise_floor") or {}).get("a_answer_rank_differ")
        ok = r.get("mode") == "dry" and r.get("reader_sha256") == EXT_READ_G6_SHA and v == n
        out["ext_read_g6 --dry on G5x (cross-check)"] = {"file": str(dry), "sha256": sha256(dry), "a_answer_rank_differ": v, "equal": ok}
        if not ok:
            raise SystemExit(f"{dry}: ext_read_g6.py --dry counts {v}, this count {n} (or not a dry by af302d6d): the main session rules")
    p4, s4, n4 = NOISE_4090
    out["4090 noise floor (R8 supplement 2, report)"] = {"file": str(p4), "sha256": sha256(p4), "sha256_registered": s4,
                                                          "n": json.loads(p4.read_text())["noise_floor"]["a_answer_rank_differ"], "n_registered": n4}
    acmp5, nf5 = a_prime_comparison(EX6, d, NAME, EXT5, EXT5_NAME, lab)
    out["G5x against S_g5's 4090 run (report)"] = {"total": acmp5["total"], "a_answer_rank_differ": nf5["a_answer_rank_differ"],
                                                   "mean_delta_rr": nf5["mean_delta_rr (this run's A' - archived A')"],
                                                   "per batch": nf5["per batch"]}
    sha = write_once(d / "g5x_noise.json", out)
    print(json.dumps({"n_prime": n, "threshold": out["threshold"], "g5x_noise.json": str(d / "g5x_noise.json"), "sha256": sha,
                      "record_sha256": out["record_sha256"], "4090 n": out["4090 noise floor (R8 supplement 2, report)"]["n"],
                      "G5x vs 4090 S_g5 A' answer ranks differing": nf5["a_answer_rank_differ"]}))
    return out


# ---------------------------------------------------------------------------------------------------------------- verify
def record_problems(d, formal):
    d = Path(d)
    rec_p = d / "g5x_record.json"
    if not rec_p.is_file():
        return [f"{rec_p} missing"]
    rec = json.loads(rec_p.read_text())
    probs = []
    if rec.get("kind") != "g5x_record" or sorted(rec.get("batches") or {}) != sorted(BATCHES):
        return [f"{rec_p}: not a g5x record of the five batches"]
    for b in BATCHES:
        br, out, rj = rec["batches"][b], d / f"{NAME}_{b}", d / f"run_{NAME}_{b}.json"
        if not out.is_dir() or not rj.is_file():
            probs.append(f"{b}: {out} or {rj.name} missing")
            continue
        files, digest = files_digest(out)
        if digest != br.get("digest") or files != br.get("files"):
            probs.append(f"{b}: output files differ from the record")
        if sha256(rj) != br.get("run_json_sha256"):
            probs.append(f"{b}: {rj.name} differs from the record")
        if formal:
            m = br.get("meta") or {}
            mp = d / "logs" / f"meta_{NAME}_{b}.json"
            if not (mp.is_file() and sha256(mp) == br.get("meta_sha256") and m.get("exit") == 0 and m.get("end_utc")):
                probs.append(f"{b}: no g5x_run.sh metadata with exit 0 in the record")
            if (br.get("run_json") or {}).get("bundle") != REF_BUNDLE:
                probs.append(f"{b}: run with bundle {(br.get('run_json') or {}).get('bundle')}, not {REF_BUNDLE}")
    if formal:
        for k, (_, want) in CODE_PINS.items():
            if (rec.get("code_sha256") or {}).get(k) != want:
                probs.append(f"record: {k} {str((rec.get('code_sha256') or {}).get(k))[:16]} is not the pinned {want[:16]}")
        if rec.get("src_tree") != SRC_TREE:
            probs.append(f"record: src tree {rec.get('src_tree')} is not {SRC_TREE}")
        if "5090" not in str(rec.get("gpu")):
            probs.append(f"record: GPU {rec.get('gpu')!r} is not the RTX 5090")
    return probs


def verify(d, formal, EX6=None):
    """(problems, info): the record and the noise record consistent with the files; n' recounted. Fail closed: any problem -> refuse."""
    d = Path(d)
    probs = []
    if formal:
        if d.is_symlink() or d.resolve() != G5X.resolve() or any(p.is_symlink() for p in d.iterdir()):
            probs.append(f"{d}: the formal G5x reference is {G5X} itself (no symlinks)")
        if d.resolve() == EXT5.resolve():
            probs.append(f"{d} is S_g5's 4090 run")
    probs += record_problems(d, formal)
    nz_p = d / "g5x_noise.json"
    if not nz_p.is_file():
        return probs + [f"{nz_p} missing"], None
    nz = json.loads(nz_p.read_text())
    n = nz.get("n_prime")
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 0):
        return probs + [f"{nz_p}: n' not a count"], None
    rec_p = d / "g5x_record.json"
    checks = {"kind g5x_noise": nz.get("kind") == "g5x_noise",
              "written by this g5x_noise.py": nz.get("script_sha256") == sha256(__file__),
              "counted by ext_read_g6.py af302d6d": nz.get("ext_read_g6_sha256") == EXT_READ_G6_SHA,
              "record SHA256 = g5x_record.json": rec_p.is_file() and nz.get("record_sha256") == sha256(rec_p),
              "threshold = max(36, 2 n')": nz.get("threshold") == threshold(n)}
    probs += [f"{nz_p}: {k}" for k, ok in checks.items() if not ok]
    if probs:
        return probs, None
    EX6, _, acmp, nf = measure(d, EX6)
    if int(nf["a_answer_rank_differ"]) != n:
        probs.append(f"n' recounted {nf['a_answer_rank_differ']}, the record says {n}")
    info = {"dir": str(d), "name": NAME, "n_prime": n, "threshold": threshold(n), "rule": nz.get("rule"),
            "g5x_noise_sha256": sha256(nz_p), "g5x_record_sha256": sha256(rec_p), "g5x_noise_py_sha256": sha256(__file__),
            "formal": bool(formal)}
    return probs, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["record", "noise", "verify"])
    ap.add_argument("--dir", default=str(G5X))
    ap.add_argument("--formal", action="store_true")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    d = Path(args.dir)
    if d.resolve() == EXT5.resolve():
        print(f"refused: {d} is S_g5's 4090 run (G5x never writes there)")
        sys.exit(3)
    if args.what == "record":
        sha = write_once(d / "g5x_record.json", make_record(d))
        print(json.dumps({"g5x_record.json": str(d / "g5x_record.json"), "sha256": sha}))
    elif args.what == "noise":
        make_noise(d)
    else:
        probs, info = verify(d, args.formal)
        if probs:
            print("refused: " + "; ".join(probs))
            sys.exit(3)
        print(json.dumps(info))


if __name__ == "__main__":
    main()
