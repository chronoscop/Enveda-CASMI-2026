#!/usr/bin/env python
"""GNN-long step 2 equivalence-gate variants of the S_g bundle (appendix D): every file a hard link of the S_g bundle, its own
casmi_bundle.json that differs from the S_g bundle's only in the gnnlong block:

  --gate=-inf | inf | <number>   the block's gate_s_star_at_least (D1: -inf -> every molecule on the A' arm; D2: +inf -> every molecule
                                 on the S arm, ungated S)
  --identity                     (D0, report only) S := A': the block's forward slot = the bundle's forward2 files (the production GNN)
                                 and its four groups = the main groups' files (H, HC, NM, NC), their SHA256 recorded; the S arm then
                                 recomputes the A path (up to the GNN scorer's run-to-run atomic-add flips, appendix B.5)
The output folder must not exist or be empty.

    python variant_bundle_gl.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-gl --out <dir> --gate=-inf
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

MARKER = "casmi_bundle.json"
KEY = "gate_s_star_at_least"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def variant(bundle, out, gate=None, identity=False):
    bundle, out = Path(bundle), Path(out)
    config = json.loads((bundle / MARKER).read_text(encoding="utf-8"))
    block = config["gnnlong"]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(p for p in bundle.iterdir() if p.is_file() and p.name != MARKER):
        os.link(p, out / p.name)
    changed = []
    if gate is not None:
        t = float(gate)
        if t != t:
            raise SystemExit("NaN gate")
        block[KEY] = t if abs(t) != float("inf") else ("inf" if t > 0 else "-inf")
        changed.append(f"{KEY} = {block[KEY]}")
    if identity:
        main, f2 = config["m3"], config["forward2"]
        block["forward"] = {**block["forward"], "weights": f2["weights"], "vocab": f2["vocab"], "config": f2.get("config"),
                            "run": f2.get("run"), "cv_run": f2.get("cv_run")}
        block["m3"] = {**block["m3"], "models": list(main["models"]), "runs": list(main.get("runs", [])),
                       "blend": dict(main["blend"]),
                       "nets": {"groups": [dict(g) for g in main["nets"]["groups"]], "weights": list(main["nets"]["weights"])}}
        names = [f2["weights"], f2["vocab"]] + list(main["models"]) + list(main["blend"]["models"]) + \
            [n for g in main["nets"]["groups"] for n in g["models"]]
        block["sha256"] = {n: sha256(bundle / n) for n in names}
        changed.append("identity: forward slot = forward2, groups = the main groups (S := A')")
    config["gnnlong"] = block
    config["variant_of"] = {"bundle": str(bundle), "casmi_bundle_json_sha256": sha256(bundle / MARKER), "changed": changed}
    (out / MARKER).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate")
    ap.add_argument("--identity", action="store_true")
    args = ap.parse_args()
    if args.gate is None and not args.identity:
        raise SystemExit("nothing to change: --gate and / or --identity")
    print(json.dumps({"out": args.out, "changed": variant(args.bundle, args.out, args.gate, args.identity)}))


if __name__ == "__main__":
    main()
