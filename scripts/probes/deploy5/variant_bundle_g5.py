#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md): variants of a derived bundle (derive_g5_bundle.py) for the local equivalence
gates and the external-set runs. Every file a hard link of the bundle, its own casmi_bundle.json that differs only in the gnnlong block:

  --gate=-inf | inf | <number>   the block's gate_s_star_at_least (D1: -inf -> every molecule on the A' arm; D2: +inf -> every molecule
                                 on the S arm)
  --ref-bundle <S_g bundle>      research only (v3.run(gl_arms=True)): the block gets "ref" = S_g's four groups (hard links of the S_g
                                 bundle's gl_m3_model_s<k>.txt / gl_m3_blend_s<k>.txt / gl_nn_m2_s<k>.pt / gl_nn_c_s<k>.pt as ref_*,
                                 SHA256 recorded) reading the main features: the same run's S_g lists on the same S table
                                 (gl_gate_arm_ref.csv, candidate_dump_gl_ref) next to the candidate's, for the external set's
                                 "S_g5 against the same run's S_g". The S_g bundle's gfwd slot must be the candidate's (same weights): the
                                 S table's 73 main columns are then S_g's own.
The output folder must not exist or be empty. A variant is never uploaded (its slug ends in "-variant").

    python variant_bundle_g5.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g5 --out <dir> --gate=-inf
    python variant_bundle_g5.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g5 --out <dir> --ref-bundle outputs/bundles/casmi-v3-s3t17c-nn-gl
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

MARKER, META = "casmi_bundle.json", "dataset-metadata.json"
KEY = "gate_s_star_at_least"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def ref_block(bundle_cfg, ref_bundle, out):
    """S_g's groups as the reference: hard links ref_<name> of the S_g bundle's group files; returns (block "ref", their SHA256)."""
    ref_bundle = Path(ref_bundle)
    rc = json.loads((ref_bundle / MARKER).read_text(encoding="utf-8"))
    rb = rc["gnnlong"]
    if "forward" not in rb:
        raise SystemExit("the reference bundle is not an S_g bundle (legacy single slot)")
    slots = bundle_cfg["gnnlong"]["forwards"]
    gslot = [s for s in slots if s["prefix"] == "gfwd"]
    if not gslot or bundle_cfg["gnnlong"]["sha256"][gslot[0]["weights"]] != rb["sha256"][rb["forward"]["weights"]]:
        raise SystemExit("the candidate's gfwd slot is not the reference's GNN-long final: the S table's main columns would not be S_g's")
    m3 = rb["m3"]
    names = list(m3["models"]) + list(m3["blend"]["models"]) + [n for g in m3["nets"]["groups"] for n in g["models"]]
    digests = {}
    for n in names:
        os.link(ref_bundle / n, out / f"ref_{n}")
        digests[f"ref_{n}"] = sha256(out / f"ref_{n}")
        if digests[f"ref_{n}"] != rb["sha256"][n]:
            raise SystemExit(f"{n}: the S_g bundle's file differs from its record")
    ref_m3 = {"models": [f"ref_{n}" for n in m3["models"]], "blend": {**m3["blend"], "models": [f"ref_{n}" for n in m3["blend"]["models"]]},
              "nets": {"groups": [{**g, "models": [f"ref_{n}" for n in g["models"]]} for g in m3["nets"]["groups"]],
                       "weights": list(m3["nets"]["weights"])},
              "features": list(m3["features"]), "x3": m3.get("x3", False), "ref_mismatch": m3.get("ref_mismatch", 0.0),
              "posthoc_veto": m3.get("posthoc_veto", 0.0)}
    if ref_m3["features"] != list(bundle_cfg["m3"]["features"]):
        raise SystemExit("the reference groups do not read the main features")
    return {"name": "S_g", "bundle": str(ref_bundle), "casmi_bundle_json_sha256": sha256(ref_bundle / MARKER), "m3": ref_m3}, digests


def variant(bundle, out, gate=None, ref_bundle=None):
    bundle, out = Path(bundle), Path(out)
    config = json.loads((bundle / MARKER).read_text(encoding="utf-8"))
    block = config["gnnlong"]
    if "forwards" not in block:
        raise SystemExit("not a slot bundle (derive_g5_bundle.py); S_g's variants: scripts/probes/gnnlong_step2/variant_bundle_gl.py")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(p for p in bundle.iterdir() if p.is_file() and p.name not in (MARKER, META)):
        os.link(p, out / p.name)
    changed = []
    if gate is not None:
        t = float(gate)
        if t != t:
            raise SystemExit("NaN gate")
        block[KEY] = t if abs(t) != float("inf") else ("inf" if t > 0 else "-inf")
        changed.append(f"{KEY} = {block[KEY]}")
    if ref_bundle is not None:
        block["ref"], digests = ref_block(config, ref_bundle, out)
        block["sha256"] = {**block["sha256"], **digests}
        changed.append(f"ref = S_g's groups from {ref_bundle} (research only: gl_arms)")
    config["gnnlong"] = block
    config["variant_of"] = {"bundle": str(bundle), "casmi_bundle_json_sha256": sha256(bundle / MARKER), "changed": changed}
    (out / MARKER).write_text(json.dumps(config, indent=2), encoding="utf-8")
    meta = json.loads((bundle / META).read_text(encoding="utf-8"))
    slug = out.name.replace("_", "-").lower() + "-variant"
    (out / META).write_text(json.dumps({**meta, "title": slug[:50], "id": f"{meta['id'].split('/')[0]}/{slug[:50]}"}, indent=2), encoding="utf-8")
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate")
    ap.add_argument("--ref-bundle")
    args = ap.parse_args()
    if args.gate is None and args.ref_bundle is None:
        raise SystemExit("nothing to change: --gate and / or --ref-bundle")
    print(json.dumps({"out": args.out, "changed": variant(args.bundle, args.out, args.gate, args.ref_bundle)}))


if __name__ == "__main__":
    main()
