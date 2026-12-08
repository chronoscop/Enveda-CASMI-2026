#!/usr/bin/env python
"""S_g7 deployment (TUNE-1206 registration appendix R14): the S_g7 bundle derived from S_g5's deployment bundle. S_g7 = S_g5's inputs
plus the six fwd48_* columns of the ML48 final (an MLP-type forward slot, mode "add", reference "forward"; fwd_* stays the A path's
production MLP), 91 features, the four groups H, HC, NM, NC retrained (their finals in --finals), the same gate.

S_g5's derivation rule is used unchanged: derive_g5_bundle.py (deploy5, sha256 f99e312a..., pinned) is imported and its derive() called
with S_g5's own base bundle (S_g5's derived_from.bundle, the incumbent A' bundle: every file a hard link, casmi_bundle.json unchanged but
for the gnnlong block and derived_from), S_g5's three slots in S_g5's order and runs (gfwd replace forward2, gfwd768 add forward2, ffwdl
add forward3: their files SHA256-checked against S_g5's block before anything is written) and then the fourth slot
fwd48:add:forward:<ML48 final>. So the S features = the main features, gfwd768_*, ffwdl_*, fwd48_* (gl_arm.s_features), = S_g5's 85 +
fwd48_*; --features-from (the S_g7 hot view's config.json) must list exactly these. After derive(): derived_from gets an "s_g7" record
(this wrapper's SHA256, S_g5's bundle and its casmi_bundle.json SHA256, the ML48 final's best.pt SHA256) and s7_checks.bundle_vs_g5 must
say OK (the A path and S_g5's three slots equal, fwd48 = ML48, features = S_g5's + fwd48_*, gate / weights equal, the 12 group files
the S_g7 finals'); a stand-in (--standin, path tests only) is checked the same way and reported, never uploaded.

    python derive_g7_bundle.py --g5 outputs/bundles/casmi-v3-s3t17c-nn-g5 --out outputs/bundles/casmi-v3-s3t17c-nn-g7 \
        --finals runs/probes/deploy7/finals7 --ml48 runs/probes/tune1206/finals/ML48/w/final --features-from <S_g7 hot view>/config.json \
        --registration runs/probes/tune1206/registration.md [--registration ...] [--note ...]
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
D5 = HERE.parent / "deploy5"
DERIVE_G5_SHA = "f99e312ad32ca7d0178bef84b8ee3be4aab7a075ddccd164e7b68fad2f7b0cfd"   # derive_g5_bundle.py (deploy5; S_g5's derivation)
G5_JSON_SHA = "18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363"    # S_g5's deployment bundle casmi_bundle.json (kernel v55)
G5_BUNDLE = "outputs/bundles/casmi-v3-s3t17c-nn-g5"
ML48_PREFIX = "fwd48"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pinned(path, want, name):
    got = sha256(path) if Path(path).is_file() else None
    if got != want:
        raise SystemExit(f"{path}: SHA256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def g5_slots(g5):
    """S_g5's slots as derive_g5_bundle.py --slot strings (PREFIX:MODE:REFERENCE:RUN, S_g5's order), each run's files = S_g5's block."""
    cfg = json.loads((Path(g5) / "casmi_bundle.json").read_text())
    block = cfg["gnnlong"]
    out = []
    for s in block["forwards"]:
        run = Path(s["run"])
        files = {s["weights"]: run / "best.pt", s["config"]: run / "config.json"}
        if "vocab" in s:
            files[s["vocab"]] = run / "vocab.npz"
        for name, src in files.items():
            if not src.is_file() or sha256(src) != block["sha256"][name]:
                raise SystemExit(f"S_g5 slot {s['prefix']}: {src} is not the file of S_g5's block ({name})")
        out.append(f"{s['prefix']}:{s['mode']}:{s['reference']}:{s['run']}")
    return cfg, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g5", default=G5_BUNDLE, help="S_g5's deployment bundle")
    ap.add_argument("--g5-json-sha", default=G5_JSON_SHA, help="the SHA256 of S_g5's casmi_bundle.json (default: S_g5's, kernel v55)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--finals", required=True, help="the S_g7 four groups' finals (trees/hot_{base,C}_s{0,1,2}, nets/{M2,C}_s{0,1,2})")
    ap.add_argument("--ml48", required=True, help="the ML48 final's folder (best.pt, config.json, vocab.npz)")
    ap.add_argument("--features-from", help="a config.json whose 'features' must equal the S features (the S_g7 hot view)")
    ap.add_argument("--registration", action="append", default=[])
    ap.add_argument("--standin", help="a stand-in bundle (path tests only, never uploaded): why")
    ap.add_argument("--slug")
    ap.add_argument("--note")
    a = ap.parse_args()
    g5 = Path(a.g5)
    if sha256(g5 / "casmi_bundle.json") != a.g5_json_sha:
        raise SystemExit(f"{g5}/casmi_bundle.json is not {a.g5_json_sha}")
    D = load_pinned(D5 / "derive_g5_bundle.py", DERIVE_G5_SHA, "derive_g5_bundle")
    cfg5, slots = g5_slots(g5)
    base = cfg5["derived_from"]["bundle"]
    ml48 = Path(a.ml48)
    slots.append(f"{ML48_PREFIX}:add:forward:{ml48}")
    gate = cfg5["gnnlong"]["gate_s_star_at_least"]
    new = D.derive(base, a.out, a.finals, slots, "S_g7", gate, a.features_from, a.registration, a.standin, a.slug, a.note)
    out = Path(a.out)
    ml48_sha = sha256(ml48 / "best.pt")
    new["derived_from"]["s_g7"] = {"wrapper": "scripts/probes/deploy7/derive_g7_bundle.py", "wrapper_sha256": sha256(__file__),
                                   "derive_g5_bundle_sha256": DERIVE_G5_SHA, "g5_bundle": str(g5), "g5_casmi_bundle_json_sha256": a.g5_json_sha,
                                   "ml48_final": str(ml48), "ml48_best_pt_sha256": ml48_sha,
                                   "construction": "S_g5's base, S_g5's three slots (same runs, same files) + fwd48:add:forward:<ML48 final>; "
                                                   "the S_g7 four groups' finals; S_g5's gate"}
    tmp = out / ".casmi_bundle.json.tmp"
    tmp.write_text(json.dumps(new, indent=2), encoding="utf-8")
    os.replace(tmp, out / "casmi_bundle.json")
    sys.path.insert(0, str(HERE))
    import s7_checks as CK
    v, t = CK.bundle_vs_g5(out, g5, ml48_sha)
    b = new["gnnlong"]
    print(json.dumps({"candidate": b["candidate"], "slots": [(s["prefix"], s["mode"], s["reference"]) for s in b["forwards"]],
                      "features": len(b["m3"]["features"]), "gate": b["gate_s_star_at_least"], "standin": b["standin"],
                      "bundle_vs_g5": [v, t]}, indent=1))
    print("casmi_bundle.json sha256", sha256(out / "casmi_bundle.json"))
    if v != "OK" and not a.standin:
        raise SystemExit(f"the derived bundle is not S_g5's + fwd48: {t}")


if __name__ == "__main__":
    main()
