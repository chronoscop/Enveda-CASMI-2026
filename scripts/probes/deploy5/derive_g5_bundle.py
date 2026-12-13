#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md): the bundle = the incumbent A' bundle + the block "gnnlong" with several
forward slots (casmi.submission.gl_arm.forward_slots) and the four S ranker groups' finals, with the class-1 gate key. The S_g bundle's
derivation (scripts/probes/gnnlong_step2/derive_gl_bundle.py) generalized to a list of slots.

  every file of the base bundle except casmi_bundle.json and dataset-metadata.json: a hard link (os.link; same inode, never modified)
  per slot --slot PREFIX:MODE:REFERENCE:RUN (RUN = a forward model's run or final folder: best.pt, config.json, flat models vocab.npz):
      gl_<prefix>_best.pt (a hard link of RUN/best.pt; read-only afterwards, its SHA256 in the block), gl_<prefix>_vocab.npz (flat
      models) and gl_<prefix>_config.json (copies); the slot's kind is its reference's (forward3 -> fragfwd), its scorer settings the
      reference's (the CV scored with the production scorers' defaults)
  gl_m3_model_s<k>.txt (H), gl_m3_blend_s<k>.txt (HC): copies of <finals>/trees/hot_base_s<k>/final.txt, hot_C_s<k>/final.txt
  gl_nn_m2_s<k>.pt (NM), gl_nn_c_s<k>.pt (NC): copies of <finals>/nets/M2_s<k>/final.pt, C_s<k>/final.pt
  (copies: a temporary name, then os.replace; SHA256 checked against the source)
  casmi_bundle.json: the base config with the added block "gnnlong" {enabled, gate_s_star_at_least, forwards, m3 (models / blend / nets
      in the base's structure; features = the base's features followed by the added slots' blocks (gl_arm.s_features), equal to
      --features-from's list when given; x3 / ref_mismatch / posthoc_veto equal to the base's), sha256 (every block file), candidate,
      construction, registration (files with their SHA256), standin} and "derived_from"; nothing of the base changes (the A path is A'
      byte for byte)
  dataset-metadata.json: the new slug (a Kaggle upload of this folder must never version the incumbent's dataset); a stand-in bundle's
      slug ends in "-standin" and its block says why: such a bundle tests the path only and is never uploaded (bundle_check_g5.py stops
      on it unless --allow-standin)
The output folder must not exist or be empty. Prints the new casmi_bundle.json's SHA256.

    python derive_g5_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-g5 \
        --candidate S_g5 --finals runs/probes/deploy5/finals5 \
        --slot gfwd:replace:forward2:runs/fwd_20261203T182200Z --slot gfwd768:add:forward2:runs/fwd_20261206T005228Z \
        --slot ffwdl:add:forward3:<FF-L24 final run> --features-from runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json \
        --registration runs/probes/ffadd/registration.md --registration runs/probes/gnn768/5fold/registration.md \
        --registration runs/probes/gnnlong/registration_5fold.md [--gate 0.8]
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

MARKER = "casmi_bundle.json"
META = "dataset-metadata.json"
GATE_KEY = "gate_s_star_at_least"
TREES = {f"gl_m3_model_s{s}.txt": f"trees/hot_base_s{s}/final.txt" for s in range(3)} | \
        {f"gl_m3_blend_s{s}.txt": f"trees/hot_C_s{s}/final.txt" for s in range(3)}
NETS = {f"gl_nn_m2_s{s}.pt": f"nets/M2_s{s}/final.pt" for s in range(3)} | {f"gl_nn_c_s{s}.pt": f"nets/C_s{s}/final.pt" for s in range(3)}
REFERENCES = ("forward", "forward2", "forward3")


def _checkout():
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(path):
    run = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=Path(path).parent).stdout.strip()  # noqa: E731
    head = run("rev-parse", "HEAD")
    return {"git_commit": head or None, "git_dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no")) if head else None}


def parse_gate(value):
    t = float(value)
    if t != t:
        raise SystemExit("a NaN gate")
    return t if abs(t) != float("inf") else ("inf" if t > 0 else "-inf")


def parse_slot(text, config):
    """PREFIX:MODE:REFERENCE:RUN -> (slot dict without files, run folder)."""
    parts = text.split(":", 3)
    if len(parts) != 4:
        raise SystemExit(f"--slot {text!r}: PREFIX:MODE:REFERENCE:RUN")
    prefix, mode, ref, run = parts
    if ref not in REFERENCES or ref not in config:
        raise SystemExit(f"--slot {text!r}: the reference must be one of the base bundle's {[r for r in REFERENCES if r in config]}")
    slot = {"prefix": prefix, "mode": mode, "reference": ref}
    if config[ref].get("kind") is not None:
        slot["kind"] = config[ref]["kind"]
    return slot, Path(run)


def slot_files(slot, run):
    """{bundle name: source} of one slot."""
    p = slot["prefix"]
    files = {f"gl_{p}_best.pt": run / "best.pt", f"gl_{p}_config.json": run / "config.json"}
    if slot.get("kind") != "fragfwd":
        files[f"gl_{p}_vocab.npz"] = run / "vocab.npz"
    return files


def derive(base, out, finals, slot_args, candidate, gate=0.8, features_from=None, registration=(), standin=None, slug=None, note=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))   # this checkout's src (the slot-aware gl_arm)
    from casmi.submission.gl_arm import forward_slots, s_features
    base, out, finals = Path(base), Path(out), Path(finals)
    config = json.loads((base / MARKER).read_text(encoding="utf-8"))
    if "gnnlong" in config:
        raise SystemExit("the base bundle already has a gnnlong block")
    if any(p.is_dir() for p in base.iterdir()):
        raise SystemExit(f"{base} has subfolders: not a flat bundle")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    m3 = config["m3"]
    nets = m3.get("nets") or {}
    if [g["table"] for g in nets.get("groups", [])] != ["m2", "c"] or len(nets.get("weights", [])) != 4 or not m3.get("blend"):
        raise SystemExit("the base bundle's ranker groups are not final A's (H, HC, NM, NC)")
    gate = parse_gate(gate)
    slots, runs = [], []
    for text in slot_args:
        slot, run = parse_slot(text, config)
        slots.append(slot)
        runs.append(run)
    sources = {}
    for slot, run in zip(slots, runs):
        files = slot_files(slot, run)
        slot.update({"weights": f"gl_{slot['prefix']}_best.pt", "config": f"gl_{slot['prefix']}_config.json",
                     **({"vocab": f"gl_{slot['prefix']}_vocab.npz"} if slot.get("kind") != "fragfwd" else {}),
                     "run": str(run), "scorer": dict(config[slot["reference"]].get("scorer") or {})})
        sources.update(files)
    sources.update({name: finals / rel for name, rel in {**TREES, **NETS}.items()})
    clash = sorted(n for n in sources if (base / n).exists())
    if clash:
        raise SystemExit(f"block file names already in the base bundle: {clash}")
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing sources: {missing}")
    features = s_features(slots, m3["features"])
    if features_from is not None:
        listed = json.loads(Path(features_from).read_text(encoding="utf-8"))["features"]
        if list(listed) != features:
            raise SystemExit(f"{features_from}'s features differ from the base's features + the added slots' blocks")
    reg = {}
    for p in registration:
        p = Path(p)
        if not p.is_file():
            raise SystemExit(f"{p} missing")
        reg[str(p)] = {"file": str(p.resolve()), "sha256": sha256(p)}   # key: the path as given (relative to the checkout)
    out.mkdir(parents=True, exist_ok=True)
    linked = {}
    for p in sorted(p for p in base.iterdir() if p.is_file()):
        if p.name in (MARKER, META):
            continue
        os.link(p, out / p.name)
        linked[p.name] = sha256(p)
    digests = {}
    for name, src in sources.items():
        digest = sha256(src)
        if name.endswith("_best.pt") and os.stat(src).st_dev == os.stat(out).st_dev:
            os.link(src, out / name)   # the forward weights: hard links (hundreds of MB; read-only afterwards)
        else:
            tmp = out / f".{name}.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, out / name)
        if sha256(out / name) != digest:
            raise AssertionError(f"{name}: the bundle file differs from {src}")
        digests[name] = digest
    block = {
        "enabled": True,
        GATE_KEY: gate,
        "forwards": slots,
        "m3": {"models": [f"gl_m3_model_s{s}.txt" for s in range(3)], "runs": [str(finals / f"trees/hot_base_s{s}") for s in range(3)],
               "blend": {"models": [f"gl_m3_blend_s{s}.txt" for s in range(3)], "runs": [str(finals / f"trees/hot_C_s{s}") for s in range(3)],
                         "weight": m3["blend"]["weight"]},
               "nets": {"groups": [{"name": "net_m2", "table": "m2", "models": [f"gl_nn_m2_s{s}.pt" for s in range(3)],
                                    "runs": [str(finals / f"nets/M2_s{s}") for s in range(3)]},
                                   {"name": "net_c", "table": "c", "models": [f"gl_nn_c_s{s}.pt" for s in range(3)],
                                    "runs": [str(finals / f"nets/C_s{s}") for s in range(3)]}],
                        "weights": list(nets["weights"])},
               "features": features, "x3": m3.get("x3", False), "ref_mismatch": m3.get("ref_mismatch", 0.0),
               "posthoc_veto": m3.get("posthoc_veto", 0.0)},
        "sha256": digests,
        "candidate": candidate,
        "construction": f"{candidate}: molecules with s* >= the gate take A''s list (the A path of this bundle, byte for byte); the others "
                        "take S = the four groups H, HC, NM, NC retrained on the CV inputs whose forward blocks came from the slots' fold "
                        "models, on the A path's feature table with each slot's six columns from its final (replace: in place; add: "
                        "appended), .25 x within-query z per group; the A path's source-shift record applied unchanged",
        "registration": reg,
        "standin": standin,
    }
    new = copy.deepcopy(config)
    new["gnnlong"] = block
    forward_slots(block, new)            # the deployment loader's slot checks, before anything is written
    new["derived_from"] = {
        "bundle": str(base), "casmi_bundle_json_sha256": sha256(base / MARKER),
        "construction": f"{candidate}: the incumbent A' bundle (every file a hard link, casmi_bundle.json unchanged but for the added "
                        "gnnlong block and this record) + the gnnlong block (forward slots, the four S groups' finals, the gate key)",
        "finals": str(finals), "slots": [{"prefix": s["prefix"], "run": str(r)} for s, r in zip(slots, runs)],
        "sources": {k: str(v) for k, v in sources.items()}, "block_sha256": digests, "hard_linked_files_sha256": linked,
        "script": "scripts/probes/deploy5/derive_g5_bundle.py", "script_sha256": sha256(__file__), **git_state(__file__),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note}
    meta = json.loads((base / META).read_text(encoding="utf-8"))
    slug = slug or out.name.replace("_", "-").lower()
    if standin and not slug.endswith("-standin"):
        slug += "-standin"
    owner = meta["id"].split("/")[0]
    new_meta = {**meta, "title": slug, "id": f"{owner}/{slug}"}
    for name, text in ((MARKER, json.dumps(new, indent=2)), (META, json.dumps(new_meta, indent=2))):
        tmp = out / f".{name}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out / name)
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--finals", required=True, help="trees/hot_{base,C}_s{0,1,2}/final.txt and nets/{M2,C}_s{0,1,2}/final.pt")
    ap.add_argument("--slot", action="append", required=True, help="PREFIX:MODE:REFERENCE:RUN (in order)")
    ap.add_argument("--candidate", required=True, help="S_g5, S_g6-mlp, S_g6-gnn, S_g6-both, ...")
    ap.add_argument("--features-from", help="a config.json whose 'features' must equal the S features (the hot85 view)")
    ap.add_argument("--registration", action="append", default=[])
    ap.add_argument("--gate", default="0.8")
    ap.add_argument("--standin", help="a stand-in bundle (path tests only, never uploaded): why")
    ap.add_argument("--slug")
    ap.add_argument("--note")
    args = ap.parse_args()
    new = derive(args.base, args.out, args.finals, args.slot, args.candidate, args.gate, args.features_from, args.registration,
                 args.standin, args.slug, args.note)
    b = new["gnnlong"]
    print(json.dumps({"candidate": b["candidate"], "slots": [(s["prefix"], s["mode"], s["reference"]) for s in b["forwards"]],
                      "features": len(b["m3"]["features"]), "gate": b[GATE_KEY], "standin": b["standin"],
                      "registration": b["registration"]}, indent=1))
    print("casmi_bundle.json sha256", sha256(Path(args.out) / MARKER))


if __name__ == "__main__":
    main()
