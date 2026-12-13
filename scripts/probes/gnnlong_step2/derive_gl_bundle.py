#!/usr/bin/env python
"""GNN-long step 2 (registration runs/probes/gnnlong/registration_5fold.md sections 1 and 5; appendix D): the S_g bundle = the incumbent
A' bundle + the block "gnnlong" (casmi.submission.gl_arm): the GNN-long final forward model as an additional forward slot and the
four S ranker groups' finals, with the class-1 gate key.

  every file of the base bundle except casmi_bundle.json and dataset-metadata.json: a hard link (os.link; same inode, never modified)
  forward2l_best.pt: a hard link of the GNN-long final's best.pt (runs/fwd_20261203T182200Z; 351 MB, the disk is tight; read-only
  afterwards, its SHA256 is in the block); forward2l_vocab.npz / forward2l_config.json: copies of the run's vocab.npz / config.json
  gl_m3_model_s<k>.txt (HS), gl_m3_blend_s<k>.txt (HCS): copies of <finals>/trees/hot_base_s<k>/final.txt, hot_C_s<k>/final.txt
  gl_nn_m2_s<k>.pt (NMS), gl_nn_c_s<k>.pt (NCS): copies of <finals>/nets/M2_s<k>/final.pt, C_s<k>/final.pt
  (copies: a temporary name, then os.replace; SHA256 checked against the source)
  casmi_bundle.json: the base config with the added block "gnnlong" {enabled, gate_s_star_at_least, forward, m3 (models / blend / nets
      in the base's structure, features / x3 / ref_mismatch / posthoc_veto equal to the base's), sha256 (every block file), construction,
      registration (+ appendices with their SHA256)} and "derived_from"; nothing of the base changes (the A path is A' byte for byte)
  dataset-metadata.json: the new slug (a Kaggle upload of this folder must never version the incumbent's dataset)
The output folder must not exist or be empty. Prints the new casmi_bundle.json's SHA256.

    python derive_gl_bundle.py --base outputs/bundles/casmi-v3-s3t17c-nn --out outputs/bundles/casmi-v3-s3t17c-nn-gl \
        --finals runs/probes/gnnlong/step2/finals --forward-run runs/fwd_20261203T182200Z [--gate 0.8]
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

MARKER = "casmi_bundle.json"
META = "dataset-metadata.json"
def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
REG_DIR = ROOT / "runs/probes/gnnlong"
REG_FILES = ["registration_5fold.md", "registration_5fold_appendix_A.md", "registration_5fold_appendix_B.md",
             "registration_5fold_appendix_C.md", "registration_5fold_appendix_D.md"]
GATE_KEY = "gate_s_star_at_least"
FORWARD = {"weights": "forward2l_best.pt", "vocab": "forward2l_vocab.npz", "config": "forward2l_config.json"}
TREES = {f"gl_m3_model_s{s}.txt": f"trees/hot_base_s{s}/final.txt" for s in range(3)} | \
        {f"gl_m3_blend_s{s}.txt": f"trees/hot_C_s{s}/final.txt" for s in range(3)}
NETS = {f"gl_nn_m2_s{s}.pt": f"nets/M2_s{s}/final.pt" for s in range(3)} | {f"gl_nn_c_s{s}.pt": f"nets/C_s{s}/final.pt" for s in range(3)}
FOLD_CV = "runs/fwdcv_gnnlong24_20261203"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(path):
    snap = Path(path).resolve().parents[4] / "COMMIT"
    if snap.is_file():
        return {"code_snapshot": str(snap.parent), "snapshot_commit": snap.read_text().strip()}
    run = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=Path(path).parent).stdout.strip()  # noqa: E731
    head = run("rev-parse", "HEAD")
    return {"git_commit": head or None, "git_dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no")) if head else None}


def parse_gate(value):
    t = float(value)
    if t != t:
        raise SystemExit("a NaN gate")
    return t if abs(t) != float("inf") else ("inf" if t > 0 else "-inf")


def block_for(config, finals, forward_run, gate, reg, digests):
    m3 = config["m3"]
    nets = m3["nets"]
    if [g["table"] for g in nets["groups"]] != ["m2", "c"] or len(nets["weights"]) != 4 or not m3.get("blend"):
        raise SystemExit("the base bundle's ranker groups are not final A's (H, HC, NM, NC)")
    return {
        "enabled": True,
        GATE_KEY: gate,
        "forward": {**FORWARD, "run": str(forward_run), "cv_run": FOLD_CV, "scorer": dict(config["forward2"].get("scorer") or {})},
        "m3": {"models": [f"gl_m3_model_s{s}.txt" for s in range(3)], "runs": [str(finals / f"trees/hot_base_s{s}") for s in range(3)],
               "blend": {"models": [f"gl_m3_blend_s{s}.txt" for s in range(3)], "runs": [str(finals / f"trees/hot_C_s{s}") for s in range(3)],
                         "weight": m3["blend"]["weight"]},
               "nets": {"groups": [{"name": "net_m2", "table": "m2", "models": [f"gl_nn_m2_s{s}.pt" for s in range(3)],
                                    "runs": [str(finals / f"nets/M2_s{s}") for s in range(3)]},
                                   {"name": "net_c", "table": "c", "models": [f"gl_nn_c_s{s}.pt" for s in range(3)],
                                    "runs": [str(finals / f"nets/C_s{s}") for s in range(3)]}],
                        "weights": list(nets["weights"])},
               "features": list(m3["features"]), "x3": m3.get("x3", False), "ref_mismatch": m3.get("ref_mismatch", 0.0),
               "posthoc_veto": m3.get("posthoc_veto", 0.0)},
        "sha256": digests,
        "construction": "S_g (GNN-long registration section 1): molecules with s* >= the gate take A''s list (the A path of this bundle, "
                        "byte for byte); the others take S = the four groups HS, HCS, NMS, NCS (the incumbent configurations retrained on "
                        "the inputs whose six gfwd_* columns came from the GNN-long fold models; nets 24 epochs) on the A path's feature "
                        "table with its six gfwd_* columns from the GNN-long final (the forward slot); .25 x within-query z per group; the "
                        "A path's source-shift record applied unchanged",
        "registration": reg,
    }


def derive(base, out, finals, forward_run, gate=0.8, slug=None, note=None, registration=True, reg_dir=None):
    base, out, finals, forward_run = Path(base), Path(out), Path(finals), Path(forward_run)
    config = json.loads((base / MARKER).read_text(encoding="utf-8"))
    if "gnnlong" in config:
        raise SystemExit("the base bundle already has a gnnlong block")
    if any(p.is_dir() for p in base.iterdir()):
        raise SystemExit(f"{base} has subfolders: not a flat bundle")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    gate = parse_gate(gate)
    names = set(FORWARD.values()) | set(TREES) | set(NETS)
    clash = sorted(n for n in names if (base / n).exists())
    if clash:
        raise SystemExit(f"block file names already in the base bundle: {clash}")
    sources = {FORWARD["weights"]: forward_run / "best.pt", FORWARD["vocab"]: forward_run / "vocab.npz",
               FORWARD["config"]: forward_run / "config.json"}
    sources.update({name: finals / rel for name, rel in {**TREES, **NETS}.items()})
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing sources: {missing}")
    reg = {}
    if registration:
        for name in REG_FILES:
            p = Path(reg_dir or REG_DIR) / name
            if not p.is_file():
                raise SystemExit(f"{p} missing")
            reg[name] = {"file": str(p), "sha256": sha256(p)}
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
        if name == FORWARD["weights"]:
            os.link(src, out / name)
        else:
            tmp = out / f".{name}.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, out / name)
        if sha256(out / name) != digest:
            raise AssertionError(f"{name}: the bundle file differs from {src}")
        digests[name] = digest
    new = copy.deepcopy(config)
    new["gnnlong"] = block_for(config, finals, forward_run, gate, reg, digests)
    new["derived_from"] = {
        "bundle": str(base), "casmi_bundle_json_sha256": sha256(base / MARKER),
        "construction": "S_g: the incumbent A' bundle (every file a hard link, casmi_bundle.json unchanged but for the added gnnlong block "
                        "and this record) + the gnnlong block (GNN-long final forward slot, the four S groups' finals, the gate key)",
        "registration": reg, "finals": str(finals), "forward_run": str(forward_run), "sources": {k: str(v) for k, v in sources.items()},
        "block_sha256": digests, "hard_linked_files_sha256": linked, "script": "scripts/probes/gnnlong_step2/derive_gl_bundle.py",
        "script_sha256": sha256(__file__), **git_state(__file__),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note}
    meta = json.loads((base / META).read_text(encoding="utf-8"))
    slug = slug or out.name.replace("_", "-").lower()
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
    ap.add_argument("--finals", required=True)
    ap.add_argument("--forward-run", required=True)
    ap.add_argument("--gate", default="0.8")
    ap.add_argument("--slug")
    ap.add_argument("--note")
    ap.add_argument("--no-registration", action="store_true", help="tests only")
    ap.add_argument("--registration-dir", default=str(REG_DIR), help="the folder of the five registration files (default "
                    "<checkout>/runs/probes/gnnlong); their paths and SHA256 are recorded in the block")
    args = ap.parse_args()
    new = derive(args.base, args.out, args.finals, args.forward_run, args.gate, args.slug, args.note, not args.no_registration,
                 args.registration_dir)
    print(json.dumps({"block_sha256": new["gnnlong"]["sha256"], "gate": new["gnnlong"][GATE_KEY],
                      "registration": new["gnnlong"]["registration"]}, indent=1))
    print("casmi_bundle.json sha256", sha256(Path(args.out) / MARKER))


if __name__ == "__main__":
    main()
