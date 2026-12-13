#!/usr/bin/env python
"""XENC overlay dataset (TUNE registration appendix R20 supplements 5 / 7; design_p2.md 5.7): the files the notebook needs next to bundle
-g6p (which stays byte for byte unchanged): the matchers (each training run's model.pt, byte for byte: the S0r weights, alpha and the
input standardisation of its training tokens), K_train's key table and xenc_spec.json (K, the feature names, every file's SHA256, the
five final forward models' bundle file names and SHA256, K_train's count and SHA256, block size and fallback budget, the SHA256 of
src/casmi/submission/xenc.py), plus README.md (lineage) and dataset-metadata.json (Kaggle id; never uploaded here).

  --p2-models DIR   the 15 fold matchers of the CV (runs/probes/xenc/p2/models: f<k>_s<s>/model.pt, DONE.json; TRAIN_DONE and
                    train_record.json pass required): the registered final matcher (R20 supplement 5: logits of the 15 averaged).
  --standin PATHS   wiring / equivalence smoke only: these model.pt files (e.g. P1's runs/probes/xenc/p1/models/s0r_seed0/model.pt);
                    the spec says "standin": true and the notebook refuses it unless run(xenc=..., allow_standin=True).
K_train = the unique official keys of bundle label_keys.parquet = those of the CV training library asset b9625c65 (checked equal;
274,195 keys), written sorted, one per line.

    .venv/bin/python -I -B /root/wt-xenc-deploy/scripts/probes/xenc_deploy/derive_xenc_overlay.py --p2-models runs/probes/xenc/p2/models \
        --out runs/probes/xenc/p2/deploy/overlay
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))
import pandas as pd  # noqa: E402

from casmi.submission import xenc as X  # noqa: E402

BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p"
ASSETS = ROOT / "runs/probes/xenc/assets_forward.json"
ASSETS_SHA = "8418841732aee8e25711328fddac98b7eb9b29df428982e2d6997367a63e3472"
LIB_ASSET = "b9625c65ef8c5c80"
DATASET_ID = "chronoscop/casmi-xenc-g6p"


def families_record(config):
    slots = {s["prefix"]: s for s in config["gnnlong"]["forwards"]}
    fa = json.loads(ASSETS.read_text())["families"]
    if X.file_sha256(ASSETS) != ASSETS_SHA:
        raise SystemExit("assets_forward.json differs from its registered sha256")
    out = {}
    for fam in X.FAMILIES:
        kind, name = X.FAMILY_SOURCE[fam]
        cfg = config[name] if kind == "config" else slots[name]
        sha = X.file_sha256(BUNDLE / cfg["weights"])
        if sha != fa[fam]["folds"]["final"]["best_pt_sha256"]:
            raise SystemExit(f"{fam}: bundle {cfg['weights']} is not the final model of assets_forward.json")
        out[fam] = {"source": f"{kind} {name}", "weights": cfg["weights"], "sha256": sha, "run": fa[fam]["folds"]["final"]["run"]}
    return out


def k_train_keys():
    lab = pd.read_parquet(BUNDLE / "label_keys.parquet", columns=["official_key"]).official_key
    lab = {str(k) for k in lab if isinstance(k, str) and k}
    m1 = json.loads((ROOT / "runs/m1_20261011T042236Z/stage1.json").read_text())["dirs"]
    if Path(m1["library"]).name != LIB_ASSET:
        raise SystemExit("CV library asset differs")
    lib = pd.read_parquet(Path(m1["library"]) / "spectra.parquet", columns=["official_key"]).official_key
    lib = {str(k) for k in lib if isinstance(k, str) and k}
    if lab != lib:
        raise SystemExit(f"label_keys keys {len(lab):,} != library keys {len(lib):,}")
    return sorted(lab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--p2-models")
    g.add_argument("--standin", help="comma-separated model.pt paths (wiring smoke only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--budget", type=float, default=0.10)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((BUNDLE / "casmi_bundle.json").read_text())
    matchers, lineage = [], {}
    if args.p2_models:
        md = Path(args.p2_models)
        rec = json.loads((md / "train_record.json").read_text())
        if not (md / "TRAIN_DONE").is_file() or not rec.get("pass"):
            raise SystemExit(f"{md}: TRAIN_DONE missing or train_record.json does not pass")
        for k in range(5):
            for s in range(3):
                d = md / f"f{k}_s{s}"
                done = json.loads((d / "DONE.json").read_text())
                sha = X.file_sha256(d / "model.pt")
                if sha != done["model_sha256"] or done["fold_k"] != k or done["seed"] != s or done["shuffle_labels"] or k in done["train_folds"]:
                    raise SystemExit(f"{d}: not M_{k},{s} of the training record")
                if rec["models"][f"f{k}_s{s}"]["model_sha256"] != sha:
                    raise SystemExit(f"{d}: train_record.json differs")
                name = f"m{k}_s{s}.pt"
                shutil.copyfile(d / "model.pt", out / name)
                matchers.append({"file": name, "sha256": sha, "fold_k": k, "seed": s, "train_folds": done["train_folds"],
                                 "selected_epoch": done["selected_epoch"], "alpha": done.get("alpha_selected"), "source": str(d / "model.pt")})
        lineage["models"] = {"dir": str(md), "train_record_sha256": X.file_sha256(md / "train_record.json")}
        standin = False
    else:
        for i, p in enumerate(args.standin.split(",")):
            p = Path(p)
            name = f"standin_{i}.pt"
            shutil.copyfile(p, out / name)
            matchers.append({"file": name, "sha256": X.file_sha256(p), "source": str(p)})
        standin = True
    for m in matchers:
        X.Matcher(out / m["file"], "cpu")     # loads, names checked
    keys = k_train_keys()
    (out / "k_train.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    sha, n = X.key_table_sha256(keys)
    spec = {"format": X.SPEC_FORMAT, "standin": standin, "k": X.K, "feature_version": "S0r tokens 59 / LP scalars 13 (TUNE R20-c)",
            "token_names": X.TOKEN_NAMES, "scalar_names": X.SCALAR_NAMES, "matchers": matchers, "families": families_record(config),
            "k_train": {"file": "k_train.txt", "n": n, "sha256": sha, "definition": "unique official keys of the training library, sorted, one per line"},
            "block_molecules": args.block, "fallback_budget": args.budget,
            "src_sha256": {"casmi/submission/xenc.py": X.file_sha256(WT / "src/casmi/submission/xenc.py")},
            "bundle": {"dir": str(BUNDLE), "casmi_bundle_json_sha256": X.file_sha256(BUNDLE / "casmi_bundle.json")},
            "lineage": {**lineage, "training_data": "train.parquet only (CV lists of S_g6' OOF fused scores, the five families' fold forward models "
                        "trained on train.parquet, w_hot, CV labels); no external set, no NIST"},
            "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / X.SPEC_FILE).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    (out / "README.md").write_text(
        "# XENC overlay for bundle casmi-v3-s3t17c-nn-g6p\n\n"
        "Matchers of the peak-aligned list re-ranker XENC (TUNE registration appendix R20, supplements 1, 3, 5, 7), K_train's key table and "
        "xenc_spec.json (every file's SHA256). Trained only on our CV lists of train.parquet (no external data, no NIST). The notebook "
        "(casmi.submission.v3.run(xenc=...)) checks every SHA256 and the bundle's five final forward models against the spec.\n",
        encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": "casmi xenc g6p", "id": DATASET_ID, "licenses": [{"name": "CC0-1.0"}]},
                                                          indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "spec_sha256": X.file_sha256(out / X.SPEC_FILE), "matchers": len(matchers), "standin": standin,
                      "k_train": n}, indent=1))


if __name__ == "__main__":
    main()
