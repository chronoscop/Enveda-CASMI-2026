#!/usr/bin/env python
"""XENC-M overlay dataset (TUNE registration appendix R22-h with supplements 9 / 10): the files the notebook needs next to bundle -g6p
(byte for byte unchanged), for casmi.submission.xenc with "arch": "xenc_m":
  m{k}_s{s}.pt     the 15 fold matchers M_{k,s} of the XENC-M five-fold training (runs/probes/xenc/m/models/f{k}_s{s}/model.pt, byte for
                   byte; their sha256 = R22 supplement 9's, checked); TRAIN_DONE and a passing train_record.json; each DONE.json: arch
                   xenc_m, config = select/final_config.json's (M-noaux), fold k not among its training folds, seed s, no shuffled labels,
                   self-check (a) passed, round trip passed (DONE.json's three items, or roundtrip_post.json with the same model sha256:
                   R22 supplement 6)
  k_train.txt      K_train (derive_xenc_overlay.k_train_keys: bundle label_keys' unique official keys = the CV library asset's; the same
                   274,195 keys and sha256 as P2's overlay, checked)
  xenc_spec.json   format, "arch": "xenc_m", config, feature version and names (casmi.submission.xenc_m), every file's sha256, the five final
                   forward models' bundle files and sha256 (derive_xenc_overlay.families_record), K_train's count and sha256, block size,
                   fallback budget, scoring chunks, the sha256 of casmi/submission/xenc.py, xenc_m.py and xenc_m_feats.py (the notebook
                   refuses other modules), the research files' sha256 (m_feats / m_data / xenc_m), lineage
  README.md, dataset-metadata.json (id chronoscop/casmi-xenc-m-g6p; never uploaded here)
Every matcher is loaded once by casmi.submission.xenc_m.MatcherM (CPU) before the spec is written.

    .venv/bin/python -I -B /root/wt-xenc-deploy/scripts/probes/xenc_deploy/derive_xenc_m_overlay.py --out runs/probes/xenc/m/deploy/overlay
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive_xenc_overlay as DXO  # noqa: E402

from casmi.submission import xenc as X  # noqa: E402
from casmi.submission import xenc_m as XM  # noqa: E402

MODELS = ROOT / "runs/probes/xenc/m/models"
FINAL_CONFIG = ROOT / "runs/probes/xenc/m/select/final_config.json"
DATASET_ID = "chronoscop/casmi-xenc-m-g6p"
K_TRAIN_SHA = "69ed5cb6eaafc87bb90c0b1b22498b58accc45c41cced97cdae2b3eb8f69c274"     # P2's overlay (R20 supplement 8; handback_deploy.md 2.2)
REGISTERED = {   # TUNE registration R22 supplement 9: the 15 XENC-M model.pt
    "f0_s0": "17e6aa5075d0a40be9c262428bf489418735bf45ef717244e643f43a53277a48", "f0_s1": "0b2616d4fcf8d5f2e99169fdfbb77158a6a2797ed260ec0cce55cb7c87084707",
    "f0_s2": "49d4612b87ef127a9398b877bb239cae1f30ed00d8d51beaf8969418d2b9171e", "f1_s0": "530768360c769f81fd6f74083f4a9bcfe4dc346241a5a2c8c7c1d2fdbbbcb486",
    "f1_s1": "af1f0e74ecc410527ca73a1473015a95da5626b8c58462fe97c267719b8ccd01", "f1_s2": "c0dfe93f667dacdbef5c3824e35bf5e3cf3b1a347ab55cfc7c04528ab9b4baff",
    "f2_s0": "3836322f756657d682f2855bbc0677f30661e6c278f22b712bfdd0083b3e2e20", "f2_s1": "48b6beecf379317d28fd8a3471a5b2c3bd5ac52b243f48835d9a17d22bb3d00e",
    "f2_s2": "75aac7eab472e492977f505b759907a58fa7fcef5ca009eb9856148b7f4f033a", "f3_s0": "2bf25cc563213034013fb08973a14219346f05a3bbdba76e7b01ab4cea6b440f",
    "f3_s1": "0d34baf846087b4063c6c873bc565f879a6990575914d500018227233787b2c1", "f3_s2": "148908e0afdbbe39fba09e5271a2ae998c731aaad21ce109ea679ef4141dface",
    "f4_s0": "e5fe158bed83ceb14e51bff7801731dc66744e60773246bf2f3245648b198ec9", "f4_s1": "618b53bd9a073ada3cd04db9920166b889bacc82fffbc8738cd174a1222620c3",
    "f4_s2": "38c32c88586e21c1dd1f5fe362178c5b478bafd5e8c2af6b0889e12dc45a9660"}
TRAIN_RECORD_SHA = "d64b7aa0866b1db145537418925dc86eefdfc1b8b330e397ef69b6244aa7d277"   # R22 supplement 9


def roundtrip_ok(d, done, sha):
    """R22 supplement 6 (m_wrapc.AIface.roundtrip_ok): DONE.json's three items, or roundtrip_post.json pass with this model sha256."""
    rt = done.get("roundtrip") or {}
    if rt.get("logits_equal") is True and rt.get("e_equal") is True and rt.get("finite") is True:
        return True
    p = d / "roundtrip_post.json"
    if not p.is_file():
        return False
    post = json.loads(p.read_text())
    return bool(post.get("pass") is True and post.get("model_sha256") == sha)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--budget", type=float, default=0.10)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    rec = json.loads((MODELS / "train_record.json").read_text())
    if not (MODELS / "TRAIN_DONE").is_file() or rec.get("pass") is not True or X.file_sha256(MODELS / "train_record.json") != TRAIN_RECORD_SHA:
        raise SystemExit(f"{MODELS}: TRAIN_DONE missing, train_record.json not passing or not the registered one")
    final = json.loads(FINAL_CONFIG.read_text())
    config = final["config"]
    if rec.get("config") != config:
        raise SystemExit(f"train_record config {rec.get('config')} != final_config {config}")
    out.mkdir(parents=True, exist_ok=True)
    bundle_config = json.loads((DXO.BUNDLE / "casmi_bundle.json").read_text())
    matchers = []
    for k in range(5):
        for s in range(3):
            tag = f"f{k}_s{s}"
            d = MODELS / tag
            done = json.loads((d / "DONE.json").read_text())
            sha = X.file_sha256(d / "model.pt")
            ok = (sha == REGISTERED[tag] and sha == done.get("model_sha256") and done.get("arch") == XM.ARCH and done.get("config") == config
                  and done.get("fold_k") == k and done.get("seed") == s and not done.get("shuffle_labels") and k not in (done.get("train_folds") or [k])
                  and (done.get("selfcheck") or {}).get("pass") is True and roundtrip_ok(d, done, sha))
            if not ok:
                raise SystemExit(f"{d}: not the registered M_{k},{s} (sha256 / DONE.json checks)")
            name = f"m{k}_s{s}.pt"
            shutil.copyfile(d / "model.pt", out / name)
            if X.file_sha256(out / name) != sha:
                raise SystemExit(f"{name}: copy differs")
            m = XM.MatcherM(out / name, "cpu")
            if m.config != config or m.meta["fold_k"] != k or m.meta["seed"] != s:
                raise SystemExit(f"{name}: checkpoint of another run ({m.meta})")
            matchers.append({"file": name, "sha256": sha, "fold_k": k, "seed": s, "train_folds": done["train_folds"],
                             "selected_epoch": done["selected_epoch"], "alpha0": m.meta["alpha0"], "alpha_at_phi0": round(m.alpha, 6),
                             "source": str(d / "model.pt")})
    keys = DXO.k_train_keys()
    (out / "k_train.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    ksha, n = X.key_table_sha256(keys)
    if ksha != K_TRAIN_SHA or X.file_sha256(out / "k_train.txt") != K_TRAIN_SHA:
        raise SystemExit(f"K_train sha256 {ksha[:12]} differs from P2's {K_TRAIN_SHA[:12]}")
    src = {name: X.file_sha256(WT / "src" / name) for name in X.M_MODULES}
    if X.file_sha256(WT / "src/casmi/submission/xenc_m_feats.py") != XM.RESEARCH_SHA256["m_feats.py"]:
        raise SystemExit("xenc_m_feats.py is not the research m_feats.py byte for byte")
    spec = {"format": X.SPEC_FORMAT, "arch": XM.ARCH, "standin": False, "k": X.K, "config": config, "feature_version": XM.F.FEATURE_VERSION,
            "feature_names": XM.FEATURE_NAMES, "matchers": matchers, "families": DXO.families_record(bundle_config),
            "k_train": {"file": "k_train.txt", "n": n, "sha256": ksha, "definition": "unique official keys of the training library, sorted, one per line"},
            "block_molecules": args.block, "fallback_budget": args.budget,
            "scoring": {"chunk_lists": XM.CHUNK_LISTS, "cuda_cells": XM.CUDA_CELLS, "order": "lists sorted by their largest peak count (stable)"},
            "src_sha256": src, "research_sha256": XM.RESEARCH_SHA256,
            "bundle": {"dir": str(DXO.BUNDLE), "casmi_bundle_json_sha256": X.file_sha256(DXO.BUNDLE / "casmi_bundle.json")},
            "lineage": {"models": {"dir": str(MODELS), "train_record_sha256": TRAIN_RECORD_SHA, "final_config": str(FINAL_CONFIG),
                                   "final_config_sha256": X.file_sha256(FINAL_CONFIG), "registration": "TUNE R22 supplements 9 / 10"},
                        "training_data": "train.parquet only (CV lists of S_g6' OOF fused scores, the five families' fold forward models trained on "
                                         "train.parquet, w_hot x c, CV labels); no external set, no NIST"},
            "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / X.SPEC_FILE).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    (out / "README.md").write_text(
        "# XENC-M overlay for bundle casmi-v3-s3t17c-nn-g6p\n\n"
        "The 15 fold matchers (configuration M-noaux) of XENC-M, the axial-attention peak-aligned list re-ranker (TUNE registration "
        "appendix R22, supplements 9 / 10), K_train's key table and xenc_spec.json (every file's SHA256, the casmi modules' SHA256). "
        "Trained only on our CV lists of train.parquet (no external data, no NIST). The notebook (casmi.submission.v3.run(xenc=...)) "
        "checks every SHA256 and the bundle's five final forward models against the spec.\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": "casmi xenc m g6p", "id": DATASET_ID, "licenses": [{"name": "CC0-1.0"}]},
                                                          indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "spec_sha256": X.file_sha256(out / X.SPEC_FILE), "matchers": len(matchers), "k_train": n,
                      "src_sha256": src}, indent=1))


if __name__ == "__main__":
    main()
