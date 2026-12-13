#!/usr/bin/env python
"""NMSTACK build step 1: copy the g1 assets out of the session scratchpad into runs/probes/nmstack/assets/ (the repository working
tree, git-ignored; nothing is git-added). Every file is copied (not linked), read back and its sha256 compared with the source's;
writes assets/manifest.json (destination -> source, bytes, sha256) and assets/SHA256SUMS. Sources are never modified.

  g1_models/f<k>/    fold k's g1 model (MassFormer-small, Graphormer from scratch; fold 0 = FWDARCH mf_g1, folds 1-4 = MFG1 g1_f<k>):
                     best.pt, config.json, history.json, done, train.log, prep_stats.json
  g1_scores/f<k>/    fold k's g1 scores of fold k's template rows (mf_score.py, real arm): scores.parquet, config.json, score.log
  g1_feats/          g1_features.py output per fold (the five g1 ranker columns on fold k's dump rows): g1_f<k>.parquet(.json)
  rankers/           H_g1 = hot_g1_s{0,1,2}, HC_g1 = hot_Cg1_s{0,1,2} (MFG1-5F): fold_<k>.txt, oof_f<k>.npy, config, fits, weights
  code/              the g1 code (mfg1, mfg1_5f, fwdarch/massformer) as it ran
  records/           registrations, readings, checks, deletion logs, run logs of MFG1, MFG1-5F, FWDARCH

    python scripts/probes/nmstack/copy_assets.py
"""
import hashlib
import json
from pathlib import Path
import shutil

SP = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad")
OUT = Path("/root/Enveda-CASMI-2026/runs/probes/nmstack/assets")
FW = SP / "fwdarch/massformer"


def plan():
    p = {}
    for name in ("best.pt", "config.json", "history.json", "done"):
        p[f"g1_models/f0/{name}"] = FW / "runs/mf_g1" / name
    p["g1_models/f0/train.log"] = FW / "runs/mf_g1.log"
    p["g1_models/f0/prep_stats.json"] = FW / "data/prep_stats.json"
    for k in range(1, 5):
        for name in ("best.pt", "config.json", "history.json", "done"):
            p[f"g1_models/f{k}/{name}"] = SP / f"mfg1/runs/g1_f{k}" / name
        p[f"g1_models/f{k}/train.log"] = SP / f"mfg1/runs/g1_f{k}.log"
        p[f"g1_models/f{k}/prep_stats.json"] = SP / f"mfg1/data/f{k}/prep_stats.json"
    for name in ("scores.parquet", "config.json"):
        p[f"g1_scores/f0/{name}"] = FW / "scores_g1/real" / name
        for k in range(1, 5):
            p[f"g1_scores/f{k}/{name}"] = SP / f"mfg1/scores/g1_f{k}/real" / name
    p["g1_scores/f0/score.log"] = FW / "scores_g1.log"
    for k in range(1, 5):
        p[f"g1_scores/f{k}/score.log"] = SP / f"mfg1/logs/score_f{k}.log"
    for k in range(5):
        for ext in (".parquet", ".parquet.json"):
            p[f"g1_feats/g1_f{k}{ext}"] = SP / f"mfg1_5f/feats/g1_f{k}{ext}"
    for arm in ("hot_g1", "hot_Cg1"):
        for s in range(3):
            d = SP / f"mfg1_5f/rankers/{arm}_s{s}"
            for f in sorted(d.iterdir()):
                p[f"rankers/{arm}_s{s}/{f.name}"] = f
    for src, dst in ((SP / "mfg1/code", "code/mfg1"), (SP / "mfg1_5f/code", "code/mfg1_5f"), (FW / "code", "code/fwdarch_massformer")):
        for f in sorted(src.iterdir()):
            if f.is_file():
                p[f"{dst}/{f.name}"] = f
    for src, dst, names in ((SP / "mfg1", "records/mfg1", ("registration.md", "registration.sha256", "registration.written_utc", "read.md",
                                                            "read.json", "check.json", "deletions.log")),
                            (SP / "mfg1_5f", "records/mfg1_5f", ("REGISTRATION.md", "REGISTRATION.sha256", "REGISTRATION_ADDENDUM.md",
                                                                 "REGISTRATION_ADDENDUM.sha256", "read.md", "read.json", "check.json",
                                                                 "reuse_check.json")),
                            (FW, "records/fwdarch_massformer", ("passline.md", "passline.sha256", "passline_addendum1.md",
                                                                "passline_addendum1.sha256", "passline_addendum2.md", "passline_addendum2.sha256",
                                                                "passline_addendum3.md", "passline_addendum3.sha256", "read_final.json",
                                                                "read_final.txt", "deletions.log"))):
        for n in names:
            p[f"{dst}/{n}"] = src / n
    for src, dst in ((SP / "mfg1/logs", "records/mfg1/logs"), (SP / "mfg1_5f/logs", "records/mfg1_5f/logs"), (FW / "logs", "records/fwdarch_massformer/logs")):
        for f in sorted(src.iterdir()):
            if f.is_file() and f.suffix in (".log", ".json", ".txt"):
                p[f"{dst}/{f.name}"] = f
    return p


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    files = plan()
    missing = [str(s) for s in files.values() if not s.is_file()]
    if missing:
        raise SystemExit(f"missing sources: {missing}")
    manifest = {}
    for dst, src in files.items():
        target = OUT / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        s_src = sha(src)
        if not (target.is_file() and sha(target) == s_src):
            shutil.copy2(src, target)
        s_dst = sha(target)
        if s_dst != s_src:
            raise SystemExit(f"copy of {src} differs")
        manifest[dst] = {"source": str(src), "bytes": target.stat().st_size, "sha256": s_dst}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (OUT / "SHA256SUMS").write_text("".join(f"{v['sha256']}  {k}\n" for k, v in manifest.items()))
    total = sum(v["bytes"] for v in manifest.values())
    print(f"{len(manifest)} files, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
