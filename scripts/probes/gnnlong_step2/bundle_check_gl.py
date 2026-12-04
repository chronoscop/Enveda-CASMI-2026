#!/usr/bin/env python
"""GNN-long step 2 (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix D): the S_g bundle against the incumbent
A' bundle and the finals, before any run uses it. Needs the deployment src with casmi.submission.gl_arm on PYTHONPATH.

  files      every file of the incumbent except casmi_bundle.json and dataset-metadata.json: in the new bundle as a hard link (same
             device and inode) and byte-identical; the block's files: SHA256 = the source (finals / the GNN-long final run) = the
             block's record; none equal to an incumbent ranker file; forward2l_vocab.npz byte-identical to the incumbent's
             forward2_vocab.npz (the GNN-long final's vocabulary is the production final's)
  json       casmi_bundle.json equals the incumbent's except the added "gnnlong" and "derived_from" (the A path is A' byte for byte);
             dataset-metadata.json differs in title / id only; the block: enabled, gate .8 (or --gate), features / x3 / ref_mismatch /
             posthoc_veto / group structure / weights equal to the incumbent's m3, the registration and its four appendices recorded
             (the registration's SHA256 = the frozen 622f7cae...; the append-only appendices: their SHA256 at derivation, recorded)
  loading    casmi.submission.gl_arm.GLArm on the CPU with the bundle (every check of the deployment loader, model-C groups (1, 3));
             each S tree: 73 features in the hot runs' order; each S net: the incumbent net's features / flag columns / hidden /
             dropout; the forward slot loads with casmi.models.forward.load_forward and has the production GNN's architecture
             (encoder gnn, n_extra, k, dim, gnn_layers, hidden, layers, dropout) with different weights
Writes --out (JSON, with the new casmi_bundle.json's SHA256); exit 1 when a check fails.

    PYTHONPATH=<snapshot>/src python bundle_check_gl.py --base outputs/bundles/casmi-v3-s3t17c-nn \
        --new outputs/bundles/casmi-v3-s3t17c-nn-gl --finals runs/probes/gnnlong/step2/finals --forward-run runs/fwd_20261203T182200Z \
        --out <json>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

MARKER, META = "casmi_bundle.json", "dataset-metadata.json"
TREES = {f"gl_m3_model_s{s}.txt": f"trees/hot_base_s{s}/final.txt" for s in range(3)} | \
        {f"gl_m3_blend_s{s}.txt": f"trees/hot_C_s{s}/final.txt" for s in range(3)}
NETS = {f"gl_nn_m2_s{s}.pt": (f"nets/M2_s{s}/final.pt", f"nn_m2_s{s}.pt") for s in range(3)} | \
       {f"gl_nn_c_s{s}.pt": (f"nets/C_s{s}/final.pt", f"nn_c_s{s}.pt") for s in range(3)}
def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
REG = str(ROOT / "runs/probes/gnnlong/registration_5fold.md")
REG_SHA = "622f7cae70d4986aebbf63ce3f2fcbde59f6cbadd60db49a127bdd8c79dfbc55"
ARCH = ("encoder", "n_extra", "k", "dim", "gnn_layers", "hidden", "layers", "dropout")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--finals", required=True)
    ap.add_argument("--forward-run", required=True)
    ap.add_argument("--gate", type=float, default=0.8)
    ap.add_argument("--base-json-sha", help="the incumbent casmi_bundle.json's SHA256 (checked first)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    import lightgbm as lgb
    from casmi.models.forward import load_forward
    from casmi.ranker.nn import NetRanker
    from casmi.submission.gl_arm import GLArm, gl_gate_threshold
    base, new, finals, fwd = Path(args.base), Path(args.new), Path(args.finals), Path(args.forward_run)
    stop, rec = [], {"base": str(base), "new": str(new)}
    if args.base_json_sha and sha256(base / MARKER) != args.base_json_sha:
        stop.append("the incumbent casmi_bundle.json changed")
    cb, cn = (json.loads((d / MARKER).read_text()) for d in (base, new))
    block = cn.get("gnnlong") or {}
    # files
    linked, bad_link = 0, []
    for p in sorted(p for p in base.iterdir() if p.is_file() and p.name not in (MARKER, META)):
        q = new / p.name
        st_p, st_q = os.stat(p), (os.stat(q) if q.exists() else None)
        if st_q is None or (st_p.st_dev, st_p.st_ino) != (st_q.st_dev, st_q.st_ino):
            bad_link.append(p.name)
        else:
            linked += 1
    rec["hard_linked_incumbent_files"] = linked
    if bad_link:
        stop.append(f"incumbent files not hard-linked: {bad_link}")
    sources = {"forward2l_best.pt": fwd / "best.pt", "forward2l_vocab.npz": fwd / "vocab.npz", "forward2l_config.json": fwd / "config.json"}
    sources.update({n: finals / r for n, r in TREES.items()})
    sources.update({n: finals / r[0] for n, r in NETS.items()})
    files = {}
    for name, src in sources.items():
        got, want, recd = sha256(new / name), sha256(src), (block.get("sha256") or {}).get(name)
        files[name] = {"sha256": got, "source": str(src), "equal_source": got == want, "equal_record": got == recd}
        if not (got == want == recd):
            stop.append(f"{name}: bundle / source / record SHA256 differ")
    extra = sorted(set(p.name for p in new.iterdir() if p.is_file()) - set(p.name for p in base.iterdir() if p.is_file()) - set(sources))
    if extra or sorted(block.get("sha256", {})) != sorted(sources):
        stop.append(f"unexpected files or block records: {extra}, {sorted(set(block.get('sha256', {})) ^ set(sources))}")
    inc_rankers = {sha256(base / n) for n in list(cb["m3"]["models"]) + list(cb["m3"]["blend"]["models"])
                   + [m for g in cb["m3"]["nets"]["groups"] for m in g["models"]] + [cb["forward2"]["weights"]]}
    same_as_incumbent = [n for n in sources if n not in ("forward2l_vocab.npz", "forward2l_config.json") and files[n]["sha256"] in inc_rankers]
    if same_as_incumbent:
        stop.append(f"block files equal to an incumbent ranker / forward file: {same_as_incumbent}")
    rec["vocab_equal_forward2_vocab"] = files["forward2l_vocab.npz"]["sha256"] == sha256(base / cb["forward2"]["vocab"])
    if not rec["vocab_equal_forward2_vocab"]:
        stop.append("forward2l_vocab.npz differs from the incumbent's forward2_vocab.npz")
    rec["files"] = files
    # json
    diff = sorted(k for k in set(cb) | set(cn) if cb.get(k) != cn.get(k))
    rec["json_top_level_differences"] = diff
    if diff != ["derived_from", "gnnlong"]:
        stop.append(f"casmi_bundle.json differs from the incumbent's beyond gnnlong / derived_from: {diff}")
    mb, mn = (json.loads((d / META).read_text()) for d in (base, new))
    md = sorted(k for k in set(mb) | set(mn) if mb.get(k) != mn.get(k))
    rec["metadata_differences"] = {k: [mb.get(k), mn.get(k)] for k in md}
    if md != ["id", "title"] or mn["id"] == mb["id"]:
        stop.append(f"dataset-metadata.json: {rec['metadata_differences']}")
    m3, main = block.get("m3", {}), cb["m3"]
    checks = {"enabled": block.get("enabled") is True, "gate": gl_gate_threshold(block) == args.gate,
              "features": m3.get("features") == main["features"],
              "x3 / ref_mismatch / posthoc_veto": all(m3.get(k) == main.get(k) for k in ("x3", "ref_mismatch", "posthoc_veto")),
              "blend weight": m3.get("blend", {}).get("weight") == main["blend"]["weight"],
              "net groups": [(g["name"], g["table"], len(g["models"])) for g in m3.get("nets", {}).get("groups", [])]
              == [(g["name"], g["table"], len(g["models"])) for g in main["nets"]["groups"]],
              "weights": m3.get("nets", {}).get("weights") == main["nets"]["weights"],
              "registration recorded (5 files; the registration itself frozen)": len(block.get("registration") or {}) == 5
              and (block.get("registration") or {}).get("registration_5fold.md", {}).get("sha256") == REG_SHA == sha256(REG)}
    rec["block_checks"] = checks
    stop += [f"block: {k}" for k, v in checks.items() if not v]
    # loading
    cpu = torch.device("cpu")
    try:
        arm = GLArm(new, cn, cpu, (1, 3))
        rec["gl_arm_summary"] = arm.summary()
        if arm.summary()["groups"] != [3, 3, 3, 3] or arm.alt_groups != (1, 3):
            stop.append(f"GLArm summary {arm.summary()}")
    except Exception as error:   # noqa: BLE001 -- recorded and stopped
        stop.append(f"GLArm does not load: {error!r}")
    for name in TREES:
        b = lgb.Booster(model_file=str(new / name))
        if b.feature_name() != main["features"]:
            stop.append(f"{name}: features")
    for name, (_, inc_name) in NETS.items():
        nr, ni = NetRanker(new / name, cpu), NetRanker(base / inc_name, cpu)
        blob, blob_i = (torch.load(str(p), map_location="cpu", weights_only=True) for p in (new / name, base / inc_name))
        same = {k: blob[k] == blob_i[k] for k in ("features", "flag_columns", "hidden", "dropout")}
        if not all(same.values()) or list(nr.features) != list(ni.features):
            stop.append(f"{name}: structure differs from {inc_name}: {same}")
    ck_new = torch.load(str(new / "forward2l_best.pt"), map_location="cpu", weights_only=False)
    ck_old = torch.load(str(base / cb["forward2"]["weights"]), map_location="cpu", weights_only=False)
    arch = {k: [ck_old.get(k), ck_new.get(k)] for k in ARCH}
    rec["forward_architecture"] = arch
    if any(a != b for a, b in arch.values()):
        stop.append(f"forward slot architecture differs from forward2's: {arch}")
    model, vocab = load_forward(new, cpu, "forward2l_best.pt", "forward2l_vocab.npz")
    same_weights = all(torch.equal(ck_new["model"][k], ck_old["model"][k]) for k in ck_old["model"])
    rec["forward_weights_equal_forward2"] = same_weights
    if same_weights:
        stop.append("the forward slot's weights equal forward2's")
    cfg_new, cfg_old = (json.loads(p.read_text()) for p in (new / "forward2l_config.json", base / cb["forward2"]["config"]))
    rec["forward_config_differences_vs_forward2"] = {k: [cfg_old.get(k), cfg_new.get(k)] for k in sorted(set(cfg_old) | set(cfg_new))
                                                      if cfg_old.get(k) != cfg_new.get(k)}
    bad_cfg = [k for k in ("annot", "m1_run", "fold", "k", "encoder", "dim", "gnn_layers", "hidden", "layers", "dropout", "lr", "batch_size",
                           "min_explained", "min_vocab_share", "dev_max", "binned_dir") if cfg_old.get(k) != cfg_new.get(k)]
    if bad_cfg or cfg_new.get("epochs") != 24:
        stop.append(f"forward slot config differs from forward2's beyond epochs / bookkeeping: {bad_cfg}, epochs {cfg_new.get('epochs')}")
    rec["casmi_bundle_json_sha256"] = sha256(new / MARKER)
    rec["stop"] = stop
    rec["pass"] = not stop
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"pass": rec["pass"], "stop": stop, "casmi_bundle_json_sha256": rec["casmi_bundle_json_sha256"],
                      "hard_linked": linked, "forward_config_differences": rec["forward_config_differences_vs_forward2"]}, default=str))
    raise SystemExit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
