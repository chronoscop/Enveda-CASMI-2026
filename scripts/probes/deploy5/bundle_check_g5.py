#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md): a slot bundle (derive_g5_bundle.py) against the incumbent A' bundle, its
finals and its slot runs, before any run uses it. S_g's bundle_check_gl.py generalized to the slots. Needs this checkout's src
(casmi.submission.gl_arm with forward_slots) on PYTHONPATH.

  files      every file of the incumbent except casmi_bundle.json / dataset-metadata.json: a hard link (same device and inode); the
             block's files: SHA256 = the source (finals, slot runs) = the block's record; no other file; none of the ranker / forward
             weights equal to an incumbent ranker or forward file; each flat slot's vocab byte-identical to its reference's vocab
  json       casmi_bundle.json equals the incumbent's except "gnnlong" and "derived_from" (the A path is A' byte for byte);
             dataset-metadata.json differs in title / id only; the block: enabled, gate (--gate), candidate, features = the main features
             followed by the added slots' blocks (gl_arm.s_features) and = --features-from's list, x3 / ref_mismatch / posthoc_veto /
             group structure / weights equal to the incumbent's; registration files recorded (their current SHA256 reported: append-only
             files grow); "standin" null (a stand-in bundle stops unless --allow-standin)
  loading    casmi.submission.gl_arm.GLArm on the CPU (every check of the deployment loader, model-C groups (1, 3)); each tree: the block's
             features; each net: the block's features, the incumbent net's hidden / dropout, flag columns = the incumbent's plus only
             columns >= the incumbent's feature count (G-c5's rule); each slot: loads with the deployment loader (load_forward /
             load_fragforward), its architecture = the reference's (--arch-differs PREFIX lets a slot differ, e.g. gfwd768: dim 768,
             10 layers), weights different from the reference's; --expect-slot PREFIX=SHA256 pins a slot's weights;
             --expect-slot PREFIX=@RECORD pins them to an FF-L24 final check (ff_final_check.py's record, deploy5 review item 1:
             passed, not a smoke, every check true, the registered recipe, its run's best.pt still the checked file; the pinned SHA256 =
             its best_pt_sha256). A FragForward slot (kind fragfwd: S_g5 / S_g6's ffwdl, the FF-L24 final) of a bundle that is not a
             stand-in must be pinned that way.
Writes --out (JSON, with the new casmi_bundle.json's SHA256); exit 1 when a check fails.

    PYTHONPATH=/root/wt-deploy5/src python bundle_check_g5.py --base outputs/bundles/casmi-v3-s3t17c-nn \
        --new outputs/bundles/casmi-v3-s3t17c-nn-g5 --finals <finals> --features-from runs/probes/ffadd/s2/hot85/m3_20261025T063530Z/config.json \
        --arch-differs gfwd768 --expect-slot gfwd=7875897627... --expect-slot ffwdl=@runs/probes/deploy5/ff_final/ff_final_check.json \
        --out <json>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

MARKER, META = "casmi_bundle.json", "dataset-metadata.json"
TREES = {f"gl_m3_model_s{s}.txt": f"trees/hot_base_s{s}/final.txt" for s in range(3)} | \
        {f"gl_m3_blend_s{s}.txt": f"trees/hot_C_s{s}/final.txt" for s in range(3)}
NETS = {f"gl_nn_m2_s{s}.pt": (f"nets/M2_s{s}/final.pt", f"nn_m2_s{s}.pt") for s in range(3)} | \
       {f"gl_nn_c_s{s}.pt": (f"nets/C_s{s}/final.pt", f"nn_c_s{s}.pt") for s in range(3)}
GNN_ARCH = ("encoder", "n_extra", "k", "dim", "gnn_layers", "hidden", "layers", "dropout")
MLP_ARCH = ("encoder", "n_in", "k", "hidden", "layers", "dropout")
FF_ARCH = ("encoder", "n_extra", "dim", "layers", "frag_dim", "hidden", "dropout", "null_prior", "null_tau", "context", "inducing",
           "weight_power", "support")
FF_DEFAULTS = {"context": 0, "inducing": 16, "weight_power": 1.0, "support": "v1"}   # casmi.models.fragforward.load_fragforward
FF_RECIPE_CONFIG_SHA = "aab40a3cc2a3ee3dcaaa5ccfc82388acd49f7d69b48e0031cd9d4caaa70ac0de"   # ff_final_check.py's recipe pins (FF-LEN fold 0)
FF_RECIPE_BEST_SHA = "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def ff_final_record(path):
    """ff_final_check.py's record (deploy5 review item 1): (problems, record); no problems = passed, not a smoke, every check true, the
    registered recipe (FF-LEN fold 0's config / best.pt), and its run's best.pt is still the checked file."""
    rec = json.loads(Path(path).read_text()) if Path(path).is_file() else {}
    best = Path(str(rec.get("run", ""))) / "best.pt"
    problems = [k for k, ok in (
        ("kind ff_final_check", rec.get("kind") == "ff_final_check"),
        ("pass", rec.get("pass") is True and rec.get("stop") == []),
        ("not a smoke", rec.get("smoke") is False),
        ("every check true", bool(rec.get("checks")) and all(v is True for v in rec["checks"].values())),
        ("the registered recipe", rec.get("recipe_config_sha256") == FF_RECIPE_CONFIG_SHA and rec.get("recipe_best_pt_sha256") == FF_RECIPE_BEST_SHA),
        ("best.pt still the checked file", bool(rec.get("best_pt_sha256")) and best.is_file() and sha256(best) == rec.get("best_pt_sha256")))
        if not ok]
    return problems, rec


def slot_pins(expect, slots, files, standin, allow_standin):
    """--expect-slot items PREFIX=SHA256 or PREFIX=@RECORD (an FF-L24 final check) against the slots' weights (files[name]["sha256"]);
    a FragForward slot of a bundle that is not a stand-in must be pinned by a check record. (record, stop list)."""
    rec, stop, pinned_by_check = {}, [], set()
    for item in expect:
        prefix, digest = item.split("=", 1)
        if digest.startswith("@"):   # an FF-L24 final check record (deploy5 review item 1)
            problems, ffr = ff_final_record(digest[1:])
            rec[prefix] = {"record": digest[1:], "record_sha256": sha256(digest[1:]) if Path(digest[1:]).is_file() else None,
                           "problems": problems, "best_pt_sha256": ffr.get("best_pt_sha256"), "best_pt_epoch": ffr.get("best_pt_epoch")}
            if problems:
                stop.append(f"slot {prefix}: the FF-L24 final check {digest[1:]} does not pin it: {problems}")
                continue
            digest = ffr["best_pt_sha256"]
            pinned_by_check.add(prefix)
        else:
            rec[prefix] = {"sha256": digest}
        slot = [s for s in slots if s["prefix"] == prefix]
        if not slot or files[slot[0]["weights"]]["sha256"] != digest:
            stop.append(f"slot {prefix}: weights are not the pinned {digest[:16]}...")
    if standin in (None, "") and not allow_standin:
        for slot in slots:
            if slot.get("kind") == "fragfwd" and slot["prefix"] not in pinned_by_check:
                stop.append(f"slot {slot['prefix']}: a FragForward final slot must be pinned by its check "
                            f"(--expect-slot {slot['prefix']}=@<ff_final_check.json>)")
    return rec, stop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--finals", required=True)
    ap.add_argument("--features-from")
    ap.add_argument("--gate", type=float, default=0.8)
    ap.add_argument("--base-json-sha", default="89988fdad5c84147597b1bc5e67ad6c42504203fac5a522913730cb7eafa7466",
                    help="the incumbent casmi_bundle.json's SHA256 (checked first; S_g's chain pinned this value)")
    ap.add_argument("--arch-differs", action="append", default=[], help="slot prefixes whose architecture may differ from the reference's")
    ap.add_argument("--expect-slot", action="append", default=[], help="PREFIX=SHA256 of the slot's weights, or PREFIX=@RECORD "
                    "(ff_final_check.py's record: its best_pt_sha256)")
    ap.add_argument("--allow-standin", action="store_true", help="path tests only: a stand-in bundle passes")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    import lightgbm as lgb
    from casmi.models.forward import load_forward
    from casmi.models.fragforward import load_fragforward
    from casmi.ranker.nn import NetRanker
    from casmi.submission.gl_arm import GLArm, forward_slots, gl_gate_threshold, s_features
    base, new, finals = Path(args.base), Path(args.new), Path(args.finals)
    stop, rec = [], {"base": str(base), "new": str(new)}
    if args.base_json_sha and sha256(base / MARKER) != args.base_json_sha:
        stop.append("the incumbent casmi_bundle.json changed")
    cb, cn = (json.loads((d / MARKER).read_text()) for d in (base, new))
    block = cn.get("gnnlong") or {}
    main_m3 = cb["m3"]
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
    slots, _ = forward_slots(block, cn)
    sources = {}
    for slot in slots:
        run = Path(slot["run"])
        sources[slot["weights"]] = run / "best.pt"
        sources[slot["config"]] = run / "config.json"
        if "vocab" in slot:
            sources[slot["vocab"]] = run / "vocab.npz"
    sources.update({n: finals / r for n, r in TREES.items()})
    sources.update({n: finals / r[0] for n, r in NETS.items()})
    files = {}
    for name, src in sources.items():
        got, want, recd = sha256(new / name), (sha256(src) if src.is_file() else None), (block.get("sha256") or {}).get(name)
        files[name] = {"sha256": got, "source": str(src), "equal_source": got == want, "equal_record": got == recd}
        if not (got == want == recd):
            stop.append(f"{name}: bundle / source / record SHA256 differ")
    extra = sorted(set(p.name for p in new.iterdir() if p.is_file()) - set(p.name for p in base.iterdir() if p.is_file()) - set(sources))
    if extra or sorted(block.get("sha256", {})) != sorted(sources):
        stop.append(f"unexpected files or block records: {extra}, {sorted(set(block.get('sha256', {})) ^ set(sources))}")
    inc_weights = {sha256(base / n) for n in list(main_m3["models"]) + list(main_m3["blend"]["models"])
                   + [m for g in main_m3["nets"]["groups"] for m in g["models"]]
                   + [cb[r]["weights"] for r in ("forward", "forward2", "forward3") if r in cb]}
    same_as_incumbent = [n for n in sources if not n.endswith(("_vocab.npz", "_config.json")) and files[n]["sha256"] in inc_weights]
    if same_as_incumbent:
        stop.append(f"block files equal to an incumbent ranker / forward file: {same_as_incumbent}")
    for slot in slots:
        if "vocab" in slot:
            ok = files[slot["vocab"]]["sha256"] == sha256(base / cb[slot["reference"]]["vocab"])
            rec[f"vocab_equal_reference_{slot['prefix']}"] = ok
            if not ok:
                stop.append(f"{slot['vocab']} differs from the reference {slot['reference']}'s vocabulary")
    rec["expect_slot"], pin_stop = slot_pins(args.expect_slot, slots, files, block.get("standin"), args.allow_standin)
    stop += pin_stop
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
    m3 = block.get("m3", {})
    expected = s_features(slots, main_m3["features"])
    listed = json.loads(Path(args.features_from).read_text())["features"] if args.features_from else expected
    reg_now = {k: {"recorded": v.get("sha256"), "now": sha256(v["file"]) if Path(v["file"]).is_file() else None}
               for k, v in (block.get("registration") or {}).items()}
    rec["registration"] = reg_now
    checks = {"enabled": block.get("enabled") is True, "gate": gl_gate_threshold(block) == args.gate,
              "features = main + added blocks = --features-from": m3.get("features") == expected == list(listed),
              "x3 / ref_mismatch / posthoc_veto": all(m3.get(k) == main_m3.get(k) for k in ("x3", "ref_mismatch", "posthoc_veto")),
              "blend weight": m3.get("blend", {}).get("weight") == main_m3["blend"]["weight"],
              "net groups": [(g["name"], g["table"], len(g["models"])) for g in m3.get("nets", {}).get("groups", [])]
              == [(g["name"], g["table"], len(g["models"])) for g in main_m3["nets"]["groups"]],
              "weights": m3.get("nets", {}).get("weights") == main_m3["nets"]["weights"],
              "registration recorded": bool(block.get("registration")) and all(v["now"] is not None for v in reg_now.values()),
              "not a stand-in": block.get("standin") in (None, "") or args.allow_standin,
              "no research reference block": "ref" not in block}
    rec["standin"] = block.get("standin")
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
        if b.feature_name() != expected:
            stop.append(f"{name}: features")
    n_main = len(main_m3["features"])
    for name, (_, inc_name) in NETS.items():
        nr = NetRanker(new / name, cpu)
        blob, blob_i = (torch.load(str(p), map_location="cpu", weights_only=True) for p in (new / name, base / inc_name))
        flags, flags_i = list(blob["flag_columns"]), list(blob_i["flag_columns"])
        ok = {"features": list(nr.features) == expected, "hidden": blob["hidden"] == blob_i["hidden"],
              "dropout": blob["dropout"] == blob_i["dropout"],
              "flag columns: the incumbent's + only columns >= main": flags[:len(flags_i)] == flags_i and all(c >= n_main for c in flags[len(flags_i):])}
        rec.setdefault("nets", {})[name] = ok
        if not all(ok.values()):
            stop.append(f"{name}: structure {ok}")
    rec["slots"] = {}
    for slot in slots:
        ref = cb[slot["reference"]]
        if slot.get("kind") == "fragfwd":
            ck_new = torch.load(str(new / slot["weights"]), map_location="cpu", weights_only=False)
            ck_old = torch.load(str(base / ref["weights"]), map_location="cpu", weights_only=False)
            load_fragforward(new, cpu, slot["weights"])
            keys = FF_ARCH
        else:
            ck_new = torch.load(str(new / slot["weights"]), map_location="cpu", weights_only=False)
            ck_old = torch.load(str(base / ref["weights"]), map_location="cpu", weights_only=False)
            load_forward(new, cpu, slot["weights"], slot["vocab"])
            keys = GNN_ARCH if ck_old.get("encoder", "mlp") == "gnn" else MLP_ARCH
        dflt = FF_DEFAULTS if slot.get("kind") == "fragfwd" else {"encoder": "mlp"}   # the loaders' defaults for keys older checkpoints lack
        arch = {k: [ck_old.get(k, dflt.get(k)), ck_new.get(k, dflt.get(k))] for k in keys}
        same_w = set(ck_new["model"]) == set(ck_old["model"]) and all(
            ck_new["model"][k].shape == ck_old["model"][k].shape and torch.equal(ck_new["model"][k], ck_old["model"][k]) for k in ck_old["model"])
        cfg_new = json.loads((new / slot["config"]).read_text())
        cfg_old = json.loads((base / ref["config"]).read_text()) if ref.get("config") else {}
        rec["slots"][slot["prefix"]] = {"reference": slot["reference"], "architecture": arch, "weights_equal_reference": same_w,
                                        "epoch": ck_new.get("epoch"), "config_differences_vs_reference": {
                                            k: [cfg_old.get(k), cfg_new.get(k)] for k in sorted(set(cfg_old) | set(cfg_new))
                                            if cfg_old.get(k) != cfg_new.get(k) and not k.startswith("git")}}
        if any(a != b for a, b in arch.values()) and slot["prefix"] not in args.arch_differs:
            stop.append(f"slot {slot['prefix']}: architecture differs from {slot['reference']}'s: {arch}")
        if same_w:
            stop.append(f"slot {slot['prefix']}: weights equal {slot['reference']}'s")
    rec["casmi_bundle_json_sha256"] = sha256(new / MARKER)
    rec["stop"] = stop
    rec["pass"] = not stop
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"pass": rec["pass"], "stop": stop, "casmi_bundle_json_sha256": rec["casmi_bundle_json_sha256"],
                      "hard_linked": linked, "slots": {k: {"epoch": v["epoch"], "config_differences": v["config_differences_vs_reference"]}
                                                       for k, v in rec["slots"].items()}}, default=str))
    raise SystemExit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
