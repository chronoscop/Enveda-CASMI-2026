#!/usr/bin/env python
"""S_g7 path test only (never a deployment): turns a stand-in S_g7 bundle made by derive_g7_bundle.py --standin with S_g5's finals into
one whose four S groups read the 91 S_g7 features but IGNORE the six fwd48_* columns, so that its S arm must give S_g5's lists:
  trees (gl_m3_model_s*, gl_m3_blend_s*): the LightGBM text header gets the six names appended to feature_names, six "none" entries to
      feature_infos and max_feature_idx + 6; no tree splits on them (the trees are S_g5's, byte for byte below the header);
  nets (gl_nn_m2_s*, gl_nn_c_s*): the six features appended to the feature list and the quantile tables (a copy of the first feature's
      rows), the first Linear layer gets zero input weights at the new z and z - top positions; flag columns unchanged (indices < 85).
The block's SHA256 records of the twelve files are rewritten and the block's "standin" text says what was done. The fwd48 slot itself
(the ML48 final) is real: the S arm scores it on every candidate row and checks its NaN / -inf positions against the A path's MLP.
Expected in a run: the A' arm byte-identical to S_g5's run on the same data; the S arm's lists equal to S_g5's (trees exactly; the nets'
first layer has extra zero terms, so a GPU may round the sum differently: reported, not required).

    python standin_pad_g7.py --bundle <stand-in folder>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

FWD48 = ["fwd48_ll", "fwd48_cos", "fwd48_gap", "fwd48_rank", "fwd48_gap_src", "fwd48_rank_src"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def pad_tree(path):
    lines = Path(path).read_text().split("\n")
    seen = set()
    for i, line in enumerate(lines[:20]):
        if line.startswith("max_feature_idx="):
            n = int(line.split("=")[1])
            lines[i] = f"max_feature_idx={n + len(FWD48)}"
            seen.add("max")
        elif line.startswith("feature_names="):
            names = line.split("=", 1)[1].split(" ")
            if any(f in names for f in FWD48):
                raise SystemExit(f"{path}: already padded")
            lines[i] = line + " " + " ".join(FWD48)
            seen.add("names")
        elif line.startswith("feature_infos="):
            lines[i] = line + " none" * len(FWD48)
            seen.add("infos")
    if seen != {"max", "names", "infos"}:
        raise SystemExit(f"{path}: header lines not found ({seen})")
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    tmp.write_text("\n".join(lines))
    os.replace(tmp, path)


def pad_net(path):
    import torch
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    f = len(blob["features"])
    k = len(FWD48)
    blob["features"] = list(blob["features"]) + FWD48
    blob["edges"] = torch.cat([blob["edges"], blob["edges"][:1].repeat(k, 1)], 0)
    blob["mids"] = torch.cat([blob["mids"], blob["mids"][:1].repeat(k, 1)], 0)
    w = blob["state_dict"]["net.0.weight"]
    nf = w.shape[1] - 2 * f
    if nf != len(blob["flag_columns"]):
        raise SystemExit(f"{path}: input width {w.shape[1]} is not 2 x {f} + {len(blob['flag_columns'])}")
    z = torch.zeros(w.shape[0], k, dtype=w.dtype)
    blob["state_dict"]["net.0.weight"] = torch.cat([w[:, :f], z, w[:, f:2 * f], z, w[:, 2 * f:]], 1)
    blob["extra"] = {**(blob.get("extra") or {}), "standin_pad_g7": f"{k} zero-weight features appended (path test only)"}
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(blob, str(tmp))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    a = ap.parse_args()
    b = Path(a.bundle)
    cfg = json.loads((b / "casmi_bundle.json").read_text())
    block = cfg["gnnlong"]
    if not block.get("standin") or not b.name.endswith("-standin"):
        raise SystemExit("only a stand-in bundle (its block's standin text, a -standin folder) is padded")
    names = [n for n in block["sha256"] if n.startswith(("gl_m3_", "gl_nn_"))]
    if len(names) != 12:
        raise SystemExit(f"{len(names)} group files")
    for n in names:
        if os.stat(b / n).st_nlink != 1:
            raise SystemExit(f"{b / n} is a hard link: copy it first (never modify a shared file)")
        (pad_tree if n.endswith(".txt") else pad_net)(b / n)
        block["sha256"][n] = sha256(b / n)
    block["standin"] += "; the 12 group files padded by standin_pad_g7.py (fwd48_* read with zero weight / never split on)"
    tmp = b / ".casmi_bundle.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2))
    os.replace(tmp, b / "casmi_bundle.json")
    import lightgbm as lgb
    for n in names:
        if n.endswith(".txt"):
            bo = lgb.Booster(model_file=str(b / n))
            assert bo.feature_name() == list(block["m3"]["features"]), n
    print(f"padded {len(names)} files; casmi_bundle.json {sha256(b / 'casmi_bundle.json')}")


if __name__ == "__main__":
    main()
