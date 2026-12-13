#!/usr/bin/env python
"""GNN768-ADD step 2 (registration runs/probes/gnn768/5fold/registration.md, frozen prefix = its first 4,067 bytes, sha256
e4eb0b712e6ea2e7...; section 2): shared paths, pins and helpers of the step-2 scripts (s2_assemble.py, s2_inputs.py,
s2_gate_r768.py, build_s4.py, read_s2.py, s2_train.sh).

S_g4 = S_g's construction with six more ranker inputs, gfwd768_* (the six gfwd_* statistics of
casmi.ranker.features.add_forward_features computed from the L768 fold models' raw scores instead of the L24 ones); every other input,
setting and code path is S_g's (runs/probes/gnnlong/registration_5fold.md, appendix C).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
G = ROOT / "runs/probes/gnn768/5fold"
S2 = G / "s2"
REG = G / "registration.md"
REG_SHA_FILE = G / "registration.sha256"
REG_PREFIX_BYTES = 4067
REG_PREFIX_SHA = "e4eb0b712e6ea2e7e963e0088d602b43092a0011efbffac5a1f5d9b2cd4cd331"
LOGS = S2 / "logs"
GATES = S2 / "gates"
BUILD = S2 / "build"
# S_g (the reference): its step-2 records, models and rank tables
SG = ROOT / "runs/probes/gnnlong/5fold/s2"
SG_READ = SG / "read/read.json"
SG_READ_SHA = "c8617b9c1c167ee228d83a21607be62190d0b64986e0d2b1c3317b0a11bb61ef"
# the pinned S_g scripts (main tree, appendix C.6 / C.8.1 of runs/probes/gnnlong/registration_5fold_appendix_C.md), imported unchanged
SG_SCRIPTS = ROOT / "scripts/probes/gnnlong5f"
PINS = {"s2_swap_inputs.py": "58590e3fd29c8925481965e9ddda1b8217c99f8212d0c1d2f238814e76908fa5",
        "s2_build.py": "0b9fa52f8027d64951fee4862a5b3d75a6eb41eedbe0d34717cbca293a1d6cba",
        "s2_read.py": "a1eb1f1076d38c8e631a1b3f12a2110d03faa7312bc83207addfb5e6dbeffb62",
        "s2_gate_r.py": "666b8a3a98959e301c02474ea4e3a1419889d03cbfadafda0e9b645e08a27eb1"}
TRAIN_PINS = {"scripts/train_c_rankers.py": "7cb4b3f37eecc2d60d210a6d96d52bd4fa5e16fa0e5212b84176546b346fc8ab",
              "scripts/train_nn_rankers.py": "48850173343619cf4ebfeea3738ff1faad90d4ae9169ba18a06883b2ca8af89f",
              "scripts/train_m3.py": "caeea0155c05733fd68d2e1cf2ddf5afeac852981edb48bb61eb36b7cc29859a",
              "scripts/forward_cv.py": "bc1a461915719a99841b3289708634d0fac84ab813ee14992a56cce5b97ec61f",
              "src/casmi/ranker/features.py": "bc57a3330aa1e9af29ba5bf7d730a277a7caf3ca54c450d6de558119c67d344c",
              "src/casmi/ranker/nn.py": "ea3c89a13ea5d18c2f51f04e1cea3d983624e4355674f00c9629df8e06ff3f7e",
              "scripts/probes/nnrlong/strip_test_key.py": "8556e22e0e338072f5e5bda166c9a43b0178f4e79d0443be50ff25688f95a10b"}
# L768 fold models (step 1; f<k>.rundir) and their step-1 scores (fwd_score_fold.py, sha256 86e49514...)
L768_MODELS = {"0": "runs/fwd_20261204T214905Z", "1": "runs/fwd_20261205T035356Z", "2": "runs/fwd_20261205T035556Z",
               "3": "runs/fwd_20261205T134954Z", "4": "runs/fwd_20261205T135409Z"}
L768_FOLD_SCORES = {0: ROOT / "runs/probes/gnn768/scores/l768/scores.parquet",
                    1: G / "scores/l768_f1/scores.parquet", 2: G / "scores/l768_f2/scores.parquet",
                    3: G / "scores/l768_f3/scores.parquet", 4: G / "scores/l768_f4/scores.parquet"}
L768_FOLD_SCORES_SHA = {0: "9094fbc66564058a01b32bd19114039e0dc0fa5192e7b5a1e4a3d3375e99dce0",
                        1: "8be39fa52e56d70112c41441db4cc300edafadf8542b5b4149676baa62852205",
                        2: "aee0a3c35547f0c9f9bb3f2117f808378d82f1879e5859b3847d6cafd49f1c79",
                        3: "212400471a023db1038d0a816eeae33a6172a9fe281f5ff90af8f2fd6bb39e74",
                        4: "16227418062baded633cf3456fb80bc8faf79a677ec7025604cd3b16e4e21d67"}
L768_CV = S2 / "l768_cv"                       # the assembled five-fold L768 CV score run (forward_cv.py format)
L768_RESIDUAL_RECORD = GATES / "r768.json"     # gate of the C_strict residual L768 run (s2_gate_r768.py)
PROD_ARCHIVE = ROOT / "runs/fwdcv_20261020T132042Z_2/scores.parquet"
PROD_ARCHIVE_SHA = "be4e28dda6ad9ab77348a3199e22b7d86ad6cdb656bd4935c9ab2febc218f43f"
L24_ARCHIVE = ROOT / "runs/fwdcv_gnnlong24_20261203"
M1 = ROOT / "runs/m1_20261011T042236Z"
PCX = "runs/pcx_20261014T172314Z"
GEN = "runs/gen_20261020T084817Z"
RES_LOW = "runs/probes/c_strict/work/batch/res_low"
# the six new inputs
SUFFIXES = ("_ll", "_cos", "_gap", "_rank", "_gap_src", "_rank_src")
GFWD = ["gfwd" + s for s in SUFFIXES]
G768F = ["gfwd768" + s for s in SUFFIXES]
# S_g4's input tables live in RAM (tmpfs): 5 x ~1.5 GB would take the disk below its 10 GB floor; regenerable by s2_inputs.py
SHM = Path("/dev/shm/casmi_gnn768add")
INPUT = SHM / "inputs/base_f{k}/inputs.parquet"
SG_REGEN = SHM / "sg_regen"                   # scratch output root of the pinned s2_swap_inputs.py (S_g's table, deleted after use)
# the hot runs and their 79-feature views (config.json with gfwd768_* appended to the 73 features; results.parquet linked)
HOT = ["runs/m3_20261025T063530Z", "runs/m3_20261025T092355Z", "runs/m3_20261025T130019Z"]
HOT79 = S2 / "hot79"
HOT79_RUNS = [str((HOT79 / Path(h).name).relative_to(ROOT)) for h in HOT]
C_DUMPS = [f"runs/repro_x17c/C_f{k}/inputs.parquet" for k in range(5)]
CHECK_WEIGHTS = "runs/probes/hot_c/hot_C_s0/weights.parquet"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def registration_ok():
    """The frozen prefix is unchanged and registration.sha256's first line is the whole file's sha256."""
    first = REG_SHA_FILE.read_text().split("\n")[0].split()[0]
    return prefix_sha256(REG) == REG_PREFIX_SHA and sha256(REG) == first


def appendix_b_pins(*files):
    """registration.md carries appendix B and the sha256 of each file (its text contains them), and the sha256 file matches."""
    text = REG.read_text()
    return registration_ok() and "## 附录 B" in text and all(sha256(f) in text for f in files)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def make_hot79():
    """The 79-feature views of the three hot runs: config.json = the run's with gfwd768_* appended to "features" (nothing else
    changed), results.parquet = a symlink to the run's (train_c_rankers / train_nn_rankers read only these two files of a hot run)."""
    rec = {}
    for h, v in zip(HOT, HOT79_RUNS):
        src, dst = ROOT / h, ROOT / v
        dst.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "config.json").read_text())
        if any(f in cfg["features"] for f in G768F) or len(cfg["features"]) != 73:
            raise SystemExit(f"{src}: unexpected feature list")
        new = dict(cfg)
        new["features"] = list(cfg["features"]) + G768F
        text = json.dumps(new, indent=1)
        if (dst / "config.json").is_file() and (dst / "config.json").read_text() != text:
            raise SystemExit(f"{dst / 'config.json'} exists with other content")
        (dst / "config.json").write_text(text)
        link = dst / "results.parquet"
        if not link.is_symlink():
            link.symlink_to(src / "results.parquet")
        if link.resolve() != (src / "results.parquet").resolve():
            raise SystemExit(f"{link} does not point to {src / 'results.parquet'}")
        back = json.loads((dst / "config.json").read_text())
        same = {k: back[k] == cfg[k] for k in cfg if k != "features"}
        rec[v] = {"source": h, "keys_equal_except_features": bool(all(same.values()) and set(back) == set(cfg)),
                  "features": [len(cfg["features"]), len(back["features"])], "prefix_equal": back["features"][:73] == cfg["features"],
                  "appended": back["features"][73:], "config_sha256": sha256(dst / "config.json"),
                  "results_link": str(link.resolve())}
        rec[v]["pass"] = bool(rec[v]["keys_equal_except_features"] and rec[v]["prefix_equal"] and rec[v]["appended"] == G768F)
    return rec
