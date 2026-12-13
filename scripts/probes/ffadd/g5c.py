#!/usr/bin/env python
"""FFADD step 2 (registration runs/probes/ffadd/registration.md, frozen prefix = its first 4,958 bytes, sha256 859537ed6958...;
section 2): shared paths, pins and helpers of the step-2 scripts (s2_ffl_cv.py, s2_gate_rff.py, s2_inputs5.py, build_s5.py,
read_s5.py, s2_train5.sh).

S_g5 = S_g4's construction (GNN768-ADD step 2: S_g's inputs + gfwd768_*) with six more ranker inputs, ffwdl_* (the six ffwd_*
statistics of casmi.ranker.features.add_forward_features computed from the FF-L24 fold models' raw scores instead of the production
FragForward ones); every other input, setting and code path is S_g4's, i.e. S_g's (runs/probes/gnnlong/registration_5fold.md,
appendix C) plus the gfwd768 block of runs/probes/gnn768/5fold/registration.md appendix B.
The S_g4 pieces are imported from the gnn768add worktree with their sha256 pinned (appendix B.1 of the GNN768-ADD registration).
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
P = ROOT / "runs/probes/ffadd"
S2 = P / "s2"
REG = P / "registration.md"
REG_SHA_FILE = P / "registration.sha256"
REG_PREFIX_BYTES = 4958
REG_PREFIX_SHA = "859537ed6958730822895384d58612dbadb7c5197ae938a47b4a539a4033e094"
LOGS = S2 / "logs"
GATES = S2 / "gates"
BUILD = S2 / "build"
RUNS = S2 / "runs"                                   # forward_cv.py runs of this step (CASMI_RUNS_DIR)

# ---- GNN768-ADD step 2 (S_g4): its scripts, imported unchanged (sha256 = its appendix B.1)
G4_WT = Path("/root/wt-gnn768add/scripts/probes/gnn768add")
G4_PINS = {"g4c.py": "5f7bef1027f9799e83a23a1a72aa744dd8f3720a233fb8eca614b7852dca15ed",
           "s2_inputs.py": "b252cf38ca22f722a0ec84742bd121bc05b7161fd3e822df20d345394e9438c4",
           "build_s4.py": "f5c0ae87e0c65e2a0313091e7a068bcbdcdfff965cdd80a98687b019819cdc8a",
           "read_s2.py": "fc3ae789453dccc1ea6880af1053d69aeea11cedd566f372d0ba09e5f00eb666"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


for _f, _h in G4_PINS.items():
    if sha256(G4_WT / _f) != _h:
        raise SystemExit(f"{G4_WT / _f} differs from its pinned sha256")
sys.path.insert(0, str(G4_WT))
import g4c as Q4  # noqa: E402   (S_g4's constants: S_g's paths and pins, the L768 run, the hot runs, C dumps)

if Path(Q4.__file__).resolve() != (G4_WT / "g4c.py").resolve():
    raise SystemExit(f"imported another g4c: {Q4.__file__}")
G4 = Q4.G                                           # runs/probes/gnn768/5fold
G4S2 = Q4.S2                                        # its step 2
G4_BUILD = Q4.BUILD                                 # S_g4's rank tables (report-only reference HM[S_g5 - S_g4])
G4_READ = G4S2 / "read/read.json"
G4_READ_SHA = "f42c6f4bfcb4ec66f90ff284cb18a3c9402aeefb37740b65e6ecc96d2eb622da"
S4_TABLE_SHA = {0: "a69047c9a2aeda5a6d0047d3f773a05d7dc7d4a1937e2c602a07d041696a18af",
                1: "d77020080f1d1bbbc397865cdc1c84958c36ba046b1d1254914ab704a07b8f2c",
                2: "871934f07f3d1b8d256a7ef3c85a28e64ea3ffd7f9b98e701d12825bb3d5d22a",
                3: "8ed6641237de6e12c103d7c0fbe9fc9016fd7146dead59dd594907e51b079ca7",
                4: "12b2a61037d0e3babf2d1cf0fd11efdd45bb49f3099664f57917b9d36d126842"}
L768_CV_SHA = "a702149283f92ca4c55835d4ed89f855571160a251aae9d833dbb3dd79acc9a0"
L768_RESIDUAL_SHA = "dc948df5e0873cdbb0f8b11f912600dc2ee8633abd91fd85484cce61faf9ffa0"
SG = Q4.SG                                          # S_g's step 2 (the reference)
SG_READ, SG_READ_SHA = Q4.SG_READ, Q4.SG_READ_SHA
SG_SCRIPTS = Q4.SG_SCRIPTS
PINS, TRAIN_PINS = Q4.PINS, Q4.TRAIN_PINS
M1, PCX, GEN, RES_LOW = Q4.M1, Q4.PCX, Q4.GEN, Q4.RES_LOW
HOT, C_DUMPS, CHECK_WEIGHTS = Q4.HOT, Q4.C_DUMPS, Q4.CHECK_WEIGHTS
SUFFIXES, GFWD, G768F = Q4.SUFFIXES, Q4.GFWD, Q4.G768F

# ---- FF-L24 (step 1): the fold models, the per-fold scores, the scorer
FFL_MODELS = {"0": "runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z",
              "1": "runs/probes/ffadd/runs/ffwd_20261206T114903Z", "2": "runs/probes/ffadd/runs/ffwd_20261206T141518Z",
              "3": "runs/probes/ffadd/runs/ffwd_20261206T164031Z", "4": "runs/probes/ffadd/runs/ffwd_20261206T190654Z"}
FFL_BEST_SHA = {0: "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd",
                1: "77133eb7b3063e20cdf4cc7e2c7f3ed89a791ccd8f30b61c850753d93dac9049",
                2: "a2d9e0e2bacd7688281530a1ae257830947b9233e9267befb421231e427720d5",
                3: "82f584ef2215eb4f7ba3526105d6a15d0f4e8ccb124236340ebc7b0883abb000",
                4: "0aba4f34acf759f0e78abf3bc2d72f47ed7f6375e244a7040a72c382477db879"}
FFL_FOLD_SCORES = {k: P / f"scores/ffl24_f{k}/scores.parquet" for k in range(5)}
FFL_FOLD_SCORES_SHA = {1: "d70bc7b24084f6cd49b3a186e4b023c07471adbb86e257f368a4333a68d027cf",
                       2: "ccc45f698c68471f49fe2d2dd83a3821755880d143cde692479958fa5ae9f916",
                       3: "352fdd387ded15924557247ffa8c21386c3e3dcb971f19eeec89d5ebb94a6ed1",
                       4: "f135589d8d90f2bc26311eca02f5df9ec19206434783a281c7946d247d9c5d08"}   # fold 0: its check record (this step)
SCORER = HERE / "ff_score_fold.py"
SCORER_SHA = "d3a8f2a02ada8cb7d363423712aeb5323e39b7537e7927238e4b1d1f70790e60"
CHECK = HERE / "check_ffl24.py"
CHECK_SHA = "eb29d170fa25f03ed5208156ef606123bec35b0d316614991a35d82bb7affb11"
FFL_CV = S2 / "ffl24_cv"                            # the assembled five-fold FF-L24 CV score run (forward_cv.py format)
FFL_RESIDUAL_RECORD = GATES / "rffl.json"          # gate of the C_strict residual FF-L24 run (s2_gate_rff.py)
FF_PROD = ROOT / "runs/fwdcv_20261020T132042Z_3"   # the production FragForward five-fold CV scores (S_g's / S_g4's ffwd_*)
FF_PROD_SHA = "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84"
FF_PROD_RESIDUAL = ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070631Z"    # production FF C_strict residual run (fwd3_low)
FF_PROD_RESIDUAL_SHA = "b3a81a01dcf51325a92fe29c7e00f0c37f7f7c6cdab0907b80e32d555a613d42"
FFWD = ["ffwd" + s for s in SUFFIXES]
FFLF = ["ffwdl" + s for s in SUFFIXES]
NEW12 = list(G768F) + FFLF                         # the twelve columns after the hot runs' 73 (S_g4's six, then this arm's six)

# ---- RAM (tmpfs): the input tables (5 x ~1.9 GB) and the S_g5 fold models (~3.4 GB) would take the disk below its 10 GB floor
SHM = Path("/dev/shm/casmi_ffadd")
INPUT = SHM / "inputs/base_f{k}/inputs.parquet"   # S_g5's ranker input tables
S4_REGEN = SHM / "s4regen/base_f{k}/inputs.parquet"   # S_g4's table regenerated by its pinned s2_inputs.build (deleted after use)
SG_REGEN = SHM / "sg_regen"                        # scratch of the pinned s2_swap_inputs.py (S_g's table, deleted after use)
MODELS = SHM / "models"
RANKERS = MODELS / "rankers"
NETS = MODELS / "nets"
HOT85 = S2 / "hot85"
HOT85_RUNS = [str((HOT85 / Path(h).name).relative_to(ROOT)) for h in HOT]


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def registration_ok():
    """The frozen prefix is unchanged and registration.sha256's first line is the whole file's sha256."""
    first = REG_SHA_FILE.read_text().split("\n")[0].split()[0]
    return prefix_sha256(REG) == REG_PREFIX_SHA and sha256(REG) == first


def appendix_b_pins(*files):
    """registration.md carries appendix B (step 2) and the sha256 of each file (its text contains them), and the sha256 file matches."""
    text = REG.read_text()
    return registration_ok() and "## 附录 B" in text and all(sha256(f) in text for f in files)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def make_hot85():
    """The 85-feature views of the three hot runs: config.json = the run's with gfwd768_* and ffwdl_* appended to "features" (nothing
    else changed; S_g4's hot79 views + six), results.parquet = a symlink to the run's (train_c_rankers / train_nn_rankers read only
    these two files of a hot run)."""
    rec = {}
    for h, v in zip(HOT, HOT85_RUNS):
        src, dst = ROOT / h, ROOT / v
        dst.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "config.json").read_text())
        if any(f in cfg["features"] for f in NEW12) or len(cfg["features"]) != 73:
            raise SystemExit(f"{src}: unexpected feature list")
        new = dict(cfg)
        new["features"] = list(cfg["features"]) + NEW12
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
        hot79 = json.loads((Q4.ROOT / Q4.HOT79_RUNS[HOT.index(h)] / "config.json").read_text())
        rec[v] = {"source": h, "keys_equal_except_features": bool(all(same.values()) and set(back) == set(cfg)),
                  "features": [len(cfg["features"]), len(back["features"])], "prefix_equal": back["features"][:73] == cfg["features"],
                  "first_79_equal_s4_hot79": back["features"][:79] == hot79["features"],
                  "appended": back["features"][73:], "config_sha256": sha256(dst / "config.json"),
                  "results_link": str(link.resolve())}
        rec[v]["pass"] = bool(rec[v]["keys_equal_except_features"] and rec[v]["prefix_equal"] and rec[v]["appended"] == NEW12
                              and rec[v]["first_79_equal_s4_hot79"])
    return rec
