"""XENC (TUNE registration appendix R20): shared paths, constants and helpers of the P1 scripts.

R20-a  base W1 = S_g7's Aoff construction rebuilt from the twelve members' training-time out-of-fold arrays; lists = the top K = 50
       non-vetoed rows of every gate-out (s* < .8 or missing), listed (archived rank_m3 != 0) main-view instance.
R20-b  per-peak evidence of the five forward families (fold k's base queries scored by fold k's models only).
R20-c  matchers S0r / T1r trained on folds 1-4 only; R20-d / R20-e the fold-0 list-level reading.
Every output goes to runs/probes/xenc/p1 (OUT).
"""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]                                   # the xenc worktree
OUT = Path(os.environ.get("XENC_OUT", str(ROOT / "runs/probes/xenc/p1")))
REGISTRATION = ROOT / "runs/probes/tune1206/registration.md"
ASSETS_JSON = ROOT / "runs/probes/xenc/assets_forward.json"
ASSETS_JSON_SHA = "8418841732aee8e25711328fddac98b7eb9b29df428982e2d6997367a63e3472"

# ---- R20-a: the pinned b9cf63d snapshot (fusion and ranks)
SNAP = ROOT / "runs/probes/nnrlong/5fold/code_b9cf63d"
SNAP_PROBES = SNAP / "scripts/probes"
SNAP_PINS = {"nmstack/nm_core.py": "933acf0806545ad3d384382c5ce7d7b33d945e5690f3f54b96917f08945db943",
             "nmstack/nm_build.py": "8307941f400ffe4e4a8139b67674ab4308d7f7016a679d542b900b031bbc0f41",
             "final_pair/cv_build.py": "e631218170b8232dc73f4d8ac3c41562fb3193a8d664fc17da76f865e7657e6d",
             "blend_rankers.py": "30d72c5bf072d1b3028dd3b90678ecd2d2d3d7a4bfe64b63dbbf08271302c388"}
TEMPLATE = ROOT / "runs/m3_20261025T063530Z/oof.parquet"
RESULTS = ROOT / "runs/m3_20261025T063530Z/results.parquet"
FOLD_ROWS = {0: 11498444, 1: 11531887, 2: 11507188, 3: 11478239, 4: 11431051}
S7_BUILD = ROOT / "runs/probes/sg7/cv/s2/build"
S7_READ = ROOT / "runs/probes/sg7/cv/s2/read/read.json"
TREE_RAM = Path("/dev/shm/casmi_sg7/models/rankers")
TREE_DISK = ROOT / "runs/probes/sg8/cv/s3a/models/rankers"          # R16's byte copy (gates/trees_copy.json); fallback only
NET_DISK = ROOT / "runs/probes/sg7/cv/s2_nets_disk/nets"
GROUPS7 = ("H7", "HC7", "NM7", "NC7")                               # build_s7.S77 order (the fused sum's order)
GROUP_DIR = {"H7": ("tree", "hot_base"), "HC7": ("tree", "hot_C"), "NM7": ("net", "M2"), "NC7": ("net", "C")}
VIEWS = ("B", "B_pc", "C_gen", "A_x", "A")
GATE = 0.8
K = 50
W_HOT_REF = ROOT / "runs/probes/hot_c/hot_C_s0/weights.parquet"
INPUT_DEV = Path("/root/shm_restore/casmi_deploy5/inputs/base_f{k}/inputs.parquet")   # S_g5's input tables (the 'dev' column)

# ---- R20-b: forward families (assets_forward.json) and the scoring inputs
M1 = ROOT / "runs/m1_20261011T042236Z"
PCX = ROOT / "runs/pcx_20261014T172314Z"
GEN = ROOT / "runs/gen_20261020T084817Z"
FAMILIES = ("mlp8", "l24", "l768", "ffprod", "ffl24")              # evidence order everywhere
FWD_FAMILIES = ("mlp8", "l24", "l768")                              # vocabulary models (ForwardScorer)
FF_FAMILIES = ("ffprod", "ffl24")                                   # FragForwardScorer
MODEL_SRC_PINS = {"src/casmi/models/forward.py": "faf0dc50bc8be94dfe142f8b5f026eabf23729da683cf0afaf68b220460a4ff8",
                  "src/casmi/models/fragforward.py": "92847ceaa7d892494142a00e0402ab2e6bcd40cc40d4b990d5491f5e43b92a71",
                  "scripts/forward_cv.py": "bc1a461915719a99841b3289708634d0fac84ab813ee14992a56cce5b97ec61f"}
LIB_ASSET = "b9625c65ef8c5c80"
CV_ASSET = "b61da58a34ee356e"
COND_ASSET = "394d5b4a3af8a385"
GPU_LOCK = "/tmp/casmi_gpu.lock"
GPU_PRIORITY = "/tmp/casmi_gpu_priority"
T0 = time.monotonic()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} {time.monotonic() - T0:8.1f}s]", *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def cgroup_gb():
    """(total_rss, total_shmem) of this container in GB (cgroup v1 memory.stat)."""
    vals = {}
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            k, v = line.split()
            if k in ("total_rss", "total_shmem"):
                vals[k] = int(v) / 1e9
    except OSError:
        pass
    return vals.get("total_rss", 0.0), vals.get("total_shmem", 0.0)


def check_snapshot():
    bad = {f: sha256(SNAP_PROBES / f) for f, s in SNAP_PINS.items() if sha256(SNAP_PROBES / f) != s}
    if bad:
        raise SystemExit(f"b9cf63d snapshot blobs differ: {bad}")


def import_nm_core():
    """nm_core of the pinned snapshot, imported as scripts/probes/gnnlong5f/s2_build.py imports it (blob sha256 checked first)."""
    import sys
    check_snapshot()
    sys.path.insert(0, str(SNAP_PROBES / "nmstack"))
    import nm_core as C
    if Path(C.WT).resolve() != SNAP.resolve():
        raise SystemExit(f"nm_core.WT is {C.WT}, not the snapshot")
    return C


def check_model_sources():
    bad = {f: sha256(WT / f) for f, s in MODEL_SRC_PINS.items() if sha256(WT / f) != s}
    if bad:
        raise SystemExit(f"model sources differ from R20-b's pins: {bad}")


def assets():
    if sha256(ASSETS_JSON) != ASSETS_JSON_SHA:
        raise SystemExit("assets_forward.json differs from its registered sha256")
    return read_json(ASSETS_JSON)["families"]
