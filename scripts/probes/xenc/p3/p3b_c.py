"""XENC P3b (TUNE registration appendix R21: the XENC features in the four ranker groups): shared paths and helpers of the P3b scripts.

P3b = S_g6''s construction (four groups H, HC, NM, NC; S_g6''s recipes, seeds, thread counts) retrained on S_g6''s 85 ranker features plus
four XENC columns computed out of fold by P2's fifteen S0r fold matchers (fold k's rows only by M_{k,0..2}, the three seeds' mean):
  xenc_e     mean_s e_{k,s}(c)                                    (the matcher's residual)
  xenc_s     mean_s [alpha_{k,s} a_c + e_{k,s}(c)]                  (= the score by which P2's X re-orders the movable rows)
  xenc_rank  1-based rank of xenc_s among the list's movable rows  (descending; ties by W's position = xenc_train.reorder_positions)
  xenc_gap   xenc_s - max over the list's movable rows of xenc_s
on every movable row of W's top-K (K = 50) non-vetoed rows of every listed instance (P2's lists p2/base, p2/base_cs); NaN on pinned rows
(R20 supplement 7 N2), rows outside the list and instances without a list (gate-in, unlisted, high branch). CV and submission: one rule.
Everything P3b writes goes under runs/probes/xenc/p3/b (OUT) and /dev/shm/casmi_p3b (SHM: the input tables).
"""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent                     # scripts/probes/xenc/p3
XENC = HERE.parent                                         # scripts/probes/xenc (P1)
P2S = XENC / "p2"                                          # P2's scripts (imported, never edited)
OUT = Path(os.environ.get("P3B_OUT", str(ROOT / "runs/probes/xenc/p3/b")))
SHM = Path(os.environ.get("P3B_SHM", "/dev/shm/casmi_p3b"))
P2 = ROOT / "runs/probes/xenc/p2"
XCOLS = OUT / "xenc"                                       # the four columns per list row (parquet per part and fold)
HOT89 = OUT / "hot89"                                      # S_g6''s hot85 views + the four XENC names
GATES = OUT / "gates"
MODELS = OUT / "models"                                    # rankers/hot_{base,C}_s<s>, nets/{M2,C}_s<s> (disk: resumable)
INPUT = SHM / "inputs/base_f{k}/inputs.parquet"
XENC_COLS = ["xenc_e", "xenc_s", "xenc_rank", "xenc_gap"]
FOLDS = (0, 1, 2, 3, 4)
K = 50
# S_g6' (W): its input tables (disk snapshot of the RAM tables; sha256 = its gates/inputs6_f<k>.json), its models and hot views
SG6 = ROOT / "runs/probes/sg6"
SG6_TABLE = SG6 / "shm_snapshot/inputs/base_f{k}/inputs.parquet"
SG6_GATES = SG6 / "s2/gates"
SG6_MODELS = SG6 / "shm_snapshot/models"
HOT85_RUNS = ["runs/probes/ffadd/s2/hot85/m3_20261025T063530Z", "runs/probes/ffadd/s2/hot85/m3_20261025T092355Z",
              "runs/probes/ffadd/s2/hot85/m3_20261025T130019Z"]
M1 = "runs/m1_20261011T042236Z"
C_DUMPS = [f"runs/repro_x17c/C_f{k}/inputs.parquet" for k in FOLDS]
CHECK_WEIGHTS = "runs/probes/hot_c/hot_C_s0/weights.parquet"
TEMPLATE = ROOT / "runs/m3_20261025T063530Z/oof.parquet"
FOLD_ROWS = {0: 11498444, 1: 11531887, 2: 11507188, 3: 11478239, 4: 11431051}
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def ok_json(path):
    try:
        return read_json(path).get("pass") is True
    except (OSError, ValueError):
        return False


def cgroup_gb():
    vals = {}
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            k, v = line.split()
            if k in ("total_rss", "total_shmem"):
                vals[k] = int(v) / 1e9
    except OSError:
        pass
    return round(vals.get("total_rss", 0.0), 2), round(vals.get("total_shmem", 0.0), 2)


def input_path(k):
    return Path(str(INPUT).format(k=k))


def p2_code_sha():
    """sha256 of the P1 / P2 modules P3b imports (recorded with every output; P3b never edits them)."""
    files = {"p2/x2c.py": P2S / "x2c.py", "p2/x2_train.py": P2S / "x2_train.py", "p2/x2_ranks.py": P2S / "x2_ranks.py",
             "xenc_train.py": XENC / "xenc_train.py", "xenc_feats.py": XENC / "xenc_feats.py", "xc.py": XENC / "xc.py",
             "xenc_export.py": XENC / "xenc_export.py"}
    return {n: sha256(p) for n, p in files.items()}


def hot89_runs():
    return [str((HOT89 / Path(h).name).relative_to(ROOT)) for h in HOT85_RUNS]
