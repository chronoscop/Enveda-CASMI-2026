"""XENC-M core (implementer A; TUNE registration runs/probes/tune1206/registration.md appendix R22 + R22 supplement 1): shared paths and
small helpers of m_feats / m_data / xenc_m / m_train. Every XENC-M output goes under runs/probes/xenc/m (OUT; XENC_M_OUT overrides it
for tests). P2's inputs are read, never written: p2/base, p2/base_cs (lists and pins), p2/export, p2/export_sh, p2/ext_export.
P1's modules are imported unchanged (x2c.check_p1_files: R20 supplement 3's sha256); xc.OUT is never read by the XENC-M core.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent              # .../scripts/probes/xenc/m
XENC = HERE.parent
P2_CODE = XENC / "p2"
for _p in (str(P2_CODE), str(XENC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import x2c  # noqa: E402

x2c.check_p1_files()

ROOT = x2c.ROOT
OUT = Path(os.environ.get("XENC_M_OUT", str(ROOT / "runs/probes/xenc/m")))
DATA = Path(os.environ.get("XENC_M_DATA", str(OUT / "data")))
SELECT = OUT / "select"
MODELS = OUT / "models"
NORM = OUT / "norm"
LOGS = OUT / "logs"
KAT = OUT / "kat"
P2 = ROOT / "runs/probes/xenc/p2"
P2_BASE, P2_BASE_CS = P2 / "base", P2 / "base_cs"
P2_EXPORT, P2_EXPORT_SH = P2 / "export", P2 / "export_sh"
EXT_ROOT = P2 / "ext_export"
EXT_BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")
CS_SSTAR = ROOT / "runs/probes/c_strict/work/batch/ranks.parquet"     # s_star_new of the C_strict instances (high branch = s* >= .8)
RESULTS = ROOT / "runs/m3_20261025T063530Z/results.parquet"
REG = ROOT / "runs/probes/tune1206/registration.md"
FOLDS = (0, 1, 2, 3, 4)
K = 50
GATE = 0.8
GPU_LOCK = "/tmp/casmi_gpu.lock"
GPU_PRIORITY = "/tmp/casmi_gpu_priority"
T0 = time.monotonic()

# code files whose sha256 a result records (A's core; B's wrappers record their own)
CORE_FILES = ("mc.py", "m_feats.py", "m_data.py", "xenc_m.py", "m_train.py", "m_train.sh", "m_kat.py")
P1_FILES = ("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py", "xenc_export.py")
P2_FILES = ("x2c.py", "x2_train.py")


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
    tmp.write_text(json.dumps(obj, indent=1, default=_jdefault))
    os.replace(tmp, path)


def _jdefault(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def code_sha():
    out = {f"m/{n}": sha256(HERE / n) for n in CORE_FILES if (HERE / n).is_file()}
    out.update({f"p2/{n}": sha256(P2_CODE / n) for n in P2_FILES})
    out.update({n: sha256(XENC / n) for n in P1_FILES})
    return out


def cgroup_gb():
    vals = {}
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            k, v = line.split()
            if k in ("total_rss", "total_shmem"):
                vals[k] = int(v) / 1e9
    except OSError:
        pass
    return vals.get("total_rss", 0.0), vals.get("total_shmem", 0.0)


def cgroup_used_gb():
    r, s = cgroup_gb()
    return r + s


def admit(need_gb, line_gb=110.0, what="step", poll=30.0, max_wait_min=600.0):
    """Wait until cgroup total_rss + total_shmem + need <= line (R22-i: 110 GB)."""
    t0, n = time.monotonic(), 0
    while True:
        used = cgroup_used_gb()
        if used + need_gb <= line_gb:
            log(f"{what}: memory admitted ({used:.1f} GB used + {need_gb:.0f} GB <= {line_gb:.0f})")
            return used
        if time.monotonic() - t0 > max_wait_min * 60:
            raise SystemExit(f"{what}: memory not admitted within {max_wait_min} min")
        if n % 10 == 0:
            log(f"{what}: waiting for memory ({used:.1f} GB used + {need_gb:.0f} GB > {line_gb:.0f})")
        n += 1
        time.sleep(poll)


def disk_free_gb(path=None):
    st = os.statvfs(str(path or ROOT))
    return st.f_bavail * st.f_frsize / 1e9


def need_disk(gb=10.0, what="write"):
    free = disk_free_gb()
    if free < gb:
        raise SystemExit(f"{what}: disk {free:.1f} GB free < {gb:.0f} GB (R22-i)")
    return free


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
