"""XENC-M wrappers and gates (implementer B; TUNE registration runs/probes/tune1206/registration.md appendix R22 and R22 supplement 1):
shared paths, the matcher interface to implementer A's core (m_data.py / xenc_m.py, contract in CONTRACT.md), the stand-ins, the GPU
block and the M_0 nested-dev population. Every output goes under runs/probes/xenc/m (OUT; XENC_M_OUT overrides it for tests).

P2's inputs are read, never written: p2/base (main lists, supplement-7 pins, + answer exemption of supplement 8 ruling 1), p2/base_cs
(C_strict lists), p2/w (W = S_g6' alias on), p2/export (per-peak evidence), p2/export_sh (placebo evidence), p2/ext_export (external
sets), p2/models/f0_s0, f0_s1 (S0r: only for the hopeless line, R22 supplement 1 item 1). P1's modules are imported unchanged
(x2c.check_p1_files: R20 supplement 3's sha256), P2's x2c / x2_train / x2_ranks / read_x unchanged (their sha256 are checked where
they are imported).

Matchers in the wrappers (the (model, norm, info) slot of x2_ranks.matchers):
  StandinM(kind, seed)  wrapper-level stand-in with predict_rows' contract, independent of A's code: logit = a + e per row (a = the
                        row's z of W within the list = W's linear term at alpha 1; CV: a = a^u; external: a = (final - mu_K(u)) / sd_K(u)
                        = a^u + o / sigma_K, the F2 linear term), e = 0 ("zero") or a fixed hash of (seed, qidx, pos) in [-1, 1)
                        ("random"). Used before A's files exist and as the reference of the A-path stand-ins.
  AMatcher(model, ...)  one of A's XENC-M models (real, or A's architecture with the output layers zero / random: the A-path stand-ins),
                        scored by A's predict_rows on A's data unit of the same lists (aligned row by row, checked).
"""
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent              # .../scripts/probes/xenc/m
XENC = HERE.parent
P2_CODE = XENC / "p2"
for _p in (str(P2_CODE), str(XENC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

import numpy as np  # noqa: E402

ROOT = x2c.ROOT
OUT = Path(os.environ.get("XENC_M_OUT", str(ROOT / "runs/probes/xenc/m")))
MODELS = OUT / "models"                     # A's fold matchers f<k>_s<s> (CONTRACT.md; checked when the real mode runs)
DATA = OUT / "data"                         # A's data units {main,cs,sh}_f<k>, ext_b<b> (CONTRACT.md)
BUILD = OUT / "build"                       # m_ranks --real
DRY = OUT / "dry"                           # m_ranks stand-ins
LOGS = OUT / "logs"
REG = ROOT / "runs/probes/tune1206/registration.md"
FOLDS = x2c.FOLDS
EXT_ROOT = ROOT / "runs/probes/xenc/p2/ext_export"
EXT_BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")
P2_MODELS = x2c.MODELS                      # runs/probes/xenc/p2/models (S0r; only f0_s0, f0_s1 are used, by m_gate)
P2_S0R_SHA = {"f0_s0": "f7a5d1f84d6fae57e6e0e347ed2d58ef54da4f188a337a59cce65ea438225a25",      # R20 supplement 8
              "f0_s1": "7d4cf0f6a86ac2b0820b5c70e19c7c53a32e97eddb01eaf1dc02928ba4855a08"}
READ_START_DEADLINE_UTC = "2026-12-12T01:00:00Z"     # R22-i: XENC-M's reading starts by 12-11 18:00 AZ, else XENC-M closes
M0_DEV = {"lists": 4232, "lists_without_e180": 4024, "bases_without_e180": 1539, "e180_lists": 208}   # R22 supplement 1 item 1
SEED0 = 20261209
sha256, read_json, write_json, log = x2c.sha256, x2c.read_json, x2c.write_json, x2c.log

# the files whose sha256 the main session registers (per result kind); A's core files are listed where they exist
CODE = {"wrap": ("m_wrapc.py", "m_ranks.py", "m_gate.py", "m_read.py", "m_ext_rerank.py", "m_ext_lists.py"),
        "core": ("m_data.py", "xenc_m.py", "m_train.py", "m_train.sh"),
        "p2": ("x2c.py", "x2_train.py", "x2_ranks.py", "read_x.py", "x2_ext_rerank.py", "read_x_ext.py"),
        "p1": ("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py", "xenc_export.py")}


USES = {"ranks": ("m_wrapc.py", "m_ranks.py"), "gate": ("m_wrapc.py", "m_gate.py"),
        "ext": ("m_wrapc.py", "m_ext_rerank.py", "m_ext_lists.py", "m_ranks.py"),
        "all": CODE["wrap"] + ("m_read_ext.py", "m_wrap_dry.sh")}
CORE_ALL = ("mc.py", "m_feats.py", "m_data.py", "xenc_m.py")


def code_sha(which="all"):
    """sha256 of the files a result of this kind depends on: B's files it runs (USES), A's core it imports, P2's and P1's modules."""
    out = {}
    for n in USES[which] + (CORE_ALL if which != "all" else CORE_ALL + CODE["core"]):
        p = HERE / n
        if p.is_file():
            out[f"m/{n}"] = sha256(p)
    for n in CODE["p2"]:
        out[f"p2/{n}"] = sha256(P2_CODE / n)
    for n in CODE["p1"]:
        out[n] = sha256(XENC / n)
    return out


def registered(path):
    """True when registration.md carries this file's sha256 (the 'real' modes refuse otherwise)."""
    return sha256(path) in REG.read_text()


def utc_now():
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def before_read_deadline(what):
    """R22-i: a formal XENC-M reading (CV, external, vs X_P2) starts by 12-11 18:00 AZ; past it the reading refuses (XENC-M closes)."""
    if utc_now() > READ_START_DEADLINE_UTC:
        raise SystemExit(f"{what}: past XENC-M's reading start deadline {READ_START_DEADLINE_UTC} (12-11 18:00 AZ, R22-i)")


def cgroup_used_gb():
    r, s = xc.cgroup_gb()
    return r + s


def admit(need_gb, line_gb=110.0, what="step", poll=30.0, max_wait_min=240.0):
    """Wait until cgroup total_rss + total_shmem + need <= line (R22-i: 110 GB)."""
    import time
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


def disk_free_gb(path=ROOT):
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9


def need_disk(gb=10.0):
    free = disk_free_gb()
    if free < gb:
        raise SystemExit(f"disk: {free:.1f} GB free < {gb:.0f} GB (R22-i)")
    return free


class GpuBlock:
    """P1's GpuGate (wait while /tmp/casmi_gpu_priority exists, hold /tmp/casmi_gpu.lock, exclusive flock) around one GPU block; a no-op
    on the CPU. This process never creates the priority file."""

    def __init__(self, device, max_wait_min=600.0):
        self.device = device
        self.gate = None
        if getattr(device, "type", str(device)) == "cuda":
            from xenc_export import GpuGate
            self.gate = GpuGate(max_wait_min)

    def run(self, fn, *a, **kw):
        if self.gate is None:
            return fn(*a, **kw)
        import torch
        if not self.gate.acquire():
            raise SystemExit("GPU lock not obtained within the wait limit")
        try:
            return fn(*a, **kw)
        finally:
            torch.cuda.synchronize()
            self.gate.release()
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------------------
def hash_unit(seed, *keys):
    """A fixed pseudo-random number in [0, 1) per row from integer keys (splitmix64 chain; platform independent)."""
    keys = [np.asarray(k).astype(np.int64).astype(np.uint64) for k in keys]
    n = len(keys[0])
    h = np.full(n, np.uint64(seed & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in keys:
            x = h ^ k
            x = x + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = x ^ (x >> np.uint64(31))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def rows_of(D, lists):
    """Row indices of these lists in D's row order (xenc_train.Data / x2_train.data_from_parts layout)."""
    lists = np.asarray(lists, np.int64)
    r0, nr = D.inst["row0"][lists], D.inst["n_rows"][lists]
    if len(lists) == 0:
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(a, a + b) for a, b in zip(r0, nr)])


class StandinM:
    """Wrapper-level stand-in with predict_rows' contract (logit, e per row): logit = a + e (alpha 1), e = 0 or a fixed hash of
    (seed, qidx, pos). With e = 0 the logit is non-increasing in W's position (a is W's z within the list), so X = W (KAT-M0)."""

    def __init__(self, kind, seed):
        if kind not in ("zero", "random"):
            raise ValueError(kind)
        self.kind, self.seed = kind, int(seed)

    def predict_rows(self, D, lists):
        rows = rows_of(D, lists)
        a = np.asarray(D.rows["a"], np.float64)[rows]
        if self.kind == "zero":
            e = np.zeros(len(rows))
        else:
            q = D.inst["qidx"][D.rows["inst"][rows]]
            e = 2.0 * (hash_unit(self.seed, q, D.rows["pos"][rows]) - 0.5)
        return a + e, e


def standins(kind):
    return [(StandinM(kind, SEED0 + s), None, {"kind": f"wrapper_{kind}", "seed": s}) for s in range(3)]


# ---------------------------------------------------------------------------------------------------------------------------------
# A's interface (CONTRACT.md). Everything A-specific goes through AI; the wrappers never touch A's internals elsewhere.
class AMatcher:
    """One of A's XENC-M models in the (model, norm, info) matcher slot (norm = A's standardisation dict)."""

    def __init__(self, model):
        self.model = model


class AIface:
    """Calls into implementer A's core as CONTRACT.md v0.3 defines them (imported lazily: the wrappers run with StandinM before A's files
    exist): MDM.mdata_for(D) (A's data unit(s) of an x2_ranks / xenc_train Data object, aligned row by row and cached on D), XM.predict_rows
    (model, norm, MD, lists, device) -> (logit, e) over MD.rows_of(lists), XM.load_model, XM.standin; training records under m/models
    (f<k>_s<s>/DONE.json) and m/select."""

    def __init__(self):
        import importlib
        self.mc = importlib.import_module("mc")
        self.MDM = importlib.import_module("m_data")
        self.XM = importlib.import_module("xenc_m")

    def files_sha(self):
        return {n: sha256(HERE / n) for n in CODE["core"] if (HERE / n).is_file()}

    @staticmethod
    def is_matcher(m):
        return isinstance(m, AMatcher)

    def standins(self, kind, device, n=3):
        out = []
        for s in range(n):
            model, norm, info = self.XM.standin(kind, device, SEED0 + s)
            out.append((AMatcher(model), norm, {"kind": f"a_{kind}", "seed": s, **({k: v for k, v in info.items() if isinstance(v, (str, int, float, bool))}
                                                                                    if isinstance(info, dict) else {})}))
        return out

    @staticmethod
    def roundtrip_ok(rd, done, model_sha):
        """'Round trip passed' (main-session fix 2026-12-10; m_train.roundtrip_passed is the same rule): DONE.json's roundtrip has
        logits_equal, e_equal and finite all true, or rd/roundtrip_post.json (m_roundtrip_post.py) has pass true and its model_sha256
        equals model_sha (the sha256 of rd/model.pt now)."""
        rt = done.get("roundtrip") or {}
        if rt.get("logits_equal") is True and rt.get("e_equal") is True and rt.get("finite") is True:
            return True
        p = Path(rd) / "roundtrip_post.json"
        if not p.is_file():
            return False
        post = read_json(p)
        return bool(post.get("pass") is True and post.get("model_sha256") == model_sha)

    def _load(self, rd, device, want_fold, want_seed=None, selection=False):
        rd = Path(rd)
        done = read_json(rd / "DONE.json")
        h = sha256(rd / "model.pt")
        ok = (h == done.get("model_sha256") and done.get("fold_k") == want_fold and want_fold not in (done.get("train_folds") or [want_fold])
              and not done.get("shuffle_labels") and done.get("arch") == "xenc_m" and (done.get("selfcheck") or {}).get("pass") is True
              and self.roundtrip_ok(rd, done, h) and (want_seed is None or done.get("seed") == want_seed))
        if selection:
            ok = ok and sorted(done.get("train_folds") or []) == [1, 2, 3, 4]
        if not ok:
            raise SystemExit(f"{rd}: not an M_{want_fold} run of the training record (DONE.json / model.pt checks)")
        model, norm, ck = self.XM.load_model(rd / "model.pt", device)
        if ck.get("fold_k") != want_fold or ck.get("shuffle_labels") or (want_seed is not None and ck.get("seed") != want_seed):
            raise SystemExit(f"{rd}/model.pt: checkpoint of another run")
        return (AMatcher(model), norm, {"kind": "xenc_m_real", "path": str(rd / "model.pt"), "sha256": h, "config": ck.get("config"),
                                        "seed": ck.get("seed"), "fold_k": ck.get("fold_k"), "alpha0": ck.get("alpha0"),
                                        "selected_epoch": done.get("selected_epoch")})

    def fold_matchers(self, k, device):
        """M_{k,0..2} of the five-fold training record (m/models/f<k>_s<s>; CONTRACT.md section 4); one configuration across the three."""
        out = [self._load(MODELS / f"f{k}_s{s}", device, k, s) for s in range(3)]
        if len({x[2]["config"] for x in out}) != 1:
            raise SystemExit(f"fold {k}: the three matchers differ in configuration")
        return out

    def load_m0_run(self, rd, device):
        return self._load(rd, device, 0, selection=True)

    def check_train_done(self):
        rec = MODELS / "train_record.json"
        if not (MODELS / "TRAIN_DONE").is_file() or not rec.is_file() or read_json(rec).get("pass") is not True:
            raise SystemExit("m/models: TRAIN_DONE / a passing train_record.json missing")
        return read_json(rec)

    @staticmethod
    def run_alpha0(infos):
        a = [i.get("alpha0") for i in infos]
        return float(a[0]) if a and all(isinstance(x, (int, float)) for x in a) and len(set(a)) == 1 else None

    def mdata(self, D):
        """A's data unit(s) of D: MDM.mdata_for(D) for a one-fold D (A's own call); for a several-fold D (m_gate: folds 1-4) the units of
        its parts in D's order, MDM.load_units + MDM.check_aligned (A's functions; the same row-by-row checks), cached on D."""
        if len(D.parts) == 1:
            return self.MDM.mdata_for(D)
        MD = getattr(D, "_m_mdata", None)
        if MD is None:
            names = [self.MDM.unit_for(p._m_export_dir, p._m_base_dir, p._m_fold) for p in D.parts]
            MD = self.MDM.load_units(names)
            self.MDM.check_aligned(MD, D)
            D._m_mdata = MD
        return MD

    def predict_on(self, m, norm, D, lists, device, block=None):
        """A's predict_rows on A's data unit(s) of D (aligned with D row by row by MDM.mdata_for); rows = D's rows of these lists."""
        MD = self.mdata(D)
        lists = np.asarray(lists, np.int64)
        rows_d, rows_m = rows_of(D, lists), np.asarray(MD.rows_of(lists), np.int64)
        if not (np.array_equal(D.inst["qidx"][lists], MD.qidx[lists]) and np.array_equal(D.rows["pos"][rows_d], MD.pos[rows_m])
                and np.array_equal(D.rows["pinned"][rows_d], MD.pinned[rows_m])):
            raise SystemExit("A's data unit does not line up with D on these lists")
        fn = self.XM.predict_rows
        lo, e = fn(m.model, norm, MD, lists, device) if block is None else block.run(fn, m.model, norm, MD, lists, device)
        lo, e = np.asarray(lo, np.float64), np.asarray(e, np.float64)
        if len(lo) != len(rows_d) or not np.isfinite(lo).all():
            raise SystemExit("A's predict_rows: wrong length or non-finite logits")
        return lo, e


_AI = None


def ai():
    global _AI
    if _AI is None:
        _AI = AIface()
    return _AI


def have_a():
    return (HERE / "xenc_m.py").is_file() and (HERE / "m_data.py").is_file()


# ---------------------------------------------------------------------------------------------------------------------------------
def fold_inputs(k, export_dir, base_dir, inst_subset=None, tokens=False):
    """xenc_feats.FoldInputs (P1, unchanged) recording the export / base directory and the fold it read (A's data unit is looked up by
    them; m_ranks.MXF records the same three attributes)."""
    import xenc_feats as XF
    p = XF.FoldInputs(k, export_dir, base_dir=base_dir, inst_subset=inst_subset, build_tokens=tokens, log=log)
    p._m_export_dir, p._m_base_dir, p._m_fold = Path(export_dir).resolve(), Path(base_dir).resolve(), int(k)
    return p


def m0_dev(tokens=False):
    """M_0's nested dev (R22-d; R22 supplement 1 item 1): the lists of folds 1-4 (p2/base, P2's lists and pins) whose answer is listed
    and movable, w_hot > 0 and dev = True (x2_train.data_from_parts + xenc_train.Data.population, the training code's own rule; w_hot and
    the dev flags as P2's training read them). X-free. Returns (D, dev list indices into D, info) with per-list query_lib and the
    'hard' flag (W's answer is not the first movable row of its list)."""
    import pandas as pd
    x2c.point_p1_at(x2c.P2)
    import x2_train as X2T
    w_hot, wrec = X2T.w_hot_p2()
    folds = [1, 2, 3, 4]
    parts = {k: fold_inputs(k, x2c.EXPORT, x2c.BASE, tokens=tokens) for k in folds}
    D = X2T.data_from_parts(parts, folds, w_hot=w_hot, with_dev=True)
    tr, dv = D.population(xenc_u=True)
    lists = np.flatnonzero(dv)
    res = pd.read_parquet(xc.RESULTS, columns=["qidx", "query_lib", "component_id", "qidx_base"]).set_index("qidx")
    q = D.inst["qidx"][lists]
    lib = res.query_lib.reindex(q).to_numpy().astype(str)
    I = D.inst
    ans_row = I["row0"][lists] + I["ans"][lists]
    hard = np.zeros(len(lists), bool)
    for j, i in enumerate(lists):
        r0, n = I["row0"][i], I["n_rows"][i]
        mv = np.flatnonzero(~D.rows["pinned"][r0:r0 + n])
        hard[j] = (ans_row[j] - r0) != mv.min()
    info = {"lists": lists, "qidx": q, "qidx_base": I["qidx_base"][lists], "fold": I["fold"][lists], "w": D.w[lists], "query_lib": lib,
            "e180": lib == "enveda-180", "hard": hard, "component_id": res.component_id.reindex(q).to_numpy(), "w_hot_record": wrec,
            "train_lists": int(tr.sum())}
    if not np.array_equal(res.qidx_base.reindex(q).to_numpy(), info["qidx_base"]):
        raise SystemExit("M_0 dev: qidx_base differs between the lists and results.parquet")
    return D, lists, info


def m0_counts(info):
    ne = ~info["e180"]
    return {"lists": int(len(info["lists"])), "bases": int(len(set(info["qidx_base"].tolist()))),
            "lists_without_e180": int(ne.sum()), "bases_without_e180": int(len(set(info["qidx_base"][ne].tolist()))),
            "e180_lists": int(info["e180"].sum()), "hard_lists": int(info["hard"].sum()), "hard_lists_without_e180": int((info["hard"] & ne).sum()),
            "components": int(len(set(info["component_id"].tolist()))), "train_lists": info["train_lists"]}


def m0_counts_ok(c):
    return bool(c["lists"] == M0_DEV["lists"] and c["lists_without_e180"] == M0_DEV["lists_without_e180"]
                and c["bases_without_e180"] == M0_DEV["bases_without_e180"] and c["e180_lists"] == M0_DEV["e180_lists"])


# ---------------------------------------------------------------------------------------------------------------------------------
def rr25(pos):
    pos = np.asarray(pos, np.float64)
    return np.where((pos >= 1) & (pos <= 25), 1.0 / np.maximum(pos, 1.0), 0.0)


def u64key(qb, src, ids):
    return x2c.key3(qb, src, ids)


def file_digest(paths):
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        h.update(p.encode())
        h.update(sha256(p).encode())
    return h.hexdigest()
