"""XENC P3a (TUNE registration appendix R21: the T1r attention matcher in place of P2's S0r, everything else P2's): shared paths, pinned
code, and the T1r matcher wrapper that lets P2's X builder (x2_ranks.py) and P2's external re-ordering run T1r instead of S0r.

Every P3a output goes under runs/probes/xenc/p3/t1r (OUT; XENC_P3A_OUT overrides it for tests). P2's inputs are read, never written:
p2/base (main lists, supplement-7 pins), p2/base_cs (C_strict lists), p2/w (W = S_g6' alias on), p2/export (merged per-peak evidence),
p2/export_sh (placebo evidence), p2/ext_export (external sets). P1's modules (scripts/probes/xenc/*.py) are imported unchanged
(x2c.check_p1_files: R20 supplement 3's sha256), and so is xenc_t1r.py (T1R_SHA, the same supplement).

T1rMatcher / XTShim / XFShim: x2_ranks.x_ranks calls XT.predict_rows(m, norm, D, lists, device) for every matcher m; with XT := XTShim(XT)
a T1rMatcher m is scored by xenc_t1r.predict_rows(m.model, norm, m.mnorm, T1Data(D, export), lists, device) (eval mode, float32; the
model's logit alpha a_c + e_c per row), every other attribute is xenc_train's own (reorder_positions etc.). T1Data needs the export
directory D's FoldInputs were read from: XF := XFShim(XF) records it on every FoldInputs it builds (the only change; the object is the
real xenc_feats.FoldInputs). T1Data is built once per D (cached on D) and shared by the three matchers of a fold.
"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
P2_CODE = HERE.parent / "p2"
if str(P2_CODE) not in sys.path:
    sys.path.insert(0, str(P2_CODE))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

ROOT = x2c.ROOT
OUT = Path(os.environ.get("XENC_P3A_OUT", str(ROOT / "runs/probes/xenc/p3/t1r")))
MODELS = OUT / "models"
LOGS = OUT / "logs"
BUILD = OUT / "build"
DRY = OUT / "dry"
REG = ROOT / "runs/probes/tune1206/registration.md"
T1R_SHA = "d057c3e0a33809fc096a33d87679b861c726047b0f34411eaa0a0e5a9388734d"      # xenc_t1r.py, R20 supplement 3
FOLDS = x2c.FOLDS
sha256, read_json, write_json, log = x2c.sha256, x2c.read_json, x2c.write_json, x2c.log


def check_t1r():
    h = sha256(x2c.XENC / "xenc_t1r.py")
    if h != T1R_SHA:
        raise SystemExit(f"xenc_t1r.py sha256 {h} differs from R20 supplement 3's {T1R_SHA}")


check_t1r()


CODE_SETS = {
    # the training (p3a_train.py): P1's modules it imports, P2's x2_train / x2c, P3a's own two files
    "train": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_t1r.py", "xenc_pins.py", "xenc_export.py"), ("x2c.py", "x2_train.py"),
              ("p3a_train.py", "p3ac.py")),
    # the X_a tables (p3a_ranks.py, which imports P2's x2_ranks unchanged)
    "ranks": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_t1r.py", "xenc_pins.py", "xenc_export.py"), ("x2c.py", "x2_train.py", "x2_ranks.py"),
              ("p3a_ranks.py", "p3ac.py")),
    # the external re-ordering (p3a_ext_rerank.py; P2's x2_ext_rerank.py is its template, recorded)
    "ext": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_t1r.py", "xenc_export.py"), ("x2c.py", "x2_train.py", "x2_ext_rerank.py"),
            ("p3a_ext_rerank.py", "p3ac.py")),
}


def code_files(which="train"):
    """The files a P3a result of this kind depends on (P1's, P2's imported ones, P3a's own)."""
    p1, p2, p3 = CODE_SETS[which]
    f = {n: x2c.XENC / n for n in p1}
    f.update({n: P2_CODE / n for n in p2})
    f.update({n: HERE / n for n in p3})
    return f


def code_sha(which="train"):
    return {n: sha256(p) for n, p in code_files(which).items() if p.is_file()}


def cgroup_used_gb():
    r, s = xc.cgroup_gb()
    return r + s


def admit(need_gb, line_gb=110.0, what="step", poll=30.0):
    """Wait until cgroup total_rss + total_shmem + need <= line (R21 / the user's 16:3x line: 110 GB)."""
    import time
    n = 0
    while True:
        used = cgroup_used_gb()
        if used + need_gb <= line_gb:
            log(f"{what}: memory admitted ({used:.1f} GB used + {need_gb:.0f} GB <= {line_gb:.0f})")
            return used
        if n % 10 == 0:
            log(f"{what}: waiting for memory ({used:.1f} GB used + {need_gb:.0f} GB > {line_gb:.0f})")
        n += 1
        time.sleep(poll)


class T1rMatcher:
    """A T1r model in x2_ranks' (model, norm, info) matcher slot (norm = the token / scalar standardisation; mnorm = the missed-peak
    tokens' standardisation)."""

    def __init__(self, model, mnorm):
        self.model, self.mnorm = model, mnorm


def t1data_for(D):
    import xenc_t1r as T1
    T = getattr(D, "_p3a_t1data", None)
    if T is None:
        dirs = {str(getattr(p, "_p3a_export_dir", "")) for p in D.parts}
        if len(dirs) != 1 or "" in dirs:
            raise SystemExit(f"T1Data: the FoldInputs of this D do not record one export directory ({dirs})")
        T = T1.T1Data(D, Path(dirs.pop()))
        D._p3a_t1data = T
    return T


class GpuBlock:
    """P1's GpuGate (the machine's convention: wait while /tmp/casmi_gpu_priority exists, hold /tmp/casmi_gpu.lock) around one GPU block;
    a no-op on the CPU. The cached CUDA blocks are returned to the driver after every block."""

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


def t1r_predict(m, norm, T, lists, device, block=None):
    """xenc_t1r.predict_rows of a T1rMatcher (eval mode, float32), inside one GPU block when one is given."""
    import xenc_t1r as T1
    fn = T1.predict_rows
    return fn(m.model, norm, m.mnorm, T, lists, device) if block is None else block.run(fn, m.model, norm, m.mnorm, T, lists, device)


class XTShim:
    """xenc_train with predict_rows dispatching T1rMatcher to xenc_t1r.predict_rows (everything else: xenc_train's own). T1Data is built
    on the CPU first; only the scoring runs inside the GPU block (when one is given)."""

    def __init__(self, XT, block=None):
        self._XT = XT
        self._block = block

    def __getattr__(self, name):
        return getattr(self._XT, name)

    def predict_rows(self, m, norm, D, lists, device, batch=256):
        if isinstance(m, T1rMatcher):
            return t1r_predict(m, norm, t1data_for(D), lists, device, self._block)
        return self._XT.predict_rows(m, norm, D, lists, device, batch)


class XFShim:
    """xenc_feats whose FoldInputs records the export directory it read (the object is the real xenc_feats.FoldInputs)."""

    def __init__(self, XF):
        self._XF = XF

    def __getattr__(self, name):
        return getattr(self._XF, name)

    def FoldInputs(self, k, export_dir, *a, **kw):
        p = self._XF.FoldInputs(k, export_dir, *a, **kw)
        p._p3a_export_dir = Path(export_dir)
        return p


def load_t1r(path, device):
    """(T1rMatcher, norm, checkpoint) of a P3a model.pt (xenc_t1r.load_model: eval mode)."""
    import xenc_t1r as T1
    model, norm, mnorm, ck = T1.load_model(path, device)
    return T1rMatcher(model, mnorm), norm, ck


def standin_t1r(kind, device, seed):
    """A T1r with the registered shape (d 96, 2 peak layers): output layer zero (e = 0, the trainer's own start) or random (fixed seed);
    alpha = 1; identity standardisation of tokens, scalars and missed-peak tokens."""
    import math
    import torch
    import xenc_feats as XF
    import xenc_t1r as T1
    torch.manual_seed(seed)
    m = T1.make_t1r(T1.HP["d"], T1.HP["peak_layers"], math.log(math.expm1(1.0)), T1.HP["dropout"]).to(device)
    if kind == "random":
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            m.out.weight.copy_(torch.randn(m.out.weight.shape, generator=g) * 0.5)
            m.out.bias.copy_(torch.randn(m.out.bias.shape, generator=g) * 0.5)
    m.eval()
    z = lambda n: torch.zeros(n, device=device)  # noqa: E731
    o = lambda n: torch.ones(n, device=device)   # noqa: E731
    return T1rMatcher(m, (z(T1.N_MISS_FEAT), o(T1.N_MISS_FEAT))), (z(XF.N_TOK), o(XF.N_TOK), z(XF.N_SC), o(XF.N_SC))
