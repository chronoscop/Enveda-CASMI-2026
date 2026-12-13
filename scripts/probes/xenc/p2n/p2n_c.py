"""XENC P2' (TUNE registration runs/probes/tune1206/registration.md appendix R23): shared paths, the one changed variable (the mask),
the FoldInputs wrapper every P2' path uses, its audit, the strict GPU gate, memory admission and code records.

P2' = P2 with ONE change: the S0r token's 23 spectrum-condition columns lose the instrument-family one-hot (condition_vector positions
12-17 = token columns 19-24) and the collision energy (positions 18-21 = token columns 25-28): ten columns, src/casmi/models/features.py
condition_vector (lines 112-144) and scripts/probes/xenc/xenc_feats.py TOKEN_NAMES (line 30; cond<j> = token column 7 + j).
Implementation (R23: "删列或恒置 0，二者等价，取其一写进代码记录"): CONSTANT ZERO. Every xenc_feats.FoldInputs built in a P2' process is
P2's object, unchanged, with X[:, 19:29] := 0 (float16) right after its constructor (MaskedFoldInputs; install_mask() rebinds
xenc_feats.FoldInputs, the one attribute every path reads at call time: x2_train.main / build_parts, x2_ranks.build_fold (lists and
placebo evidence), xenc_train.Data (the external re-ordering), so training, CV scoring, placebo scoring and the external re-ordering are
masked by the same code). Consequences, all registered by the same record (mask_record()):
  - the training standardisation sees constant-0 columns: xenc_feats.standardizer keeps (mean 0, sd 1) for them (binary / constant
    rule), so the standardised input is exactly 0 in training and scoring;
  - the network keeps P2's shape (59 token inputs): the stand-ins, x2_ranks, xenc_train.predict_rows and the checkpoints are P2's code;
    the input LayerNorm(59) still counts the ten zeros in its per-token mean and variance (a fixed function of the other 49 columns:
    no instrument / collision-energy information can enter, which is what R23 removes);
  - the 13 LP scalars, the per-peak evidence, the list context, alpha a_c are untouched (R23).
The 13 condition dimensions kept: adduct one-hot 11 (token 7-17), polarity (18), precursor / 1000 (29).
Audit (MaskAudit; every FoldInputs built in the process): before the mask, the number of non-zero values in each masked column (the
information removed) and a SHA256 of the other 49 columns (row chunks); after the mask, the same SHA256 (must be equal: the 49 columns are
P2's FoldInputs bit for bit) and max |X[:, 19:29]| (must be 0). write_audit() -> <dir>/mask_audit_<stamp>.json.
P2's code and records are read, never written: P2's inputs (p2/base, p2/base_cs, p2/w, p2/export, p2/export_sh, p2/ext_export) are
shared; every P2' output goes under runs/probes/xenc/p2n (OUT; XENC_P2N_OUT overrides it for tests).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
XENC = HERE.parent
P2_CODE = XENC / "p2"
for _p in (str(XENC), str(P2_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import x2c  # noqa: E402   (P2's shared paths; checks the P1 modules' registered bytes)

x2c.check_p1_files()
import xc  # noqa: E402

ROOT = x2c.ROOT
OUT = Path(os.environ.get("XENC_P2N_OUT", str(ROOT / "runs/probes/xenc/p2n")))
MODELS = OUT / "models"
LOGS = OUT / "logs"
BUILD = OUT / "build"
DRY = OUT / "dry"
READX = OUT / "read_x"
READ = OUT / "read"
EXT = OUT / "ext"                      # research-side external re-ordering of the 15 P2' matchers (rows_f<b>) + lists_f<b>
EXT_GATE = OUT / "ext_gate"            # E1-E3
EXT_LISTS_GATE = OUT / "ext_lists_gate"
EXT_READ = OUT / "ext_read"            # the external reading (read_x_ext.py, role-mapped by p2n_ext_read.py)
KAT = OUT / "kat"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_MARK = "## 附录 R23"
P2 = x2c.P2
FOLDS = x2c.FOLDS
sha256, read_json, write_json, log = x2c.sha256, x2c.read_json, x2c.write_json, x2c.log

# ---- the one variable
MASK_LO, MASK_HI = 19, 29                          # token columns 19..28
MASK_COLS = tuple(range(MASK_LO, MASK_HI))
MASK_VALUE = 0.0
MASK_COND_POSITIONS = tuple(range(12, 22))         # condition_vector positions 12..21
MASK_NAMES = tuple(f"cond{j}" for j in MASK_COND_POSITIONS)
MASK_MEANING = ("instrument family one-hot: timstof, orbitrap_ft, qtof, qqq, iontrap, other (cond12-17 = token 19-24); collision energy: "
                "count > 1, min / 100, max / 100, present (cond18-21 = token 25-28)")
# the registered bytes of P2's files P2' imports unchanged (R20 supplement 8)
P2_SHA = {"x2_train.py": "1554db41261ad8efd1e318f7720463b189a25141e7731156c2412d4bebbe6cdb",
          "x2_ranks.py": "b337d8d78a5aa60414590bced75e906c0ceaeb0feeb5729d43c276460da82a99",
          "read_x.py": "5fba6859321966c69bcb685121a8d173dcfb70dd5b03d4c78b4c75228cd81713",
          "build_x.py": "fdfe0d6a353dbe1c0886456590863e38edd2d59348c2ff19a464bac186bf6046",
          "x2_pins.py": "5015e34138ecfbbd2f9d72d99110f81221773f137b59ee0b56a9eb101977c382",
          "x2_placebo.py": "d9d11824eab5b8ca35cdb75ffba6c2afc2ac79dbf42ee4a02dac8ab63505df0f"}


def check_names():
    import xenc_feats as XF
    got = tuple(XF.TOKEN_NAMES[MASK_LO:MASK_HI])
    if got != MASK_NAMES or XF.N_TOK != 59:
        raise SystemExit(f"token layout: columns {MASK_LO}..{MASK_HI - 1} are {got}, not {MASK_NAMES}")
    return got


def check_p2_file(name):
    h = sha256(P2_CODE / name)
    if h != P2_SHA[name]:
        raise SystemExit(f"P2's {name} is {h}, not the registered {P2_SHA[name]} (R20 supplement 8)")
    return h


def mask_record():
    return {"rule": "TUNE R23: S0r token columns 19-28 (condition_vector 12-21) := constant 0 in every FoldInputs (training, CV scoring, "
                    "placebo scoring, external re-ordering); the other 49 token columns, the 13 LP scalars, alpha a_c unchanged",
            "implementation": "constant zero (not column deletion): xenc_feats.FoldInputs := p2n_c.MaskedFoldInputs (P2's constructor, then "
                              "X[:, 19:29] = 0 in float16); network shape 59 unchanged; standardisation keeps (0, 1) for the zero columns",
            "token_columns": list(MASK_COLS), "token_names": list(MASK_NAMES), "condition_vector_positions": list(MASK_COND_POSITIONS),
            "meaning": MASK_MEANING, "value": MASK_VALUE}


# ---- the wrapper and its audit
AUDIT = []
AUDIT_DIGESTS = os.environ.get("P2N_MASK_AUDIT", "full") == "full"
_CHUNK = 1 << 20


def _keep_digest(X):
    h = hashlib.sha256()
    for a in range(0, len(X), _CHUNK):
        blk = X[a:a + _CHUNK]
        h.update(blk[:, :MASK_LO].tobytes())
        h.update(blk[:, MASK_HI:].tobytes())
    return h.hexdigest()


def mask_tokens(p, source=None):
    """X[:, 19:29] := 0 on a built FoldInputs (no-op without tokens), with its audit record (appended to AUDIT and returned)."""
    import numpy as np
    rec = {"fold": getattr(p, "k", None), "source": source, "n_inst": int(getattr(p, "n_inst", 0)), "n_tok": int(getattr(p, "n_tok", 0)),
           "tokens_built": p.X is not None}
    if p.X is None:
        rec["pass"] = True
        AUDIT.append(rec)
        return rec
    X = p.X
    if X.dtype != np.float16 or X.ndim != 2 or X.shape[1] != 59:
        raise SystemExit(f"FoldInputs token matrix {X.dtype} {X.shape}: not P2's float16 [T, 59]")
    nz = [int(np.count_nonzero(X[:, j])) for j in MASK_COLS]
    pre = _keep_digest(X) if AUDIT_DIGESTS else None
    X[:, MASK_LO:MASK_HI] = np.float16(MASK_VALUE)
    post = _keep_digest(X) if AUDIT_DIGESTS else None
    mx = float(np.abs(X[:, MASK_LO:MASK_HI].astype(np.float32)).max()) if len(X) else 0.0
    rec.update({"nonzero_before_mask_per_column": dict(zip(MASK_NAMES, nz)), "max_abs_masked_after": mx,
                "keep49_sha256_before": pre, "keep49_sha256_after": post,
                "keep49_unchanged": (pre == post) if AUDIT_DIGESTS else None})
    rec["pass"] = bool(mx == 0.0 and (not AUDIT_DIGESTS or pre == post))
    p._p2n_masked = True
    AUDIT.append(rec)
    if not rec["pass"]:
        raise SystemExit(f"mask audit failed: {rec}")
    return rec


def install_mask():
    """xenc_feats.FoldInputs := MaskedFoldInputs (idempotent). Returns (masked class, P2's class)."""
    check_names()
    import xenc_feats as XF
    cur = XF.FoldInputs
    if getattr(cur, "_p2n_masked_class", False):
        return cur, cur._p2n_orig
    orig = cur

    class MaskedFoldInputs(orig):
        """P2's xenc_feats.FoldInputs, unchanged, then token columns 19-28 := 0 (TUNE R23)."""
        _p2n_masked_class = True
        _p2n_orig = orig

        def __init__(self, k, export_dir, *a, **kw):
            super().__init__(k, export_dir, *a, **kw)
            base = kw.get("base_dir", a[0] if len(a) > 0 else None)
            sub = kw.get("inst_subset", a[1] if len(a) > 1 else None)
            mask_tokens(self, {"export_dir": str(export_dir), "base_dir": None if base is None else str(base),
                               "inst_subset": None if sub is None else int(len(sub))})

    XF.FoldInputs = MaskedFoldInputs
    return MaskedFoldInputs, orig


def mask_installed():
    import xenc_feats as XF
    return bool(getattr(XF.FoldInputs, "_p2n_masked_class", False))


def audit_summary(records=None):
    recs = AUDIT if records is None else records
    built = [r for r in recs if r.get("tokens_built")]
    return {"foldinputs": len(recs), "with_tokens": len(built), "tokens": int(sum(r["n_tok"] for r in built)),
            "all_pass": bool(all(r.get("pass") for r in recs)),
            "keep49_unchanged_all": bool(all(r.get("keep49_unchanged") for r in built)) if AUDIT_DIGESTS else None,
            "max_abs_masked_after": max([r["max_abs_masked_after"] for r in built], default=0.0),
            "nonzero_before_mask_total": {n: int(sum(r["nonzero_before_mask_per_column"][n] for r in built)) for n in MASK_NAMES}}


def write_audit(out_dir, what):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    p = out_dir / f"mask_audit_{what}_{stamp}_{os.getpid()}.json"
    write_json(p, {"what": what, "pid": os.getpid(), "made_utc": stamp, "mask": mask_record(), "digests": AUDIT_DIGESTS,
                   "summary": audit_summary(), "records": AUDIT})
    return p


def audits_ok(out_dir, what):
    """Every mask audit of this kind in out_dir passed (and at least one exists with tokens)."""
    files = sorted(Path(out_dir).glob(f"mask_audit_{what}_*.json"))
    recs = [read_json(f) for f in files]
    ok = bool(recs) and all(r["summary"]["all_pass"] and r["summary"]["with_tokens"] > 0 and r["digests"] for r in recs)
    return ok, {f.name: {"sha256": sha256(f), "summary": r["summary"]} for f, r in zip(files, recs)}


# ---- the GPU (the machine's convention, no CPU fallback)
def install_gpu_gate(max_wait_min=None):
    """xenc_export.GpuGate := a gate that waits for /tmp/casmi_gpu.lock (flock, P1's GpuGate) up to P2N_GPU_WAIT_MIN minutes (default
    720) whatever the caller asks, and stops (SystemExit) instead of returning False: x2_train.main would otherwise train on the CPU."""
    import xenc_export
    base = getattr(xenc_export.GpuGate, "_p2n_base", xenc_export.GpuGate)
    wait = float(max_wait_min if max_wait_min is not None else os.environ.get("P2N_GPU_WAIT_MIN", "720"))

    class GpuGateStrict(base):
        _p2n_base = base

        def __init__(self, _ignored_max_wait_min=None):
            super().__init__(wait)

        def acquire(self):
            t0 = time.monotonic()
            ok = super().acquire()
            if not ok:
                raise SystemExit(f"GPU lock {xc.GPU_LOCK} not obtained within {wait:.0f} min: stopping (no CPU fallback)")
            if time.monotonic() - t0 > 5:
                log(f"GPU lock obtained after {time.monotonic() - t0:.0f} s")
            return True

    xenc_export.GpuGate = GpuGateStrict
    return GpuGateStrict


# ---- memory admission (R23: cgroup total_rss + total_shmem + the step's peak <= 110 GB)
def cgroup_used_gb():
    r, s = xc.cgroup_gb()
    return r + s


def admit(need_gb, line_gb=110.0, what="step", poll=30.0):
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


def disk_free_gb(path=ROOT):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


# ---- code records
CODE_SETS = {
    "train": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py", "xenc_export.py"), ("x2c.py", "x2_train.py"),
              ("p2n_c.py", "p2n_train.py")),
    "ranks": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py", "xenc_export.py"), ("x2c.py", "x2_train.py", "x2_ranks.py"),
              ("p2n_c.py", "p2n_ranks.py")),
    "read": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_pins.py"),
             ("x2c.py", "read_x.py", "x2_ranks.py", "build_x.py", "x2_train.py", "x2_pins.py", "x2_placebo.py"),
             ("p2n_c.py", "p2n_train.py", "p2n_ranks.py", "p2n_read.py")),
    "ext": (("xc.py", "xenc_feats.py", "xenc_train.py", "xenc_export.py"), ("x2c.py", "x2_train.py", "x2_ext_rerank.py"),
            ("p2n_c.py", "p2n_ext_rerank.py")),
}


def code_files(which):
    p1, p2, p2n = CODE_SETS[which]
    f = {n: XENC / n for n in p1}
    f.update({n: P2_CODE / n for n in p2})
    f.update({n: HERE / n for n in p2n})
    return f


def code_sha(which):
    return {n: sha256(p) for n, p in code_files(which).items() if p.is_file()}


def model_shas():
    out = {}
    for k in FOLDS:
        for s in range(3):
            p = MODELS / f"f{k}_s{s}" / "model.pt"
            out[f"f{k}_s{s}"] = sha256(p) if p.is_file() else None
    return out


def registration_has(*hashes):
    text = REG.read_text(encoding="utf-8")
    return {h: bool(h and h in text) for h in hashes}, REG_MARK in text


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def dumps(o):
    return json.dumps(o, indent=1, default=str)
