#!/usr/bin/env python
"""B-slot failure branch reader, scenario 1 ("甲", A = S_g5 59534261): TUNE-1206 registration runs/probes/tune1206/registration.md
appendix R18 with the main session's ruling R18-l (only 甲 is read; L5 = trust setting (1), middle setting; L4 = GuardSpec(-.02, -.02,
point)). Candidates S_g 59357310 (public .420) and S_g6' (bundle casmi-v3-s3t17c-nn-g6p, not submitted); default B' 59101065 (.435).

Statistics (R18-b; nothing re-implemented that a registered script provides):
  world model   world_g6.world (deploy5 69ebab6, 4f4ef869..., imported unchanged through r12_check.py f7eb687f...'s load_pinned): FINAL-
                REVIEW's monte_carlo, prior FR, 20,000 worlds, seed 1, cons ["A", "B"] + sorted nm_<name>; cold slot dpm_rowkey (lines),
                stored dpm (report). Delta E_m(X) = world(..., new = X, old = B', b = A)[m]["d"], m in {cv, ext, ext2} (lines), ext_ma /
                ext2_ma (report). The reader runs one more F.monte_carlo with the same parameters and tables (its world parameter array
                feeds Delta P); every statistic world() returns is recomputed from that run's matrices and must equal world()'s bit for bit.
  Delta P       mean_t Phi((mu_t + max(D_A, D_X)_t) / sd_t) - mean_t Phi((mu_t + max(D_A, D_B')_t) / sd_t), (mu, sd, _) =
                fr_common.gap_draws(worlds, h, default_rng(17)) (fr_common 2766ff98...); lines h in {H_shift, H_sel, agnostic} x m in {cv,
                ext}; H_mid report.
  J             (Delta E_cv + Delta E_ext) / 2 (ranking among candidates that pass).
  L5 (trust)    conjugate Gaussian: m_X, s_X = mean / SD (ddof 0) over the cv worlds of D_X - D_A; obs = public(X) - public(A); s_pub =
                per-molecule SD (ddof 1) of RR(X) - RR(A) on the 1,192 external molecules (line columns) / sqrt(124); tau = tau_B (X or A
                is B') else tau_1; mu_post = (m/tau^2 + obs/s_pub^2) / (1/tau^2 + 1/s_pub^2), v_post = 1 / (...); V = f(mu_post,
                sqrt(s_X^2 + v_post)), f(mu, s) = mu Phi(mu/s) + s phi(mu/s). Line: middle setting (tau_B, tau_1) = (.009, .004), V_X - V_B'
                >= 0, only for candidates with a public score (S_g at the reading; S_g6' after its score, through --decide).
Columns (R18-c): CV = one read_s6.Reader6 (4cb8bd99...) on runs/probes/sg6/s2/build with S_g5's tables: "S_g5", "Bp_P" (B'), "S_g",
  "S_g6" (S_g6'), "A_P" (known answers only). External (1,192 v2 + R2): S_g5 = ext_rr_g5.parquet rr_N_pk, S_g = rr_A_pk, B' = rr_B_pk;
  S_g6' (line) = clip(S_g5 + d12_6, 0, 1), d12_6 = [RR(S_g6') - RR(A')]_G6 - [RR(S_g5) - RR(A')]_G5x per molecule by r12_check.per_molecule
  (unchanged); A' consistency (G6 vs G5x, 1,353) <= max(36, 2 n') = 60. Report only: the bridge column (ext_rr_g6 rr_N_pk), S_g5's own
  run (ext_rr_g5 rr_cand), the run-noise twin S_g5r = clip(S_g5 + d12(S_g5's 4090 run vs G5x), 0, 1), MycoMSBase (161).
Order (R18-d): refusals -> pins, Reader6, per-molecule frames, built-in checks (N5, the runs rebuilt = their readings' tables, G5x
  verify) -> known answers K1-K7, K-tau (i)-(v), the line-column path (G5x -> 0; S_g5's 4090 run -> 31) -> the two formal dry runs in
  process (candidates := B'; candidates := A) -> O_EXCL marker runs/probes/bslot/read1/read.started -> the new quantities -> K4' and the
  invariance check -> read.json / read.md. A check failing after the marker writes read_stopped.json without any new quantity and no
  decision (B stays B'; the main session rules).

Modes:
  --scenario 1          the reading (once). Refused (exit 3, nothing written) when read1/read.json, read.md, read.started or
                        read_stopped.json exists; when the registration's frozen prefix (5,289 bytes, b287b1d4...) or its .sha256 file
                        disagree; when appendix R18 / R18-l is not in it or it lacks this file's SHA256; when kat/kat.json or the two dry
                        records (dry/b/out/read.json, dry/a/out/read.json) are missing, not passing, not this reader's, or their SHA256 is not
                        in the registration (R18-h supplement 1); when any pinned script or input differs; after 2026-12-11 12:00 AZ.
  --scenario 2          refused: R18-l item 4 (乙 is not read).
  --kat                 known answers only (K1-K7, K-tau, line-column path, built-ins) -> runs/probes/bslot/kat/kat.json, kat.md
  --dry b | a           a formal dry run on the real tables (everything before the marker, then the reading path with every candidate
                        := B' (b) or := A = S_g5 (a)) -> runs/probes/bslot/dry/<kind>/out/read.json, read.md
  --decide --reading F --state S [--out O]   R18-f / R18-g decision recomputed from read.json (pure: no world model, no data file);
                        S = {"now_utc": "...Z", "S_g6p": {"status": "unsubmitted" | "submitted" | "scored" | "ineligible", "public":
                        0.xxx, "strict_ok": true | false | null, "note": "..."}}.
Exit: 0 done; 1 a check after the marker failed (stopped); 3 refused; 4 a check before the marker failed (nothing read); 5 memory.
Resources: OMP / BLAS 4 threads, pyarrow 4, no GPU; admission total_rss + total_shmem + 10 GB <= 88 GB (cgroup v1), else wait.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-bslot/scripts/probes/bslot/read_bslot.py --scenario 1 2>&1 | tee -a runs/probes/bslot/logs/read1.log
"""
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtr  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/bslot"
READ1 = OUT / "read1"
READ_JSON, READ_MD, READ_STARTED, READ_STOPPED = (READ1 / "read.json", READ1 / "read.md", READ1 / "read.started",
                                                  READ1 / "read_stopped.json")
KAT_DIR = OUT / "kat"
DRY_DIR = OUT / "dry"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_SHA_FILE = ROOT / "runs/probes/tune1206/registration.sha256"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
REG_RETRIES, REG_WAIT_S = 3, 60
R18_MARKS = ("## 附录 R18", "### R18-l")

# ---- pinned scripts (absolute paths + sha256, as r12_g7.py)
D5 = Path("/root/wt-deploy5/scripts/probes/deploy5")
R12_PATH, R12_SHA = D5 / "r12_check.py", "f7eb687f1f9da51fba07e345a2de5e463b996f6fb2756ba7d09e446ada6fb06a"
WORLD_G6_SHA = "4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c"
EXT_READ_G6_SHA = "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa"
G5X_NOISE_SHA = "97b62f0389fac319f9f0ef7dabc4499c244fb29e7b8fdafe9b0d62f4652bd2e6"
READ_S6_SHA = "4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310"
FR_COMMON_SHA = "2766ff988978324013f2b84bf11785a57392cea6c573054986b03af1fc1a384a"
GUARDS_SHA = "a882bb4fcc342d0b68a86bc36d01e02814da317ccc3f135a4fc85cb8c97f7693"

# ---- pinned inputs (R18-b / c / d; design section 10)
EXT5, EXT6, G5X = ROOT / "runs/probes/deploy5/ext", ROOT / "runs/probes/deploy5/ext6", ROOT / "runs/probes/deploy5/ext_g5x"
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
S6_RUN = ROOT / "runs/probes/sg6/s2"
S6_BUILD, S6_READ, S6_GATES = S6_RUN / "build", S6_RUN / "read/read.json", S6_RUN / "gates/build_gates.json"
S5_BUILD = ROOT / "runs/probes/ffadd/s2/build"
REHEARSAL = ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json"
VALUE_MD = ROOT / "runs/probes/bpp/value.md"
FABLE_MD = ROOT / "runs/probes/next1208/fable_consult.md"
AN2_JSON = ROOT / "runs/probes/private_probes_1205/scratch/an2.json"
PRIOR_V1 = ROOT / "runs/probes/bslot/prior_v1.py"
RECOMPUTE = S6_RUN / "recompute/recompute.json"
INPUT_PINS = {
    EXT5 / "world_g5.json": "caace3a026a7a1f9bf34282d2da160cbac51cb7fa3e3baa493efb95486da13f1",
    EXT5 / "ext_rr_g5.parquet": "afe224a82d68e32d5f2345465c85a14fdbe2b454b569672b2d3577609b095480",
    EXT5 / "ext_rr_g5_myco.parquet": "67044d48a5232f4abe93b502a07e4c96bbbd17822bc3b14aaf1c27062391e988",
    EXT5 / "ext_read_g5.json": "ceb1acb7f16599bc6e1fca81d413c094a5ab295cbad8f0f79b7c7b40e7bb3d7c",
    SG_EXT / "ext_rr_gl.parquet": "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236",
    SG_EXT / "ext_rr_gl_myco.parquet": "fe09413d9690c98ac31246b733859c600494e1ddbaff75cb7c28191332db4ff5",
    S6_READ: "eef5b55e8d0fd57f2a342e50169a2c08871f1c5276f3938747b9de57616b1dfb",
    S6_GATES: "3244931850a8bb6da2714cbcf1b324e92b1a7a88c6ae1f8d4ebeb40617faa76c",
    EXT6 / "world_g6.json": "32118f20091ad32669635cf98434ad3fca041e66e69b3ad6050b3b6862dad316",
    EXT6 / "ext_read_g6.json": "aa1bbf9a8455d0f7889376a9415f7822beabe2c536812036c5cc4661b536298b",
    EXT6 / "ext_rr_g6.parquet": "62cdc6ebf31f1fecf8c6f2f31e2dfef5ba7815b2db919461411c618d530430ca",
    EXT6 / "ext_rr_g6_myco.parquet": "0695d5f2548904d9a6ddc97397ad97be23b9df965160e70f8a8e0457c71b505b",
    REHEARSAL: "7063095ecb3deac0742b3d01dbb6d31940564a38dbb8159eebf25df8646f3970",
    G5X / "g5x_record.json": "8863ba3b2cc95c4b13d36353dca9059e627e4f0225be3f3aa6e3800234018042",
    G5X / "g5x_noise.json": "20d32b6b72594af7a02e33a2398d596b2fdf5ae75d9da7afac7f4c6b5afccdc8",
    VALUE_MD: "165f071a916fe398e99650c50c869f77e059de65215194c2518f088123656d80",
    FABLE_MD: "9a4e44bee8963d4739848e26b7e53d9e29097aa0976e25dd450e75346c4ca16d",
    AN2_JSON: "7c093d2b7f8580e0595c2f1434884d803fb3e370e450573008a47a4dd8964e67",
    PRIOR_V1: "8b8f5afe40bedf9290b95a1eb5d07e3cd9f61d0cbedf83b4cc814ed2291eb048",
    RECOMPUTE: "f46f922d08045147d1dc8fd0a6221c3c2765a83d5f2ce990eed525d252620221",
}

# ---- registered constants
N_WORLDS = 20000
MODELS = ("cv", "ext", "ext2", "ext_ma", "ext2_ma")
COLDS = ("cold", "dpm")
LINE_COLD = "cold"
HYPS = ("H_shift", "H_mid", "H_sel", "agnostic")
LINE_HYPS = ("H_shift", "H_sel", "agnostic")
DP_MODELS = ("cv", "ext", "ext2")
LINE_DP_MODELS = ("cv", "ext")
TOL = 1e-12
TOL_K4 = 1e-15
N_EXT, N_PUB = 1192, 124
L1_MIN = 0.0003
COST_MARGIN = 0.0003
TIE = 1e-9
PUBLIC = {"S_g5": 0.438, "Bp": 0.435, "S_g": 0.420}
VETO_LINE, FLOOR = 0.418, 0.400
STRICT_BAND = (0.424, 0.426)
ID_CHECK_GAP = 0.04
TAU_SETTINGS = {"weak (.005/.003)": (0.005, 0.003), "mid (.009/.004)": (0.009, 0.004), "strong (.015/.005)": (0.015, 0.005)}
L5_SETTING = "mid (.009/.004)"
L4_SPEC = {"anp_seen_min": -0.02, "ax_min": -0.02, "stat": "point"}
TIE_ORDER = ("S_g5", "S_g6p", "S_g")
CANDS = ("S_g", "S_g6p")
LABEL = {"S_g": "S_g", "S_g6p": "S_g6′", "Bp": "B′", "S_g5": "S_g5"}
ARM = {"S_g": "S_g", "S_g6p": "S_g6"}          # Reader6 names
SUBMISSION = {"S_g": "59357310", "S_g5": "59534261", "Bp": "59101065"}
READ_START_DEADLINE_UTC = "2026-12-11T19:00:00Z"   # 12-11 12:00 AZ (R18-h)
S_G6P_SUBMIT_DEADLINE_UTC = "2026-12-13T15:00:00Z"  # 12-13 08:00 AZ (R18-g, R18-l item 7)
SE_CV_REGISTERED = {"S_g6p": {"S_g6′ − S_g5 (registration.md:443)": 0.0006, "with the seed floor (registration.md:493)": 0.0011},
                    "S_g": {"S_g5 − S_g (fable_consult.md:133)": 0.00068}}
A_PRIME_STAT_S5_4090 = 31            # R13 supplement 4 / r12_g8 --test s5: G5x vs S_g5's 4090 run
A_PRIME_MAX = 60                     # R18-c / R13 supplement 4: max(36, 2 n'), n' = 30
MEM_LINE_GB, MEM_RESERVE_GB = 88.0, 10.0
OWN_KEYS = ("d", "d_mc95", "mean_term", "mean_term_mc95", "rest", "d_q05", "d_q95", "E_new_Bp", "E_old_Bp")


# =====================================================================================================================================
# small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def az_now():
    return (datetime.now(timezone.utc) - timedelta(hours=7)).strftime("%m-%d %H:%M:%S AZ")


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_utc(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def log(msg):
    print(f"[{az_now()}] {msg}", flush=True)


class Refused(Exception):
    pass


class PreMarkerFail(Exception):
    pass


def refuse(msg):
    raise Refused(msg)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def clean(o):
    """JSON-safe copy (numpy scalars / arrays, tuples, non-finite floats as strings)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else str(v)
    if isinstance(o, Path):
        return str(o)
    return o


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256(path)


def write_json(path, obj):
    return write_atomic(path, json.dumps(clean(obj), indent=1, ensure_ascii=False))


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(o, (int, float, np.integer, np.floating)) and not isinstance(o, (bool, np.bool_)):
        yield path, float(o)


def compare_leaves(mine, theirs, tol=TOL, rename=None):
    """Every numeric leaf of `theirs` against `mine` (world_g6.compare's rule, with a tolerance argument)."""
    rename = rename or {}
    a = dict(leaves(mine))
    diffs, missing = [], []
    for p, v in leaves(theirs):
        q = p
        for old, new in rename.items():
            q = q.replace(old, new)
        if q not in a:
            missing.append(p)
        else:
            diffs.append(abs(a[q] - v))
    mx = max(diffs) if diffs else None
    return {"values": len(diffs), "missing": missing, "max_abs_diff": mx, "tolerance": tol,
            "pass": bool(diffs and not missing and mx <= tol)}


def exactly_equal(mine, theirs):
    a, b = dict(leaves(mine)), dict(leaves(theirs))
    same_keys = set(a) == set(b)
    diff = max((abs(a[k] - b[k]) for k in a if k in b), default=None)
    return {"values": len(a), "same_keys": same_keys, "max_abs_diff": diff, "pass": bool(same_keys and a and diff == 0.0)}


# ---- printed numbers ("到印出的位数")
def printed(s):
    """(value, tolerance) of a printed number: '−.0127' -> (-.0127, 5e-5); '5.7%' -> (.057, 5e-4); '**+.00193**' -> (.00193, 5e-6)."""
    t = str(s).strip().replace("*", "").replace("−", "-").replace("+", "").replace(" ", "")
    pct = t.endswith("%")
    if pct:
        t = t[:-1]
    val = float(t)
    dec = len(t.split(".")[1]) if "." in t else 0
    if pct:
        val, dec = val / 100.0, dec + 2
    return val, 0.5 * 10.0 ** (-dec)


def check_printed(value, s, slack=1e-12):
    want, tol = printed(s)
    return {"printed": s, "value": float(value), "diff": float(value) - want, "tolerance": tol,
            "pass": bool(abs(float(value) - want) <= tol + slack)}


# =====================================================================================================================================
# L5: the conjugate trust function (R18-b)
def f_opt(mu, s):
    """E[max(0, D)], D ~ N(mu, s^2); s = 0 -> max(mu, 0)."""
    mu, s = float(mu), float(s)
    if s <= 0.0:
        return max(mu, 0.0)
    z = mu / s
    return mu * float(ndtr(z)) + s * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def conj(m, s, obs, s_pub, tau):
    """Posterior of the hidden-test mean difference: prior N(m, tau^2), public obs ~ N(mu, s_pub^2); value V = f(mu_post, sqrt(s^2 +
    v_post)). s_pub = 0 -> mu_post = obs, v_post = 0; tau = 0 -> mu_post = m, v_post = 0."""
    m, s, obs, s_pub, tau = float(m), float(s), float(obs), float(s_pub), float(tau)
    if s_pub <= 0.0:
        mu, v = obs, 0.0
    elif tau <= 0.0:
        mu, v = m, 0.0
    else:
        prec = 1.0 / tau ** 2 + 1.0 / s_pub ** 2
        mu = (m / tau ** 2 + obs / s_pub ** 2) / prec
        v = 1.0 / prec
    sd = math.sqrt(s * s + v)
    return {"mu_post": mu, "v_post": v, "sd": sd, "V": f_opt(mu, sd)}


def trust_value(mom, s_pub, obs, tau_kind, setting):
    """V_X under one trust setting; without a public score: f(m, s) and f(m, sqrt(s^2 + tau^2)) (labelled no public)."""
    tB, t1 = TAU_SETTINGS[setting]
    tau = tB if tau_kind == "B" else t1
    if obs is None:
        return {"public": False, "tau": tau, "f(m,s)": f_opt(mom["m"], mom["s"]),
                "f(m,sqrt(s^2+tau^2))": f_opt(mom["m"], math.sqrt(mom["s"] ** 2 + tau ** 2)), "V": None}
    c = conj(mom["m"], mom["s"], obs, s_pub, tau)
    return {"public": True, "tau": tau, "obs": float(obs), "s_pub": float(s_pub), "m": float(mom["m"]), "s": float(mom["s"]), **c}


def l5_table(cand, bp, a_public, which="cv"):
    """V_X - V_B' under the three settings (cand / bp: {"moments": {model: {m, s}}, "s_pub", "public", "tau_kind"})."""
    out = {}
    for st in TAU_SETTINGS:
        vb = trust_value(bp["moments"][which], bp["s_pub"], bp["public"] - a_public, "B", st)
        obs = None if cand.get("public") is None else cand["public"] - a_public
        vx = trust_value(cand["moments"][which], cand["s_pub"], obs, cand["tau_kind"], st)
        out[st] = {"V_X": vx, "V_Bp": vb, "V_X - V_Bp": None if vx["V"] is None else vx["V"] - vb["V"]}
    return out


# =====================================================================================================================================
# world statistics (world_g6.world's block, verbatim formulas) and the candidate quantities
def world_stats(M, j, new, old, b):
    """world_g6.world's statistics of (new, b) vs (old, b) on one model matrix (same expressions, same rng(5) resampling)."""
    x, ya, yb = M[:, j[new]], M[:, j[old]], M[:, j[b]]
    d = np.maximum(x, yb) - np.maximum(ya, yb)
    mt = x - ya
    bidx = np.random.default_rng(5).integers(0, len(M), (200, len(M)))
    bm, bt = d[bidx].mean(axis=1), mt[bidx].mean(axis=1)
    return {"d": float(d.mean()), "d_mc95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
            "mean_term": float(mt.mean()), "mean_term_mc95": [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
            "rest": float(d.mean() - mt.mean()), "d_q05": float(np.quantile(d, .05)), "d_q95": float(np.quantile(d, .95)),
            "E_new_Bp": float(np.maximum(x, yb).mean()), "E_old_Bp": float(np.maximum(ya, yb).mean())}


def rename_b_is_a(w):
    """world() used with b = A: E_new_Bp / E_old_Bp are E[max(D_X, D_A)] / E[max(D_B', D_A)] (R18-d key names)."""
    if w is None:
        return None
    out = {k: v for k, v in w.items() if k not in ("E_new_Bp", "E_old_Bp")}
    out["E_max_A_X"], out["E_max_A_Bp"] = w["E_new_Bp"], w["E_old_Bp"]
    return out


def moments(a, x):
    """Second-slot moments of X against A on one model (pairs.py's columns; SD ddof 0)."""
    dx = x - a
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = float(np.corrcoef(a, x)[0, 1]) if np.std(x) > 0 and np.std(a) > 0 else float("nan")
    return {"m": float(dx.mean()), "s": float(dx.std()), "P_X_gt_A": float((dx > 0).mean()), "corr_A_X": corr,
            "E_D_X": float(x.mean()), "E_max_minus_E_A": float(np.maximum(a, x).mean() - a.mean())}


F_GAP = None     # set to fr_common.gap_draws wrapper at load time (tests may set a stand-in)


def delta_p(a, x, bp, g):
    """Delta P for one hypothesis: mean Phi((mu + max(a, x)) / sd) - mean Phi((mu + max(a, bp)) / sd) (pairs.py / medal_table)."""
    mu, sd = g
    new, base = np.maximum(a, x), np.maximum(a, bp)
    return float(ndtr((mu + new) / sd).mean() - ndtr((mu + base) / sd).mean())


# =====================================================================================================================================
# the decision (R18-f / R18-g; pure)
def _pick(names, J, zero_cost):
    best = max(J[n] for n in names)
    ties = [n for n in names if abs(J[n] - best) <= TIE]
    if len(ties) > 1:
        pool = [n for n in ties if n in zero_cost] or ties
        return min(pool, key=TIE_ORDER.index), ties
    return ties[0], ties


def _status(name, c, st, now):
    """(status, public, notes): S_g scored at .420; S_g6' from the state (default unsubmitted) or its public at the reading."""
    notes = []
    if c.get("public_at_reading") is not None:
        return "scored", float(c["public_at_reading"]), notes
    s = dict((st or {}).get(name) or {})
    status = s.get("status", "unsubmitted")
    if status not in ("unsubmitted", "submitted", "scored", "ineligible"):
        raise ValueError(f"{name}: unknown status {status!r}")
    if status == "unsubmitted" and now is not None and now >= parse_utc(S_G6P_SUBMIT_DEADLINE_UTC):
        notes.append("过了 12-13 08:00 AZ 的提交时限（R18-g）")
        status = "ineligible"
    if status == "scored" and s.get("public") is None:
        raise ValueError(f"{name}: status scored without a public score")
    if status == "ineligible" and s.get("note"):
        notes.append(str(s["note"]))
    return status, (None if s.get("public") is None else float(s["public"])), notes


def decide(di, state=None):
    """R18-f (甲) from the reading's decide_inputs and a state. Returns the choice, the action, the fallback if S_g6' turns ineligible,
    and the trace (P, zero-cost, to-submit, pending, excluded with reasons, L5 recomputed, cost margin, ties)."""
    state = state or {}
    now = parse_utc(state["now_utc"]) if state.get("now_utc") else None
    a_pub = float(di["A"]["public"])
    bp = di["B_prime"]
    J = {n: float(c["J"]) for n, c in di["candidates"].items() if c.get("J") is not None}
    P, zero, to_submit, pending, excluded, l5, flags = [], [], [], [], {}, {}, []
    for name, c in di["candidates"].items():
        lines = c["lines_L0_L4"]
        bad = [k for k, ok in lines.items() if not ok]
        if bad or name not in J:
            excluded[name] = "L0–L4 不全过（" + "、".join(bad or ["无 J"]) + "）"
            continue
        status, pub, notes = _status(name, c, state, now)
        if status == "ineligible":
            excluded[name] = "不合格：" + ("；".join(notes) or "状态 ineligible")
            continue
        if status == "unsubmitted":
            to_submit.append(name)
            P.append(name)
            continue
        if status == "submitted":
            pending.append(name)
            P.append(name)
            continue
        # scored: its own veto, then L5 (R18-a: S_g only needs public > .400; S_g6': R18-g rules 1-3)
        if name == "S_g6p" and pub <= VETO_LINE + 1e-9:
            excluded[name] = f"公榜 {pub:.3f} ≤ .418：否决（R18-g 第 1 条）"
            continue
        if name != "S_g6p" and pub <= FLOOR + 1e-9:
            excluded[name] = f"公榜 {pub:.3f} ≤ .400"
            continue
        if name == "S_g6p" and abs(pub - PUBLIC["S_g5"]) >= ID_CHECK_GAP - 1e-9:
            flags.append(f"S_g6′ 公榜 {pub:.3f} 与 .438 相差 ≥ .04：先核提交号、kernel 版本、数据集版本（R18-g 第 4 条）")
        cand = {"moments": c["l5_moments"], "s_pub": c["s_pub"], "public": pub, "tau_kind": c["tau_kind"]}
        t = l5_table(cand, {"moments": bp["l5_moments"], "s_pub": bp["s_pub"], "public": bp["public"], "tau_kind": "B"}, a_pub)
        d = t[L5_SETTING]["V_X - V_Bp"]
        l5[name] = {"public": pub, "setting": L5_SETTING, "V_X - V_Bp": d, "pass": bool(d >= 0), "all settings": t}
        if d < 0:
            excluded[name] = f"L5 否决（中间档 V_X − V_B′ = {d:+.6f} < 0）"
            continue
        if name == "S_g6p" and STRICT_BAND[0] - 1e-9 <= pub <= STRICT_BAND[1] + 1e-9:
            sok = (state.get(name) or {}).get("strict_ok")
            if sok is False:
                excluded[name] = "公榜在 .424–.426，strict 判别报错或赶不上 12-13 17:00：不换（R18-g 第 2 条）"
                continue
            if sok is None:
                flags.append(f"S_g6′ 公榜 {pub:.3f} 在 .424–.426：先不换，等 strict 判别提交评分成功（R18-g 第 2 条）")
                pending.append(name)
                P.append(name)
                continue
        zero.append(name)
        P.append(name)
    trace = {"P": list(P), "zero_cost": list(zero), "to_submit": list(to_submit), "pending": list(pending), "excluded": excluded,
             "J": J, "L5": l5, "flags": flags}

    def choose(pool):
        if not pool:
            return "B′", {"rule": "P 空 → B′"}
        X, ties = _pick(pool, J, zero)
        info = {"X_star": X, "ties": ties}
        if X in to_submit:
            Zs = [n for n in pool if n in zero]
            Z = _pick(Zs, J, zero)[0] if Zs else None
            ref = J[Z] if Z else 0.0
            ok = J[X] >= ref + COST_MARGIN
            info["cost_margin"] = {"Z": Z, "J_X": J[X], "J_ref": ref, "margin": COST_MARGIN, "pass": bool(ok)}
            if not ok:
                return (Z or "B′"), info
        return X, info

    choice, info = choose(P)
    fallback, finfo = choose([n for n in P if n != "S_g6p" and n in zero])
    if choice == "B′":
        action, kind = "B 维持 B′ 59101065（不换勾）", "default"
    elif choice in to_submit:
        action, kind = ("提交 S_g6′（冒烟过后用 -v <冒烟版本>，最晚 12-13 08:00 AZ），出分后按 R18-g 判、用 --decide 重算；"
                        f"不合格时回退 = {LABEL.get(fallback, fallback)}"), "to_submit"
    elif choice in pending:
        action, kind = (f"等 {LABEL.get(choice, choice)} 出分（或 strict 判别评分成功），之后用 --decide 重算；先不换勾；"
                        f"不合格时回退 = {LABEL.get(fallback, fallback)}"), "pending"
    else:
        action, kind = f"换勾：B := {LABEL.get(choice, choice)}（在 12-12 18:00 至 12-13 12:00 AZ 的合并换勾窗做；R18-i）", "zero_cost"
    return {"choice": LABEL.get(choice, choice), "choice_key": choice if choice != "B′" else "Bp", "choice_kind": kind, "action": action,
            "switch_allowed_now": kind in ("zero_cost", "default"),
            "fallback_if_S_g6p_ineligible": LABEL.get(fallback, fallback), "trace": {**trace, "choose": info, "fallback_choose": finfo},
            "state_used": state}


# =====================================================================================================================================
# loading (pinned modules), inputs, admission
def load_module(path, want, name):
    p = Path(path)
    got = sha256(p) if p.is_file() else None
    if got != want:
        refuse(f"{p}: SHA256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def mem_used_gb():
    st = {}
    with open("/sys/fs/cgroup/memory/memory.stat") as f:
        for line in f:
            k, v = line.split()
            st[k] = int(v)
    return (st["total_rss"] + st["total_shmem"]) / 1e9


def admit(max_wait_min):
    t0 = time.time()
    while True:
        used = mem_used_gb()
        if used + MEM_RESERVE_GB <= MEM_LINE_GB:
            log(f"memory admission: rss + shmem {used:.1f} GB + {MEM_RESERVE_GB:.0f} GB <= {MEM_LINE_GB:.0f} GB")
            return {"rss_plus_shmem_gb": round(used, 2), "reserve_gb": MEM_RESERVE_GB, "line_gb": MEM_LINE_GB,
                    "waited_s": round(time.time() - t0, 1)}
        if time.time() - t0 > max_wait_min * 60:
            print(f"memory never admitted within {max_wait_min} min (rss + shmem {used:.1f} GB)", file=sys.stderr, flush=True)
            sys.exit(5)
        log(f"memory: rss + shmem {used:.1f} GB + {MEM_RESERVE_GB:.0f} GB > {MEM_LINE_GB:.0f} GB; waiting 60 s")
        time.sleep(60)


def registration_state(me, need_me, retries=REG_RETRIES, wait=REG_WAIT_S):
    for i in range(retries + 1):
        rec = {"file": str(REG), "frozen_prefix_sha256": prefix_sha256(REG), "file_sha256": sha256(REG)}
        rec["sha256_file_first_field"] = (REG_SHA_FILE.read_text().split() or [None])[0] if REG_SHA_FILE.is_file() else None
        rec["prefix_ok"] = rec["frozen_prefix_sha256"] == REG_PREFIX_SHA
        rec["sha_file_ok"] = rec["file_sha256"] == rec["sha256_file_first_field"]
        if (rec["prefix_ok"] and rec["sha_file_ok"]) or i == retries:
            break
        time.sleep(wait)
    text = REG.read_text(encoding="utf-8")
    rec["looks"] = i + 1
    rec["appendix_R18_and_R18_l"] = all(m in text for m in R18_MARKS)
    rec["reader_sha256"] = me
    rec["reader_registered"] = me in text
    problems = [k for k in ("prefix_ok", "sha_file_ok", "appendix_R18_and_R18_l") if not rec[k]]
    if need_me and not rec["reader_registered"]:
        problems.append("reader_registered (R18-h supplement 1)")
    rec["pass"] = not problems
    if problems:
        refuse("the TUNE registration: " + "; ".join(problems))
    return rec, text


def pinned_inputs():
    got = {str(p): (sha256(p) if p.is_file() else None) for p in INPUT_PINS}
    bad = [f"{p} ({str(got[str(p)])[:12]} != {want[:12]})" for p, want in INPUT_PINS.items() if got[str(p)] != want]
    if bad:
        refuse("pinned inputs differ: " + "; ".join(bad))
    return got


def formal_record_checks(me, reg_text):
    """R18-h supplement 1: the known-answer record and the two formal dry runs exist, pass, are this reader's, and are registered."""
    out, probs = {}, []
    for tag, p in (("kat", KAT_DIR / "kat.json"), ("dry b", DRY_DIR / "b/out/read.json"), ("dry a", DRY_DIR / "a/out/read.json")):
        rec = {"file": str(p), "exists": p.is_file()}
        if p.is_file():
            j = json.loads(p.read_text(encoding="utf-8"))
            rec.update({"sha256": sha256(p), "reader_sha256_equal": j.get("reader_sha256") == me, "pass": j.get("pass") is True,
                        "mode": j.get("mode")})
            rec["registered"] = rec["sha256"] in reg_text
            want_mode = "kat" if tag == "kat" else f"dry-{tag[-1]}"
            rec["mode_ok"] = rec["mode"] == want_mode
            for k in ("reader_sha256_equal", "pass", "registered", "mode_ok"):
                if not rec[k]:
                    probs.append(f"{tag}: {k}")
        else:
            probs.append(f"{tag}: missing")
        out[tag] = rec
    if probs:
        refuse("supplement-1 records: " + "; ".join(probs))
    return out


class Ctx:
    pass


def load_all(mode, reg_text):
    """Pinned modules, inputs, Reader6, per-molecule frames and every column (nothing statistical about a B candidate here)."""
    C = Ctx()
    C.mode = mode
    C.reg_text = reg_text
    C.R12 = load_module(R12_PATH, R12_SHA, "bslot_r12_check")
    C.EX6, C.W6, C.GX = C.R12.load_pinned("ext_read_g6.py"), C.R12.load_pinned("world_g6.py"), C.R12.load_pinned("g5x_noise.py")
    if C.R12.SCRIPT_PINS["world_g6.py"] != WORLD_G6_SHA or C.R12.SCRIPT_PINS["ext_read_g6.py"] != EXT_READ_G6_SHA \
            or C.R12.SCRIPT_PINS["g5x_noise.py"] != G5X_NOISE_SHA or C.W6.READ_S6_SHA != READ_S6_SHA:
        refuse("r12_check's / world_g6's pins are not R18's")
    log("read_s6 (pinned, through world_g6.load_read_s6)")
    C.RS = C.W6.load_read_s6()
    C.F, C.Wm = C.RS.F, C.RS.W
    fr_sha, g_sha = sha256(C.F.__file__), sha256(C.F.G.__file__)
    if fr_sha != FR_COMMON_SHA or g_sha != GUARDS_SHA:
        refuse(f"fr_common {fr_sha[:12]} / guards {g_sha[:12]} are not 2766ff98 / a882bb4f")
    global F_GAP
    F_GAP = (lambda worlds, h: C.F.gap_draws(worlds, h, np.random.default_rng(17))[:2])
    C.scripts = {"r12_check.py": {"path": str(R12_PATH), "sha256": R12_SHA}, "world_g6.py": WORLD_G6_SHA, "ext_read_g6.py": EXT_READ_G6_SHA,
                 "g5x_noise.py": G5X_NOISE_SHA, "read_s6.py": {"path": str(C.W6.READ_S6), "sha256": READ_S6_SHA},
                 "fr_common.py": {"path": C.F.__file__, "sha256": fr_sha}, "guards.py": {"path": C.F.G.__file__, "sha256": g_sha}}
    C.inputs = pinned_inputs()
    C.inputs_r12 = C.R12.pinned_inputs()            # r12_check's own pins (S_g5's readings, S_g's archive, the noise record)
    s5checks, C.e5read, C.w5, C.r5 = C.R12.s5_readings()
    log("G5x: g5x_noise.verify (formal)")
    C.g5x = C.R12.g5x_reference(C.GX, G5X, True)
    C.g5x["records_in_registration"] = C.R12.g5x_registered(C.g5x, C.reg_text)
    if max(36, 2 * int(C.g5x["n_prime"])) != A_PRIME_MAX:
        refuse(f"G5x n' {C.g5x['n_prime']} gives a threshold other than {A_PRIME_MAX}")
    C.pre = {"S_g5 readings": s5checks, "G5x": C.g5x}
    # CV inputs: S_g6's reading, its build tables, S_g5's tables, the archives (world_g6.cv_inputs_ok, real)
    cvin, C.stored6 = C.W6.cv_inputs_ok(C.RS, S6_READ, S6_BUILD, S5_BUILD, real=True, reg_text=C.reg_text)
    if not cvin["pass"]:
        refuse(f"S_g6's CV reading / tables (world_g6.cv_inputs_ok): {json.dumps(clean(cvin))[:1500]}")
    C.pre["cv_inputs"] = cvin
    t = time.time()
    log(f"Reader6 on {S6_BUILD} (S_g5 tables {S5_BUILD})")
    C.R = C.RS.Reader6(str(S5_BUILD), Path(S6_BUILD))
    log(f"Reader6 ready ({time.time() - t:.0f} s; peak RSS {peak_rss_gb():.1f} GB)")
    C.cv = {nm: (C.R.RR[nm], C.R.ST[nm]) for nm in ("S_g5", "Bp_P", "S_g", "S_g6", "A_P")}
    return C


def per_molecule_frames(C):
    """r12_check.per_molecule (unchanged): G6 vs G5x (S_g6''s line), the built-in rebuilds, and the line-column path's known runs."""
    R12, EX6 = C.R12, C.EX6
    C.lab, C.stored = R12.labels(EX6)
    C.sg, C.sgm = R12.table(SG_EXT / "ext_rr_gl.parquet"), R12.table(SG_EXT / "ext_rr_gl_myco.parquet")
    C.e5, C.e5m = R12.table(EXT5 / "ext_rr_g5.parquet"), R12.table(EXT5 / "ext_rr_g5_myco.parquet")
    fr = {}
    for tag, (cr, cn, rr_, rn) in {"G6 vs G5x": (EXT6, "G6", G5X, "G5"), "S_g5 4090 vs G5x": (EXT5, "G5", G5X, "G5"),
                                   "S_g5 4090 vs 4090": (EXT5, "G5", EXT5, "G5"), "G5x vs G5x": (G5X, "G5", G5X, "G5")}.items():
        t = time.time()
        fr[tag] = R12.per_molecule(EX6, cr, cn, C.lab, rr_, rn)
        log(f"per molecule {tag}: {time.time() - t:.0f} s")
    C.frames = fr
    frame, acmp = fr["G6 vs G5x"]
    main, myco = frame[frame.batch != "myco"].copy(), frame[frame.batch == "myco"].copy()
    if len(main) != N_EXT or set(main.index) != set(C.stored.index) or len(myco) != EX6.MYCO_N:
        raise PreMarkerFail(f"{len(main)} v2 / R2 molecules ({len(myco)} MycoMSBase): not the stored 1,192 (161)")
    main = main.join(C.stored[["set", "subset", "high"]])
    sg, e5 = C.sg, C.e5
    main["sg_d"], myco["sg_d"] = sg.d.reindex(main.index).to_numpy(np.float64), C.sgm.d.reindex(myco.index).to_numpy(np.float64)
    main["d6"], myco["d6"] = main.term_cand - main.sg_d, myco.term_cand - myco.sg_d
    main["sg_ext"] = sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["g5_ext"] = e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["sgA_ext"] = e5.rr_A_pk.reindex(main.index).to_numpy(np.float64)
    main["bp_ext"] = e5.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    main["g5_direct"] = e5.rr_cand.reindex(main.index).to_numpy(np.float64)
    main["ap_ext"] = sg.rr_A_pk.reindex(main.index).to_numpy(np.float64)
    main["new_ext"] = np.clip(main.g5_ext.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)
    main["bridge_ext"] = np.clip(main.sg_ext.to_numpy() + main.d6.to_numpy(), 0.0, 1.0)
    f5, _ = fr["S_g5 4090 vs G5x"]
    main["twin_d12"] = f5.d12.reindex(main.index).to_numpy(np.float64)
    main["twin_ext"] = np.clip(main.g5_ext.to_numpy() + main.twin_d12.to_numpy(), 0.0, 1.0)
    cols = ["sg_d", "sg_ext", "g5_ext", "sgA_ext", "bp_ext", "g5_direct", "ap_ext", "new_ext", "bridge_ext", "twin_ext"]
    if main[cols].isna().any().any() or myco[["sg_d"]].isna().any().any():
        raise PreMarkerFail("missing values in the external reading tables")
    C.main, C.myco, C.acmp6 = main, myco, acmp
    C.ext_index = main.index
    return main


def col(C, name):
    return pd.Series(C.main[name].to_numpy(np.float64), index=C.ext_index)


def builtin_checks(C):
    """Global checks before any known answer (R18-c): N5, the per-molecule rebuilds = the readings' tables, rows aligned."""
    R12, EX6, W6, main, myco = C.R12, C.EX6, C.W6, C.main, C.myco
    b = {}
    b["N5: ext_rr_g5 rr_A_pk = ext_rr_gl rr_N_pk, rr_B_pk equal, the same 1,192 (world_g6.n5_check)"] = W6.n5_check(EXT5 / "ext_rr_g5.parquet")
    b["ext_rr_g6: S_g and B' columns = S_g's archive (world_g6.n5_check)"] = W6.n5_check(EXT6 / "ext_rr_g6.parquet")
    e6t = W6.ext_table(EXT6 / "ext_rr_g6.parquet")
    b["ext_rr_g6: rr_N_pk = clip(rr_A_pk + d6, 0, 1) (world_g6.n_consistency)"] = W6.n_consistency(e6t)
    f4, _ = C.frames["S_g5 4090 vs 4090"]
    main4, myco4 = f4[f4.batch != "myco"].copy(), f4[f4.batch == "myco"].copy()
    inc_pairs = (("rank_g5", "rank_cand"), ("rank_A5", "rank_A"), ("rank_S5", "rank_C"), ("arm_5", "arm"))
    b["S_g5 run (4090) = ext_rr_g5.parquet"] = R12.match(main4, C.e5, inc_pairs, "ext_rr_g5")
    b["S_g5 run (4090) = ext_rr_g5_myco.parquet"] = R12.match(myco4, C.e5m, inc_pairs, "ext_rr_g5_myco")
    main4 = main4.join(C.stored[["set", "subset", "high"]])
    g_54 = R12.groups(main4, "arm_5", "source_5", EX6.SOURCES, EX6.BATCHES)
    b["term (S_g5 - A')_4090: group means = ext_read_g5.json"] = R12.term_check(main4, myco4, "term_g5", C.e5read["pairs"][R12.PAIR5_TERM], g_54)
    g_c = R12.groups(main, "arm_c", "source_c", EX6.SOURCES, EX6.BATCHES)
    den = {g: [int(g_c[g].sum()), n] for g, n in EX6.DENOM.items() if g in g_c}
    b["denominators (ext_read_g6.DENOM)"] = {"counts": den, "pass": all(v[0] == v[1] for v in den.values())}
    e6read = json.loads((EXT6 / "ext_read_g6.json").read_text())
    b.update(R12.s6_reading_checks(main, myco, EXT6, "", e6read, EX6, g_c, "S_g6′ run G6"))
    n = len(C.R.q)
    rows = {nm: bool(len(v[0]) == n and len(v[1]) == n and np.isfinite(v[0]).all()) for nm, v in C.cv.items()}
    b["CV columns: one Reader6, 93,348 rows each, finite RR"] = {"rows": n, "per column": rows, "pass": bool(n == 93348 and all(rows.values()))}
    ext_ok = {c: bool(np.isfinite(main[c]).all() and (main[c] >= 0).all() and (main[c] <= 1).all())
              for c in ("g5_ext", "sgA_ext", "bp_ext", "new_ext", "bridge_ext", "twin_ext", "ap_ext")}
    b["external columns: 1,192, in [0, 1]"] = {"per column": ext_ok, "pass": bool(len(main) == N_EXT and all(ext_ok.values()))}
    b["the S_g line column = S_g's archive (ext_rr_g5 rr_A_pk = ext_rr_gl rr_N_pk per molecule)"] = {
        "pass": bool(np.array_equal(main.sgA_ext.to_numpy(), main.sg_ext.to_numpy()))}
    out = {k: v for k, v in b.items()}
    out["failed"] = [k for k, v in b.items() if not v.get("pass")]
    out["pass"] = not out["failed"]
    return out


# =====================================================================================================================================
# Monte Carlo runs
def own_mc(C, cold, tables, fold_mask=None):
    """F.monte_carlo with world_g6.world's data set-up (Data(reps=10), cold -> dpm_rowkey weights from Reader6's bins, the same aliases
    and cons); fold_mask: every view mask intersected (report: folds 1-4 only)."""
    F, Wm = C.F, C.Wm
    data = F.Data(reps=10, guards=False)
    if cold == "cold":
        data.stick.weights["dpm"] = Wm.weights(data, "dpm_rowkey", C.R.bins)
    names = sorted(tables)
    alias = {nm: f"nm_{nm}" for nm in names}
    for nm in names:
        rr_, st_, ex = tables[nm]
        data.add(alias[nm], cv_rr=rr_, strict_rr=np.where(data.P, st_, np.nan), ext_rr=ex)
    if fold_mask is not None:
        data.stick.masks = {k: v & fold_mask for k, v in data.stick.masks.items()}
    cons = ["A", "B"] + [alias[nm] for nm in names]
    worlds, mods = F.monte_carlo(data, "FR", n=N_WORLDS, seed=1, cons=cons)
    del data
    return worlds, {m: (list(cl), M) for m, (cl, M) in mods.items()}


def jmap(cl):
    return {c: i for i, c in enumerate(cl)}


def fingerprint(entry):
    rr_, st_, ex = entry
    h = hashlib.sha256(np.ascontiguousarray(rr_, np.float64).tobytes())
    h.update(np.ascontiguousarray(st_, np.float64).tobytes())
    if ex is not None:
        s = ex.sort_index()
        h.update("|".join(map(str, s.index)).encode())
        h.update(np.ascontiguousarray(s.to_numpy(np.float64)).tobytes())
    else:
        h.update(b"no-ext")
    return h.hexdigest()


# =====================================================================================================================================
# known answers (before the marker)
VALUE_HEADER = "| 模型 | E[max] | E D_A | E D_B′ | P(B′ > S_g5) | B′ 的对冲值 E[max] − E D_A |"
FABLE_HEADER = ("| 第二槽 | 模型 | X − S_g5 均值 | 世界间 SD | P(X > S_g5) | E[max] − E[S_g5] | 对 (S_g5, B′) 的 ΔE[max] | "
                "Δ拿牌 P（H-shift / H-sel / 不可知） |")
FABLE_ROWS = {61: ("Bp_P", ("cv", "ext", "ext2")), 62: ("S_g6", ("cv",)), 63: ("S_g", ("cv",)), 64: ("S_g", ("ext",)),
              65: ("S_g", ("ext2",)), 66: ("A_P", ("cv", "ext"))}
FABLE_FIRST = {61: "B′（现行）", 62: "**S_g6′**", 63: "**S_g**", 64: "S_g", 65: "S_g", 66: "A′_P"}
PRIOR_V1_LINES = ('cands = {"B\'": (-0.0127, 0.0082, 0.152, 0.435 - 0.438, "B"), "S_g": (-0.0038, 0.0052, 0.113, 0.420 - 0.438, "1"),',
                  '"S_g6\'": (0.00088, 0.0037, 0.077, None, "1")}')
PRIOR_V1_INPUTS = {"Bp": (-0.0127, 0.0082, 0.152, 0.435 - 0.438, "B"), "S_g": (-0.0038, 0.0052, 0.113, 0.420 - 0.438, "1"),
                   "S_g6p": (0.00088, 0.0037, 0.077, None, "1")}
# design.md section 8.4 (= prior_v1.py's printed trust-settings lines): value of B', S_g, S_g6' and X - B'
PRIOR_V1_TABLE = {"weak (.005/.003)": {"Bp": ".00051", "S_g": ".00068", "S_g6p": ".00237", "S_g-Bp": "+.00017", "S_g6p-Bp": "+.00187"},
                  "mid (.009/.004)": {"Bp": ".00116", "S_g": ".00065", "S_g6p": ".00264", "S_g-Bp": "−.00051", "S_g6p-Bp": "+.00148"},
                  "strong (.015/.005)": {"Bp": ".00231", "S_g": ".00062", "S_g6p": ".00295", "S_g-Bp": "−.00169", "S_g6p-Bp": "+.00064"}}


def table_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def k_tau():
    """K-tau (i)-(v): the conjugate function's identities and its two printed references."""
    out = {}
    vecs = [(m, s, sp, obs) for (m, s, sp, obs, _) in PRIOR_V1_INPUTS.values() if obs is not None]
    vecs += [(0.00088, 0.0037, 0.077, -0.004), (0.0099, 0.0073, 0.0111 * math.sqrt(124), -0.015)]
    i_d, ii_d, iii_d = [], [], []
    for m, s, sdm, obs in vecs:
        sp = sdm / math.sqrt(N_PUB)
        for tau in (0.003, 0.004, 0.005, 0.009, 0.015):
            i_d.append(abs(conj(m, s, obs, sp, 1e-9)["V"] - f_opt(m, s)))
            ii_d.append(abs(conj(m, s, m, sp, tau)["mu_post"] - m))
            iii_d.append(abs(conj(m, s, obs, 1e9, tau)["V"] - f_opt(m, math.sqrt(s * s + tau * tau))))
    out["(i) tau = 1e-9: V = f(m, s)"] = {"cases": len(i_d), "max_abs_diff": max(i_d), "tolerance": 1e-12, "pass": max(i_d) <= 1e-12}
    out["(ii) obs = m: mu_post = m"] = {"cases": len(ii_d), "max_abs_diff": max(ii_d), "tolerance": 1e-15, "pass": max(ii_d) <= 1e-15}
    out["(iii) s_pub = 1e9: V = f(m, sqrt(s^2 + tau^2))"] = {"cases": len(iii_d), "max_abs_diff": max(iii_d), "tolerance": 1e-12,
                                                            "pass": max(iii_d) <= 1e-12}
    # (iv) an2.json "blend": m0 x tau0, s_pub .0111, s_priv .0073, obs -.015
    blend = json.loads(AN2_JSON.read_text())["blend"]
    rows, ok = [], True
    for r in blend:
        c = conj(r["prior mean"], 0.0073, -0.015, 0.0111, r["tau0"])
        mine = {"posterior mean S_g-B'": c["mu_post"], "sd private D": c["sd"], "P(B' better on private)": float(ndtr(-c["mu_post"] / c["sd"])),
                "OV(B'|S_g)": f_opt(-c["mu_post"], c["sd"]), "OV(S_g|B')": c["V"]}
        cells = {k: check_printed(mine[k], (f"{r[k]:.3f}" if k.startswith("P(") else f"{r[k]:.5f}")) for k in mine}
        ok &= all(v["pass"] for v in cells.values())
        rows.append({"prior mean": r["prior mean"], "tau0": r["tau0"], "cells": cells})
    out["(iv) an2.json blend (10 rows)"] = {"rows": rows, "n_rows": len(rows), "pass": bool(ok and len(rows) == 10)}
    # (v) design 8.4 from v1's inputs (prior_v1.py lines 25-26 carry these inputs verbatim)
    src = PRIOR_V1.read_text()
    inputs_in_file = all(s in src for s in PRIOR_V1_LINES)
    cells, ok = {}, inputs_in_file
    for st, want in PRIOR_V1_TABLE.items():
        tB, t1 = TAU_SETTINGS[st]
        v = {}
        for nm, (m, sw, sdm, obs, kind) in PRIOR_V1_INPUTS.items():
            tau = tB if kind == "B" else t1
            v[nm] = (f_opt(m, math.sqrt(sw * sw + tau * tau)) if obs is None else conj(m, sw, obs, sdm / math.sqrt(N_PUB), tau)["V"])
        got = {"Bp": v["Bp"], "S_g": v["S_g"], "S_g6p": v["S_g6p"], "S_g-Bp": v["S_g"] - v["Bp"], "S_g6p-Bp": v["S_g6p"] - v["Bp"]}
        cells[st] = {k: check_printed(got[k], want[k]) for k in want}
        ok &= all(c["pass"] for c in cells[st].values())
    out["(v) design 8.4 from prior_v1.py's inputs"] = {"inputs_verbatim_in_prior_v1.py": inputs_in_file, "cells": cells, "pass": bool(ok)}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def known_answers(C):
    """K1-K7, K-tau, the line-column path (R18-d), all before the marker; also builds MC_pre (no S_g6' external column)."""
    W6, R, RS = C.W6, C.R, C.RS
    ka = {}
    cv = C.cv
    # K1: (S_g5, B') vs (S_g, B') with the line columns = world_g5.json, every model, both cold slots
    t1 = {"S_g5": (*cv["S_g5"], col(C, "g5_ext")), "S_g": (*cv["S_g"], col(C, "sgA_ext")), "Bp_P": (*cv["Bp_P"], col(C, "bp_ext"))}
    k1 = {}
    for cold in COLDS:
        log(f"K1 ({cold}): (S_g5, B') vs (S_g, B') against world_g5.json")
        got = W6.world(RS, R, cold, t1, "S_g5", "S_g", "Bp_P", N_WORLDS, with_ext=True)
        k1[cold] = compare_leaves(got, C.w5[cold])
    k1["pass"] = all(k1[c]["pass"] for c in COLDS)
    ka["K1 world_g5.json"] = k1
    # K2: line 6 of S_g6''s CV reading (world_g6.cv_reproduction, unchanged)
    log("K2: (S_g6', B') vs (S_g, B') cv against the S_g6 reading's line 6 (world_g6.cv_reproduction)")
    _, k2 = W6.cv_reproduction(RS, R, {k: cv[k] for k in ("S_g6", "S_g", "Bp_P")}, C.stored6, N_WORLDS)
    ka["K2 read.json world (line 6)"] = k2
    # K3: (S_g6', B') vs (S_g, B') with the bridge column = world_g6.json
    e6 = W6.ext_table(EXT6 / "ext_rr_g6.parquet")
    w6 = json.loads((EXT6 / "world_g6.json").read_text())
    t3 = {"S_g6": (*cv["S_g6"], e6.rr_N_pk), "S_g": (*cv["S_g"], e6.rr_A_pk), "Bp_P": (*cv["Bp_P"], e6.rr_B_pk)}
    k3 = {}
    for cold in COLDS:
        log(f"K3 ({cold}): (S_g6', B') vs (S_g, B') with the bridge column against world_g6.json")
        got = W6.world(RS, R, cold, t3, "S_g6", "S_g", "Bp_P", N_WORLDS, with_ext=True)
        k3[cold] = compare_leaves(got, w6[cold])
    k3["pass"] = all(k3[c]["pass"] for c in COLDS)
    ka["K3 world_g6.json"] = k3
    # K4: d12_6 mean and molecule-bootstrap SE = the rehearsal record's combined_input; A' statistic = its integer
    reh = json.loads(REHEARSAL.read_text())
    d = C.main.d12.to_numpy(np.float64)
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    se = float(np.std(d[idx].mean(axis=1), ddof=1))
    nf = C.EX6.noise_floor_measure(C.acmp6)
    ci = reh["combined_input"]
    stat_reh = reh["a_prime_consistency"]["measure"]["a_answer_rank_differ"]
    C.a_prime_stat = int(nf["a_answer_rank_differ"])
    ka["K4 rehearsal combined_input / A' statistic"] = {
        "d_ext_diff": abs(float(d.mean()) - ci["d_ext"]), "se_ext_diff": abs(se - ci["se_ext"]), "tolerance": TOL_K4,
        "n": int(len(d)), "a_prime_statistic": C.a_prime_stat, "a_prime_statistic_record": stat_reh,
        "record_script_sha256 (c5f6f472..., numbers only)": reh.get("script_sha256"),
        "pass": bool(abs(float(d.mean()) - ci["d_ext"]) <= TOL_K4 and abs(se - ci["se_ext"]) <= TOL_K4 and C.a_prime_stat == stat_reh
                     and len(d) == ci["n"])}
    # MC_pre (cold and dpm): S_g5, B', S_g (line ext), A'_P (ext = ext_rr_gl rr_A_pk), S_g6 (cv only)
    C.tables_pre = {"S_g5": (*cv["S_g5"], col(C, "g5_ext")), "Bp_P": (*cv["Bp_P"], col(C, "bp_ext")), "S_g": (*cv["S_g"], col(C, "sgA_ext")),
                    "A_P": (*cv["A_P"], col(C, "ap_ext")), "S_g6": (*cv["S_g6"], None)}
    C.mc_pre = {}
    for cold in COLDS:
        log(f"MC_pre ({cold}): S_g5, B', S_g, A'_P with external columns; S_g6' cv only")
        C.mc_pre[cold] = own_mc(C, cold, C.tables_pre)
    worlds, mods = C.mc_pre[LINE_COLD]
    G = {h: F_GAP(worlds, h) for h in HYPS}
    # K5: value.md lines 22-26
    vl = VALUE_MD.read_text(encoding="utf-8").split("\n")
    k5 = {"header_verbatim": vl[21].strip() == VALUE_HEADER}
    ok = k5["header_verbatim"]
    for ln, model in ((24, "cv"), (25, "ext"), (26, "ext2")):
        cells = table_cells(vl[ln - 1])
        cl, M = mods[model]
        j = jmap(cl)
        a, bp = M[:, j["nm_S_g5"]], M[:, j["nm_Bp_P"]]
        mine = {"E[max]": np.maximum(a, bp).mean(), "E D_A": a.mean(), "E D_B'": bp.mean(), "P(B' > S_g5)": (bp > a).mean(),
                "hedge": np.maximum(a, bp).mean() - a.mean()}
        row = {k: check_printed(v, cells[i + 1]) for i, (k, v) in enumerate(mine.items())}
        row["model_cell_ok"] = cells[0] == model
        ok &= row["model_cell_ok"] and all(v["pass"] for k, v in row.items() if isinstance(v, dict))
        k5[model] = row
    k5["pass"] = bool(ok)
    ka["K5 value.md (S_g5, B')"] = k5
    C.k5_hedge = {m: float(np.maximum(mods[m][1][:, jmap(mods[m][0])["nm_S_g5"]], mods[m][1][:, jmap(mods[m][0])["nm_Bp_P"]]).mean()
                           - mods[m][1][:, jmap(mods[m][0])["nm_S_g5"]].mean()) for m in ("cv", "ext", "ext2")}
    C.k5_cells = {m: table_cells(vl[ln - 1])[5] for ln, m in ((24, "cv"), (25, "ext"), (26, "ext2"))}
    # K6: fable_consult.md lines 59-66
    fl = FABLE_MD.read_text(encoding="utf-8").split("\n")
    k6 = {"header_verbatim": fl[58].strip() == FABLE_HEADER}
    ok = k6["header_verbatim"]
    for ln, (nm, models) in FABLE_ROWS.items():
        cells = table_cells(fl[ln - 1])
        first_ok = cells[0].startswith(FABLE_FIRST[ln]) and [m.strip() for m in cells[1].split("/")] == list(models)
        row = {"first_cells_ok": first_ok}
        ok &= first_ok
        for k_m, model in enumerate(models):
            cl, M = mods[model]
            j = jmap(cl)
            a, bp, x = M[:, j["nm_S_g5"]], M[:, j["nm_Bp_P"]], M[:, j[f"nm_{nm}"]]
            mo = moments(a, x)
            dE = float(np.maximum(a, x).mean() - np.maximum(a, bp).mean())
            dps = [delta_p(a, x, bp, G[h]) for h in LINE_HYPS]

            def cell(i):
                parts = [p.strip() for p in cells[i].split("/")]
                return parts[k_m] if len(parts) == len(models) else (parts[0] if len(parts) == 1 else None)
            got = {"mean": (mo["m"], cell(2)), "world SD": (mo["s"], cell(3)), "P(X > S_g5)": (mo["P_X_gt_A"], cell(4)),
                   "E[max] - E[S_g5]": (mo["E_max_minus_E_A"], cell(5)), "dE vs (S_g5, B')": (dE, cell(6))}
            res = {}
            for k, (v, s) in got.items():
                if s in (None, "—"):
                    res[k] = {"value": v, "printed": s, "checked": False}
                elif s == "0":
                    res[k] = {"value": v, "printed": s, "pass": bool(v == 0.0)}
                else:
                    res[k] = check_printed(v, s)
            dcell = cells[7]
            if dcell == "0":
                res["dP (H_shift / H_sel / agnostic)"] = {"values": dps, "pass": bool(all(v == 0.0 for v in dps))}
            elif dcell.startswith("≈"):
                res["dP (H_shift / H_sel / agnostic)"] = {"values": dps, "printed": dcell, "checked": False,
                                                          "note": "'≈ 0' carries no printed digits: reported, not checked"}
            else:
                parts = [p.strip() for p in dcell.split("/")]
                res["dP (H_shift / H_sel / agnostic)"] = {h: check_printed(v, p) for h, v, p in zip(LINE_HYPS, dps, parts)}
                res["dP (H_shift / H_sel / agnostic)"]["pass"] = all(v["pass"] for v in res["dP (H_shift / H_sel / agnostic)"].values()
                                                                     if isinstance(v, dict))
            ok &= all(v.get("pass", True) for v in res.values())
            row[model] = res
        k6[f"line {ln} {nm}"] = row
    k6["pass"] = bool(ok)
    ka["K6 fable_consult.md second-slot table"] = k6
    # K7 (report): (S_g6', B') vs (S_g5, B') cv against recompute.json (an independent implementation)
    rc = json.loads(RECOMPUTE.read_text())["results"]["world"]
    k7 = {}
    for cold in COLDS:
        cl, M = C.mc_pre[cold][1]["cv"]
        w = world_stats(M, jmap(cl), "nm_S_g6", "nm_S_g5", "nm_Bp_P")
        ref = rc[cold]["(S_g6, B') vs (S_g5, B') (report; R12-2 cv part)"]
        k7[cold] = {"d": w["d"], "recompute_d": ref["d"], "diff": w["d"] - ref["d"], "3 x d_mc_se": 3 * ref["d_mc_se"],
                    "within_3_mc_se": bool(abs(w["d"] - ref["d"]) <= 3 * ref["d_mc_se"])}
    k7["report_only"] = True
    ka["K7 recompute.json (report)"] = k7
    # K-tau
    ka["K-tau"] = k_tau()
    # the line-column path
    fg, ag = C.frames["G5x vs G5x"]
    mg = fg[fg.batch != "myco"]
    dg = mg.d12.to_numpy(np.float64)
    idx = np.random.default_rng(0).integers(0, len(dg), (2000, len(dg)))
    se0 = float(np.std(dg[idx].mean(axis=1), ddof=1))
    st0 = int(C.EX6.noise_floor_measure(ag)["a_answer_rank_differ"])
    ka["line path: candidate run := G5x"] = {"every d12 exactly 0 (1,353)": bool((fg.d12 == 0).all()), "A' statistic": st0, "se_ext": se0,
                                             "pass": bool((fg.d12 == 0).all() and st0 == 0 and se0 == 0.0)}
    f5, a5 = C.frames["S_g5 4090 vs G5x"]
    f44, _ = C.frames["S_g5 4090 vs 4090"]
    want = f44.term_g5.reindex(f5.index) - f5.term_g5
    st5 = int(C.EX6.noise_floor_measure(a5)["a_answer_rank_differ"])
    n_a = int((f5.rank_A5 != f44.rank_A5.reindex(f5.index)).sum())
    ka["line path: candidate run := S_g5's 4090 run"] = {
        "per molecule d12 = term_4090 - term_G5x exactly": bool(np.array_equal(f5.d12.to_numpy(), want.to_numpy())),
        "A' statistic": st5, "registered": A_PRIME_STAT_S5_4090, "A' answer ranks differing (G5x vs 4090)": n_a,
        "pass": bool(np.array_equal(f5.d12.to_numpy(), want.to_numpy()) and st5 == A_PRIME_STAT_S5_4090 and n_a == st5)}
    gating = [k for k in ka if not k.startswith("K7")]
    ka["failed"] = [k for k in gating if not ka[k].get("pass")]
    ka["pass"] = not ka["failed"]
    return ka


# =====================================================================================================================================
# the reading path (formal and dry)
def candidate_specs(C, kind):
    """Candidate columns: formal = their own; dry b = every candidate := B' (columns, public, tau type); dry a = := A (S_g5)."""
    cv = C.cv
    own = {"S_g": {"cv": cv["S_g"], "ext": "sgA_ext", "public": PUBLIC["S_g"], "tau_kind": "1", "bridge": None, "myco": "sg"},
           "S_g6p": {"cv": cv["S_g6"], "ext": "new_ext", "public": None, "tau_kind": "1", "bridge": "bridge_ext", "myco": "d12_6"}}
    if kind == "formal":
        return own
    if kind == "b":
        sub = {"cv": cv["Bp_P"], "ext": "bp_ext", "public": PUBLIC["Bp"], "tau_kind": "B", "bridge": "bp_ext", "myco": None}
    else:
        sub = {"cv": cv["S_g5"], "ext": "g5_ext", "public": PUBLIC["S_g5"], "tau_kind": "1", "bridge": "g5_ext", "myco": "zero"}
    return {n: dict(sub) for n in CANDS}


def build_tables(C, specs):
    cv = C.cv
    t = {"S_g5": (*cv["S_g5"], col(C, "g5_ext")), "Bp_P": (*cv["Bp_P"], col(C, "bp_ext")), "A_P": (*cv["A_P"], col(C, "ap_ext")),
         "S_g5r": (*cv["S_g5"], col(C, "twin_ext")), "S_g5dir": (*cv["S_g5"], col(C, "g5_direct"))}
    for n in CANDS:
        s = specs[n]
        t[ARM[n]] = (*s["cv"], col(C, s["ext"]))
    s = specs["S_g6p"]
    t["S_g6br"] = (*s["cv"], col(C, s["bridge"] or s["ext"]))
    return t


def guards_block(C, specs):
    """L4 (GuardSpec(-.02, -.02, point)) and the default GuardSpec() (report) of each candidate against B', plus the CV panels X - B'."""
    F = C.F
    G = F.G
    data = F.Data(reps=10, guards=True)
    names = {"Bp_P": C.cv["Bp_P"], **{ARM[n]: specs[n]["cv"] for n in CANDS}}
    for nm, (rr_, st_) in names.items():
        data.add(f"nm_{nm}", cv_rr=rr_, strict_rr=np.where(data.P, st_, np.nan))
    spec_l4 = G.GuardSpec(**L4_SPEC)
    out = {}
    st = data.stick
    for n in CANDS:
        x = f"nm_{ARM[n]}"
        v = F.guard_verdict(data, x, "nm_Bp_P", spec_l4)
        vd = F.guard_verdict(data, x, "nm_Bp_P", G.GuardSpec())
        panels = {}
        for view in ("A_np", "A_x", "B timsTOF NP", "timsTOF panel"):
            (px, bx), (pb, bb) = st.mean(data.rr[x], view, "raw"), st.mean(data.rr["nm_Bp_P"], view, "raw")
            panels[view] = {"X - B'": F.tri(px - pb, bx - bb), "n": int(st.masks[view].sum())}
        out[n] = {"L4 (GuardSpec(-.02, -.02, point))": v, "default GuardSpec() (report)": vd, "panels X - B' (raw; n)": panels,
                  "A_np source": v["A_np^seen"]["source"], "A_np n": int(st.masks["A_np"].sum()), "A_x n": int(st.masks["A_x"].sum())}
    del data
    return out


def reading_core(C, kind):
    """Every candidate quantity (R18-b / e / j) for kind formal / b / a. world() per candidate and cold slot, one own monte_carlo per cold
    slot on the same tables (its matrices give every statistic; world()'s are recomputed from them bit for bit)."""
    W6, RS, R = C.W6, C.RS, C.R
    specs = candidate_specs(C, kind)
    tables = build_tables(C, specs)
    fp = {k: fingerprint(v) for k, v in tables.items()}
    world_out, own, own_eq, mc = {}, {}, {}, {}
    for cold in COLDS:
        log(f"[{kind}] own monte_carlo ({cold})")
        mc[cold] = own_mc(C, cold, tables)
        for n in CANDS:
            log(f"[{kind}] world() ({cold}): ({LABEL[n]}, A) vs (B', A)")
            w = W6.world(RS, R, cold, tables, ARM[n], "Bp_P", "S_g5", N_WORLDS, with_ext=True)
            world_out[(n, cold)] = w
            o = {m: world_stats(mc[cold][1][m][1], jmap(mc[cold][1][m][0]), f"nm_{ARM[n]}", "nm_Bp_P", "nm_S_g5") for m in MODELS}
            own[(n, cold)] = o
            own_eq[f"{n} {cold}"] = {m: exactly_equal(o[m], w[m]) for m in MODELS}
    own_ok = all(v["pass"] for d in own_eq.values() for v in d.values())
    worlds = mc[LINE_COLD][0]
    G = {h: F_GAP(worlds, h) for h in HYPS}
    Gd = {h: F_GAP(mc["dpm"][0], h) for h in HYPS}
    cands = {}
    a_ext = C.main.g5_ext.to_numpy(np.float64)
    bp_ext = C.main.bp_ext.to_numpy(np.float64)
    bp_mom = {}
    for m in MODELS:
        cl, M = mc[LINE_COLD][1][m]
        j = jmap(cl)
        bp_mom[m] = moments(M[:, j["nm_S_g5"]], M[:, j["nm_Bp_P"]])
    bp_block = {"moments": bp_mom, "s_pub": float(np.std(bp_ext - a_ext, ddof=1) / math.sqrt(N_PUB)), "public": PUBLIC["Bp"], "tau_kind": "B"}
    for n in CANDS:
        s = specs[n]
        dE = {cold: {m: rename_b_is_a(world_out[(n, cold)][m]) for m in MODELS} for cold in COLDS}
        mom, dP, dPd = {}, {}, {}
        for m in MODELS:
            cl, M = mc[LINE_COLD][1][m]
            j = jmap(cl)
            a, bp, x = M[:, j["nm_S_g5"]], M[:, j["nm_Bp_P"]], M[:, j[f"nm_{ARM[n]}"]]
            mom[m] = moments(a, x)
            if m in DP_MODELS:
                dP[m] = {h: delta_p(a, x, bp, G[h]) for h in HYPS}
                cld, Md = mc["dpm"][1][m]
                jd = jmap(cld)
                dPd[m] = {h: delta_p(Md[:, jd["nm_S_g5"]], Md[:, jd[f"nm_{ARM[n]}"]], Md[:, jd["nm_Bp_P"]], Gd[h]) for h in HYPS}
        x_ext = C.main[s["ext"]].to_numpy(np.float64)
        dx = x_ext - a_ext
        idx = np.random.default_rng(0).integers(0, len(dx), (2000, len(dx)))
        se_mean_ext = float(np.std(dx[idx].mean(axis=1), ddof=1))
        cand = {"moments": mom, "s_pub": float(np.std(dx, ddof=1) / math.sqrt(N_PUB)), "public": s["public"], "tau_kind": s["tau_kind"]}
        l5_cv = l5_table(cand, bp_block, PUBLIC["S_g5"], "cv")
        l5_ext = l5_table(cand, bp_block, PUBLIC["S_g5"], "ext")
        line = dE[LINE_COLD]
        J = 0.5 * (line["cv"]["d"] + line["ext"]["d"])
        se_cv = {k: mom["cv"]["P_X_gt_A"] * v for k, v in SE_CV_REGISTERED[n].items()} if kind == "formal" else "无（空跑）"
        cands[n] = {"label": LABEL[n], "columns": {"cv": f"Reader6 {ARM[n] if kind == 'formal' else ('Bp_P' if kind == 'b' else 'S_g5')}",
                                                   "ext": s["ext"], "public": s["public"], "tau_kind": s["tau_kind"]},
                    "dE": dE, "J": J, "moments_line_cold": mom, "dP_line_cold": dP, "dP_dpm (report)": dPd,
                    "L5_inputs": {"s_pub": cand["s_pub"], "public": s["public"], "tau_kind": s["tau_kind"],
                                  "moments_cv": {k: mom["cv"][k] for k in ("m", "s")}, "moments_ext": {k: mom["ext"][k] for k in ("m", "s")}},
                    "L5_cv": l5_cv, "L5_ext (report)": l5_ext,
                    "approx_sampling_SE (report)": {"ext": {"SE(mean term)": se_mean_ext, "P(X > A) ext": mom["ext"]["P_X_gt_A"],
                                                            "approx SE": mom["ext"]["P_X_gt_A"] * se_mean_ext},
                                                    "cv": se_cv}}
    # report-only variants: bridge column, run-noise twin, S_g5's own run, folds 1-4
    rep = {}
    rep["bridge column S_g6′ (ext_rr_g6 rr_N_pk) vs B′"] = {
        c: {m: rename_b_is_a(world_stats(mc[c][1][m][1], jmap(mc[c][1][m][0]), "nm_S_g6br", "nm_Bp_P", "nm_S_g5")) for m in MODELS}
        for c in COLDS}
    rep["run-noise twin S_g5r = clip(S_g5 + d12(4090 vs G5x)) vs B′"] = {
        m: rename_b_is_a(world_stats(mc[LINE_COLD][1][m][1], jmap(mc[LINE_COLD][1][m][0]), "nm_S_g5r", "nm_Bp_P", "nm_S_g5")) for m in MODELS}
    rep["S_g5's own run (ext_rr_g5 rr_cand) - line column: ext-world mean of D"] = {
        m: moments(mc[LINE_COLD][1][m][1][:, jmap(mc[LINE_COLD][1][m][0])["nm_S_g5"]],
                   mc[LINE_COLD][1][m][1][:, jmap(mc[LINE_COLD][1][m][0])["nm_S_g5dir"]])["m"] for m in MODELS if m != "cv"}
    log(f"[{kind}] own monte_carlo (cold, folds 1-4 only; report)")
    w14, m14 = own_mc(C, LINE_COLD, tables, fold_mask=(R.fold != 0))
    rep["cv world on folds 1-4 only (masks intersected; report)"] = {
        n: rename_b_is_a(world_stats(m14["cv"][1], jmap(m14["cv"][0]), f"nm_{ARM[n]}", "nm_Bp_P", "nm_S_g5")) for n in CANDS}
    myco = {}
    for n in CANDS:
        tag = specs[n]["myco"]
        if tag is None:
            myco[n] = "B′ 无 MycoMSBase 列：不报"
            continue
        if tag == "zero":
            d = np.zeros(len(C.myco))
        elif tag == "d12_6":
            d = C.myco.d12.to_numpy(np.float64)
        else:
            d = -C.e5m.d.reindex(C.myco.index).to_numpy(np.float64)
        myco[n] = {"X − S_g5 on MycoMSBase": C.EX6.boot(d), "definition": {"d12_6": "d12_6 (A′ difference vs G5x)", "zero": "X := A",
                                                                          "sg": "−(S_g5 − same-run S_g) = −ext_rr_g5_myco d"}[tag]}
    rep["MycoMSBase (161; B′ has no column there)"] = myco
    guards = guards_block(C, specs)
    # lines
    for n in CANDS:
        c = cands[n]
        line = c["dE"][LINE_COLD]
        L = {}
        if n == "S_g6p":
            a_ok = (kind != "formal") or (C.a_prime_stat <= A_PRIME_MAX)
            l0 = {"columns complete": True, "known answers (global K1-K6, K-tau; own K2-K4)": True,
                  "A' consistency (G6 vs G5x) <= 60": {"statistic": C.a_prime_stat, "threshold": A_PRIME_MAX, "pass": bool(a_ok)}}
        else:
            l0 = {"columns complete": True, "known answers (global K1-K6, K-tau; own K1, K6)": True,
                  "A' consistency": "不适用（S_g 的线列是 4090 存档的直接列，没有 d12 构造）"}
        L["L0"] = {"detail": l0, "pass": all(v if isinstance(v, bool) else v.get("pass", True) for v in l0.values() if not isinstance(v, str))}
        L["L1"] = {"dE_cv": line["cv"]["d"], "dE_ext": line["ext"]["d"], "line": L1_MIN,
                   "pass": bool(line["cv"]["d"] >= L1_MIN and line["ext"]["d"] >= L1_MIN)}
        L["L2"] = {"dE_ext2": line["ext2"]["d"], "pass": bool(line["ext2"]["d"] >= 0)}
        cells = {f"{h} {m}": c["dP_line_cold"][m][h] for h in LINE_HYPS for m in LINE_DP_MODELS}
        L["L3"] = {"cells": cells, "pass": bool(all(v >= 0 for v in cells.values()))}
        g = guards[n]["L4 (GuardSpec(-.02, -.02, point))"]
        L["L4"] = {"A_np (source)": g["A_np^seen"]["source"], "A_np value": g["A_np^seen"]["value"], "A_x value": g["A_x"]["value"],
                   "threshold": -0.02, "pass": bool(g["ok"])}
        l5 = c["L5_cv"][L5_SETTING]
        if c["L5_inputs"]["public"] is None:
            L["L5"] = {"status": "未判（无公榜；出分后由 --decide 按补记的公榜算）", "pass": None}
        else:
            L["L5"] = {"setting": L5_SETTING, "V_X - V_Bp": l5["V_X - V_Bp"], "pass": bool(l5["V_X - V_Bp"] >= 0)}
        c["lines"] = L
        c["passes_L0_L4"] = all(L[k]["pass"] for k in ("L0", "L1", "L2", "L3", "L4"))
        c["passes_lines"] = c["passes_L0_L4"] and L["L5"]["pass"] is not False
        c["guards"] = guards[n]
    di = {"A": {"name": "S_g5", "public": PUBLIC["S_g5"]},
          "B_prime": {"public": PUBLIC["Bp"], "s_pub": bp_block["s_pub"], "l5_moments": {"cv": {k: bp_mom["cv"][k] for k in ("m", "s")},
                                                                                         "ext": {k: bp_mom["ext"][k] for k in ("m", "s")}}},
          "candidates": {n: {"J": cands[n]["J"], "lines_L0_L4": {k: bool(cands[n]["lines"][k]["pass"]) for k in ("L0", "L1", "L2", "L3", "L4")},
                             "public_at_reading": cands[n]["L5_inputs"]["public"], "tau_kind": cands[n]["L5_inputs"]["tau_kind"],
                             "s_pub": cands[n]["L5_inputs"]["s_pub"],
                             "l5_moments": {"cv": cands[n]["L5_inputs"]["moments_cv"], "ext": cands[n]["L5_inputs"]["moments_ext"]}}
                         for n in CANDS},
          "constants": {"L1": L1_MIN, "cost_margin": COST_MARGIN, "tie": TIE, "veto": VETO_LINE, "floor": FLOOR, "strict_band": STRICT_BAND,
                        "tau_settings": TAU_SETTINGS, "L5_setting": L5_SETTING, "S_g6p_submit_deadline_utc": S_G6P_SUBMIT_DEADLINE_UTC}}
    return {"kind": kind, "tables_fingerprint": fp, "own_mc_equals_world": {"per": own_eq, "pass": own_ok}, "candidates": cands,
            "B_prime": bp_block, "report_only": rep, "decide_inputs": di, "_mc": mc, "_world14": w14, "_tables": tables}


def dry_expectations(C, core, kind):
    """Dry b: every Delta E / Delta P / J / V_X - V_B' / guard difference exactly 0, decision B'. Dry a: Delta E_m = -(E[max(D_A, D_B')] -
    E[D_A]) (K5's hedge, negated; and at K5's printed digits), Delta P <= 0, decision B'."""
    chk = {}
    cands = core["candidates"]
    dec = decide(core["decide_inputs"], {})
    if kind == "b":
        z = {}
        for n in CANDS:
            c = cands[n]
            vals = [v for cold in COLDS for m in MODELS for k, v in leaves(c["dE"][cold][m]) if not k.startswith("/E_max")]
            vals += [v for _, v in leaves(c["dP_line_cold"])] + [v for _, v in leaves(c["dP_dpm (report)"])] + [c["J"]]
            vals += [t["V_X - V_Bp"] for t in c["L5_cv"].values()] + [t["V_X - V_Bp"] for t in c["L5_ext (report)"].values()]
            g = c["guards"]["panels X - B' (raw; n)"]
            vals += [x for p in g.values() for x in p["X - B'"]]
            z[n] = {"values": len(vals), "nonzero": int(sum(v != 0.0 for v in vals)), "pass": bool(all(v == 0.0 for v in vals))}
        chk["every dE, dP, J, V_X - V_Bp, guard difference exactly 0"] = {"per candidate": z, "pass": all(v["pass"] for v in z.values())}
    else:
        z = {}
        for n in CANDS:
            c = cands[n]
            per = {}
            for m in ("cv", "ext", "ext2"):
                d = c["dE"][LINE_COLD][m]["d"]
                per[m] = {"dE": d, "minus hedge (MC_pre)": -C.k5_hedge[m], "diff": d + C.k5_hedge[m],
                          "K5 printed (negated)": check_printed(-d, C.k5_cells[m])}
                per[m]["pass"] = bool(abs(d + C.k5_hedge[m]) <= TOL and per[m]["K5 printed (negated)"]["pass"])
            dps = [v for _, v in leaves(c["dP_line_cold"])] + [v for _, v in leaves(c["dP_dpm (report)"])]
            z[n] = {"dE = -hedge": per, "dP all <= 0": bool(all(v <= 0 for v in dps)),
                    "pass": bool(all(v["pass"] for v in per.values()) and all(v <= 0 for v in dps))}
        chk["dE_m = -(E[max(D_A, D_B')] - E[D_A]), dP <= 0"] = {"per candidate": z, "pass": all(v["pass"] for v in z.values())}
    chk["own monte_carlo = world() bit for bit"] = {"pass": core["own_mc_equals_world"]["pass"]}
    chk["decision B′"] = {"choice": dec["choice"], "pass": dec["choice"] == "B′"}
    chk["pass"] = all(v["pass"] for v in chk.values() if isinstance(v, dict))
    return chk, dec


def invariance(C, core):
    """Columns whose inputs are unchanged give the same matrices with and without the new external columns (every model, both cold
    slots; worlds equal)."""
    fp_pre = {k: fingerprint(v) for k, v in C.tables_pre.items()}
    fp_post = core["tables_fingerprint"]
    same = sorted(k for k in fp_pre if k in fp_post and fp_pre[k] == fp_post[k])
    cv_only_same = sorted(k for k in fp_pre if C.tables_pre[k][2] is None and k in fp_post
                          and fingerprint((*C.tables_pre[k][:2], None)) == fingerprint((*core["_tables"][k][:2], None)))
    res = {"columns with identical inputs": same, "cv-only columns (cv model compared)": cv_only_same, "per": {}}
    ok = True
    for cold in COLDS:
        wp, mp = C.mc_pre[cold]
        wq, mq = core["_mc"][cold]
        res["per"][f"{cold} worlds"] = bool(np.array_equal(wp, wq))
        ok &= res["per"][f"{cold} worlds"]
        for m in MODELS:
            cp, Mp = mp[m]
            cq, Mq = mq[m]
            jp, jq = jmap(cp), jmap(cq)
            names = ["A", "B"] + [f"nm_{k}" for k in same]
            if m == "cv":
                names += [f"nm_{k}" for k in cv_only_same]
            for c in names:
                if c in jp and c in jq:
                    eq = bool(np.array_equal(Mp[:, jp[c]], Mq[:, jq[c]]))
                    res["per"][f"{cold} {m} {c}"] = eq
                    ok &= eq
    res["pass"] = bool(ok)
    return res


def k4_prime(C, core):
    """K4' (after the marker): the rehearsal record's world block W5 (S_g6', B') vs (S_g5, B') and WG (S_g6' bridge, B') vs (S_g, B'),
    every model, both cold slots, 1e-12."""
    reh = json.loads(REHEARSAL.read_text())["world"]
    out = {}
    for pair, (new, old) in {"W5": ("nm_S_g6", "nm_S_g5"), "WG": ("nm_S_g6br", "nm_S_g")}.items():
        for cold in COLDS:
            mine = {m: world_stats(core["_mc"][cold][1][m][1], jmap(core["_mc"][cold][1][m][0]), new, old, "nm_Bp_P") for m in MODELS}
            c = compare_leaves(mine, reh[pair][cold])
            out[f"{pair} {cold}"] = {"values": c["values"], "missing": len(c["missing"]), "pass": c["pass"],
                                     "within_1e-12": c["pass"]}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def strip_core(core):
    return {k: v for k, v in core.items() if not k.startswith("_")}


# =====================================================================================================================================
# markdown
PANEL_KEY = "X - B'"
K4P = "K4'"


def fmt(x, nd=5):
    return "—" if x is None else f"{x:+.{nd}f}"


def md_header(rec, title):
    return [f"# {title}", "", f"- 写出 {rec.get('finished_utc')}（UTC；AZ = UTC−7）；读数器 read_bslot.py sha256 {rec['reader_sha256']}",
            f"- 登记：冻结前缀 {rec['registration']['frozen_prefix_sha256'][:16]}…，全文件 {rec['registration']['file_sha256'][:16]}…，"
            f"附录 R18 与 R18-l 在：{rec['registration']['appendix_R18_and_R18_l']}；本读数器 sha 已登记：{rec['registration']['reader_registered']}",
            f"- 峰值 RSS {rec.get('peak_rss_gb', 0):.1f} GB；用时 {rec.get('runtime_s', 0):.0f} s；内存入场 {rec.get('admission')}", ""]


def md_known(ka):
    out = ["## 已知答案（标记之前）", ""]
    for k, v in ka.items():
        if k in ("failed", "pass"):
            continue
        p = v.get("pass")
        extra = ""
        if k.startswith("K1") or k.startswith("K3"):
            extra = "；".join(f"{c} {v[c]['values']} 个数 最大差 {v[c]['max_abs_diff']:.2e}" for c in COLDS)
        elif k.startswith("K2"):
            extra = "；".join(f"{c} 最大差 {v[c]['max_abs_diff']:.2e}" for c in COLDS)
        elif k.startswith("K4"):
            extra = (f"d_ext 差 {v['d_ext_diff']:.1e}，se_ext 差 {v['se_ext_diff']:.1e}（容差 1e-15）；A′ 统计量 {v['a_prime_statistic']} = 记录 "
                     f"{v['a_prime_statistic_record']}")
        elif k.startswith("K7"):
            extra = "；".join(f"{c} 差 {v[c]['diff']:+.2e}（3 × d_mc_se = {v[c]['3 x d_mc_se']:.1e}）" for c in COLDS)
            p = "只报告"
        elif k == "K-tau":
            extra = "；".join(f"{kk} {'过' if vv['pass'] else '不过'}" for kk, vv in v.items() if isinstance(vv, dict))
        out.append(f"- {k}：{'过' if p is True else ('不过' if p is False else p)}" + (f"（{extra}）" if extra else ""))
    out.append(f"- 全部（K7 只报告）：{'过' if ka['pass'] else '不过：' + '、'.join(ka['failed'])}")
    return out + [""]


def md_core(core, formal):
    out = []
    cands = core["candidates"]
    out += ["## 候选（对 B′，A = S_g5；冷槽 dpm_rowkey）", "",
            "| 候选 | ΔE_cv | ΔE_ext | ΔE_ext2 | J | ΔP cv（H_shift / H_sel / 不可知） | ΔP ext（同） | L4 A_np / A_x | L5 中间档 V_X − V_B′ | L0 L1 L2 L3 L4 L5 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n in CANDS:
        c = cands[n]
        L = c["lines"]
        d = c["dE"][LINE_COLD]
        dp = c["dP_line_cold"]
        l5 = L["L5"].get("V_X - V_Bp")
        flags = " ".join(("✓" if L[k]["pass"] else ("—" if L[k]["pass"] is None else "✗")) for k in ("L0", "L1", "L2", "L3", "L4", "L5"))
        out.append(f"| {c['label']} | {fmt(d['cv']['d'])} | {fmt(d['ext']['d'])} | {fmt(d['ext2']['d'])} | {fmt(c['J'])} | "
                   + " / ".join(fmt(dp["cv"][h], 4) for h in LINE_HYPS) + " | " + " / ".join(fmt(dp["ext"][h], 4) for h in LINE_HYPS)
                   + f" | {fmt(L['L4']['A_np value'], 4)} / {fmt(L['L4']['A_x value'], 4)} | {fmt(l5) if l5 is not None else '无公榜'} | {flags} |")
    out += ["", "- L4 的 A_np 来源：" + "；".join(f"{cands[n]['label']}：{cands[n]['lines']['L4']['A_np (source)']}（n {cands[n]['guards']['A_np n']}，"
                                              f"A_x n {cands[n]['guards']['A_x n']}）" for n in CANDS)]
    out.append("- 默认 GuardSpec()（−.005）只报告：" + "；".join(
        f"{cands[n]['label']} {'过' if cands[n]['guards']['default GuardSpec() (report)']['ok'] else '不过'}" for n in CANDS))
    out.append("- 世界模型逐位核对（自跑 monte_carlo = world()）：" + ("过" if core["own_mc_equals_world"]["pass"] else "不过"))
    out += ["", "### 只报告", ""]
    for n in CANDS:
        c = cands[n]
        mo = c["moments_line_cold"]
        out.append(f"- {c['label']}：均值项 cv {fmt(mo['cv']['m'])} / ext {fmt(mo['ext']['m'])}；世界间 SD cv {mo['cv']['s']:.5f} / ext {mo['ext']['s']:.5f}；"
                   f"P(X > A) cv {mo['cv']['P_X_gt_A']:.3f} / ext {mo['ext']['P_X_gt_A']:.3f}；ext_ma {fmt(c['dE'][LINE_COLD]['ext_ma']['d'])}，"
                   f"ext2_ma {fmt(c['dE'][LINE_COLD]['ext2_ma']['d'])}；存储 dpm 槽 cv {fmt(c['dE']['dpm']['cv']['d'])} / ext {fmt(c['dE']['dpm']['ext']['d'])}；"
                   f"H_mid cv {fmt(c['dP_line_cold']['cv']['H_mid'], 4)}")
        out.append("  - L5 三档（cv 矩）：" + "；".join(
            f"{st} " + (fmt(v['V_X - V_Bp']) if v["V_X - V_Bp"] is not None else
                        f"无公榜：f(m,s) {v['V_X']['f(m,s)']:.5f}，f(m,√(s²+τ²)) {v['V_X']['f(m,sqrt(s^2+tau^2))']:.5f}")
            for st, v in c["L5_cv"].items()))
        se = c["approx_sampling_SE (report)"]
        out.append(f"  - 近似抽样 SE：ext {se['ext']['approx SE']:.5f}（P {se['ext']['P(X > A) ext']:.3f} × 分子自助 {se['ext']['SE(mean term)']:.5f}）；cv {se['cv']}")
    rep = core["report_only"]
    br = rep["bridge column S_g6′ (ext_rr_g6 rr_N_pk) vs B′"][LINE_COLD]
    out.append(f"- S_g6′ 桥列（只报告）ΔE：cv {fmt(br['cv']['d'])}，ext {fmt(br['ext']['d'])}，ext2 {fmt(br['ext2']['d'])}")
    tw = rep["run-noise twin S_g5r = clip(S_g5 + d12(4090 vs G5x)) vs B′"]
    out.append(f"- 运行噪声孪生 S_g5r ΔE：cv {fmt(tw['cv']['d'])}，ext {fmt(tw['ext']['d'])}，ext2 {fmt(tw['ext2']['d'])}")
    f14 = rep["cv world on folds 1-4 only (masks intersected; report)"]
    out.append("- 只用第 1–4 折的 cv 世界 ΔE：" + "；".join(f"{cands[n]['label']} {fmt(f14[n]['d'])}" for n in CANDS))
    for n in CANDS:
        p = cands[n]["guards"]["panels X - B' (raw; n)"]
        out.append(f"- {cands[n]['label']} − B′ 面板（raw）：" + "；".join(f"{v} {fmt(p[v][PANEL_KEY][0], 4)}（n {p[v]['n']}）" for v in p))
    return out + [""]


def md_decision(dec):
    t = dec["trace"]
    out = ["## 决定（R18-f；纯函数，--decide 可由本 read.json 重算）", "",
           f"- **选择：{dec['choice']}**（{dec['choice_kind']}）；动作：{dec['action']}",
           f"- S_g6′ 不合格时的回退：{dec['fallback_if_S_g6p_ineligible']}",
           f"- P = {t['P']}；零成本 = {t['zero_cost']}；要提交 = {t['to_submit']}；待出分 = {t['pending']}",
           f"- 排除：{t['excluded'] or '无'}", f"- J：{ {k: round(v, 6) for k, v in t['J'].items()} }",
           f"- 成本门槛 / 平局：{t['choose']}"]
    if t["L5"]:
        out.append("- L5（中间档）：" + "；".join(f"{k} {v['V_X - V_Bp']:+.6f} → {'过' if v['pass'] else '否决'}" for k, v in t["L5"].items()))
    if t["flags"]:
        out.append("- 标记：" + "；".join(t["flags"]))
    return out + [""]


DISCLOSURE = [
    "## 披露（R18-k，照录要点）", "",
    "- 甲 cv 的两个主数（S_g6′ +.00175、S_g +.00046）与 S_g 的 ext +.00113 / ext2 +.00212 已在 12-08 的探索里看过（fable_consult.md 1.2 节）；"
    "K6 复现的正是这些数。",
    "- S_g6′ 外部集的 X 线、d12_6 的均值（K4）在标记之前已公开；r12_g7 演练记录的 W5 几乎决定 ΔE_ext(S_g6′)，主会话按“看过”处理："
    "**甲的 ext 部分不是盲读**（R18-l 第 11 条）。",
    "- 设计 v1 第 8 节在定线之前做过先验算术（prior_v1.py 8b8f5afe…；K-τ (v) 只核接线）；L5 照 R14 原句进线（中间档）。",
    "- 选择偏差：S_g5 与 S_g6′ 都按同批 CV 选出（方向见 R18-k）；J 取 cv 与 ext 的平均，部分对消。",
    "- 噪声与赢家诅咒：近孪生的 ΔE 抽样 SE cv 约 .00035–.00065、ext 约 .0009–.0012，J 约 .0005；+.0003 是期望值 / 成本门槛，不防噪声。",
    "- 世界模型第①类只看 A_e180（故设 L4）；L5 的共轭隐含“公榜是隐藏测试的随机子样”，只作否决、不作挑选。",
    "- 读数器实现者没有在真数据上算或印标记之后的新量（空跑里候选列 := B′ 或 := A）。", ""]


# =====================================================================================================================================
def run(args):
    me = sha256(__file__)
    mode = "formal" if args.scenario == 1 else ("kat" if args.kat else f"dry-{args.dry}")
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT} (the readers' archived paths are relative to it)")
    rec = {"kind": "bslot_read", "scenario": 1, "mode": mode, "reader_sha256": me, "reader_path": str(Path(__file__).resolve()),
           "worlds": N_WORLDS, "prior": "FR", "seed": 1, "started_utc": utc_now()}
    if mode == "formal":
        existing = [str(p) for p in (READ_JSON, READ_MD, READ_STARTED, READ_STOPPED) if p.exists()]
        if existing:
            refuse(f"the reading runs once; these exist: {existing}")
        if datetime.now(timezone.utc) >= parse_utc(READ_START_DEADLINE_UTC):
            refuse("past 12-11 12:00 AZ (R18-h): the reading is not started; the main session records 甲未读, B = B′")
    reg, reg_text = registration_state(me, need_me=(mode == "formal"))
    rec["registration"] = reg
    if mode == "formal":
        rec["supplement_1_records"] = formal_record_checks(me, reg_text)
    rec["admission"] = admit(args.max_wait_min)
    if mode == "formal" and datetime.now(timezone.utc) >= parse_utc(READ_START_DEADLINE_UTC):
        refuse("past 12-11 12:00 AZ after the memory wait (R18-h)")
    try:
        import pyarrow as pa
        pa.set_cpu_count(4)
        pa.set_io_thread_count(4)
    except Exception:
        pass
    C = load_all(mode, reg_text)
    rec["scripts"] = C.scripts
    rec["inputs_sha256"] = C.inputs
    rec["inputs_sha256 (r12_check pins)"] = C.inputs_r12
    rec["preconditions"] = C.pre
    per_molecule_frames(C)
    rec["global_checks"] = builtin_checks(C)
    log("built-in checks: " + ("all pass" if rec["global_checks"]["pass"] else "FAILED " + "; ".join(rec["global_checks"]["failed"])))
    if not rec["global_checks"]["pass"]:
        rec["pass"] = False
        return rec, C, "prefail"
    rec["known_answers"] = known_answers(C)
    log("known answers: " + ("all pass" if rec["known_answers"]["pass"] else "FAILED " + "; ".join(rec["known_answers"]["failed"])))
    if not rec["known_answers"]["pass"]:
        rec["pass"] = False
        return rec, C, "prefail"
    if mode == "kat":
        rec["pass"] = True
        return rec, C, "kat"
    dry = {}
    for kind in (("b", "a") if mode == "formal" else (args.dry,)):
        core = reading_core(C, kind)
        chk, dec = dry_expectations(C, core, kind)
        inv = invariance(C, core)
        dry[kind] = {"expectations": chk, "invariance (report in dry)": inv, "decision": dec, "pass": bool(chk["pass"])}
        if mode != "formal":
            dry[kind]["core"] = strip_core(core)
        log(f"dry {kind}: " + ("pass" if chk["pass"] else "FAIL") + f"; decision {dec['choice']}")
    rec["dry_runs"] = dry
    if not all(v["pass"] for v in dry.values()):
        rec["pass"] = False
        return rec, C, "prefail"
    if mode != "formal":
        rec["pass"] = True
        return rec, C, "dry"
    # ---- the marker (once), then the new quantities
    if datetime.now(timezone.utc) >= parse_utc(READ_START_DEADLINE_UTC):
        refuse("past 12-11 12:00 AZ before the marker (R18-h)")
    READ1.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(READ_STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        refuse(f"{READ_STARTED} exists: the reading has been started once already")
    os.write(fd, f"{utc_now()} pid {os.getpid()} read_bslot.py {me}\n".encode())
    os.close(fd)
    rec["marker"] = {"file": str(READ_STARTED), "created_utc": utc_now()}
    log(f"every check passed; {READ_STARTED} created (the reading starts now, once)")
    try:
        core = reading_core(C, "formal")
        post = {"own monte_carlo = world() bit for bit": {"pass": core["own_mc_equals_world"]["pass"]},
                "K4'": k4_prime(C, core), "invariance": invariance(C, core)}
        post["pass"] = all(v["pass"] for v in post.values())
    except Exception as e:      # after the marker: a stopped record without any new quantity
        rec["post_marker_checks"] = {"exception": f"{type(e).__name__}: {e}"[:500], "traceback_tail": traceback.format_exc()[-1500:], "pass": False}
        rec["stopped"] = "an exception after the marker: no decision; B stays B′; the main session rules"
        return rec, C, "stopped"
    rec["post_marker_checks"] = {k: (v if k != "invariance" else {"pass": v["pass"], "columns": v["columns with identical inputs"]})
                                 for k, v in post.items()}
    if not post["pass"]:
        rec["stopped"] = "a check after the marker failed: no decision; B stays B′; the main session rules"
        return rec, C, "stopped"
    out = strip_core(core)
    rec["candidates"] = out["candidates"]
    rec["B_prime"] = out["B_prime"]
    rec["report_only"] = out["report_only"]
    rec["own_mc_equals_world"] = out["own_mc_equals_world"]
    rec["decide_inputs"] = out["decide_inputs"]
    try:
        rec["decision"] = decide(out["decide_inputs"], {"now_utc": utc_now()})
    except Exception as e:      # the reading stands; the decision is recomputed with --decide
        rec["decision"] = None
        rec["decision_error"] = f"{type(e).__name__}: {e}"[:500]
    rec["pass"] = True
    return rec, C, "formal"


def formal_md(rec):
    pm = rec["post_marker_checks"]
    md = md_header(rec, "B 槽读数 甲（A = S_g5；R18 + R18-l）") + md_known(rec["known_answers"])
    md += ["## 两次正式空跑（进程内，标记之前）", ""] + [f"- 空跑 {k}：{'过' if v['pass'] else '不过'}；决定 {v['decision']['choice']}"
                                                     for k, v in rec["dry_runs"].items()] + [""]
    md += ["## 标记之后的核对", "", f"- 自跑 monte_carlo = world() 逐位：{'过' if pm['own monte_carlo = world() bit for bit']['pass'] else '不过'}",
           f"- K4′（演练记录 W5 / WG，1e-12）：{'过' if pm[K4P]['pass'] else '不过'}",
           f"- 不变性（加 S_g6′ 外部列前后，已有列逐位相同）：{'过' if pm['invariance']['pass'] else '不过'}", ""]
    md += md_core({"candidates": rec["candidates"], "report_only": rec["report_only"], "own_mc_equals_world": rec["own_mc_equals_world"]}, True)
    if rec.get("decision"):
        md += md_decision(rec["decision"])
    else:
        md += ["## 决定", "", f"- 没有决定：{rec.get('decision_error')}（以 --decide 由 read.json 重算）", ""]
    return "\n".join(md + DISCLOSURE) + "\n"


def finish(rec, outcome, t0):
    rec["finished_utc"] = utc_now()
    rec["runtime_s"] = round(time.time() - t0, 1)
    rec["peak_rss_gb"] = round(peak_rss_gb(), 2)
    mode = rec["mode"]
    if outcome == "stopped":
        keep = ("kind", "scenario", "mode", "reader_sha256", "reader_path", "worlds", "prior", "seed", "started_utc", "registration",
                "supplement_1_records", "admission", "scripts", "inputs_sha256", "inputs_sha256 (r12_check pins)", "preconditions",
                "global_checks", "known_answers", "dry_runs", "marker", "post_marker_checks", "stopped", "finished_utc", "runtime_s",
                "peak_rss_gb")
        stopped = {k: rec[k] for k in keep if k in rec}
        if "dry_runs" in stopped:
            stopped["dry_runs"] = {k: {"pass": v["pass"]} for k, v in stopped["dry_runs"].items()}
        digest = write_json(READ_STOPPED, stopped)
        log(f"STOPPED ({READ_STOPPED}, sha256 {digest}): {rec['stopped']}")
        return 1
    if mode == "formal" and outcome == "prefail":
        p = READ1 / f"prestop_{rec['finished_utc'].replace(':', '')}.json"
        digest = write_json(p, rec)
        log(f"a check before the marker failed: nothing read ({p}, sha256 {digest})")
        return 4
    if mode == "formal":
        js = write_json(READ_JSON, rec)          # the record first: the markdown cannot lose a reading
        try:
            text = formal_md(rec)
        except Exception as e:
            text = f"# B 槽读数 甲\n\n- read.md 生成出错（{type(e).__name__}: {e}）；以 read.json 为准（sha256 {js}）\n"
        mds = write_atomic(READ_MD, text)
        log(f"written {READ_JSON} (sha256 {js}) and {READ_MD} (sha256 {mds})")
        dec = rec.get("decision") or {}
        print(json.dumps(clean({"decision": {k: dec.get(k) for k in ("choice", "choice_kind", "action", "fallback_if_S_g6p_ineligible")}}),
                         ensure_ascii=False, indent=1))
        return 0
    if mode == "kat":
        p = KAT_DIR / "kat.json"
        js = write_json(p, rec)
        md = md_header(rec, "B 槽读数器的已知答案（K1–K7、K-τ、线列路径；标记之前，真数据）") + md_known(rec["known_answers"])
        md += ["## 全局核对", ""] + [f"- {k}：{'过' if v.get('pass') else '不过'}" for k, v in rec["global_checks"].items() if isinstance(v, dict)]
        mds = write_atomic(KAT_DIR / "kat.md", "\n".join(md) + "\n")
        log(f"written {p} (sha256 {js}); kat.md sha256 {mds}; pass {rec['pass']}")
        return 0 if rec["pass"] else 4
    kind = mode[-1]
    od = DRY_DIR / kind / "out"
    js = write_json(od / "read.json", rec)
    title = {"b": "候选 := B′", "a": "候选 := A（S_g5）"}[kind]
    md = md_header(rec, f"B 槽读数器 正式空跑（{title}；真表，标记之前）") + md_known(rec.get("known_answers", {"pass": False, "failed": []}))
    if "dry_runs" in rec:
        d = rec["dry_runs"][kind]
        md += ["## 空跑的应有结果", ""] + [f"- {k}：{'过' if v.get('pass') else '不过'}" for k, v in d["expectations"].items() if isinstance(v, dict)]
        md += [f"- 不变性（只报告）：{'过' if d['invariance (report in dry)']['pass'] else '不过'}", ""]
        md += md_core(d["core"], False) + md_decision(d["decision"])
    mds = write_atomic(od / "read.md", "\n".join(md) + "\n")
    log(f"written {od / 'read.json'} (sha256 {js}); read.md sha256 {mds}; pass {rec.get('pass')}")
    return 0 if rec.get("pass") else 4


def decide_mode(args):
    r = json.loads(Path(args.reading).read_text(encoding="utf-8"))
    if r.get("mode") not in ("formal", "dry-a", "dry-b") or ("decide_inputs" not in r and "dry_runs" not in r):
        refuse(f"{args.reading}: not a read_bslot.py reading with decide inputs")
    di = r.get("decide_inputs")
    if di is None:      # a dry record: its core's decide inputs
        di = next(iter(r["dry_runs"].values()))["core"]["decide_inputs"]
    state = json.loads(Path(args.state).read_text(encoding="utf-8")) if args.state else {}
    dec = decide(di, state)
    out = {"kind": "bslot_decide", "reading": str(args.reading), "reading_sha256": sha256(args.reading), "decider_sha256": sha256(__file__),
           "written_utc": utc_now(), "decision": dec}
    if args.out:
        o = Path(args.out).resolve()
        if o in (READ_JSON.resolve(), READ_MD.resolve(), READ_STARTED.resolve(), READ_STOPPED.resolve()):
            refuse("--out must not be the reading's own files")
        write_json(o, out)
    print(json.dumps(clean(out), ensure_ascii=False, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", type=int, choices=[1, 2])
    ap.add_argument("--kat", action="store_true")
    ap.add_argument("--dry", choices=["b", "a"])
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--reading", help="--decide: the read.json")
    ap.add_argument("--state", help="--decide: the state JSON")
    ap.add_argument("--out", help="--decide: write the decision here too")
    ap.add_argument("--max-wait-min", type=float, default=240.0, help="memory admission: give up after this many minutes (exit 5)")
    args = ap.parse_args()
    try:
        if args.decide:
            if not args.reading or args.scenario or args.kat or args.dry:
                refuse("--decide takes --reading (and --state, --out) only")
            sys.exit(decide_mode(args))
        if args.scenario == 2:
            refuse("R18-l item 4: 乙 is not read (only 甲, --scenario 1)")
        if sum(bool(x) for x in (args.scenario, args.kat, args.dry)) != 1:
            refuse("give exactly one of --scenario 1, --kat, --dry b|a, --decide")
        t0 = time.time()
        try:
            rec, _, outcome = run(args)
        except PreMarkerFail as e:
            print(f"CHECK FAILED BEFORE THE MARKER (nothing read): {e}", file=sys.stderr, flush=True)
            sys.exit(4)
        sys.exit(finish(rec, outcome, t0))
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
